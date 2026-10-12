"""CUDA-synchronized timing wrappers for the three existing planners.

This module deliberately subclasses the project planners instead of modifying them.
Each JSONL row is one measured nuPlan planning tick after the configured warm-up.
"""

from __future__ import annotations

import json
import os
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch

from diffusion_planner.planner.planner import DiffusionPlanner
from flow_planner.planner import FlowPlanner
from hdp_nuplan.planner.planner_drift import HyperDriftPlanner


def _nested_attr(obj: Any, dotted_path: str) -> Optional[Any]:
    for name in dotted_path.split("."):
        if not hasattr(obj, name):
            return None
        obj = getattr(obj, name)
    return obj


def _prediction_horizon(output: Any) -> Optional[int]:
    """Find a trajectory tensor and return its time dimension."""
    if torch.is_tensor(output):
        if output.ndim >= 2 and output.shape[-1] in (3, 4):
            return int(output.shape[-2])
        return None
    if isinstance(output, dict):
        for key in ("prediction_all", "prediction", "pred_all"):
            if key in output:
                horizon = _prediction_horizon(output[key])
                if horizon is not None:
                    return horizon
        for value in output.values():
            horizon = _prediction_horizon(value)
            if horizon is not None:
                return horizon
        return None
    if isinstance(output, (tuple, list)):
        for value in reversed(output):
            horizon = _prediction_horizon(value)
            if horizon is not None:
                return horizon
    return None


class _RuntimeBenchmarkMixin:
    """Measure top-level model and complete planner latency without changing behavior."""

    runtime_planner_label = "planner"
    runtime_nfe_module_path: Optional[str] = None

    def _setup_runtime_benchmark(
        self,
        runtime_log_path: str,
        runtime_warmup_steps: int = 10,
        runtime_max_measurements: int = 80,
        runtime_run_id: str = "",
    ) -> None:
        self._runtime_log_path = Path(runtime_log_path).expanduser()
        self._runtime_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._runtime_warmup_steps = int(runtime_warmup_steps)
        self._runtime_max_measurements = int(runtime_max_measurements)
        self._runtime_run_id = str(runtime_run_id or os.environ.get("RUNTIME_BENCHMARK_RUN_ID", ""))
        self._runtime_call_index = 0
        self._runtime_measurement_index = 0
        self._runtime_model_call_ms: list[float] = []
        self._runtime_output_horizon: Optional[int] = None
        self._runtime_nfe_count = 0

        self._runtime_model_start_ns: Optional[int] = None
        self._runtime_model_pre_hook = self._planner.register_forward_pre_hook(
            self._runtime_model_start
        )
        self._runtime_model_post_hook = self._planner.register_forward_hook(
            self._runtime_model_finish
        )

        nfe_module = (
            _nested_attr(self._planner, self.runtime_nfe_module_path)
            if self.runtime_nfe_module_path
            else None
        )
        self._runtime_nfe_hook = None
        if isinstance(nfe_module, torch.nn.Module):
            self._runtime_nfe_hook = nfe_module.register_forward_pre_hook(self._runtime_count_nfe)

    def _runtime_count_nfe(self, _module: torch.nn.Module, _inputs: Any) -> None:
        self._runtime_nfe_count += 1

    def _runtime_model_start(self, _module: torch.nn.Module, _inputs: Any) -> None:
        self._runtime_cuda_sync()
        self._runtime_model_start_ns = time.perf_counter_ns()

    def _runtime_model_finish(
        self, _module: torch.nn.Module, _inputs: Any, output: Any
    ) -> None:
        self._runtime_cuda_sync()
        if self._runtime_model_start_ns is not None:
            elapsed_ms = (time.perf_counter_ns() - self._runtime_model_start_ns) / 1e6
            self._runtime_model_call_ms.append(elapsed_ms)
        self._runtime_output_horizon = _prediction_horizon(output)

    def _runtime_cuda_sync(self) -> None:
        if torch.cuda.is_available() and str(getattr(self, "_device", "")).startswith("cuda"):
            torch.cuda.synchronize()

    def _runtime_solver_steps(self) -> int:
        return 1

    def _runtime_native_future_len(self) -> Optional[int]:
        config = getattr(self, "_config", None)
        if config is not None:
            if hasattr(config, "future_len"):
                return int(config.future_len)
            if hasattr(config, "model") and hasattr(config.model, "future_len"):
                return int(config.model.future_len)
        planner_params = getattr(getattr(self, "_planner", None), "planner_params", None)
        if isinstance(planner_params, dict) and "future_len" in planner_params:
            return int(planner_params["future_len"])
        return None

    def _runtime_record(self, current_input: Any, planner_ms: float) -> None:
        model_ms = float(sum(self._runtime_model_call_ms))
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        sampling = getattr(self, "_future_trajectory_sampling", None)
        checkpoint = getattr(
            self, "_ckpt_path", getattr(self, "_planner_ckpt", "")
        )
        device = getattr(self, "_device", getattr(self, "device", ""))
        row = {
            "schema_version": 1,
            "run_id": self._runtime_run_id,
            "planner": self.runtime_planner_label,
            "scenario_token": str(getattr(current_input, "token", "")),
            "map_name": str(getattr(current_input, "map_name", "")),
            "iteration": int(current_input.iteration.index),
            "call_index": int(self._runtime_call_index),
            "measurement_index": int(self._runtime_measurement_index),
            "model_ms": model_ms,
            "planner_ms": float(planner_ms),
            "pre_post_ms": max(float(planner_ms) - model_ms, 0.0),
            "top_model_calls": len(self._runtime_model_call_ms),
            "model_nfe": int(self._runtime_nfe_count),
            "solver_steps": int(self._runtime_solver_steps()),
            "prediction_horizon_points": self._runtime_output_horizon,
            "native_future_len": self._runtime_native_future_len(),
            "trajectory_sampling_num_poses": (
                int(sampling.num_poses) if sampling is not None else None
            ),
            "checkpoint": str(checkpoint or ""),
            "scorer_checkpoint": str(getattr(self, "_scorer_ckpt_path", "") or ""),
            "device": str(device),
            "gpu": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        with self._runtime_log_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    def compute_planner_trajectory(self, current_input: Any) -> Any:
        self._runtime_model_call_ms = []
        self._runtime_output_horizon = None
        self._runtime_nfe_count = 0
        self._runtime_cuda_sync()
        start_ns = time.perf_counter_ns()
        with torch.inference_mode():
            trajectory = super().compute_planner_trajectory(current_input)
        self._runtime_cuda_sync()
        planner_ms = (time.perf_counter_ns() - start_ns) / 1e6

        should_record = (
            self._runtime_call_index >= self._runtime_warmup_steps
            and self._runtime_measurement_index < self._runtime_max_measurements
        )
        if should_record:
            self._runtime_record(current_input, planner_ms)
            self._runtime_measurement_index += 1
        self._runtime_call_index += 1
        return trajectory


class TimedHyperDriftPlanner(_RuntimeBenchmarkMixin, HyperDriftPlanner):
    runtime_planner_label = "Drift Planner"
    # forward_modes is called directly, so hook its first projection once per pass.
    runtime_nfe_module_path = "decoder.decoder.drift_net.preproj"

    def __init__(
        self,
        *args: Any,
        runtime_log_path: str,
        runtime_warmup_steps: int = 10,
        runtime_max_measurements: int = 80,
        runtime_run_id: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._setup_runtime_benchmark(
            runtime_log_path,
            runtime_warmup_steps,
            runtime_max_measurements,
            runtime_run_id,
        )


class TimedFlowPlanner(_RuntimeBenchmarkMixin, FlowPlanner):
    runtime_planner_label = "Flow Planner"
    runtime_nfe_module_path = "model_decoder"

    def __init__(
        self,
        *args: Any,
        runtime_log_path: str,
        runtime_warmup_steps: int = 10,
        runtime_max_measurements: int = 80,
        runtime_run_id: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._setup_runtime_benchmark(
            runtime_log_path,
            runtime_warmup_steps,
            runtime_max_measurements,
            runtime_run_id,
        )

    def _runtime_solver_steps(self) -> int:
        return int(self._planner.flow_ode.sample_params["sample_steps"])

    def planner_input_to_model_inputs(self, planner_input: Any) -> Any:
        data = super().planner_input_to_model_inputs(planner_input)
        expected_dim = len(self._config.normalization_stats.ego_current.mean)
        actual_dim = int(data.ego_current.shape[-1])
        if actual_dim < expected_dim:
            raise ValueError(
                f"Flow ego_current has {actual_dim} features, but checkpoint statistics "
                f"require {expected_dim}"
            )
        if actual_dim > expected_dim:
            # The online DataProcessor currently appends vehicle-size/type fields that
            # are absent from this checkpoint's saved normalization/model schema.
            data.ego_current = data.ego_current[..., :expected_dim]
        return data


class TimedDiffusionPlanner(_RuntimeBenchmarkMixin, DiffusionPlanner):
    runtime_planner_label = "Diffusion Planner"
    runtime_nfe_module_path = "decoder.decoder.dit"

    def __init__(
        self,
        *args: Any,
        runtime_log_path: str,
        runtime_warmup_steps: int = 10,
        runtime_max_measurements: int = 80,
        runtime_run_id: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._setup_runtime_benchmark(
            runtime_log_path,
            runtime_warmup_steps,
            runtime_max_measurements,
            runtime_run_id,
        )

    def _runtime_solver_steps(self) -> int:
        # Diffusion-Planner's decoder calls dpm_sampler without overriding its default.
        return 10
