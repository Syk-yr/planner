"""CUDA-synchronized timing adapter for the existing Pluto planner."""

from __future__ import annotations

import time
from typing import Any

import torch

from runtime_benchmark.planners import _RuntimeBenchmarkMixin, _prediction_horizon
from src.planners.pluto_planner import PlutoPlanner


class TimedPlutoPlanner(_RuntimeBenchmarkMixin, PlutoPlanner):
    """Run Pluto unchanged while recording model and complete-planner latency."""

    runtime_planner_label = "PLUTO"
    runtime_nfe_module_path = None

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

        # Pluto calls model.forward(...) directly, which bypasses nn.Module hooks.
        # Replace only this instance method with a pickle-safe bound method so the
        # timing covers the complete PlanningModel forward path.
        self._runtime_model_pre_hook.remove()
        self._runtime_model_post_hook.remove()
        self._runtime_original_pluto_forward = self._planner.forward
        self._planner.forward = self._runtime_timed_pluto_forward

    def _runtime_timed_pluto_forward(self, *args: Any, **kwargs: Any) -> Any:
        self._runtime_cuda_sync()
        start_ns = time.perf_counter_ns()
        output = self._runtime_original_pluto_forward(*args, **kwargs)
        self._runtime_cuda_sync()
        self._runtime_model_call_ms.append((time.perf_counter_ns() - start_ns) / 1e6)
        self._runtime_output_horizon = _prediction_horizon(output)
        self._runtime_nfe_count += 1
        return output

    def _runtime_cuda_sync(self) -> None:
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.synchronize()

    def _runtime_solver_steps(self) -> int:
        return 1

    def _runtime_native_future_len(self) -> int:
        return int(self._planner.future_steps)
