
import warnings
import torch
import numpy as np
import logging
from typing import Deque, Dict, List, Type
from pathlib import Path
warnings.filterwarnings("ignore", category=RuntimeWarning)
logger = logging.getLogger(__name__)
import os
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.utils.interpolatable_state import InterpolatableState
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.simulation.observation.observation_type import Observation, DetectionsTracks
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner, PlannerInitialization, PlannerInput, PlannerReport
)
from hdp_nuplan.planner.render.scenario_manager.scenario_manager import ScenarioManager
from hdp_nuplan.planner.render.nuplan_scenario_render import NuplanScenarioRender
from hdp_nuplan.model.drift_utils.draw import *
from hdp_nuplan.model.hyper_drift_planner import Hyper_Drift_Planner
from hdp_nuplan.data_process.data_processor import DataProcessor
from hdp_nuplan.utils.config import Config
from hdp_nuplan.planner.pdm_score.pdm_scorer import PDMSimpleReranker
from hdp_nuplan.planner.pdm_score.utils.pdm_array_representation import local_xycs_to_global_xycs
from hdp_nuplan.planner.refine import ExternalSTRPDMRefiner
from hdp_nuplan.model.score_head import Mode_Scorer, PDM_Mode_Scorer, Safety_Gated_Mode_Scorer
from copy import deepcopy
from dataclasses import dataclass
from hdp_nuplan.planner.candidate_feasibility import candidate_checks, scene_metrics


@dataclass(frozen=True)
class CandidateFeasibilityReport(PlannerReport):
    candidate_metrics: dict

    def compute_summary_statistics(self):
        stats = PlannerReport(self.compute_trajectory_runtimes).compute_summary_statistics()
        stats.update({f"candidate_eval_{key}": value for key, value in self.candidate_metrics.items()})
        return stats


def identity(ego_state, predictions):
    return predictions


class HyperDriftPlanner(AbstractPlanner):
    def __init__(
            self,
            config: Config,
            ckpt_path: str,

            past_trajectory_sampling: TrajectorySampling, 
            future_trajectory_sampling: TrajectorySampling,

            enable_ema: bool = True,
            device: str = "cpu",
            scorer_ckpt_path: str = None,
            enable_refine: bool =  False,
            render: bool = False,
            save_dir=None,
            evaluate_candidates: bool = False,
        ):

        assert device in ["cpu", "cuda"], f"device {device} not supported"
        if device == "cuda":
            assert torch.cuda.is_available(), "cuda is not available"
        self._render = render
        self._evaluate_candidates = evaluate_candidates
        self._imgs = []
        self._render_candidate_topk = int(getattr(config, "render_candidate_topk", 20))

        self._future_horizon = future_trajectory_sampling.time_horizon # [s] 
        self._step_interval = future_trajectory_sampling.time_horizon / future_trajectory_sampling.num_poses # [s]
        
        self._config = config
        self._ckpt_path = ckpt_path
        self._scorer_ckpt_path = scorer_ckpt_path

        self._past_trajectory_sampling = past_trajectory_sampling
        self._future_trajectory_sampling = future_trajectory_sampling

        self._ema_enabled = enable_ema
        self._device = device

        self._planner = Hyper_Drift_Planner(config)

        self._scorer = None
        if self._scorer_ckpt_path is not None:
            scorer_type = getattr(config, "scorer_type", "gt")
            if scorer_type == "pdm":
                self._scorer = PDM_Mode_Scorer(config)
            elif scorer_type == "safety":
                self._scorer = Safety_Gated_Mode_Scorer(config)
            else:
                self._scorer = Mode_Scorer(config)

        self.data_processor = DataProcessor(config)
        
        self.observation_normalizer = config.observation_normalizer

        self._enable_refine = bool(enable_refine)
        self._refine_fail_fast = bool(getattr(config, "refine_fail_fast", False))
        self._refine_log_interval = int(getattr(config, "refine_log_interval", 50))
        self._refine_attempts = 0
        self._refine_successes = 0
        self._refine_failures = 0
        self.pdm_reranker = None
        self.refiner = None

        self.idx = 1
        if render:
            self._scene_render = NuplanScenarioRender()
            if save_dir is not None:
                self.video_dir = Path(save_dir)
            else:
                self.video_dir = Path(os.getcwd())
            self.video_dir.mkdir(exist_ok=True, parents=True)

    def name(self) -> str:
        """
        Inherited.
        """
        return "hyper_drift_planner"
    
    def observation_type(self) -> Type[Observation]:
        """
        Inherited.
        """
        return DetectionsTracks

    def initialize(self, initialization: PlannerInitialization) -> None:
        """
        Inherited.
        """
        self._map_api = initialization.map_api
        self._candidate_metrics = None
        self._route_roadblock_ids = initialization.route_roadblock_ids

        if self._ckpt_path is not None:
            state_dict:Dict = torch.load(self._ckpt_path, map_location=self._device)
            
            if self._ema_enabled:
                state_dict = state_dict['ema_state_dict']
            else:
                if "model" in state_dict.keys():
                    state_dict = state_dict['model']
            # use for ddp
            if self._config.ddp:
                model_state_dict = {k[len("module."):]: v for k, v in state_dict.items() if k.startswith("module.")}
            else:
                model_state_dict = state_dict
            self._planner.load_state_dict(model_state_dict)
        else:
            print("load random model")
        
        if self._scorer_ckpt_path is not None:
            ckpt: Dict = torch.load(self._scorer_ckpt_path, map_location=self._device)
            if self._ema_enabled and "scorer_ema_state_dict" in ckpt:
                scorer_state_dict = ckpt["scorer_ema_state_dict"]
            else:
                scorer_state_dict = ckpt["scorer_state_dict"]
            

            scorer_state_dict = {k[len("module."):] if k.startswith("module.") else k: v for k, v in scorer_state_dict.items()}
        
            self._scorer.load_state_dict(scorer_state_dict, strict=True)
            self._scorer.eval()
            self._scorer = self._scorer.to(self._device)
        if self._scorer_ckpt_path is None:
            self.pdm_reranker = PDMSimpleReranker(
                proposal_sampling=TrajectorySampling(num_poses=40, interval_length=0.1),
                trajectory_sampling=TrajectorySampling(num_poses=80, interval_length=0.1),
                map_radius=50.0,
                pred_is_rear_axle=True,          # 如果你的 prediction_all 是 ego center，这里改成 False
                input_includes_current=False,    # prediction_all 通常只包含未来轨迹
            )
            self.pdm_reranker.initialize(initialization)
        if self._enable_refine:
            self.refiner = ExternalSTRPDMRefiner(self._config)
            self.refiner.initialize(initialization)
            logger.info("STR/PDM refine is enabled.")
        
        self._planner.eval()
        self._planner = self._planner.to(self._device)
        self._initialization = initialization
        if self._render:
            self._eval_dt = 0.1
            self._eval_num_frames = 40
            self._scenario_manager = ScenarioManager(
                map_api=initialization.map_api,
                ego_state=None,
                route_roadblocks_ids=initialization.route_roadblock_ids,
                radius=self._eval_dt * self._eval_num_frames * 60 / 4.0,
            )
            self._scene_render.scenario_manager = self._scenario_manager

    def planner_input_to_model_inputs(self, planner_input: PlannerInput) -> Dict[str, torch.Tensor]:
        history = planner_input.history
        traffic_light_data = list(planner_input.traffic_light_data)
        model_inputs = self.data_processor.observation_adapter(history, traffic_light_data, self._map_api, self._route_roadblock_ids, self._device)

        return model_inputs

    def outputs_to_trajectory(self, outputs: Dict[str, torch.Tensor], ego_state_history: Deque[EgoState]) -> List[InterpolatableState]:    

        predictions = outputs['prediction'][0].detach().cpu().numpy().astype(np.float64) # T, 4
        heading = np.arctan2(predictions[:, 3], predictions[:, 2])[..., None]
        predictions = np.concatenate([predictions[..., :2], heading], axis=-1) 
        self._future_horizon =  predictions.shape[0] * self._step_interval

        states = transform_predictions_to_states(predictions, ego_state_history, self._future_horizon, self._step_interval)

        return states
    
    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        """
        Inherited.
        """
        inputs = self.planner_input_to_model_inputs(current_input)

        raw_inputs = deepcopy(inputs)

        inputs = self.observation_normalizer(inputs)
        refined_trajectory = None
        with torch.inference_mode():        
            _, outputs = self._planner(inputs)
            batch_size = inputs["neighbor_agents_past"].shape[0]
            ego_state, _ = current_input.history.current_state
            pred_local_all = outputs["prediction_all"]
            if self._evaluate_candidates and current_input.iteration.index == 0:
                candidates = pred_local_all[0]
                masks = candidate_checks(candidates, current_input, self._map_api, self._step_interval)
                self._candidate_metrics = scene_metrics(candidates, masks)
                self._candidate_metrics.update(num_poses=candidates.shape[1], dt_s=self._step_interval)
            pred_global_all = local_xycs_to_global_xycs(
                pred_local=pred_local_all,
                ego_state=ego_state,
                pred_is_rear_axle=True,
            )
           
            if self._scorer is not None:
                scorer_outputs = self._scorer(outputs)
                outputs.update(scorer_outputs)
                if "prediction_scorer_best" in scorer_outputs:
                    outputs["prediction"] = scorer_outputs["prediction_scorer_best"]
                elif "best_idx" in scorer_outputs:
                    best_idx = scorer_outputs["best_idx"].to(device=pred_local_all.device, dtype=torch.long)
                    batch_idx = torch.arange(pred_local_all.shape[0], device=pred_local_all.device)
                    outputs["prediction"] = pred_local_all[batch_idx, best_idx]
            else:
                outputs = self.pdm_reranker.apply(
                    decoder_outputs=outputs,
                    planner_input=current_input,
                    batch_size=batch_size,
                    pred_global_all=pred_global_all,
                )

            if self.refiner is not None:
                self._refine_attempts += 1
                try:
                    selected_states = self.outputs_to_trajectory(
                        outputs,
                        current_input.history.ego_states,
                    )
                    refined_trajectory = self.refiner.refine(
                        current_input=current_input,
                        selected_states=selected_states,
                    )
                    self._refine_successes += 1
                except Exception as exc:
                    self._refine_failures += 1
                    message = (
                        "STR/PDM refine failed; using scorer-selected trajectory. "
                        f"attempts={self._refine_attempts} successes={self._refine_successes} "
                        f"failures={self._refine_failures}. Reason: {exc}"
                    )
                    logger.exception(message)
                    if self._refine_fail_fast:
                        raise RuntimeError(message) from exc
                
        raw_inputs['map_name'] = current_input.map_name
        raw_inputs['token'] = current_input.token
        self.token = current_input.token
        # draw(raw_inputs,outputs, self.idx)
        # self.idx += 1

        trajectory = refined_trajectory or InterpolatedTrajectory(
            trajectory=self.outputs_to_trajectory(outputs, current_input.history.ego_states)
        )

        
        if self._render:
            self._update_render_context(ego_state)

            best_candidate_idx = self._extract_best_candidate_idx(outputs)
            candidate_trajectories, render_candidate_idx = self._prepare_render_candidates(
                outputs=outputs,
                best_candidate_idx=best_candidate_idx,
            )

            planning_trajectory = self._global_to_local(trajectory, ego_state)

            img = self._scene_render.render_from_simulation(
                current_input=current_input,
                initialization=self._initialization,
                route_roadblock_ids=self._scenario_manager.get_route_roadblock_ids(),
                scenario=getattr(self, "_scenario", None),
                iteration=current_input.iteration.index,
                planning_trajectory=planning_trajectory,
                candidate_trajectories=candidate_trajectories,
                candidate_index=render_candidate_idx,
                predictions=None,
                return_img=True,
            )

            if img is not None:
                self._imgs.append(img)


        return trajectory

    def _should_log_refine_status(self) -> bool:
        if self._refine_attempts <= 3:
            return True
        return self._refine_log_interval > 0 and self._refine_attempts % self._refine_log_interval == 0
    
    def generate_planner_report(self, clear_stats: bool = True):
        """
        Generate a report containing runtime stats from the planner.
        By default, returns a report containing the time-series of compute_trajectory runtimes.
        :param clear_stats: whether or not to clear stored stats after creating report.
        :return: report containing planner runtime stats.
        """
        if self._evaluate_candidates:
            if self._candidate_metrics is None:
                raise RuntimeError("No candidate set was observed at iteration 0")
            report = CandidateFeasibilityReport(self._compute_trajectory_runtimes, self._candidate_metrics)
        else:
            report = PlannerReport(compute_trajectory_runtimes=self._compute_trajectory_runtimes)
        if clear_stats:
            self._compute_trajectory_runtimes: List[float] = []
        
        if self._render:
            video_path = self.video_dir / f"{self.token}"
            video_path.mkdir(parents=True, exist_ok=True)
            import imageio
            imageio.mimsave(
                self.video_dir / f"{self.token}" / f"{self.token}.mp4",
                self._imgs,
                fps=10,
            )
            print("\n video saved to ", self.video_dir / "video.mp4\n")

            # ---- 保存为逐帧图片 ----
            img_dir = self.video_dir / f"{self.token}" / "frames"
            img_dir.mkdir(parents=True, exist_ok=True)
            for i, img in enumerate(self._imgs):
                imageio.imwrite(str(img_dir / f"frame_{i:04d}.png"), img)
            print(f"frames saved to {img_dir}")

        return report

    def _to_numpy(self, x):
        if x is None:
            return None
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        return np.asarray(x)


    def _normalize_angle(self, angle: np.ndarray) -> np.ndarray:
        return np.arctan2(np.sin(angle), np.cos(angle))


    def _xycs_to_xyh(self, xycs) -> np.ndarray:
        """
        Convert local trajectory from [x, y, cos_h, sin_h] to [x, y, heading].

        Accepts:
            [T, 4], [M, T, 4], [B, M, T, 4]
        Returns:
            same leading shape, last dim = 3
        """
        xycs = self._to_numpy(xycs).astype(np.float64)

        if xycs.shape[-1] == 3:
            out = xycs
            out[..., 2] = self._normalize_angle(out[..., 2])
            return out

        if xycs.shape[-1] != 4:
            raise ValueError(f"Expected xycs last dim 4 or xyh last dim 3, got {xycs.shape}")

        heading = np.arctan2(xycs[..., 3], xycs[..., 2])[..., None]
        return np.concatenate([xycs[..., :2], heading], axis=-1)


    def _global_to_local(self, global_trajectory, ego_state: EgoState) -> np.ndarray:
        """
        Convert global [x, y, heading] or AbstractTrajectory to current ego-local [x, y, heading].
        """
        if isinstance(global_trajectory, AbstractTrajectory):
            states: List[EgoState] = global_trajectory.get_sampled_trajectory()
            global_trajectory = np.stack(
                [
                    np.array(
                        [state.rear_axle.x, state.rear_axle.y, state.rear_axle.heading],
                        dtype=np.float64,
                    )
                    for state in states
                ],
                axis=0,
            )
        else:
            global_trajectory = self._to_numpy(global_trajectory).astype(np.float64)

        origin = ego_state.rear_axle.array
        angle = ego_state.rear_axle.heading

        rot_mat = np.array(
            [
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)],
            ],
            dtype=np.float64,
        )

        position = np.matmul(global_trajectory[..., :2] - origin, rot_mat)
        heading = self._normalize_angle(global_trajectory[..., 2] - angle)

        return np.concatenate([position, heading[..., None]], axis=-1)


    def _prepend_current_pose_if_needed(self, trajectories: np.ndarray) -> np.ndarray:
        """
        Render candidates are easier to compare if they include current ego pose [0, 0, 0].
        prediction_all normally contains only future points because PDM reranker is configured
        with input_includes_current=False.
        """
        if trajectories.ndim != 3:
            raise ValueError(f"Expected candidate trajectories [M, T, 3], got {trajectories.shape}")

        first_xy_norm = np.linalg.norm(trajectories[:, 0, :2], axis=-1)
        already_has_current = np.nanmedian(first_xy_norm) < 1e-3

        if already_has_current:
            return trajectories

        current = np.zeros((trajectories.shape[0], 1, 3), dtype=trajectories.dtype)
        return np.concatenate([current, trajectories], axis=1)


    def _extract_best_candidate_idx(self, outputs: Dict[str, torch.Tensor]) -> int:
        """
        Extract selected candidate index from scorer / PDM reranker outputs.
        Fallback: find the candidate closest to outputs["prediction"].
        """
        best_idx = outputs.get("best_idx", None)

        if best_idx is not None:
            best_idx_np = self._to_numpy(best_idx).reshape(-1)
            if best_idx_np.size > 0 and best_idx_np[0] is not None:
                return int(best_idx_np[0])

        # Fallback: match selected prediction to nearest candidate.
        prediction = outputs.get("prediction", None)
        prediction_all = outputs.get("prediction_all", None)

        if prediction is None or prediction_all is None:
            return 0

        pred = self._to_numpy(prediction)
        cand = self._to_numpy(prediction_all)

        # prediction: [B, T, 4] or [T, 4]
        # prediction_all: [B, M, T, 4] or [M, T, 4]
        if pred.ndim == 3:
            pred = pred[0]
        if cand.ndim == 4:
            cand = cand[0]

        if pred.shape[-1] >= 2 and cand.shape[-1] >= 2:
            t = min(pred.shape[-2], cand.shape[-2])
            dist = np.linalg.norm(cand[:, :t, :2] - pred[None, :t, :2], axis=-1).mean(axis=-1)
            return int(np.argmin(dist))

        return 0


    def _prepare_render_candidates(
        self,
        outputs: Dict[str, torch.Tensor],
        best_candidate_idx: int,
    ) -> tuple[np.ndarray, int]:
        """
        Prepare local render candidates.

        outputs["prediction_all"] is local metric xycs after decoder postprocess.
        Do NOT apply global_to_local to it.
        """
        if "prediction_all" not in outputs:
            raise KeyError("outputs does not contain prediction_all; cannot render candidates.")

        candidate_xycs = outputs["prediction_all"]

        # [B, M, T, 4] -> [M, T, 4]
        candidate_xycs = self._to_numpy(candidate_xycs)
        if candidate_xycs.ndim == 4:
            candidate_xycs = candidate_xycs[0]

        candidate_xyh = self._xycs_to_xyh(candidate_xycs)
        candidate_xyh = self._prepend_current_pose_if_needed(candidate_xyh)

        num_candidates = candidate_xyh.shape[0]
        best_candidate_idx = int(np.clip(best_candidate_idx, 0, num_candidates - 1))

        max_num = self._render_candidate_topk
        if max_num is None or max_num <= 0 or num_candidates <= max_num:
            return candidate_xyh, best_candidate_idx

        keep = list(range(min(max_num, num_candidates)))
        if best_candidate_idx not in keep:
            keep[-1] = best_candidate_idx

        # preserve order and remove duplicates
        keep = list(dict.fromkeys(keep))
        remapped_best_idx = keep.index(best_candidate_idx)

        return candidate_xyh[keep], remapped_best_idx


    def _update_render_context(self, ego_state: EgoState) -> None:
        """
        Keep ScenarioManager synchronized with simulation ego state before route/drivable queries.
        """
        if self._scenario_manager is None:
            return

        if hasattr(self._scenario_manager, "update_ego_state"):
            self._scenario_manager.update_ego_state(ego_state)
        else:
            self._scenario_manager._ego_state = ego_state

        if hasattr(self._scenario_manager, "update_drivable_area_map"):
            self._scenario_manager.update_drivable_area_map()