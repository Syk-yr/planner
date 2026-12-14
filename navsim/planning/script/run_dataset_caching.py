from typing import Any, Dict, List, Optional, Union
from pathlib import Path
import gc
import logging
import uuid
import os

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl

from nuplan.planning.utils.multithreading.worker_pool import WorkerPool
from nuplan.planning.utils.multithreading.worker_utils import worker_map

from navsim.planning.training.dataset import Dataset
from navsim.common.dataloader import SceneLoader
from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.agents.abstract_agent import AbstractAgent

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"


def _drift_multimodal_config(cfg: DictConfig) -> DictConfig:
    """Add the existing offline-refiner defaults to the public cache config."""
    defaults = OmegaConf.create({
        "metric_cache_path": "${oc.env:NAVSIM_EXP_ROOT}/metric_cache_navtrain",
        "refined_cache_path": "${oc.env:REFINED_CACHE_PATH,${oc.env:NAVSIM_EXP_ROOT}/pdm_refined_cache_v3}",
        "force_feature_computation": False,
    })
    defaults.refiner = OmegaConf.load(
        Path(__file__).parent / "config/pdm_refinement/refiner/pdm_refiner.yaml"
    )
    return OmegaConf.merge(defaults, cfg)


def cache_features(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[Optional[Any]]:
    """
    Helper function to cache features and targets of learnable agent.
    :param args: arguments for caching
    """
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())

    log_names = [a["log_file"] for a in args]
    tokens = [t for a in args for t in a["tokens"]]
    cfg: DictConfig = args[0]["cfg"]

    agent: AbstractAgent = instantiate(cfg.agent)

    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.log_names = log_names
    scene_filter.tokens = tokens
    loader_class = getattr(agent, "scene_loader_class", SceneLoader)
    scene_loader = loader_class(
        data_path=Path(cfg.navsim_log_path),
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )
    logger.info(f"Extracted {len(scene_loader.tokens)} scenarios for thread_id={thread_id}, node_id={node_id}.")

    dataset = Dataset(
        scene_loader=scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )
    return []


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for dataset caching script.
    :param cfg: omegaconf dictionary
    """
    logger.info("Global Seed set to 0")
    pl.seed_everything(0, workers=True)

    if (OmegaConf.select(cfg, "agent._target_") == "navsim.agents.drift.drift_agent.DriftAgent"
            and OmegaConf.select(cfg, "agent.config.refined_supervision") == "multimodal"
            and OmegaConf.select(cfg, "agent.config.use_refine", default=True)):
        from navsim.planning.script import run_drift_caching

        logger.info("Caching Drift features, perception labels, metrics and refined trajectories in one pass")
        return run_drift_caching.main.__wrapped__(_drift_multimodal_config(cfg))

    if OmegaConf.select(cfg, "agent._target_") == "navsim.agents.dino_drift.dino_drift_agent.DinoDriftAgent":
        if OmegaConf.select(cfg, "agent.config.supervision_mode") == "frontier_pdm":
            from navsim.agents.dino_drift.frontier_recording import run_frontier_caching

            logger.info("Caching recording-disjoint Frontier FP32 pool via run_dataset_caching")
            return run_frontier_caching(cfg)
        from navsim.agents.dino_drift import cache_by_log

        logger.info("Caching DinoDrift features/targets by log via run_dataset_caching")
        return cache_by_log.main.__wrapped__(cfg)

    logger.info("Building Worker")
    worker: WorkerPool = instantiate(cfg.worker)

    logger.info("Building SceneLoader")
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    data_path = Path(cfg.navsim_log_path)
    sensor_blobs_path = Path(cfg.sensor_blobs_path)
    scene_loader = SceneLoader(
        sensor_blobs_path=sensor_blobs_path,
        data_path=data_path,
        scene_filter=scene_filter,
        sensor_config=SensorConfig.build_no_sensors(),
    )
    logger.info(f"Extracted {len(scene_loader)} scenarios for training/validation dataset")

    data_points = [
        {
            "cfg": cfg,
            "log_file": log_file,
            "tokens": tokens_list,
        }
        for log_file, tokens_list in scene_loader.get_tokens_list_per_log().items()
    ]

    num_scenes = len(scene_loader)
    # Workers reload scenes from tokens; release the discovery copy first.
    del scene_loader
    gc.collect()
    _ = worker_map(worker, cache_features, data_points)
    logger.info(f"Finished caching {num_scenes} scenarios for training/validation dataset")


if __name__ == "__main__":
    main()
