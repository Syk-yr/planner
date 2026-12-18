from typing import Tuple
from pathlib import Path
import logging

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
import pytorch_lightning as pl

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SceneFilter
from navsim.common.dataloader import SceneLoader
from navsim.planning.training.dataset import CacheOnlyDataset, Dataset
from navsim.planning.training.agent_lightning_module import AgentLightningModule

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"


def build_datasets(cfg: DictConfig, agent: AbstractAgent) -> Tuple[Dataset, Dataset]:
    """
    Builds training and validation datasets from omega config
    :param cfg: omegaconf dictionary
    :param agent: interface of agents in NAVSIM
    :return: tuple for training and validation dataset
    """
    train_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if train_scene_filter.log_names is not None:
        train_scene_filter.log_names = [
            log_name for log_name in train_scene_filter.log_names if log_name in cfg.train_logs
        ]
    else:
        train_scene_filter.log_names = cfg.train_logs

    val_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if val_scene_filter.log_names is not None:
        val_scene_filter.log_names = [log_name for log_name in val_scene_filter.log_names if log_name in cfg.val_logs]
    else:
        val_scene_filter.log_names = cfg.val_logs

    data_path = Path(cfg.navsim_log_path)
    sensor_blobs_path = Path(cfg.sensor_blobs_path)

    loader_class = getattr(agent, "scene_loader_class", SceneLoader)
    train_scene_loader = loader_class(
        data_path=data_path,
        sensor_blobs_path=sensor_blobs_path,
        scene_filter=train_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    val_scene_loader = loader_class(
        data_path=data_path,
        sensor_blobs_path=sensor_blobs_path,
        scene_filter=val_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    train_data = Dataset(
        scene_loader=train_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    val_data = Dataset(
        scene_loader=val_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    return train_data, val_data


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for training an agent.
    :param cfg: omegaconf dictionary
    """

    pl.seed_everything(cfg.seed, workers=True)
    logger.info(f"Global Seed set to {cfg.seed}")

    logger.info(f"Path where all results are stored: {cfg.output_dir}")

    if (cfg.ckpt_path and OmegaConf.select(cfg, "agent.config.supervision_mode") == "pdm_selector"
            and not cfg.agent.checkpoint_path):
        from navsim.agents.dino_drift.pdm_pool_cache import resume_pool_paths
        source, manifest = resume_pool_paths(cfg.ckpt_path, cfg.cache_path)
        cfg.agent.checkpoint_path, cfg.cache_path = str(source), str(manifest)

    logger.info("Building Agent")
    agent: AbstractAgent = instantiate(cfg.agent)

    logger.info("Building Lightning Module")
    lightning_module = AgentLightningModule(
        agent=agent,
    )

    val_loader_params = dict(cfg.dataloader.params)
    agent_cfg = getattr(agent, "config", None)
    if getattr(agent_cfg, "supervision_mode", None) == "pdm_selector":
        from navsim.agents.dino_drift.pdm_pool_cache import file_digest, replay_datasets
        train_data, val_data = replay_datasets(cfg.cache_path, cfg.agent.checkpoint_path, cfg.train_logs, cfg.val_logs)
        lightning_module.pdm_training_source = dict(
            checkpoint=str(Path(cfg.agent.checkpoint_path).resolve()), sha256=train_data.source_sha256,
            manifest=str(Path(cfg.cache_path).resolve()), manifest_sha256=file_digest(cfg.cache_path),
        )
        # Deployment scores one scene at a time. FP16 batching can change the winner of a near tie.
        val_loader_params["batch_size"] = 1
    elif getattr(agent_cfg, "supervision_mode", None) == "frontier_pdm":
        import numpy as np
        import torch
        from navsim.agents.dino_drift.frontier_recording import frontier_recording_datasets
        from navsim.agents.dino_drift.frontier_scorer import _OfflineW4STeacher

        train_data, val_data, audit_bundle = frontier_recording_datasets(
            cfg.cache_path, cfg.agent.checkpoint_path,
            val_bins=agent_cfg.frontier_val_bins,
        )
        agent.frontier_audit_bundle = audit_bundle
        if not cfg.ckpt_path and hasattr(agent._model.final_selector, "scene_adapter"):
            oof_ds = train_data.datasets[0]
            rng = np.random.default_rng(cfg.seed)
            n_fit = min(16384, len(oof_ds.rows))
            fit_rows = [oof_ds.rows[j] for j in rng.choice(len(oof_ds.rows), size=n_fit, replace=False)]
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            x_fit = torch.from_numpy(oof_ds.arrays["scene_tokens"][fit_rows].copy()).to(dev)
            y_fit = torch.from_numpy(oof_ds.w4s_scene[fit_rows].copy()).to(dev)
            agent._model.final_selector.scene_adapter.init_from_ridge(x_fit, y_fit)
            del x_fit, y_fit
            logger.info("Initialized SceneAdapter.proj via closed-form ridge regression on %d train scenes", n_fit)
        frozen_ref = _OfflineW4STeacher()
        frozen_ref.load_w4s_reference(agent_cfg.teacher_checkpoint_path)
        frozen_ref.requires_grad_(False).eval()
        agent._model._train_refs = {
            "frozen_w4s_ref": frozen_ref,
            "prior_shift_ratios": audit_bundle["prior_shift_ratios"],
        }
        # Match single-scene FP32 deployment during validation selection.
        val_loader_params["batch_size"] = 1
    elif (
        getattr(agent_cfg, "freeze_proposal_frontend", False)
        and cfg.cache_path is not None
        and Path(cfg.cache_path).is_file()
    ):
        logger.info("Using pre-extracted Frontier FP32 pool manifest: %s", cfg.cache_path)
        from navsim.agents.dino_drift.frontier_pool_cache import frontier_replay_datasets
        train_data, val_data = frontier_replay_datasets(
            manifest_path=cfg.cache_path,
            checkpoint_path=cfg.agent.checkpoint_path,
            teacher_path=getattr(agent_cfg, "teacher_checkpoint_path", None),
            train_logs=cfg.train_logs,
            val_logs=cfg.val_logs,
        )
    elif cfg.use_cache_without_dataset:
        logger.info("Using cached data without building SceneLoader")
        assert (
            not cfg.force_cache_computation
        ), "force_cache_computation must be False when using cached data without building SceneLoader"
        assert (
            cfg.cache_path is not None
        ), "cache_path must be provided when using cached data without building SceneLoader"
        train_data = CacheOnlyDataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=cfg.train_logs,
        )
        val_data = CacheOnlyDataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=cfg.val_logs,
        )
    else:
        logger.info("Building SceneLoader")
        train_data, val_data = build_datasets(cfg, agent)

    logger.info("Building Datasets")
    train_dataloader = DataLoader(train_data, **cfg.dataloader.params, shuffle=True)
    logger.info("Num training samples: %d", len(train_data))
    val_dataloader = DataLoader(val_data, **val_loader_params, shuffle=False)
    logger.info("Num validation samples: %d", len(val_data))

    logger.info("Building Trainer")
    trainer = pl.Trainer(**cfg.trainer.params, callbacks=agent.get_training_callbacks())

    logger.info("Starting Training")
    trainer.fit(
        model=lightning_module,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
        ckpt_path=cfg.ckpt_path,
    )


if __name__ == "__main__":
    main()
