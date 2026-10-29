"""Regression checks for sensor-only selection and submission dispatch."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from navsim.agents.drift.drift_agent import DriftAgent
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
from navsim.agents.diffusiondrive.transfuser_loss import transfuser_loss
from navsim.planning.script import run_create_submission_pickle


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(()))
    def forward(self, features, targets=None):
        assert targets is None
        candidates = torch.zeros(1, 4, 8, 3)
        candidates[0, :, :, 0] = torch.arange(4)[:, None]
        return {"trajectory_candidates": candidates, "trajectory": candidates[:, 3]}


def agent_instance():
    agent = DriftAgent.__new__(DriftAgent)
    nn.Module.__init__(agent)
    agent.requires_scene = False
    agent._model = Model()
    agent._config = TransfuserConfig()
    agent._checkpoint_path = None
    agent.get_feature_builders = lambda: [SimpleNamespace(compute_features=lambda _: {"status_feature": torch.zeros(8)})]
    return agent


def test_trajectory_uses_sensor_only_selected_output_and_candidates_api():
    agent = agent_instance()
    assert not agent.requires_metric_cache
    selected = agent.compute_trajectory(object())
    candidates = agent.compute_trajectory_candidates(object())
    assert len(candidates) == 4
    np.testing.assert_array_equal(selected.poses, candidates[3].poses)
    assert np.all(selected.poses[:, 0] == 3)


def test_submission_dispatches_to_drift_loader():
    agent = agent_instance()
    class Loader:
        def __init__(self, **kwargs):
            assert kwargs["sensor_blobs_path"] == Path("/sensors")
        def __iter__(self):
            return iter(["token"])
        def get_agent_input_from_token(self, token):
            assert token == "token"
            return object()
    agent.scene_loader_class = Loader
    agent.get_sensor_config = lambda: None
    result = run_create_submission_pickle.run_test_evaluation(agent, object(), Path("/logs"), Path("/sensors"))
    assert list(result) == ["token"]
    assert np.all(result["token"].poses[:, 0] == 3)


def test_pdm_uses_learned_trajectory_not_cache_reranking(tmp_path):
    import lzma
    import pickle
    from dataclasses import dataclass
    from navsim.planning.script import run_pdm_score as score_module

    agent = agent_instance()
    agent.get_sensor_config = lambda: None
    class Loader:
        def __init__(self, **kwargs):
            self.tokens = ["token"]
        def get_agent_input_from_token(self, token):
            return object()
    agent.scene_loader_class = Loader
    cache_path = tmp_path / "metric.pkl"
    with lzma.open(cache_path, "wb") as stream:
        pickle.dump({"metric": 1}, stream)
    metric_loader = SimpleNamespace(tokens=["token"], metric_cache_paths={"token": cache_path})
    simulator = SimpleNamespace(proposal_sampling=object())
    scorer = SimpleNamespace(proposal_sampling=simulator.proposal_sampling)
    scene_filter = SimpleNamespace(log_names=None, tokens=None)
    cfg = SimpleNamespace(simulator="simulator", scorer="scorer", agent="agent",
        metric_cache_path=str(tmp_path), train_test_split=SimpleNamespace(scene_filter="filter"),
        navsim_log_path="/logs", sensor_blobs_path="/sensors")
    @dataclass
    class Result:
        score: float = 0.5
    objects = {"simulator": simulator, "scorer": scorer, "agent": agent, "filter": scene_filter}
    with patch.object(score_module, "instantiate", side_effect=lambda name: objects[name]), \
         patch.object(score_module, "MetricCacheLoader", return_value=metric_loader), \
         patch.object(score_module, "select_pdm_trajectory", side_effect=AssertionError("oracle reranking forbidden")), \
         patch.object(score_module, "pdm_score", return_value=Result()) as score:
        result = score_module.run_pdm_score([dict(cfg=cfg, log_file="log", tokens=["token"])])
    assert result == [{"token": "token", "valid": True, "score": 0.5}]
    assert np.all(score.call_args.kwargs["model_trajectory"].poses[:, 0] == 3)


def test_validation_uses_original_selected_trajectory_loss():
    agent = agent_instance()
    predictions = agent.forward({"status_feature": torch.zeros(1, 8)})
    target = {"trajectory": torch.zeros(1, 8, 3)}
    result = agent.compute_loss({}, target, predictions)
    torch.testing.assert_close(result["selected_ade"], torch.tensor(3.0))
    torch.testing.assert_close(result["oracle_ade"], torch.tensor(0.0))
    torch.testing.assert_close(result["all_mode_ade"], torch.tensor(1.5))
    torch.testing.assert_close(result["worst_mode_ade"], torch.tensor(3.0))
    # Perception losses belong to DiffusionDrive, not to the Select comparison.
    reference_predictions = {**predictions, "bev_semantic_map": torch.zeros(1, 1, 1, 1)}
    reference_targets = {**target, "bev_semantic_map": torch.zeros(1, 1, 1, dtype=torch.long)}
    with patch("navsim.agents.diffusiondrive.transfuser_loss._agent_loss", return_value=(0, 0)):
        expected = transfuser_loss(reference_targets, reference_predictions, agent._config)
    torch.testing.assert_close(result["loss"], expected["trajectory_loss"])
    torch.testing.assert_close(result["trajectory_loss"], torch.tensor(12.0))


def test_eval_hydra_agent_requires_no_refine_path_but_training_does(monkeypatch):
    import pytest
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from navsim.agents.drift import drift_agent

    monkeypatch.delenv("REFINED_CACHE_PATH", raising=False)
    monkeypatch.setenv("NAVSIM_EXP_ROOT", "/tmp")
    config_dir = Path(__file__).resolve().parents[1] / "navsim/planning/script/config/pdm_scoring"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        for name in ("default_run_pdm_score", "default_run_create_submission_pickle"):
            cfg = compose(config_name=name, overrides=["agent=drift_agent", "train_test_split=navtest",
                                                       "experiment_name=selection_test"])
            with patch.object(drift_agent, "DriftModel", return_value=nn.Linear(1, 1)):
                agent = instantiate(cfg.agent)
            assert agent._config.pdm_refined_cache_path is None
            assert agent._config.refined_supervision == "multimodal"
            with pytest.raises(ValueError, match="pdm_refined_cache_path"):
                agent.get_target_builders()
            agent._config.refined_supervision = "none"
            assert len(agent.get_target_builders()) == 1
