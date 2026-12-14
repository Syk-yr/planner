"""Pointwise scoring, recording isolation and conditional PDMS regression."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from navsim.agents.dino_drift import frontier_recording as recording
from navsim.agents.dino_drift.frontier_scorer import FrontierScorer, conditional_pdm_bce, expected_pdms
from scripts.training.train_frontier import RecordingDataset, evaluate, fit, paired_report


def _keys():
    return (["a_veh-01_01_10/t1", "a_veh-01_11_20/t2", "b_veh-01_00_10/t3", "c_veh-02_00_10/t4"],
            ["d_veh-01_01_11/t5", "d_veh-01_12_22/t6", "e_veh-03_00_10/t7"])


def test_recording_disjoint_and_deterministic():
    train, val = _keys()
    groups = recording.make_plan(train, val, 3)
    assert groups == recording.make_plan(train[::-1], val[::-1], 3)
    seen = set()
    for name, keys in groups.items():
        records = {recording.recording_id(log) for log in recording.logs(keys)}
        assert not seen & records
        seen |= records
        producer = name if name.startswith("fold") else "full"
        assert not records & set(map(recording.recording_id, recording.fit_logs(groups, producer)))
    assert recording.fit_logs(groups, "full") == recording.logs(train)
    with pytest.raises(ValueError, match="overlap"):
        recording.make_plan(train, val + ["a_veh-01_31_34/t8"], 3)
    with pytest.raises(ValueError, match="Duplicate"):
        recording.make_plan(train, val + ["x_veh-03_00_01/t1"], 3)
    with pytest.raises(ValueError, match="Unknown"):
        recording.recording_id("truncated-log")


def test_training_manifest_rejects_full_checkpoint_substitution(monkeypatch):
    train, val = _keys()
    groups = recording.make_plan(train, val, 3)
    monkeypatch.setattr(recording, "load_log_splits", lambda _: (
        recording.logs(train), recording.logs(val), set(recording.logs(train + val)),
        {k.split("/")[1] for k in train + val}))
    spec = dict(schema=1, dtype="fp32", batch=1, prior="eval-seed0")
    sources = {p: dict(train_logs=recording.fit_logs(groups, p), sha256=p, teacher="w", plan=recording.digest(groups))
               for p in recording.fold_names(groups) + ["full"]}
    prefix = "cache/" + recording.digest(spec)[:20]
    rows = {}
    for name, keys in groups.items():
        producer = name if name in sources else "full"
        rows[name] = [[k, f"{prefix}/{producer}/{k}-{'a'*16}.npz"] for k in keys]
    manifest = dict(identity=spec, sources=sources, groups=rows, teacher="w")
    recording.validate_manifest(manifest, groups)
    first = rows["fold_0"][0]
    first[1] = first[1].replace("fold_0", "full")
    with pytest.raises(ValueError, match="Wrong producer"):
        recording.validate_manifest(manifest, groups)
    sources["fold_0"]["train_logs"] = recording.logs(train)
    with pytest.raises(ValueError, match="scope"):
        recording.validate_manifest(manifest, groups)


def test_conditional_optimum_for_fractional_nc_and_dependent_targets():
    # Four observations at the same x, including fractional NC and a closed DAC gate.
    y = torch.tensor([[0., 1., 1., 1., 1.], [.5, 1., 0., .1, 1.],
                      [1., 0., 0., 1., 1.], [1., 1., 1., .8, 0.]])
    gate = y[:, 0] * y[:, 1]
    mean = (gate * (5*y[:, 2] + 5*y[:, 3] + 2*y[:, 4]) / 12).mean()
    q = torch.tensor([y[:, 0].mean(), gate.sum()/y[:, 0].sum(), *((gate[:, None]*y[:, 2:]).sum(0)/gate.sum())])
    raw = torch.logit(q).requires_grad_()
    logits = raw.expand(1, 4, 5)
    conditional_pdm_bce(logits, y[None]).backward()
    torch.testing.assert_close(raw.grad, torch.zeros(5), atol=1e-7, rtol=0)
    torch.testing.assert_close(expected_pdms(logits), mean.expand(1, 4))
    only_fail = torch.zeros(1, 1, 5, requires_grad=True)
    conditional_pdm_bce(only_fail, torch.zeros_like(only_fail)).backward()
    assert torch.equal(only_fail.grad, torch.tensor([[[.5, 0., 0., 0., 0.]]]))


def test_score_is_pointwise_for_removal_permutation_and_duplicate():
    torch.manual_seed(7)
    model = FrontierScorer().eval()
    poses = torch.randn(2, 20, 8, 3)
    scene, ego = torch.randn(2, 64, 256), torch.randn(2, 11)
    with torch.no_grad():
        out = model(poses, scene, ego)
        assert out["subscore_logits"].shape == (2, 20, 5)
        for order in ([7], [5, 0, 5, 19], list(reversed(range(20)))):
            other = model(poses[:, order], scene, ego)
            for key in ("subscore_logits", "selection_scores"):
                torch.testing.assert_close(other[key], out[key][:, order], atol=2e-6, rtol=1e-5)
        assert torch.equal(out["trajectory"], poses[torch.arange(2), out["selection_scores"].argmax(1)])


def test_recording_training_and_audit_without_ddc(tmp_path):
    rng = np.random.default_rng(8)
    rows = []
    for i, key in enumerate(sum(_keys(), [])):
        path = f"{i}.npz"
        labels = rng.random((20, 6), dtype=np.float32)
        labels[:, 2] = 99.  # DDC in the offline report cannot enter the objective.
        np.savez(tmp_path / path, trajectory_candidates=rng.random((20, 8, 3), dtype=np.float32),
                 scene_tokens=rng.random((64, 256), dtype=np.float32), ego=rng.random(11, dtype=np.float32),
                 pdm_subscores=labels, pdms=rng.random(20), crzr_index=np.int64(3))
        rows.append([key, path])

    def loader(entries):
        return DataLoader(RecordingDataset(tmp_path, entries), batch_size=2)

    train, val = loader(rows[:4]), loader(rows[4:6])
    assert next(iter(train))[3].max() <= 1.
    model, metrics = fit(SimpleNamespace(lr=2e-4, weight_decay=1e-4, device="cpu", epochs=1), train, val)
    assert metrics["epoch"] == 0 and np.isfinite(metrics["val_pdms"])
    assert np.isfinite(evaluate(model, loader(rows[6:]), "cpu")).all()
    results = np.zeros((3, 8))
    results[:, :3] = [[0., 1., 1.], [.5, .5, .5], [1., 0., 1.]]
    report = paired_report(_keys()[1], results)
    assert report["recordings"] == 2 and report["delta"] == 0
    assert report["lost"] == report["saved"] == 1
    assert report["paired_ci95"] == [-50., 100.]


@pytest.mark.skipif("FRONTIER_TEST_SMOKE" not in os.environ, reason="Set FRONTIER_TEST_SMOKE to the smoke.json file")
@torch.no_grad()
def test_sensor_export_and_cached_scores_agree_on_real_scenes(tmp_path):
    from navsim.agents.dino_drift.image_codec import load_pickle_gz
    from scripts.training.train_frontier import export

    path = Path(os.environ["FRONTIER_TEST_SMOKE"])
    smoke = json.loads(path.read_text())
    rows = smoke["groups"]["val"]
    torch.manual_seed(42)
    head = FrontierScorer().eval()
    agent = export(smoke["sources"]["full"]["checkpoint"], head, {"test": True}, tmp_path / "test.ckpt")
    agent.initialize()
    device = next(agent.parameters()).device
    assert not agent.requires_scene and not agent.requires_metric_cache and agent._teacher is None
    calls = []
    hook = agent._model.vision.register_forward_hook(lambda *_: calls.append(1))
    data = RecordingDataset(path.parent, rows)
    for i, (key, _) in enumerate(rows):
        raw = load_pickle_gz(Path(os.environ["FRONTIER_TEST_CACHE"]) / key / "dino_drift_feature_v1.gz")
        online = agent({k: v[None].to(device) for k, v in raw.items()})
        inputs = [torch.from_numpy(v)[None].to(device) for v in data[i][:3]]
        cached = head.to(device)(*inputs)
        torch.testing.assert_close(inputs[0], online["trajectory_candidates"])
        for field, tensor in cached.items():
            torch.testing.assert_close(tensor, online[field])
    hook.remove()
    assert len(calls) == len(rows)
    audited = evaluate(agent._model.final_selector, DataLoader(data, batch_size=1), "cpu")
    assert audited.shape == (len(rows), 8) and np.isfinite(audited).all()
