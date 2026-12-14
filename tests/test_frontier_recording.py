"""Pointwise scoring, recording isolation, incremental caching and Lightning Frontier training."""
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
    sources = {p: dict(train_logs=recording.fit_logs(groups, p), sha256=p, teacher="w", plan=recording.digest(groups))
               for p in recording.fold_names(groups) + ["full"]}
    rows = recording.group_rows(groups, sources)
    manifest = dict(format="frontier_recording_fp32", sources=sources, groups=rows, teacher="w")
    recording.validate_manifest(manifest, groups)
    rows["fold_0"]["producer"] = "full"
    with pytest.raises(ValueError, match="Wrong producer"):
        recording.validate_manifest(manifest, groups)
    rows["fold_0"]["producer"] = "fold_0"
    rows["val"]["rows"] = rows["calibration"]["rows"]
    with pytest.raises(ValueError, match="row assignment"):
        recording.validate_manifest(manifest, groups)
    sources["fold_0"]["train_logs"] = recording.logs(train)
    with pytest.raises(ValueError, match="scope"):
        recording.validate_manifest(manifest, groups)


def test_conditional_optimum_for_fractional_nc_and_dependent_targets():
    y = torch.tensor([[0., 1., 1., 1., 1.], [.5, 1., 0., .1, 1.],
                      [1., 0., 0., 1., 1.], [1., 1., 1., .8, 0.]])
    gate = y[:, 0] * y[:, 1]
    mean = (gate * (5 * y[:, 2] + 5 * y[:, 3] + 2 * y[:, 4]) / 12).mean()
    q = torch.tensor([y[:, 0].mean(), gate.sum() / y[:, 0].sum(), *((gate[:, None] * y[:, 2:]).sum(0) / gate.sum())])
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


def test_recording_dataset_training_step_and_audit_without_ddc(tmp_path):
    rng = np.random.default_rng(8)
    rows = list(range(7))
    paths = {k: tmp_path / f"{k}.npy" for k in recording.FIELDS}
    arrays = recording.open_arrays(paths, len(rows), writable=True)
    for name in recording.FEATURES + recording.TRUTH:
        arrays[name][:] = rng.random(arrays[name].shape, dtype=arrays[name].dtype)
    arrays["pdm_subscores"][:, :, 2] = 99.  # DDC cannot enter the objective.
    arrays["status"]["chosen"] = 3

    train = DataLoader(recording.FrontierRecordingDataset(arrays, rows[:4]), batch_size=2)
    cal = DataLoader(recording.FrontierRecordingDataset(arrays, rows[4:]), batch_size=1)
    features, targets = next(iter(train))
    assert targets["pdm_subscores"].shape == (2, 20, 5)
    assert targets["pdm_subscores"].max() <= 1.

    scorer = FrontierScorer()
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=2e-4, weight_decay=1e-4)
    out = scorer(features["trajectory_candidates"], features["scene_tokens"], features["ego_status"][:, -1])
    loss = conditional_pdm_bce(out["subscore_logits"], targets["pdm_subscores"])
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert np.isfinite(recording.evaluate_scorer(scorer, cal, "cpu")).all()

    results = np.zeros((3, 8))
    results[:, :3] = [[0., 1., 1.], [.5, .5, .5], [1., 0., 1.]]
    report = recording.paired_report(_keys()[1], results)
    assert report["recordings"] == 2 and report["delta"] == 0
    assert report["lost"] == report["saved"] == 1
    assert report["paired_ci95"] == [-50., 100.]


def test_incremental_repair_and_changed_producer(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    keys = ["a_veh-01_00_12/a", "b_veh-01_00_12/b"]
    paths = {name: tmp_path / f"{name}.npy" for name in recording.FIELDS}
    arrays = recording.open_arrays(paths, 2, writable=True)
    metrics = {}
    for key in keys:
        folder = tmp_path / key
        folder.mkdir(parents=True)
        (folder / "dino_drift_feature_v1.gz").write_bytes(b"pixels")
        metrics[key] = folder / "metric.pkl"
        metrics[key].write_bytes(b"metric")

    calls = []
    monkeypatch.setattr(recording, "metric_paths", lambda *_: metrics)
    monkeypatch.setattr(recording, "load_model", lambda path, _: int(path.name))
    monkeypatch.setattr(recording, "choose", lambda *_: 0)

    def extract(model, pixels, values, i, device):
        calls.append(("vision", i))
        for name in recording.FEATURES:
            values[name][i] = 10 * model + i

    def score(metric, poses):
        calls.append(("simulation", metric.parent.name))
        return np.ones((20, 6), np.float32), np.ones(20)

    monkeypatch.setattr(recording, "extract", extract)
    monkeypatch.setattr(recording, "score_candidates", score)
    args = SimpleNamespace(output=tmp_path, cache=tmp_path, metrics=tmp_path, navsim_logs=tmp_path,
                           maps_root=tmp_path, device="cpu", workers=1, force=False)

    def build(version="1"):
        calls.clear()
        with ThreadPoolExecutor(max_workers=1) as pool:
            recording.build_group(args, "fold_0", keys, [0, 1], dict(sha256=version, checkpoint=version), arrays, pool)

    build()
    assert len(calls) == 4
    build()
    assert not calls
    arrays["pdms"][1, 0] = np.nan
    build()
    assert calls == [("simulation", "b")]
    assert np.isfinite(arrays["pdms"]).all()
    metrics[keys[0]].write_bytes(b"changed metric")
    build()
    assert calls == [("simulation", "a")]
    arrays["scene_tokens"][0, 1, 0] = np.nan
    build()
    assert calls == [("vision", 0)]
    build("2")
    assert len(calls) == 4
    assert np.array_equal(arrays["trajectory_candidates"][:, 0, 0, 0], [20, 21])
    assert np.all(recording.valid_scores(arrays["pdm_subscores"], arrays["pdms"]))


def test_frozen_vision_crzr_init_and_decode_only_extraction(tmp_path):
    from navsim.agents.dino_drift.dino_drift_agent import DinoDriftAgent
    from navsim.agents.dino_drift.dino_drift_config import DinoDriftConfig
    from navsim.agents.dino_drift.dino_drift_model import DinoDriftModel

    # Create a tiny synthetic full CRZR checkpoint with EMA.
    base_cfg = DinoDriftConfig(architecture_mode="crzr", use_future_emb_loss=True, use_ema=True)
    full_model = DinoDriftModel(base_cfg, initialize_visual=False)
    with torch.no_grad():
        full_model.view_embedding.fill_(0.25)
    ckpt = tmp_path / "full_crzr.ckpt"
    state = {"agent._model." + k: v for k, v in full_model.state_dict().items()}
    ema = {"_model." + k: v.detach().clone() for k, v in full_model.named_parameters() if v.requires_grad}
    torch.save({"state_dict": state, "ema_state_dict": ema, "epoch": 19, "global_step": 100}, ckpt)

    # Frozen-vision fold loads ONLY vision + view_embedding, keeps decoder/selector trainable & freshly initialized.
    fold_cfg = DinoDriftConfig(architecture_mode="crzr", use_future_emb_loss=True, freeze_vision=True, use_ema=True)
    fold_agent = DinoDriftAgent(fold_cfg, checkpoint_path=str(ckpt))
    trainable = [n for n, p in fold_agent._model.named_parameters() if p.requires_grad]
    assert trainable and all(not n.startswith("vision.") and n != "view_embedding" for n in trainable)
    torch.testing.assert_close(fold_agent._model.view_embedding, full_model.view_embedding)

    # Decode candidates directly from cached scene_tokens without touching vision.
    fold_agent._model.eval()
    vision_calls = []
    fold_agent._model.vision.register_forward_hook(lambda *_: vision_calls.append(1))
    feats = {"scene_tokens": torch.randn(2, 64, 256), "ego_status": torch.randn(2, 4, 11)}
    scene, ego, poses, _ = fold_agent._model.fixed_candidates(feats)
    assert poses.shape == (2, 20, 8, 3) and not vision_calls

    # Verify frozen-vision EMA checkpoint (decoder+selector only in ema_state_dict) reloads cleanly for extraction.
    fold_ckpt = tmp_path / "fold_0.ckpt"
    fold_state = {"agent._model." + k: v for k, v in fold_agent._model.state_dict().items()}
    fold_ema = {"_model." + k: v.detach().clone() for k, v in fold_agent._model.named_parameters() if v.requires_grad}
    torch.save({"state_dict": fold_state, "ema_state_dict": fold_ema, "epoch": 19, "global_step": 50}, fold_ckpt)
    reloaded = DinoDriftAgent(DinoDriftConfig(), checkpoint_path=str(fold_ckpt))._model.eval()
    _, _, poses2, _ = reloaded.fixed_candidates(feats)
    torch.testing.assert_close(poses, poses2)


def test_progressive_frontier_scorers_equivariance_loss_and_reload(tmp_path):
    from navsim.agents.dino_drift.dino_drift_agent import DinoDriftAgent
    from navsim.agents.dino_drift.dino_drift_config import DinoDriftConfig
    from navsim.agents.dino_drift.dino_drift_model import DinoDriftModel
    from navsim.agents.dino_drift.frontier_scorer import build_frontier_scorer, frontier_pdm_loss

    torch.manual_seed(11)
    poses = torch.randn(2, 20, 8, 3)
    scene = torch.randn(2, 64, 256)
    scene_w4s = torch.randn(2, 64, 256)
    ego = torch.randn(2, 11)
    base = torch.randn(2, 20, 5)
    labels = torch.rand(2, 20, 5)
    pdms = torch.rand(2, 20)
    perm = list(reversed(range(20)))

    # Synthetic source CRZR ckpt for export/reload verification
    src_cfg = DinoDriftConfig(architecture_mode="crzr", use_ema=True)
    src_model = DinoDriftModel(src_cfg, initialize_visual=False)
    src_ckpt = tmp_path / "crzr.ckpt"
    torch.save({
        "state_dict": {"agent._model." + k: v for k, v in src_model.state_dict().items()},
        "ema_state_dict": {"_model." + k: v.detach().clone() for k, v in src_model.named_parameters() if v.requires_grad},
    }, src_ckpt)

    for arch in ("crzr_res", "wm_shared_vit", "wm_dual_vit"):
        cfg = DinoDriftConfig(architecture_mode="crzr", supervision_mode="frontier_pdm", frontier_arch=arch)
        scorer = build_frontier_scorer(cfg, load_w4s=False).eval()
        out = scorer(poses, scene, ego, base_logits=base, scene_w4s=scene_w4s if arch == "wm_dual_vit" else None)
        assert out["subscore_logits"].shape == (2, 20, 5)
        if arch == "crzr_res":
            # Zero-initialized delta_head starts at exact CRZR base_logits.
            torch.testing.assert_close(out["subscore_logits"], base, atol=1e-6, rtol=0)
        else:
            assert not any(p.requires_grad for p in scorer.ref.hist_encoding.parameters())
            if arch == "wm_dual_vit":
                assert not any(p.requires_grad for p in scorer.ref.vision.parameters())
        # Permutation equivariance across candidate ordering
        out_p = scorer(
            poses[:, perm], scene, ego, base_logits=base[:, perm],
            scene_w4s=scene_w4s if arch == "wm_dual_vit" else None,
        )
        torch.testing.assert_close(out_p["subscore_logits"], out["subscore_logits"][:, perm], atol=1e-5, rtol=1e-4)

        # Pure conditional BCE + Expected PDMS Regret backward
        scorer.train()
        logits = scorer.predict_logits(
            poses, scene, ego, base_logits=base, scene_w4s=scene_w4s if arch == "wm_dual_vit" else None,
        )
        loss, bce, reg = frontier_pdm_loss(logits, labels, pdms, regret_weight=1.5)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(bce) and torch.isfinite(reg)

        # Export and auto-detect reload (without specifying frontier_arch in config)
        exported_path = tmp_path / f"{arch}.ckpt"
        reloaded = recording.export_frontier_checkpoint(src_ckpt, scorer.eval(), {"arch": arch}, exported_path)
        assert reloaded.config.supervision_mode == "frontier_pdm"
        assert reloaded.config.frontier_arch == arch
