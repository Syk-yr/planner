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


def test_training_manifest_validates_on_policy_full_producer(monkeypatch):
    train, val = _keys()
    groups = recording.make_plan(train, val, 3)
    monkeypatch.setattr(recording, "load_log_splits", lambda _: (
        recording.logs(train), recording.logs(val), set(recording.logs(train + val)),
        {k.split("/")[1] for k in train + val}))
    sources = {"full": dict(train_logs=recording.fit_logs(groups, "full"), sha256="full", teacher="w", plan=recording.digest(groups))}
    rows = recording.group_rows(groups, sources)
    manifest = dict(format="frontier_recording_fp32", sources=sources, groups=rows, teacher="w")
    recording.validate_manifest(manifest, groups)
    rows["fold_0"]["producer"] = "other"
    with pytest.raises(ValueError, match="Wrong producer"):
        recording.validate_manifest(manifest, groups)
    rows["fold_0"]["producer"] = "full"
    rows["val"]["rows"] = rows["calibration"]["rows"]
    with pytest.raises(ValueError, match="row assignment"):
        recording.validate_manifest(manifest, groups)
    sources["full"]["train_logs"] = recording.logs(val)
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


def test_conjugate_prior_exact_bayes_optimum_and_censored_anchor():
    from navsim.agents.dino_drift.frontier_scorer import conjugate_prior_pdm_bce

    # Binary safety channels + continuous EP/C: at p_ref == q_true, Bayes optimum is EXACTLY q_true!
    y = torch.tensor([[0., 1., 1., 1., 1.], [1., 1., 0., .1, 1.],
                      [1., 0., 0., 1., 1.], [1., 1., 1., .8, 0.]])
    gate = y[:, 0] * y[:, 1]
    q_true = torch.tensor([y[:, 0].mean(), gate.sum() / y[:, 0].sum(), *((gate[:, None] * y[:, 2:]).sum(0) / gate.sum())])
    ref_logits = torch.logit(q_true).expand(1, 4, 5)
    raw = torch.logit(q_true).requires_grad_()
    loss, _, _ = conjugate_prior_pdm_bce(raw.expand(1, 4, 5), y[None], ref_logits, prior_weight=1.2)
    loss.backward()
    torch.testing.assert_close(raw.grad, torch.zeros(5), atol=1e-6, rtol=0)

    # Symmetric Conjugate Beta-Binomial posterior mean: q* = (Z * p_oos + lam * p_ref) / (Z + lam).
    # For a single NC=0 failure (Z=1, p_oos=0) with lam=1.2 and p_ref=0.8 -> q* = 1.2 * 0.8 / 2.2.
    lam, p_ref_val = 1.2, 0.8
    q_post = torch.tensor(lam * p_ref_val / (1.0 + lam))
    post_logits = torch.full((1, 1, 5), torch.logit(torch.tensor(p_ref_val)).item())
    post_logits[0, 0, 0] = torch.logit(q_post)
    post_logits.requires_grad_()
    ref_l = torch.full((1, 1, 5), torch.logit(torch.tensor(p_ref_val)).item())
    l_post, _, _ = conjugate_prior_pdm_bce(post_logits, torch.tensor([[[0., 1., 1., 1., 1.]]]), ref_l, prior_weight=lam)
    l_post.backward()
    torch.testing.assert_close(post_logits.grad, torch.zeros(1, 1, 5), atol=1e-6, rtol=0)

    # When NC=DAC=0 (censored TTC/EP/C), censored channels anchor cleanly to p_ref without drifting.
    ref_cens = torch.tensor([[[2.0, 2.0, 0.5, -0.5, 1.0]]])
    cens_logits = ref_cens.clone().requires_grad_()
    cens_labels = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0]]])
    loss_c, _, _ = conjugate_prior_pdm_bce(cens_logits, cens_labels, ref_cens, prior_weight=1.2)
    loss_c.backward()
    assert cens_logits.grad[0, 0, 0].item() > 0.0   # NC=0 pulls logit down
    torch.testing.assert_close(cens_logits.grad[0, 0, 1:], torch.zeros(4), atol=1e-6, rtol=0)

    # Exact Radon-Nikodym label-shift recovery: source fail rate 1/4 -> target fail rate 1/2.
    y_src = torch.ones(1, 4, 5)
    y_src[0, 0, 0] = 0.0  # pi_tr = 0.25 -> pass rate 0.75
    pi_tr, pi_oos = 0.25, 0.50
    ratios = torch.tensor([[pi_oos / pi_tr, 1.0, 1.0], [(1 - pi_oos) / (1 - pi_tr), 1.0, 1.0]])
    z_opt = torch.zeros(1, 4, 5, requires_grad=True)  # sigmoid(0) = 0.50 == 1 - pi_oos
    conditional_pdm_bce(z_opt, y_src, is_oos=torch.tensor([False]), prior_shift_ratios=ratios).backward()
    torch.testing.assert_close(z_opt.grad[:, :, 0].sum(), torch.tensor(0.0), atol=1e-6, rtol=0)


def test_recording_dataset_training_step_and_audit_without_ddc(tmp_path):
    from navsim.agents.dino_drift.dino_drift_config import DinoDriftConfig
    from navsim.agents.dino_drift.frontier_scorer import build_frontier_scorer, frontier_pdm_loss
    from navsim.agents.dino_drift.selector import TrajectoryQualitySelector

    rng = np.random.default_rng(8)
    rows = list(range(7))
    paths = {k: tmp_path / f"{k}.npy" for k in recording.FIELDS}
    arrays = recording.open_arrays(paths, len(rows), writable=True)
    for name in recording.FEATURES + recording.TRUTH:
        arrays[name][:] = rng.random(arrays[name].shape, dtype=arrays[name].dtype)
    arrays["pdm_subscores"][:, :, 2] = 99.  # DDC cannot enter the objective.
    arrays["status"]["chosen"] = 3
    w4s_scene = rng.random((len(rows), 64, 256), dtype=np.float32)
    native_anchors = rng.random((len(rows), 64, 8, 3), dtype=np.float32)

    train = DataLoader(recording.FrontierRecordingDataset(arrays, rows[:4], w4s_scene=w4s_scene, native_anchors=native_anchors), batch_size=2)
    val = DataLoader(recording.FrontierRecordingDataset(arrays, rows[4:], w4s_scene=w4s_scene, native_anchors=native_anchors), batch_size=1)
    features, targets = next(iter(train))
    assert targets["pdm_subscores"].shape == (2, 20, 5)
    assert targets["pdm_subscores"].max() <= 1.

    cfg = DinoDriftConfig(architecture_mode="crzr", supervision_mode="frontier_pdm")
    scorer = build_frontier_scorer(cfg, load_w4s=False, with_aux=True)
    base_sel = TrajectoryQualitySelector(256, 11, num_layers=2, causal_rollout=True).eval()
    poses = features["trajectory_candidates"]
    scene = features["scene_tokens"]
    ego = features["ego_status"][:, -1]
    with torch.no_grad():
        roll = base_sel.forward_rollout(poses, scene, ego)
        base_logits = roll["subscore_logits"][..., recording.PDM_COLUMNS]
    out = scorer(poses, scene, ego, base_logits)
    assert "aux_logits" in out
    loss, bce, prior, reg, sasc, l_sc, l_lat = frontier_pdm_loss(
        out["subscore_logits"], targets["pdm_subscores"], targets["pdms"], base_logits,
        wm_latent=out["wm_latent"], ref_latent=out["wm_latent"].detach(),
        scene_aligned=out["scene_aligned"], target_scene=features["w4s_scene_tokens"],
        aux_pdms_logits=out["aux_logits"],
    )
    optimizer = torch.optim.AdamW([p for p in scorer.parameters() if p.requires_grad], lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    assert all(torch.isfinite(x) for x in (loss, bce, prior, reg, sasc, l_sc, l_lat))
    assert np.isfinite(recording.evaluate_scorer(scorer, val, "cpu", base_selector=base_sel)).all()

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


def test_single_vit_single_decoder_frontier_scorer_equivariance_and_reload(tmp_path):
    from navsim.agents.dino_drift.dino_drift_config import DinoDriftConfig
    from navsim.agents.dino_drift.dino_drift_model import DinoDriftModel
    from navsim.agents.dino_drift.frontier_scorer import build_frontier_scorer, frontier_pdm_loss

    torch.manual_seed(11)
    poses = torch.randn(2, 20, 8, 3)
    scene_crzr = torch.randn(2, 64, 256)
    scene_w4s = torch.randn(2, 64, 256)
    z_2s = torch.randn(2, 20, 256)
    z_4s = torch.randn(2, 20, 256)
    ego = torch.randn(2, 11)
    base = torch.randn(2, 20, 5)
    labels = torch.ones(2, 20, 5)
    labels[0, 0, 0] = 0.0
    labels[0, 1, 1] = 0.0
    pdms = torch.rand(2, 20)
    pdms[0, 0] = 0.0
    pdms[0, 1] = 0.0
    perm = list(reversed(range(20)))

    cfg = DinoDriftConfig(architecture_mode="crzr", supervision_mode="frontier_pdm")
    scorer = build_frontier_scorer(cfg, load_w4s=False, with_aux=True)
    # Strictly single-ViT + single-decoder: zero 2nd ViT, zero 2nd 64-anchor decoder!
    assert not hasattr(scorer.world_model, "vision")
    assert not hasattr(scorer.world_model, "trajectory_decoder")
    assert not hasattr(scorer.world_model, "traj_head")
    assert not any(p.requires_grad for p in scorer.world_model.hist_encoding.parameters())
    assert any(p.requires_grad for p in scorer.scene_adapter.parameters())
    assert any(p.requires_grad for p in scorer.world_model.future_predictor.parameters())

    # Ridge init smoke check
    scorer.scene_adapter.init_from_ridge(scene_crzr, scene_w4s)

    scorer.eval()
    out = scorer(poses, scene_crzr, ego, base)
    assert out["subscore_logits"].shape == (2, 20, 5)
    assert "aux_logits" not in out
    # Pure world-model scorer at consensus_weight=1.0 outputs wm_logits directly (zero train-test mismatch).
    torch.testing.assert_close(out["subscore_logits"], out["wm_logits"], atol=1e-6, rtol=0)

    # Train-test consistency when scene noise is disabled.
    scorer.scene_noise = 0.0
    scorer.train()
    out_tr_clean = scorer(poses, scene_crzr, ego, base)
    torch.testing.assert_close(out_tr_clean["subscore_logits"], out["subscore_logits"], atol=1e-6, rtol=0)

    # Permutation equivariance of the 4-layer world-model trunk.
    scorer.eval()
    out_p = scorer(poses[:, perm], scene_crzr, ego, base[:, perm])
    torch.testing.assert_close(out_p["subscore_logits"], out["subscore_logits"][:, perm], atol=1e-5, rtol=1e-4)

    scorer.scene_noise = 0.05
    scorer.train()
    out_tr = scorer(poses, scene_crzr, ego, base)
    losses = frontier_pdm_loss(
        out_tr["subscore_logits"], labels, pdms, base,
        wm_latent=out_tr["wm_latent"], ref_latent=out_tr["wm_latent"].detach(),
        scene_aligned=out_tr["scene_aligned"], target_scene=scene_w4s,
        aux_pdms_logits=out_tr["aux_logits"],
    )
    losses[0].backward()
    assert all(torch.isfinite(x) for x in losses)

    # Synthetic source CRZR ckpt for export/reload verification (aux_head must be stripped)
    src_cfg = DinoDriftConfig(architecture_mode="crzr", use_ema=True)
    src_model = DinoDriftModel(src_cfg, initialize_visual=False)
    src_ckpt = tmp_path / "crzr.ckpt"
    torch.save({
        "state_dict": {"agent._model." + k: v for k, v in src_model.state_dict().items()},
        "ema_state_dict": {"_model." + k: v.detach().clone() for k, v in src_model.named_parameters() if v.requires_grad},
    }, src_ckpt)
    exported_path = tmp_path / "frontier.ckpt"
    reloaded = recording.export_frontier_checkpoint(src_ckpt, scorer.eval(), {"loss": "stage_a"}, exported_path)
    assert reloaded.config.supervision_mode == "frontier_pdm"
    assert not reloaded.requires_scene and not reloaded.requires_metric_cache
    assert reloaded._model.final_selector.aux_head is None
    assert not hasattr(reloaded._model.final_selector.world_model, "vision")
