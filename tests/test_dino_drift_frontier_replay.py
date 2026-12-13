"""Equivalence, resumability, integrity, and hot-path tests for Frontier FP32 pool replay."""
from copy import deepcopy
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from navsim.agents.dino_drift.dino_drift_agent import DinoDriftAgent
from navsim.agents.dino_drift.dino_drift_config import DinoDriftConfig
from navsim.agents.dino_drift.dino_drift_features import DinoDriftFeatureBuilder, DinoDriftTeacherTargetBuilder
from navsim.agents.dino_drift.dino_drift_model import DinoDriftModel, is_frontier_replay_batch
from navsim.agents.dino_drift.frontier_loss import _hard_indices, frontier_losses
from navsim.agents.dino_drift.frontier_pool_cache import (
    BYTES_PER_SAMPLE,
    FRONTIER_FIELDS,
    FRONTIER_SCHEMA_VERSION,
    FrontierPoolDataset,
    discover_split_samples,
    extract_split,
    frontier_replay_datasets,
    pin_source_checkpoint,
    resolve_auto_batch_size,
    write_frontier_manifest,
)
from navsim.agents.dino_drift.image_codec import write_pickle_gz_atomic
from navsim.agents.dino_drift.pdm_pool_cache import file_digest
from navsim.agents.dino_drift.selector import TrajectoryQualitySelector, nav1_selection_scores
from navsim.planning.training.agent_lightning_module import AgentLightningModule


def _make_selector(seed: int = 0) -> TrajectoryQualitySelector:
    torch.manual_seed(seed)
    return TrajectoryQualitySelector(
        scene_dim=256,
        ego_dim=11,
        causal_rollout=True,
        pointwise=True,
        with_latent_readout=True,
        check_finite=True,
    )


def _synthetic_frontier_batch(batch_size: int = 3, *, seed: int = 7, all_hard_invalid: bool = False,
                              partial_hard_invalid: bool = False):
    g = torch.Generator().manual_seed(seed)
    scene = torch.randn(batch_size, 64, 256, generator=g)
    ego_history = torch.randn(batch_size, 4, 11, generator=g)
    poses = torch.randn(batch_size, 20, 8, 3, generator=g)
    teacher_trajectories = torch.randn(batch_size, 64, 8, 3, generator=g)
    teacher_subscore_logits = torch.randn(batch_size, 64, 6, generator=g)
    student_subscore_logits = torch.randn(batch_size, 20, 6, generator=g)
    student_teacher_latent = torch.randn(batch_size, 20, 256, generator=g)
    native_teacher_latent = torch.randn(batch_size, 64, 256, generator=g)

    if all_hard_invalid:
        # Make every lower-half native anchor an exact duplicate of poses[:, 0], forcing hard_valid == False.
        teacher_trajectories[:] = poses[:, :1].expand(-1, 64, -1, -1)
    elif partial_hard_invalid and batch_size >= 2:
        teacher_trajectories[0] = poses[0, :1].expand(64, -1, -1)

    features = {"scene_tokens": scene, "ego_status": ego_history}
    targets = {
        "trajectory_candidates": poses,
        "student_subscore_logits": student_subscore_logits,
        "student_teacher_latent": student_teacher_latent,
        "teacher_trajectories": teacher_trajectories,
        "teacher_subscore_logits": teacher_subscore_logits,
        "native_teacher_latent": native_teacher_latent,
    }
    return features, targets


class _ReplayOnlyModel(torch.nn.Module):
    """Minimal harness exposing DinoDriftModel._frontier_forward without loading DINOv2 weights."""

    def __init__(self, config: DinoDriftConfig, selector: TrajectoryQualitySelector):
        super().__init__()
        self.config = config
        self.final_selector = selector

    def forward(self, features, targets=None, teacher=None, teacher_selection=False):
        return DinoDriftModel._frontier_forward(self, features, targets, teacher, teacher_selection)


@pytest.mark.parametrize(
    "hard_negative_count,all_hard_invalid,partial_hard_invalid",
    [
        (4, False, False),
        (0, False, False),
        (4, True, False),
        (4, False, True),
    ],
)
def test_merged_20_plus_kh_selector_matches_two_calls_and_gradients(
    hard_negative_count, all_hard_invalid, partial_hard_invalid
):
    cfg = DinoDriftConfig(
        freeze_proposal_frontend=True,
        hard_negative_count=hard_negative_count,
        debug_check_finite=True,
    )
    features, targets = _synthetic_frontier_batch(
        batch_size=3,
        seed=11 + hard_negative_count,
        all_hard_invalid=all_hard_invalid,
        partial_hard_invalid=partial_hard_invalid,
    )

    sel_ref = _make_selector(seed=42)
    sel_merged = deepcopy(sel_ref)

    # Reference: original two-call path (deployment selector call + internal hard-negative selector call)
    ref_calls = []
    ref_hook = sel_ref.register_forward_hook(lambda *_: ref_calls.append(1))
    scene = features["scene_tokens"].float()
    ego = features["ego_status"][:, -1].float()
    poses = targets["trajectory_candidates"].float()
    out_ref = sel_ref(poses, scene, ego)
    losses_ref = frontier_losses(sel_ref, out_ref, poses, scene, ego, targets, cfg)
    losses_ref["loss"].backward()
    ref_hook.remove()

    # Merged: single-call path via DinoDriftModel._frontier_forward
    merged_calls = []
    merged_hook = sel_merged.register_forward_hook(lambda *_: merged_calls.append(1))
    harness = _ReplayOnlyModel(cfg, sel_merged)
    out_merged = harness(features, targets)
    losses_merged = out_merged["losses"]
    losses_merged["loss"].backward()
    merged_hook.remove()

    # Call counts: merged must invoke final_selector strictly ONCE regardless of K_h
    assert len(merged_calls) == 1
    assert len(ref_calls) == (2 if hard_negative_count > 0 else 1)

    # Verify hard_valid boundary setup actually triggered
    if hard_negative_count > 0:
        native_u = nav1_selection_scores(targets["teacher_subscore_logits"].float())
        _, hard_valid = _hard_indices(targets["teacher_trajectories"], native_u, poses, hard_negative_count)
        if all_hard_invalid:
            assert not hard_valid.any()
            assert losses_merged["loss_hard_kl"].item() == 0.0
        elif partial_hard_invalid:
            assert not hard_valid[0].any()
            assert hard_valid[1:].any()

    # Output tensor equivalence (deployment Top-1 strictly from first 20 candidates)
    for key in ("subscore_logits", "selection_scores", "trajectory", "z_2s", "z_4s", "z_base"):
        diff = (out_merged[key] - out_ref[key]).abs().max().item()
        assert diff < 1e-5, f"{key} max diff={diff}"
    assert torch.equal(out_merged["selected_index"], out_ref["selected_index"])
    assert (out_merged["selected_index"] < 20).all()

    # Loss and sub-loss equivalence
    assert set(losses_merged.keys()) == set(losses_ref.keys())
    for key in losses_ref:
        diff = (losses_merged[key] - losses_ref[key]).abs().max().item()
        assert diff < 1e-5, f"loss {key} max diff={diff}"

    # Per-parameter gradient equivalence
    max_grad_diff = 0.0
    for (name, p_ref), (_, p_merged) in zip(sel_ref.named_parameters(), sel_merged.named_parameters()):
        assert (p_ref.grad is None) == (p_merged.grad is None), name
        if p_ref.grad is not None:
            gdiff = (p_merged.grad - p_ref.grad).abs().max().item()
            max_grad_diff = max(max_grad_diff, gdiff)
            assert gdiff < 1e-4, f"grad {name} max diff={gdiff}"
    assert max_grad_diff < 1e-4


def test_top1_selection_strictly_ignores_higher_scoring_hard_negatives():
    cfg = DinoDriftConfig(freeze_proposal_frontend=True, hard_negative_count=4)
    sel = _make_selector(seed=99)
    features, targets = _synthetic_frontier_batch(batch_size=2, seed=123)
    # Force huge norm on native anchors so hard negatives could score differently from deploy 20
    targets["teacher_trajectories"] = targets["teacher_trajectories"] * 5.0
    harness = _ReplayOnlyModel(cfg, sel)

    with torch.no_grad():
        merged = harness(features, targets)
        deploy_only = sel(
            targets["trajectory_candidates"].float(),
            features["scene_tokens"].float(),
            features["ego_status"][:, -1].float(),
        )
    assert merged["subscore_logits"].shape == (2, 20, 6)
    assert merged["selection_scores"].shape == (2, 20)
    assert torch.equal(merged["selected_index"], deploy_only["selected_index"])
    assert torch.allclose(merged["trajectory"], deploy_only["trajectory"], atol=1e-6)


class _StubFrozenFrontend:
    """Deterministic FP32 stub mimicking DinoDriftModel.fixed_candidates on CPU."""

    def fixed_candidates(self, features):
        b = features["ego_status"].shape[0]
        base = features["ego_status"][:, -1, 0].float()
        scene = torch.linspace(-1.0, 1.0, 64 * 256).view(1, 64, 256) + base[:, None, None] * 0.01
        ego = features["ego_status"][:, -1].float()
        poses = torch.linspace(-0.5, 0.5, 20 * 8 * 3).view(1, 20, 8, 3) + base[:, None, None, None] * 0.05
        return scene.float(), ego.float(), poses.float(), None


class _StubTeacher:
    """Deterministic FP32 stub mimicking TeacherAdapter.label on CPU."""

    def label(self, features, *, native=False, ghost_candidates=None, native_anchors=None,
              scene_tokens=None, scene_valid=None):
        b = ghost_candidates.shape[0]
        s_scale = ghost_candidates.mean(dim=(2, 3), keepdim=False)  # [B, 20]
        n_scale = native_anchors.mean(dim=(2, 3), keepdim=False)    # [B, 64]
        return {
            "teacher_trajectories": native_anchors.float(),
            "teacher_subscore_logits": n_scale[..., None].expand(b, 64, 6).clone(),
            "native_teacher_latent": n_scale[..., None].expand(b, 64, 256).clone(),
            "student_subscore_logits": s_scale[..., None].expand(b, 20, 6).clone(),
            "student_teacher_latent": s_scale[..., None].expand(b, 20, 256).clone(),
        }


def test_frontier_pool_write_interrupt_resume_read_and_sha_validation(tmp_path):
    # Create dummy source and teacher checkpoints
    src_ckpt = tmp_path / "source.ckpt"
    teacher_ckpt = tmp_path / "teacher.ckpt"
    torch.save({"state_dict": {"w": torch.zeros(2)}, "ema_state_dict": {"w": torch.zeros(2)}, "epoch": 19, "global_step": 100}, src_ckpt)
    torch.save({"state_dict": {"t": torch.ones(2)}}, teacher_ckpt)

    cfg = DinoDriftConfig(
        freeze_proposal_frontend=True,
        use_cached_teacher_scene=False,
        teacher_checkpoint_path=str(teacher_ckpt),
        image_size=(28, 28),
    )
    feat_builder = DinoDriftFeatureBuilder(cfg)
    teacher_builder = DinoDriftTeacherTargetBuilder(cfg)
    pixel_name = feat_builder.get_unique_name() + ".gz"
    teacher_name = teacher_builder.get_unique_name() + ".gz"

    # Populate synthetic dino_w4s_cache_v1 with 4 train + 2 val samples
    cache_dir = tmp_path / "dino_cache"
    train_logs = ["log_train_a", "log_train_b"]
    val_logs = ["log_val_a"]
    for log_name, tokens in (("log_train_a", ["t0", "t1"]), ("log_train_b", ["t2", "t3"]), ("log_val_a", ["v0", "v1"])):
        for i, tok in enumerate(tokens):
            d = cache_dir / log_name / tok
            d.mkdir(parents=True, exist_ok=True)
            ego = torch.full((4, 11), float(i + 1) + (0.5 if "b" in log_name else 0.0), dtype=torch.float32)
            write_pickle_gz_atomic(d / pixel_name, {"image": torch.zeros(4, 3, 28, 28, dtype=torch.uint8), "ego_status": ego})
            anchors = torch.randn(64, 8, 3, dtype=torch.float32)
            write_pickle_gz_atomic(d / teacher_name, {"teacher_trajectories": anchors})

    groups = discover_split_samples(cache_dir, pixel_name, teacher_name, train_logs, val_logs)
    assert len(groups["train"]) == 4 and len(groups["val"]) == 2

    pool_out = tmp_path / "frontier_pool"
    pinned, src_sha, epoch, step = pin_source_checkpoint(src_ckpt, pool_out / "sources")
    teacher_sha = file_digest(teacher_ckpt)
    pool_root = pool_out / "pool_test"
    pool_root.mkdir(parents=True, exist_ok=True)

    stub_model = _StubFrozenFrontend()
    stub_teacher = _StubTeacher()

    # 1) Simulate crash/interruption after 1 batch (2 of 4 train samples)
    rel_tr, total_tr, written_1 = extract_split(
        "train", groups["train"], pool_root, stub_model, stub_teacher, feat_builder,
        torch.device("cpu"), batch_size=2, num_workers=0, max_batches=1,
    )
    assert total_tr == 4 and written_1 == 2
    done_arr = np.load(pool_root / rel_tr / "done.npy", mmap_mode="r")
    assert done_arr.tolist() == [True, True, False, False]

    # 2) Resume: must skip the 2 completed rows and only write the remaining 2
    rel_tr_2, _, written_2 = extract_split(
        "train", groups["train"], pool_root, stub_model, stub_teacher, feat_builder,
        torch.device("cpu"), batch_size=2, num_workers=0,
    )
    assert rel_tr_2 == rel_tr and written_2 == 2
    assert bool(np.load(pool_root / rel_tr / "done.npy", mmap_mode="r").all())

    # 3) Second resume: must write 0 rows
    _, _, written_3 = extract_split(
        "train", groups["train"], pool_root, stub_model, stub_teacher, feat_builder,
        torch.device("cpu"), batch_size=2, num_workers=0,
    )
    assert written_3 == 0

    # Extract val split completely
    rel_val, total_val, written_val = extract_split(
        "val", groups["val"], pool_root, stub_model, stub_teacher, feat_builder,
        torch.device("cpu"), batch_size=2, num_workers=0,
    )
    assert total_val == 2 and written_val == 2

    identity = {
        "schema": FRONTIER_SCHEMA_VERSION,
        "producer": src_sha,
        "teacher": teacher_sha,
        "image_size": list(cfg.image_size),
        "precision": "fp32",
        "prior": "eval-seed0",
    }
    manifest_path = write_frontier_manifest(
        pool_root,
        source_sha=src_sha,
        teacher_sha=teacher_sha,
        source_epoch=epoch,
        source_step=step,
        identity=identity,
        splits={"train": (rel_tr, [x[0] for x in groups["train"]]), "val": (rel_val, [x[0] for x in groups["val"]])},
        device="cpu",
        batch_size=2,
    )

    # 4) Validate FrontierPoolDataset loading (including multi-worker DataLoader)
    train_ds, val_ds = frontier_replay_datasets(manifest_path, pinned, teacher_ckpt, train_logs, val_logs)
    assert isinstance(train_ds, FrontierPoolDataset) and len(train_ds) == 4 and len(val_ds) == 2
    loader = DataLoader(train_ds, batch_size=2, num_workers=2, shuffle=False)
    batches = list(loader)
    assert len(batches) == 2
    f0, t0 = batches[0]
    assert is_frontier_replay_batch(f0, t0)
    assert f0["scene_tokens"].shape == (2, 64, 256) and f0["scene_tokens"].dtype == torch.float32
    assert f0["ego_status"].shape == (2, 4, 11) and f0["ego_status"].dtype == torch.float32
    assert t0["trajectory_candidates"].shape == (2, 20, 8, 3) and t0["trajectory_candidates"].dtype == torch.float32
    assert t0["native_teacher_latent"].shape == (2, 64, 256) and t0["native_teacher_latent"].dtype == torch.float32

    # 5) SHA-256 mismatch rejection (source & teacher) and split overlap rejection
    bad_ckpt = tmp_path / "wrong.ckpt"
    torch.save({"state_dict": {"w": torch.ones(2)}}, bad_ckpt)
    with pytest.raises(ValueError, match="producer checkpoint"):
        frontier_replay_datasets(manifest_path, bad_ckpt, teacher_ckpt, train_logs, val_logs)
    with pytest.raises(ValueError, match="teacher checkpoint"):
        frontier_replay_datasets(manifest_path, pinned, bad_ckpt, train_logs, val_logs)
    with pytest.raises(ValueError, match="overlap"):
        frontier_replay_datasets(manifest_path, pinned, teacher_ckpt, train_logs, val_logs + [train_logs[0]])

    # 6) Check BYTES_PER_SAMPLE constant matches exact FP32 schema
    assert BYTES_PER_SAMPLE == 161808


def test_lightning_module_val_disables_on_step_and_keeps_on_epoch():
    class _DummyAgent(torch.nn.Module):
        def forward(self, features, targets=None):
            return {"losses": {"loss": torch.tensor(1.5), "loss_frontier_kl": torch.tensor(0.5)}}

        def compute_loss(self, features, targets, predictions):
            return predictions["losses"]

    module = AgentLightningModule(agent=_DummyAgent())
    logged = []
    module.log = lambda name, val, **kw: logged.append((name, kw))
    batch = ({"scene_tokens": torch.zeros(4, 64, 256)}, {})

    module._step(batch, "train")
    module._step(batch, "val")

    train_logs = {name: kw for name, kw in logged if name.startswith("train/")}
    val_logs = {name: kw for name, kw in logged if name.startswith("val/")}
    assert all(kw["on_step"] is True and kw["on_epoch"] is True for kw in train_logs.values())
    assert all(kw["on_step"] is False and kw["on_epoch"] is True for kw in val_logs.values())


def test_debug_check_finite_flag_and_auto_batch_size():
    sel_off = TrajectoryQualitySelector(scene_dim=256, ego_dim=11, causal_rollout=True, pointwise=True, check_finite=False)
    sel_on = TrajectoryQualitySelector(scene_dim=256, ego_dim=11, causal_rollout=True, pointwise=True, check_finite=True)
    nan_scene = torch.full((1, 64, 256), float("nan"))
    poses = torch.zeros(1, 20, 8, 3)
    ego = torch.zeros(1, 11)
    # Default (check_finite=False) does not trigger sync/raise
    out = sel_off(poses, nan_scene, ego)
    assert torch.isnan(out["subscore_logits"]).any()
    # Explicit debug_check_finite=True raises immediately
    with pytest.raises(ValueError, match="Non-finite predicted trajectory subscores"):
        sel_on(poses, nan_scene, ego)

    # Auto batch size mapping on CPU
    assert resolve_auto_batch_size(torch.device("cpu")) == 2


REAL_CKPT = Path(__file__).resolve().parents[1] / "data/ckpt/crzr_drift_ep19.ckpt"
REAL_TEACHER = Path(__file__).resolve().parents[1] / "data/ckpt/w4s_navsim_ep23.ckpt"
REAL_CACHE = Path(__file__).resolve().parents[1] / "data/dino_w4s_cache_v1"


@pytest.mark.skipif(
    not (REAL_CKPT.is_file() and REAL_TEACHER.is_file() and REAL_CACHE.is_dir()),
    reason="Real crzr_drift_ep19 / w4s_navsim_ep23 / dino_w4s_cache_v1 not present",
)
def test_real_checkpoint_online_vs_replay_forward_grad_and_step_equivalence(tmp_path):
    """End-to-end equivalence using real crzr_drift_ep19 + w4s_navsim_ep23 on 2 real cached scenes."""
    from navsim.agents.dino_drift.frontier_pool_cache import load_log_splits
    from navsim.agents.dino_drift.image_codec import load_pickle_gz
    from navsim.agents.dino_drift.teacher_adapter import TeacherAdapter

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DinoDriftConfig(
        freeze_proposal_frontend=True,
        use_cached_teacher_scene=True,
        teacher_checkpoint_path=str(REAL_TEACHER),
        debug_check_finite=True,
    )
    feat_builder = DinoDriftFeatureBuilder(cfg)
    teacher_builder = DinoDriftTeacherTargetBuilder(cfg)
    pixel_name = feat_builder.get_unique_name() + ".gz"
    teacher_name = teacher_builder.get_unique_name() + ".gz"

    train_logs, val_logs, allowed_logs, allowed_tokens = load_log_splits("navtrain")
    groups = discover_split_samples(
        REAL_CACHE, pixel_name, teacher_name, train_logs, val_logs,
        allowed_logs=allowed_logs, allowed_tokens=allowed_tokens,
        limit_train=2, limit_val=1,
    )

    # Load real source agent & teacher once
    torch.manual_seed(0)
    agent_online = DinoDriftAgent(cfg, checkpoint_path=str(REAL_CKPT)).to(device).train()
    agent_replay = deepcopy(agent_online).to(device).train()
    assert agent_replay._teacher is None

    # Extract 2 train + 1 val scenes into temp frontier pool (using batch_size=2 for exact bit-for-bit
    # online-batch match, plus a separate B=1 interrupt/resume check on val/train).
    teacher_rt = TeacherAdapter(agent_online.config)
    pool_root = tmp_path / "real_pool"
    pool_root.mkdir(parents=True, exist_ok=True)
    agent_online._model.eval()
    rel_tr, _, w_tr = extract_split(
        "train", groups["train"], pool_root, agent_online._model, teacher_rt, feat_builder,
        device, batch_size=2, num_workers=0,
    )
    assert w_tr == 2
    rel_val, _, wv = extract_split(
        "val", groups["val"], pool_root, agent_online._model, teacher_rt, feat_builder,
        device, batch_size=1, num_workers=0,
    )
    assert wv == 1
    agent_online.train()

    src_sha = file_digest(REAL_CKPT)
    teacher_sha = file_digest(REAL_TEACHER)
    manifest_path = write_frontier_manifest(
        pool_root,
        source_sha=src_sha,
        teacher_sha=teacher_sha,
        source_epoch=19,
        source_step=0,
        identity={
            "schema": FRONTIER_SCHEMA_VERSION,
            "producer": src_sha,
            "teacher": teacher_sha,
            "image_size": list(cfg.image_size),
            "precision": "fp32",
            "prior": "eval-seed0",
        },
        splits={
            "train": (rel_tr, [x[0] for x in groups["train"]]),
            "val": (rel_val, [x[0] for x in groups["val"]]),
        },
        device=str(device),
        batch_size=1,
    )

    train_ds, _ = frontier_replay_datasets(manifest_path, REAL_CKPT, REAL_TEACHER, train_logs, val_logs)
    replay_features, replay_targets = next(iter(DataLoader(train_ds, batch_size=2, shuffle=False)))
    replay_features = {k: v.to(device) for k, v in replay_features.items()}
    replay_targets = {k: v.to(device) for k, v in replay_targets.items()}

    # Construct matching online batch from exact same 2 cached scenes
    online_f_list, online_t_list = [], []
    for _, pixel_path, teacher_path, _ in groups["train"]:
        f = load_pickle_gz(pixel_path)
        f.update(feat_builder.load_cached_extras(pixel_path))
        t = load_pickle_gz(teacher_path)
        online_f_list.append(f)
        online_t_list.append(t)
    online_features = {k: torch.stack([row[k] for row in online_f_list]).to(device) for k in online_f_list[0]}
    online_targets = {k: torch.stack([row[k] for row in online_t_list]).to(device) for k in online_t_list[0]}

    # 1) Forward + backward + 1 AdamW step on both online and replay agents
    opt_online = torch.optim.AdamW([p for p in agent_online.parameters() if p.requires_grad], lr=2e-4)
    opt_replay = torch.optim.AdamW([p for p in agent_replay.parameters() if p.requires_grad], lr=2e-4)

    agent_online._teacher = teacher_rt
    out_online = agent_online(online_features, online_targets)
    out_replay = agent_replay(replay_features, replay_targets)

    # Critical: replay agent must NEVER instantiate TeacherAdapter
    assert agent_replay._teacher is None

    out_online["losses"]["loss"].backward()
    out_replay["losses"]["loss"].backward()

    # Compare outputs and losses (allowing tiny B=1 vs B=2 FP32 GEMM/SDPA associativity ~1e-4)
    logits_diff = (out_replay["subscore_logits"] - out_online["subscore_logits"]).abs().max().item()
    loss_diff = (out_replay["losses"]["loss"] - out_online["losses"]["loss"]).abs().max().item()
    assert logits_diff < 5e-4, f"subscore_logits max diff={logits_diff}"
    assert loss_diff < 5e-4, f"total loss max diff={loss_diff}"
    for key in out_online["losses"]:
        sub_diff = (out_replay["losses"][key] - out_online["losses"][key]).abs().max().item()
        assert sub_diff < 5e-4, f"{key} max diff={sub_diff}"
    assert torch.equal(out_replay["selected_index"], out_online["selected_index"])

    # Compare gradients
    max_grad_diff = 0.0
    for (name, p_on), (_, p_rep) in zip(
        agent_online._model.final_selector.named_parameters(),
        agent_replay._model.final_selector.named_parameters(),
    ):
        gdiff = (p_rep.grad - p_on.grad).abs().max().item()
        max_grad_diff = max(max_grad_diff, gdiff)
    assert max_grad_diff < 5e-4, f"max grad diff={max_grad_diff}"

    # 2) One optimizer step equivalence
    opt_online.step()
    opt_replay.step()
    max_weight_diff = 0.0
    for (name, p_on), (_, p_rep) in zip(
        agent_online._model.final_selector.named_parameters(),
        agent_replay._model.final_selector.named_parameters(),
    ):
        wdiff = (p_rep.detach() - p_on.detach()).abs().max().item()
        max_weight_diff = max(max_weight_diff, wdiff)
    assert max_weight_diff < 1e-5, f"max updated weight diff={max_weight_diff}"


def test_v13_context_uses_separate_projection_before_rounding():
    from types import SimpleNamespace
    from navsim.agents.dino_drift.frontier_v13_replay_agent import V13ReplayAgent

    visual = torch.full((1, 64, 256), 1.0004)
    ego = torch.ones(1, 11)
    generate = mock.Mock(return_value=torch.full((1, 64, 8, 3), 2.0004))
    ref = SimpleNamespace(generate=generate)
    ensemble = SimpleNamespace(w11_a=SimpleNamespace(ref=ref))
    agent = SimpleNamespace(
        _model=SimpleNamespace(manifold_ensemble_scorer=ensemble),
        anchor_weight=torch.ones(256, 11),
        anchor_bias=torch.ones(256),
    )
    scene, anchors = V13ReplayAgent.context(agent, visual, ego)
    actual_visual, projection = generate.call_args.args
    assert torch.equal(actual_visual, visual)
    assert torch.equal(projection, torch.full((1, 1, 256), 12.0))
    assert torch.equal(scene, visual.half().float())
    assert torch.equal(anchors, generate.return_value.half().float())


def test_v13_mixes_logits_and_skips_zero_weight_expert():
    from types import SimpleNamespace
    from navsim.agents.dino_drift.frontier_dual_scorer import FrontierManifoldEnsembleScorer

    rng = torch.Generator().manual_seed(42)
    poses = torch.randn(2, 20, 8, 3, generator=rng)
    w10, c11, base = torch.randn(3, 2, 20, 6, generator=rng)
    weights = torch.tensor([0.6, 0., 0.2, 0.2])[:, None].expand(4, 6)
    ensemble = SimpleNamespace(
        expert_weights=weights,
        w11_a=SimpleNamespace(score_branch=mock.Mock(return_value=(None, w10, None))),
        w11_b=SimpleNamespace(score_branch=mock.Mock(side_effect=AssertionError)),
        c11=mock.Mock(return_value=(c11, None)),
    )
    empty = torch.empty(0)
    result = FrontierManifoldEnsembleScorer.score_from_cached(
        ensemble, poses, empty, empty, empty, empty,
        {"z_2s": empty, "z_4s": empty, "subscore_logits": base},
    )
    expected = 0.6 * w10 + 0.2 * c11 + 0.2 * base
    idx = nav1_selection_scores(expected).argmax(1)
    torch.testing.assert_close(result["subscore_logits"], expected)
    assert torch.equal(result["trajectory"], poses[torch.arange(2), idx])


def test_v13_chain_loss_ignores_gated_targets_and_accepts_half_nc():
    from scripts.training.train_frontier_manifold_v13 import exact_chain_rule_pdm_loss

    logits = torch.zeros(1, 2, 6, requires_grad=True)
    labels = torch.ones_like(logits)
    labels[0, :, 0] = torch.tensor([0., 0.5])
    loss = exact_chain_rule_pdm_loss(
        logits, torch.zeros(1, 2), labels, torch.tensor([[0., 0.5]]),
        torch.zeros_like(logits), torch.tensor([True]),
        w_pdms_direct=0., w_fail_regret=0., w_anchor=0.,
    )
    loss.backward()
    assert torch.isfinite(loss)
    torch.testing.assert_close(logits.grad[0, 0, 1:], torch.zeros(5))
    torch.testing.assert_close(logits.grad[0, 1], torch.tensor([0., -.125, 0., -.125, -.125, -.0625]))
