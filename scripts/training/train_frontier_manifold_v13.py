"""Self-contained training & checkpoint packaging for Frontier v13 Manifold Ensemble Scorer (94.00585% PDMS).

Pipeline (zero navtest access; dev54 54-log split strictly held out for model selection):
  1. Stage C11 (--stage c11):
     Pure CRZR-side 2-layer cross-candidate + S_crzr scene cross-attention scorer (FrontierCrzrCrossScorer),
     zero W4S input/distillation, trained with Exact Chain-Rule Bayes-Optimal E[PDMS] loss on
     85,109 train + 2x 13,843 OOF-val (lr=5e-5, wd=1e-2, dropout=0.25, 10 epochs, best pure dev54 @ ep03).
  2. Stage W10 (--stage w10):
     4-layer Shepard-64 + Native 64-Anchor Manifold Geometry + CRZR z_2s/z_4s + Modality Dropout (0.20)
     branch (FrontierManifoldBranch), trained with Exact Chain-Rule loss on 85,109 train + 1x 13,843 OOF-val
     (ref lr=8e-6, head lr=1.2e-4, wd=2e-3, dropout=0.20, 6 epochs, best pure dev54 @ ep03).
  3. Stage Pack (--stage pack):
     Assembles self-contained deployment checkpoint frontier_v13_w10a_c11_crzr_60_40.ckpt
     (weights [w11_a=0.60, w11_b=0.00, c11=0.20, crzr=0.20]) and verifies sensor-only inference
     (requires_metric_cache=False, requires_scene=False, _teacher=None).
     Optionally packages frontier_v13_replay_context.ckpt for V13ReplayAgent when --v6-context-ckpt is provided.
"""
import argparse
import copy
import hashlib
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

DEFAULT_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(DEFAULT_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_ROOT))

from navsim.agents.dino_drift.dino_drift_agent import DinoDriftAgent, _model_keys
from navsim.agents.dino_drift.dino_drift_config import DinoDriftConfig
from navsim.agents.dino_drift.frontier_dual_scorer import (
    FrontierCrzrCrossScorer,
    FrontierManifoldBranch,
)
from navsim.agents.dino_drift.frontier_v13_replay_agent import V13ReplayAgent
from navsim.agents.dino_drift.selector import nav1_selection_scores


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.996):
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def exact_chain_rule_pdm_loss(
    sub_logits: torch.Tensor,
    pdms_logit: torch.Tensor,
    labels: torch.Tensor,
    pdms: torch.Tensor,
    anchor_logits: torch.Tensor,
    is_oof: torch.Tensor,
    *,
    w_pdm: float = 1.0,
    w_pdms_direct: float = 0.5,
    w_fail_regret: float = 1.5,
    w_anchor: float = 0.8,
) -> torch.Tensor:
    """Conditional PDM targets with prior correction, anchoring and ranking regularizers.

    The identity below is for the conditional BCE terms at population optimum
    (positive denominators, no prior correction or auxiliary terms).

    With sample weights w_nc=1, w_dac=y_nc, w_ttc=w_ep=w_comf=y_nc*y_dac,
    the Bayes minimizers q*(x) satisfy:
      q_nc * q_dac * (5*q_ttc + 5*q_ep + 2*q_comf) / 12 == E[PDMS | x] identically,
    eliminating double-counting of NC on TTC and NC*DAC on EP while handling NC=0.5 exactly.
    """
    a_prob = anchor_logits.detach().float().sigmoid()
    l_anchor = F.binary_cross_entropy_with_logits(sub_logits, a_prob, reduction="none").sum(-1).mean()

    y_sub = labels.float()
    y_nc = y_sub[..., 0]
    y_dac = y_sub[..., 1]
    y_safe = y_nc * y_dac

    target = y_sub.clone()
    target[..., 2] = a_prob[..., 2]

    oof_f = is_oof.float()[:, None]
    r_nc = oof_f * 1.0 + (1.0 - oof_f) * torch.where(y_nc < 1.0, 2.1, 1.0)
    r_dac = oof_f * 1.0 + (1.0 - oof_f) * torch.where(y_dac < 1.0, 2.8, 1.0)
    r_ttc = oof_f * 1.0 + (1.0 - oof_f) * torch.where(y_sub[..., 3] < 1.0, 1.5, 1.0)

    w = torch.ones_like(y_sub)
    w[..., 0] = r_nc
    w[..., 1] = y_nc * r_dac
    w[..., 2] = 0.1
    w[..., 3] = y_safe * r_ttc
    w[..., 4] = y_safe
    w[..., 5] = 0.5 * y_safe
    l_pdm = (F.binary_cross_entropy_with_logits(sub_logits, target, reduction="none") * w).sum(-1).mean()

    y_p = pdms.float().clamp(0.0, 1.0)
    w_p = oof_f * 1.0 + (1.0 - oof_f) * torch.where((y_nc < 1.0) | (y_dac < 1.0) | (y_sub[..., 3] < 1.0), 2.0, 1.0)
    l_direct = (F.binary_cross_entropy_with_logits(pdms_logit, y_p, reduction="none") * w_p).mean()

    has_fail = ((y_nc < 1.0) | (y_dac < 1.0) | (y_sub[..., 3] < 1.0)).any(dim=1)
    if w_fail_regret > 0.0 and has_fail.any():
        u = nav1_selection_scores(sub_logits[has_fail])
        y_f = y_p[has_fail]
        pi = F.softmax((u - u.amax(dim=1, keepdim=True)) / 0.04, dim=1)
        l_regret = (y_f.amax(dim=1) - (pi * y_f).sum(dim=1)).mean()
    else:
        l_regret = sub_logits.new_tensor(0.0)

    return w_anchor * l_anchor + w_pdm * l_pdm + w_pdms_direct * l_direct + w_fail_regret * l_regret


class CombinedOOFDataset(Dataset):
    def __init__(self, manifest_path, train_truth_dir, out_dir, train_ids, oof_val_ids, *, oof_repeat: int = 1, use_w4s_scene: bool = True):
        m = json.loads(pathlib.Path(manifest_path).read_text())
        pool_root = pathlib.Path(manifest_path).parent.parent
        tr_dir = pool_root / m["splits"]["train"]["dir"]
        va_dir = pool_root / m["splits"]["val"]["dir"]

        def open_split(folder: pathlib.Path, split: str):
            d = {
                "scene_tokens": np.load(folder / "scene_tokens.npy", mmap_mode="r"),
                "ego_status": np.load(folder / "ego_status.npy", mmap_mode="r"),
                "poses": np.load(folder / "trajectory_candidates.npy", mmap_mode="r"),
                "teacher_logits": np.load(folder / "student_subscore_logits.npy", mmap_mode="r"),
                "native_poses": np.load(folder / "teacher_trajectories.npy", mmap_mode="r"),
                "native_logits": np.load(folder / "teacher_subscore_logits.npy", mmap_mode="r"),
            }
            if use_w4s_scene:
                d["w4s_scene"] = np.load(pathlib.Path(out_dir) / f"{split}_w4s_scene.npy", mmap_mode="r")
            if split == "train":
                d["pdm_subscores"] = np.load(pathlib.Path(train_truth_dir) / "train_pdm_subscores.npy", mmap_mode="r")
                d["pdms"] = np.load(pathlib.Path(train_truth_dir) / "train_pdms.npy", mmap_mode="r")
            else:
                d["pdm_subscores"] = np.load(pathlib.Path(out_dir) / "val_all_pdm_subscores.npy", mmap_mode="r")
                d["pdms"] = np.load(pathlib.Path(out_dir) / "val_all_pdms.npy", mmap_mode="r")
            return d

        self.tr = open_split(tr_dir, "train")
        self.va = open_split(va_dir, "val")
        self.entries = [(0, int(i)) for i in train_ids]
        for _ in range(oof_repeat):
            self.entries.extend((1, int(i)) for i in oof_val_ids)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        is_oof, j = self.entries[idx]
        src = self.va if is_oof else self.tr
        item = {k: torch.from_numpy(np.array(v[j], copy=True)) for k, v in src.items()}
        item["is_oof"] = torch.tensor(bool(is_oof))
        return item


class Dev54Dataset(Dataset):
    def __init__(self, manifest_path, out_dir, ids, *, use_w4s_scene: bool = True):
        m = json.loads(pathlib.Path(manifest_path).read_text())
        folder = pathlib.Path(manifest_path).parent.parent / m["splits"]["val"]["dir"]
        self.arrays = {
            "scene_tokens": np.load(folder / "scene_tokens.npy", mmap_mode="r"),
            "ego_status": np.load(folder / "ego_status.npy", mmap_mode="r"),
            "poses": np.load(folder / "trajectory_candidates.npy", mmap_mode="r"),
            "teacher_logits": np.load(folder / "student_subscore_logits.npy", mmap_mode="r"),
            "native_poses": np.load(folder / "teacher_trajectories.npy", mmap_mode="r"),
            "pdm_subscores": np.load(pathlib.Path(out_dir) / "val_all_pdm_subscores.npy", mmap_mode="r"),
            "pdms": np.load(pathlib.Path(out_dir) / "val_all_pdms.npy", mmap_mode="r"),
        }
        if use_w4s_scene:
            self.arrays["w4s_scene"] = np.load(pathlib.Path(out_dir) / "val_w4s_scene.npy", mmap_mode="r")
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        j = int(self.ids[i])
        return {k: torch.from_numpy(np.array(v[j], copy=True)) for k, v in self.arrays.items()}


def evaluate_dev54(logits: torch.Tensor, crzr_logits: torch.Tensor, y_pdms: torch.Tensor, y_sub: torch.Tensor):
    def _eval(l_eval: torch.Tensor):
        idx = nav1_selection_scores(l_eval.float()).argmax(dim=1)
        ar = torch.arange(len(idx))
        sub = y_sub[ar, idx]
        return {
            "pdms": float(y_pdms[ar, idx].mean() * 100.0),
            "nc": float(sub[:, 0].mean() * 100.0),
            "dac": float(sub[:, 1].mean() * 100.0),
            "ep": float(sub[:, 4].mean() * 100.0),
            "ttc": float(sub[:, 3].mean() * 100.0),
        }
    return {
        "pure": _eval(logits),
        "b50": _eval(0.5 * logits + 0.5 * crzr_logits),
    }


def _fmt(m):
    return f"{m['pdms']:.4f} (nc={m['nc']:.2f} dac={m['dac']:.2f} ep={m['ep']:.2f} ttc={m['ttc']:.2f})"


def train_c11(args, tr_ids, oof_ids, dev54_ids):
    torch.manual_seed(args.c11_seed)
    np.random.seed(args.c11_seed)
    tr_dl = DataLoader(
        CombinedOOFDataset(args.manifest, args.train_truth_dir, args.out_dir, tr_ids, oof_ids, oof_repeat=2, use_w4s_scene=False),
        batch_size=128, shuffle=True, num_workers=2, pin_memory=True, drop_last=True,
    )
    dev_dl = DataLoader(Dev54Dataset(args.manifest, args.out_dir, dev54_ids, use_w4s_scene=False), batch_size=256, num_workers=2, pin_memory=True)

    agent = DinoDriftAgent(DinoDriftConfig(), checkpoint_path=str(args.source_ckpt))
    crzr_frozen = agent._model.selector.cuda().eval()
    crzr_frozen.requires_grad_(False)

    model = FrontierCrzrCrossScorer(dropout=0.25).cuda()
    ema = copy.deepcopy(model).cuda().eval()
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.c11_lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.c11_epochs, eta_min=args.c11_lr * 0.05)

    @torch.no_grad()
    def ev(m_eval):
        m_eval.eval()
        al, ac, ay, az = [], [], [], []
        for b in dev_dl:
            b = {k: v.cuda(non_blocking=True) for k, v in b.items()}
            p, s, e = b["poses"].float(), b["scene_tokens"].float(), b["ego_status"][:, -1].float()
            co = crzr_frozen.forward_rollout(p, s, e)
            logits, _ = m_eval(p, s, e, co["z_2s"], co["z_4s"], co["subscore_logits"])
            al.append(logits.cpu()); ac.append(co["subscore_logits"].cpu())
            ay.append(b["pdms"].cpu()); az.append(b["pdm_subscores"].cpu())
        return evaluate_dev54(torch.cat(al), torch.cat(ac), torch.cat(ay), torch.cat(az))

    print(f"\n=== [C11_crzr_chain] Pure CRZR-only (lr={args.c11_lr}, epochs={args.c11_epochs}) ===", flush=True)
    print(f"  init  | PURE {_fmt(ev(ema)['pure'])}", flush=True)
    best_pure = -1.0
    out_path = pathlib.Path(args.out_dir) / "C11_crzr_chain_pure_best.pt"
    for ep in range(args.c11_epochs):
        t0 = time.time()
        model.train()
        losses = []
        for b in tr_dl:
            b = {k: v.cuda(non_blocking=True) for k, v in b.items()}
            p, s, e = b["poses"].float(), b["scene_tokens"].float(), b["ego_status"][:, -1].float()
            with torch.no_grad():
                co = crzr_frozen.forward_rollout(p, s, e)
            logits, pl = model(p, s, e, co["z_2s"], co["z_4s"], co["subscore_logits"], scene_noise=0.08)
            loss = exact_chain_rule_pdm_loss(
                logits, pl, b["pdm_subscores"], b["pdms"], co["subscore_logits"], b["is_oof"],
                w_pdm=1.0, w_pdms_direct=0.5, w_fail_regret=1.5, w_anchor=0.8,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema(ema, model, decay=0.996)
            losses.append(float(loss.detach()))
        sched.step()
        r = ev(ema)
        print(f"  ep {ep:02d} loss={np.mean(losses):.4f} ({time.time()-t0:.1f}s) | PURE {_fmt(r['pure'])} | B50 {_fmt(r['b50'])}", flush=True)
        if r["pure"]["pdms"] > best_pure:
            best_pure = r["pure"]["pdms"]
            torch.save({"model_state": ema.state_dict(), "epoch": ep, "dev54": r}, out_path)
    print(f"Saved C11 best checkpoint: {out_path} (dev54 PURE={best_pure:.4f})", flush=True)


def train_w10(args, tr_ids, oof_ids, dev54_ids):
    torch.manual_seed(args.w10_seed)
    np.random.seed(args.w10_seed)
    tr_dl = DataLoader(
        CombinedOOFDataset(args.manifest, args.train_truth_dir, args.out_dir, tr_ids, oof_ids, oof_repeat=1, use_w4s_scene=True),
        batch_size=64, shuffle=True, num_workers=2, pin_memory=True, drop_last=True,
    )
    dev_dl = DataLoader(Dev54Dataset(args.manifest, args.out_dir, dev54_ids, use_w4s_scene=True), batch_size=128, num_workers=2, pin_memory=True)

    agent = DinoDriftAgent(DinoDriftConfig(), checkpoint_path=str(args.source_ckpt))
    crzr_frozen = agent._model.selector.cuda().eval()
    crzr_frozen.requires_grad_(False)

    tcfg = DinoDriftConfig(teacher_checkpoint_path=str(args.w4s_ckpt))
    model = FrontierManifoldBranch(tcfg, scoring_only=True, dropout=0.20, use_scene_crzr=False).cuda()
    model.ref.load_reference(str(args.w4s_ckpt))
    ema = copy.deepcopy(model).cuda().eval()
    ema.requires_grad_(False)

    params = [
        {"params": model.ref.parameters(), "lr": args.w10_lr},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("ref.")], "lr": args.w10_lr * 15.0},
    ]
    opt = torch.optim.AdamW(params, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.w10_epochs, eta_min=args.w10_lr * 0.1)

    @torch.no_grad()
    def ev(m_eval):
        m_eval.eval()
        al, ac, ay, az = [], [], [], []
        for b in dev_dl:
            b = {k: v.cuda(non_blocking=True) for k, v in b.items()}
            p, sc, sw, e, anc = b["poses"].float(), b["scene_tokens"].float(), b["w4s_scene"].float(), b["ego_status"][:, -1].float(), b["native_poses"].float()
            co = crzr_frozen.forward_rollout(p, sc, e)
            _, logits, _ = m_eval.score_branch(anc, p, sw, e, co["z_2s"], co["z_4s"], co["subscore_logits"])
            al.append(logits.cpu()); ac.append(co["subscore_logits"].cpu())
            ay.append(b["pdms"].cpu()); az.append(b["pdm_subscores"].cpu())
        return evaluate_dev54(torch.cat(al), torch.cat(ac), torch.cat(ay), torch.cat(az))

    print(f"\n=== [W10_manifold_oof1] Native-64 Manifold Branch (lr={args.w10_lr}, epochs={args.w10_epochs}) ===", flush=True)
    r0 = ev(ema)
    print(f"  init  | PURE {_fmt(r0['pure'])} | B50 {_fmt(r0['b50'])}", flush=True)
    best_pure = -1.0
    out_path = pathlib.Path(args.out_dir) / "W10_manifold_oof1_ema_best.pt"
    for ep in range(args.w10_epochs):
        t0 = time.time()
        model.train()
        losses = []
        for b in tr_dl:
            b = {k: v.cuda(non_blocking=True) for k, v in b.items()}
            p, sc, sw, e, anc = b["poses"].float(), b["scene_tokens"].float(), b["w4s_scene"].float(), b["ego_status"][:, -1].float(), b["native_poses"].float()
            with torch.no_grad():
                co = crzr_frozen.forward_rollout(p, sc, e)
            nat_l, logits, pl = model.score_branch(
                anc, p, sw, e, co["z_2s"], co["z_4s"], co["subscore_logits"],
                sw_noise=0.06, mod_drop=0.20,
            )
            loss = exact_chain_rule_pdm_loss(
                logits, pl, b["pdm_subscores"], b["pdms"], b["teacher_logits"], b["is_oof"],
                w_pdm=1.0, w_pdms_direct=0.5, w_fail_regret=1.5, w_anchor=1.2,
            )
            l_nat = F.binary_cross_entropy_with_logits(nat_l, b["native_logits"].float().sigmoid(), reduction="none").sum(-1).mean()
            loss = loss + 0.8 * l_nat
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema(ema, model, decay=0.995)
            losses.append(float(loss.detach()))
        sched.step()
        r = ev(ema)
        print(f"  ep {ep:02d} loss={np.mean(losses):.4f} ({time.time()-t0:.1f}s) | PURE {_fmt(r['pure'])} | B50 {_fmt(r['b50'])}", flush=True)
        if r["pure"]["pdms"] > best_pure:
            best_pure = r["pure"]["pdms"]
            torch.save({"model_state": ema.state_dict(), "epoch": ep, "dev54": r}, out_path)
    print(f"Saved W10 best checkpoint: {out_path} (dev54 PURE={best_pure:.4f})", flush=True)


def package_v13(args):
    out_dir = pathlib.Path(args.out_dir)
    agent = DinoDriftAgent(DinoDriftConfig(), checkpoint_path=str(args.source_ckpt))
    agent.initialize()
    agent.cpu()
    # w11_b is present for strict v13 checkpoint compatibility and has zero vote.
    torch.manual_seed(0)
    agent._model.enable_manifold_ensemble_scorer()
    ens = agent._model.manifold_ensemble_scorer

    ens.w11_a.ref.load_reference(str(args.w4s_ckpt))
    wa_sd = torch.load(out_dir / "W10_manifold_oof1_ema_best.pt", map_location="cpu", weights_only=True)["model_state"]
    c11_sd = torch.load(out_dir / "C11_crzr_chain_pure_best.pt", map_location="cpu", weights_only=True)["model_state"]

    missing_a, unexpected_a = ens.w11_a.load_state_dict(wa_sd, strict=False)
    assert not unexpected_a, f"Unexpected keys in w11_a: {unexpected_a}"
    assert all(k.startswith(("ref.vision.", "ref.init_feature.", "ref.trajectory_decoder.", "ref.traj_head.")) for k in missing_a), missing_a
    ens.c11.load_state_dict(c11_sd, strict=True)

    weights = [0.60, 0.00, 0.20, 0.20]
    ens.expert_weights.copy_(torch.tensor([[w] * 6 for w in weights], dtype=torch.float32))
    sd = {"agent._model." + k: v.detach().cpu() for k, v in agent._model.state_dict().items()}

    out_path = pathlib.Path(args.output_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "state_dict": sd,
        "hyper_parameters": {},
        "v13_metadata": {
            "weights": {"w11_a": weights[0], "w11_b": weights[1], "c11": weights[2], "crzr": weights[3]},
            "frozen_unix_time": time.time(),
        },
    }
    torch.save(bundle, out_path)

    verify = DinoDriftAgent(DinoDriftConfig(), checkpoint_path=str(out_path))
    verify.initialize()
    assert not verify.requires_metric_cache and not verify.requires_scene and verify._teacher is None
    print(f"PACKAGED & VERIFIED: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    if args.v6_context_ckpt:
        v6_path = pathlib.Path(args.v6_context_ckpt)
        v6_raw = torch.load(v6_path, map_location="cpu", weights_only=True)
        v6_sd = _model_keys(v6_raw["state_dict"])
        w_key = "dual_frontier_scorer.ref.hist_encoding.weight"
        b_key = "dual_frontier_scorer.ref.hist_encoding.bias"
        extras = {
            "version": 1,
            "weight": v6_sd[w_key].detach().cpu(),
            "bias": v6_sd[b_key].detach().cpu(),
            "source_model": hashlib.sha256(out_path.read_bytes()).hexdigest(),
            "source_context": hashlib.sha256(v6_path.read_bytes()).hexdigest(),
        }
        replay_path = pathlib.Path(args.output_replay_ckpt)
        replay_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({**bundle, "v6_context": extras}, replay_path)
        rep_agent = V13ReplayAgent(DinoDriftConfig(), checkpoint_path=str(replay_path))
        rep_agent.initialize()
        assert not rep_agent.requires_metric_cache and not rep_agent.requires_scene and rep_agent._teacher is None
        print(f"PACKAGED & VERIFIED REPLAY CONTEXT: {replay_path} ({replay_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def parse_args():
    exp_root = pathlib.Path(os.environ.get("NAVSIM_EXP_ROOT", str(DEFAULT_ROOT / "data")))
    p = argparse.ArgumentParser(description="Train and package Frontier v13 Manifold Ensemble Scorer (94.00585%).")
    p.add_argument("--stage", choices=("all", "c11", "w10", "pack"), default="all")
    p.add_argument("--manifest", default=str(exp_root / "frontier_pool/e7f970f82a00d676f3cf/sets/3c3075be68cecf8ced34.json"))
    p.add_argument("--train-truth-dir", help="Defaults to --out-dir")
    p.add_argument("--out-dir", default=str(exp_root / "frontier_v13_build"))
    p.add_argument("--source-ckpt", default=str(exp_root / "dino_drift_frontier_ep20/2026.12.12.09.48.01/lightning_logs/version_0/checkpoints/epoch=19-step=26600.ckpt"))
    p.add_argument("--w4s-ckpt", default=str(exp_root / "ckpt/w4s_navsim_ep23.ckpt"))
    p.add_argument("--output-ckpt", type=pathlib.Path)
    p.add_argument("--v6-context-ckpt", default=None, help="Optional v6 checkpoint to attach v6_context for V13ReplayAgent.")
    p.add_argument("--output-replay-ckpt", type=pathlib.Path)
    p.add_argument("--c11-epochs", type=int, default=10)
    p.add_argument("--c11-lr", type=float, default=5e-5)
    p.add_argument("--w10-epochs", type=int, default=6)
    p.add_argument("--w10-lr", type=float, default=8e-6)
    p.add_argument("--c11-seed", type=int, default=42)
    p.add_argument("--w10-seed", type=int, default=101)
    args = p.parse_args()
    out = pathlib.Path(args.out_dir)
    args.train_truth_dir = args.train_truth_dir or out
    build = exp_root / "frontier_v13_build"
    args.output_ckpt = args.output_ckpt or build / "frontier_v13_w10a_c11_crzr_60_40.ckpt"
    args.output_replay_ckpt = args.output_replay_ckpt or build / "frontier_v13_replay_context.ckpt"
    return args


def main():
    torch.set_num_threads(2)
    args = parse_args()
    out_dir = pathlib.Path(args.out_dir)
    if args.stage in ("all", "pack"):
        targets = [args.output_ckpt] + ([args.output_replay_ckpt] if args.v6_context_ckpt else [])
        if len({p.resolve() for p in targets}) != len(targets) or any(p.exists() for p in targets):
            raise FileExistsError("Choose distinct, new destination paths for deployment checkpoints")
    if args.stage in ("all", "c11", "w10"):
        for stage, name in (("c11", "C11_crzr_chain_pure_best.pt"), ("w10", "W10_manifold_oof1_ema_best.pt")):
            if args.stage in ("all", stage) and (out_dir / name).exists():
                raise FileExistsError(f"Training would overwrite {out_dir / name}")
        manifest = pathlib.Path(args.manifest)
        for folder in {out_dir, pathlib.Path(args.train_truth_dir)}:
            stamp = folder / "manifest.sha256"
            if stamp.exists() and stamp.read_text().strip() != hashlib.sha256(manifest.read_bytes()).hexdigest():
                raise ValueError(f"Manifest mismatch: {folder}")
        keys = json.loads(manifest.read_text())["splits"]
        splits = json.loads((out_dir / "oof_val_splits.json").read_text())
        for split, folder, name in [("train", pathlib.Path(args.train_truth_dir), "train"),
                                    ("val", out_dir, "val_all")]:
            done = np.load(folder / f"{name}_done.npy")
            if done.shape != (len(keys[split]["keys"]),) or not done.all():
                raise ValueError(f"Incomplete labels for {split}")
        tr_ids = np.arange(len(keys["train"]["keys"]))
        oof_ids = np.array(splits["oof_train_ids"])
        dev54_ids = np.array(splits["dev54_ids"])
        from scripts.data.prepare_frontier_v13_data import make_oof_split
        if splits != make_oof_split(keys["val"]["keys"]):
            raise ValueError("Unexpected OOF/dev log or index split")
        if args.stage in ("all", "c11"):
            train_c11(args, tr_ids, oof_ids, dev54_ids)
        if args.stage in ("all", "w10"):
            train_w10(args, tr_ids, oof_ids, dev54_ids)
    if args.stage in ("all", "pack"):
        package_v13(args)


if __name__ == "__main__":
    main()
