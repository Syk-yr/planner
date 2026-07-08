import argparse
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt

def safe_torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")

def load_anchor_data(pt_path):
    raw = safe_torch_load(pt_path)

    if not isinstance(raw, dict):
        anchors = raw.float()
        M, T, D = anchors.shape
        state_mean = torch.zeros(D)
        state_std = torch.ones(D)
        step_xy = anchors[..., :2]
        xy_mean = step_xy.cumsum(dim=1)
        anchor_std = torch.full((M, T, D), 0.1, dtype=torch.float32)
        std_key = "fallback_noise_std=0.1"
        return raw, anchors, xy_mean, step_xy, anchor_std, state_mean, state_std, std_key

    if "anchors" not in raw or not torch.is_tensor(raw["anchors"]):
        raise KeyError("The pt file must contain tensor key `anchors`.")

    anchors = raw["anchors"].float()
    M, T, D = anchors.shape

    state_mean = raw.get("state_mean", torch.zeros(D)).float()
    state_std = raw.get("state_std", torch.ones(D)).float()

    if "anchors_xy_cum" in raw and torch.is_tensor(raw["anchors_xy_cum"]):
        xy_mean = raw["anchors_xy_cum"].float()
        first = xy_mean[:, :1, :]
        rest = xy_mean[:, 1:, :] - xy_mean[:, :-1, :]
        step_xy = torch.cat([first, rest], dim=1)
    else:
        step_xy = anchors[..., :2] * state_std[:2] + state_mean[:2]
        xy_mean = step_xy.cumsum(dim=1)

    anchor_std = None
    std_key = None
    for key in ["anchor_std", "residual_std", "center_std", "cluster_std", "gaussian_std", "std"]:
        if key in raw and torch.is_tensor(raw[key]):
            anchor_std = raw[key].float()
            std_key = key
            break

    if anchor_std is None:
        anchor_std = torch.full((M, T, D), 0.1, dtype=torch.float32)
        std_key = "fallback_noise_std=0.1"

    if anchor_std.ndim == 0:
        anchor_std = torch.full((M, T, D), float(anchor_std.item()), dtype=torch.float32)
    elif anchor_std.ndim == 1:
        if anchor_std.shape[0] == M:
            anchor_std = anchor_std[:, None, None].expand(M, T, D).contiguous()
        elif anchor_std.shape[0] == D:
            anchor_std = anchor_std[None, None, :].expand(M, T, D).contiguous()
        else:
            raise ValueError(f"Unsupported std shape: {tuple(anchor_std.shape)}")
    elif anchor_std.ndim == 2:
        if tuple(anchor_std.shape) == (M, D):
            anchor_std = anchor_std[:, None, :].expand(M, T, D).contiguous()
        elif tuple(anchor_std.shape) == (T, D):
            anchor_std = anchor_std[None, :, :].expand(M, T, D).contiguous()
        else:
            raise ValueError(f"Unsupported std shape: {tuple(anchor_std.shape)}")
    elif anchor_std.ndim == 3:
        if anchor_std.shape[0] != M or anchor_std.shape[-1] != D:
            raise ValueError(f"std shape mismatch: got {tuple(anchor_std.shape)}, expected [M,T,4]")
        if anchor_std.shape[1] == 1:
            anchor_std = anchor_std.expand(M, T, D).contiguous()
        elif anchor_std.shape[1] >= T:
            anchor_std = anchor_std[:, :T, :].contiguous()
        else:
            raise ValueError(f"std temporal length too short: {anchor_std.shape[1]} < {T}")
    else:
        raise ValueError(f"Unsupported std shape: {tuple(anchor_std.shape)}")

    return raw, anchors, xy_mean, step_xy, anchor_std.clamp_min(1e-6), state_mean, state_std, std_key

def sample_anchor_gaussian(step_xy_mean, anchor_std_norm, state_std, samples_per_mode=48, seed=7):
    gen = torch.Generator().manual_seed(seed)
    M, T, _ = step_xy_mean.shape
    eps = torch.randn(M, samples_per_mode, T, 2, generator=gen)
    step_std_xy = anchor_std_norm[..., :2] * state_std[:2].abs()
    step = step_xy_mean[:, None, :, :] + eps * step_std_xy[:, None, :, :]
    return step.cumsum(dim=2)

def draw_reference_road(ax, xlim, ylim):
    xs = np.linspace(xlim[0], xlim[1], 400)
    for y in [-6, -3, 0, 3, 6]:
        ax.plot(xs, np.full_like(xs, y), linewidth=0.7, alpha=0.35, color="#5a7fb8")
    theta = np.linspace(0.0, np.pi / 2.3, 180)
    for r in [18, 24, 32]:
        ax.plot(r * np.sin(theta),  r * (1 - np.cos(theta)), linewidth=0.7, alpha=0.30, color="#5a7fb8")
        ax.plot(r * np.sin(theta), -r * (1 - np.cos(theta)), linewidth=0.7, alpha=0.30, color="#5a7fb8")

def plot_left_only(pt_path, out_path, samples_per_mode=48, seed=7):
    raw, anchors, xy_mean, step_xy, anchor_std, state_mean, state_std, std_key = load_anchor_data(pt_path)
    sampled_xy = sample_anchor_gaussian(step_xy, anchor_std, state_std, samples_per_mode=samples_per_mode, seed=seed)

    M, T, _ = xy_mean.shape
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    xmin = min(float(sampled_xy[..., 0].min()), float(xy_mean[..., 0].min())) - 2
    xmax = max(float(sampled_xy[..., 0].max()), float(xy_mean[..., 0].max())) + 4
    ymin = min(float(sampled_xy[..., 1].min()), float(xy_mean[..., 1].min())) - 3
    ymax = max(float(sampled_xy[..., 1].max()), float(xy_mean[..., 1].max())) + 3
    xlim = (max(-8, xmin), min(105, xmax))
    ylim = (max(-28, ymin), min(45, ymax))

    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=240)
    draw_reference_road(ax, xlim, ylim)

    for i in range(M):
        c = colors[i % len(colors)]
        pts = sampled_xy[i].reshape(-1, 2).numpy()
        ax.scatter(pts[:, 0], pts[:, 1], s=0.55, alpha=0.5, color=c, linewidths=0)
        ax.plot(xy_mean[i, :, 0], xy_mean[i, :, 1], color=c, linewidth=1.1, alpha=0.92)

    ax.scatter([0], [0], marker="s", s=46, color="#ff3b8d", edgecolors="black", linewidths=0.4, zorder=12)
    ax.text(0.8, 0.55, "ego", fontsize=7)

    ax.set_title("(a) Maneuver-aware Anchor-Gaussian Prior", fontsize=11)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    print(f"Saved to: {out_path}")
    print(f"std={std_key}, anchor_shape={tuple(anchors.shape)}, xy_shape={tuple(xy_mean.shape)}, std_shape={tuple(anchor_std.shape)}")
    print(f"std min/max/mean = {float(anchor_std.min()):.6f}/{float(anchor_std.max()):.6f}/{float(anchor_std.mean()):.6f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt", type=str, default="/home/syk/workspace/Planner/anchor_traj_20_2_astd2.pt")
    parser.add_argument("--out", type=str, default="/home/syk/workspace/Planner/anchor_traj_20_2_astd2.png")
    parser.add_argument("--samples_per_mode", type=int, default=48)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    plot_left_only(
        pt_path=args.pt,
        out_path=args.out,
        samples_per_mode=args.samples_per_mode,
        seed=args.seed,
    )
