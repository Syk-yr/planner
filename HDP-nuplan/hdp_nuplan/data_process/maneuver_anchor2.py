import os
import json
import glob
import math
import argparse
from collections import defaultdict

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm


# =========================================================
# basic utilities
# =========================================================
def wrap_angle(angle: float) -> float:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def load_npz_paths(data_root, list_json=None, max_files=None):
    if list_json is not None:
        with open(list_json, "r") as f:
            rels = json.load(f)

        if isinstance(rels, dict):
            if "files" in rels:
                rels = rels["files"]
            else:
                rels = list(rels.values())

        paths = []
        for x in rels:
            if isinstance(x, str):
                p = x
            elif isinstance(x, dict):
                p = x.get("path", x.get("file", x.get("npz_path", None)))
                if p is None:
                    continue
            else:
                continue

            if not os.path.isabs(p):
                p = os.path.join(data_root, p)
            paths.append(p)
    else:
        paths = sorted(glob.glob(os.path.join(data_root, "*.npz")))

    paths = [p for p in paths if os.path.isfile(p)]
    if max_files is not None:
        paths = paths[:max_files]
    return paths


# =========================================================
# representation conversion
# =========================================================
def future_xyz_to_xycossin(fut_xyz: np.ndarray) -> np.ndarray:
    """
    fut_xyz: [T, 3] = [x, y, yaw]
    return:  [T, 4] = [x, y, cos, sin]
    """
    xy = fut_xyz[:, :2]
    yaw = fut_xyz[:, 2]
    traj = np.concatenate(
        [xy, np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)],
        axis=-1,
    ).astype(np.float32)
    return traj


def xycossin_to_incremental(traj_xycs: np.ndarray) -> np.ndarray:
    """
    traj_xycs: [T, 4] cumulative [x, y, cos, sin]
    return:    [T, 4] incremental [dx, dy, cos, sin]
    """
    traj_inc = np.diff(
        np.concatenate([np.zeros((1, 4), dtype=np.float32), traj_xycs], axis=0),
        axis=0,
    )
    traj_inc[:, 2:] = traj_xycs[:, 2:]
    return traj_inc.astype(np.float32)


def normalize_incremental(
    traj_inc: np.ndarray,
    state_mean: np.ndarray,
    state_std: np.ndarray,
) -> np.ndarray:
    return ((traj_inc - state_mean) / state_std).astype(np.float32)


def future_xyz_to_normalized_incremental(
    fut_xyz: np.ndarray,
    state_mean: np.ndarray,
    state_std: np.ndarray,
):
    """
    return:
        traj_norm: [T, 4] normalized incremental [dx, dy, cos, sin]
        traj_xycs: [T, 4] cumulative [x, y, cos, sin]
    """
    traj_xycs = future_xyz_to_xycossin(fut_xyz)
    traj_inc = xycossin_to_incremental(traj_xycs)
    traj_norm = normalize_incremental(traj_inc, state_mean, state_std)
    return traj_norm, traj_xycs


def recover_cumulative_xy_from_norm_incremental(
    anchors_norm: np.ndarray,   # [K, T, 4]
    state_mean: np.ndarray,     # [4]
    state_std: np.ndarray,      # [4]
) -> np.ndarray:
    """
    normalized incremental [dx, dy, cos, sin] -> cumulative xy
    return: [K, T, 2]
    """
    traj_inc = anchors_norm * state_std[None, None, :] + state_mean[None, None, :]
    anchors_xy_cum = np.cumsum(traj_inc[..., :2], axis=1).astype(np.float32)
    return anchors_xy_cum


# =========================================================
# maneuver classification
# =========================================================
def classify_maneuver(
    traj_xycs: np.ndarray,
    stationary_x_thresh: float = 3.0,
    stationary_dist_thresh: float = 4.0,
    lane_change_lat_thresh: float = 2.5,
    lane_change_heading_thresh_deg: float = 12.0,
    lane_change_x_thresh: float = 10.0,
    turn_heading_thresh_deg: float = 18.0,
):
    """
    traj_xycs: [T, 4] cumulative [x, y, cos, sin]
    returns one of:
      stationary / straight / left_turn / right_turn /
      lane_change_left / lane_change_right / other
    """
    xy = traj_xycs[:, :2]
    heading = np.arctan2(traj_xycs[:, 3], traj_xycs[:, 2])

    end_x = float(xy[-1, 0])
    end_y = float(xy[-1, 1])

    total_dist = float(np.linalg.norm(xy[-1] - xy[0]))
    delta_heading = wrap_angle(float(heading[-1] - heading[0]))
    delta_heading_deg = delta_heading * 180.0 / math.pi

    # 1) stationary / creep
    if abs(end_x) < stationary_x_thresh or total_dist < stationary_dist_thresh:
        return "stationary"

    # 2) explicit turning
    if delta_heading_deg >= turn_heading_thresh_deg:
        return "left_turn"
    if delta_heading_deg <= -turn_heading_thresh_deg:
        return "right_turn"

    # 3) lane change / lateral shift
    if (
        abs(delta_heading_deg) < lane_change_heading_thresh_deg
        and end_x > lane_change_x_thresh
        and abs(end_y) > lane_change_lat_thresh
    ):
        if end_y > 0:
            return "lane_change_left"
        else:
            return "lane_change_right"

    # 4) straight
    if abs(delta_heading_deg) < lane_change_heading_thresh_deg and abs(end_y) <= lane_change_lat_thresh:
        return "straight"

    # 5) fallback
    if end_y > 0:
        return "lane_change_left"
    else:
        return "lane_change_right"


# =========================================================
# clustering
# =========================================================
def cluster_bucket(
    trajs: np.ndarray,          # [N, T, 4]
    num_clusters: int,
    random_state: int = 3407,
    batch_size: int = 4096,
):
    """
    Return:
        centers: [K, T, 4]
        labels:  [N] for normal kmeans case.
                 For very small bucket case, labels are only auxiliary.
    """
    if len(trajs) == 0:
        return None, None

    X = trajs.reshape(len(trajs), -1)

    # very small bucket: sample / repeat
    if len(trajs) <= num_clusters:
        idx = np.arange(len(trajs))
        if len(trajs) < num_clusters:
            extra = np.random.choice(idx, size=num_clusters - len(trajs), replace=True)
            idx = np.concatenate([idx, extra], axis=0)
        centers = trajs[idx].copy()
        labels = np.arange(len(idx)) % num_clusters
        return centers.astype(np.float32), labels

    kmeans = MiniBatchKMeans(
        n_clusters=num_clusters,
        random_state=random_state,
        batch_size=min(batch_size, len(trajs)),
        n_init=10,
        max_iter=200,
        verbose=0,
    )
    kmeans.fit(X)

    centers = kmeans.cluster_centers_.reshape(
        num_clusters,
        trajs.shape[1],
        trajs.shape[2],
    ).astype(np.float32)
    labels = kmeans.labels_
    return centers, labels


def subsample_bucket(trajs: np.ndarray, max_samples: int, seed: int = 3407):
    if len(trajs) <= max_samples:
        return trajs
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(trajs), size=max_samples, replace=False)
    return trajs[idx]


def compute_anchor_std_from_centers(
    trajs: np.ndarray,          # [N, T, 4], normalized incremental
    centers: np.ndarray,        # [K, T, 4], normalized incremental
    chunk_size: int = 8192,
    min_std: float = 1e-3,
    max_std: float = None,
    std_scale: float = 1.0,
):
    """
    Compute per-anchor residual std:
        std_k = std(traj - center_k), where traj is assigned to nearest center_k.

    This function is designed for GMN:
        center_k = Gaussian component mean
        std_k    = Gaussian component residual std

    Return:
        anchor_std:     [K, T, 4]
        cluster_counts: [K]
    """
    assert trajs.ndim == 3 and centers.ndim == 3
    assert trajs.shape[1:] == centers.shape[1:], (
        f"trajs shape {trajs.shape}, centers shape {centers.shape}"
    )

    N, T, D = trajs.shape
    K = centers.shape[0]

    X = trajs.reshape(N, -1).astype(np.float32)
    C = centers.reshape(K, -1).astype(np.float32)

    labels = np.empty(N, dtype=np.int64)

    # Memory-safe nearest-center assignment.
    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        diff = X[s:e, None, :] - C[None, :, :]
        dist = np.mean(diff * diff, axis=-1)  # [chunk, K]
        labels[s:e] = np.argmin(dist, axis=1)

    anchor_std = np.zeros((K, T, D), dtype=np.float32)
    cluster_counts = np.zeros((K,), dtype=np.int64)

    global_residuals = []

    for k in range(K):
        members = trajs[labels == k]
        cluster_counts[k] = len(members)

        if len(members) >= 2:
            residual = members - centers[k][None]
            std_k = residual.std(axis=0)
        elif len(members) == 1:
            residual = members - centers[k][None]
            std_k = np.abs(residual[0])
        else:
            std_k = np.zeros((T, D), dtype=np.float32)

        anchor_std[k] = std_k.astype(np.float32)

        if len(members) > 0:
            global_residuals.append(members - centers[k][None])

    # Fallback for empty / tiny clusters.
    if len(global_residuals) > 0:
        global_std = np.concatenate(global_residuals, axis=0).std(axis=0).astype(np.float32)
    else:
        global_std = np.full((T, D), min_std, dtype=np.float32)

    for k in range(K):
        if cluster_counts[k] < 2:
            anchor_std[k] = np.maximum(anchor_std[k], global_std)

    anchor_std = anchor_std * float(std_scale)
    anchor_std = np.maximum(anchor_std, float(min_std))

    if max_std is not None and float(max_std) > 0:
        anchor_std = np.minimum(anchor_std, float(max_std))

    return anchor_std.astype(np.float32), cluster_counts


# =========================================================
# main pipeline
# =========================================================
def build_maneuver_anchor_bank(
    paths,
    state_mean,
    state_std,
    quota_dict,
    max_samples_per_bucket=100000,
    seed=3407,
    return_anchor_stats: bool = False,
    anchor_std_min: float = 1e-3,
    anchor_std_max: float = None,
    anchor_std_scale: float = 1.0,
):
    """
    Build maneuver-aware anchor bank.

    Default behavior:
        return_anchor_stats=False
        returns:
            anchors, anchor_bucket_names, bucket_counts, bucket_data

    GMN behavior:
        return_anchor_stats=True
        returns:
            anchors, anchor_bucket_names, bucket_counts, bucket_data,
            anchor_std, anchor_cluster_counts
    """
    bucket_data = defaultdict(list)
    bad = 0

    for p in tqdm(paths, desc="Loading and bucketing trajectories"):
        try:
            data = np.load(p, allow_pickle=True)
            fut = data["ego_agent_future"]   # [80, 3]
            if fut.shape != (80, 3):
                bad += 1
                continue

            traj_norm, traj_xycs = future_xyz_to_normalized_incremental(
                fut_xyz=fut,
                state_mean=state_mean,
                state_std=state_std,
            )

            bucket = classify_maneuver(traj_xycs)
            bucket_data[bucket].append(traj_norm)
        except Exception:
            bad += 1

    print(f"\nBad files: {bad}")
    for k in sorted(bucket_data.keys()):
        print(f"{k:>18s}: {len(bucket_data[k])}")

    anchor_list = []
    anchor_bucket_names = []
    bucket_counts = {}

    anchor_std_list = []
    anchor_cluster_count_list = []

    for bucket_name, num_clusters in quota_dict.items():
        if num_clusters <= 0:
            continue

        trajs = bucket_data.get(bucket_name, [])
        if len(trajs) == 0:
            print(f"[WARN] bucket {bucket_name} is empty, skipped.")
            continue

        trajs = np.stack(trajs, axis=0)  # [N, T, 4]
        trajs = subsample_bucket(
            trajs,
            max_samples=max_samples_per_bucket,
            seed=seed,
        )

        centers, labels = cluster_bucket(
            trajs=trajs,
            num_clusters=num_clusters,
            random_state=seed,
        )

        if centers is None:
            print(f"[WARN] bucket {bucket_name} failed.")
            continue

        anchor_list.append(centers)
        anchor_bucket_names.extend([bucket_name] * len(centers))
        bucket_counts[bucket_name] = len(trajs)

        if return_anchor_stats:
            center_std, center_counts = compute_anchor_std_from_centers(
                trajs=trajs,
                centers=centers,
                min_std=anchor_std_min,
                max_std=anchor_std_max,
                std_scale=anchor_std_scale,
            )
            anchor_std_list.append(center_std)
            anchor_cluster_count_list.append(center_counts)

            print(
                f"[OK] bucket={bucket_name:>18s}, "
                f"samples={len(trajs):>7d}, anchors={len(centers):>3d}, "
                f"std_mean={center_std.mean():.4f}, "
                f"std_min={center_std.min():.4f}, "
                f"std_max={center_std.max():.4f}"
            )
        else:
            print(
                f"[OK] bucket={bucket_name:>18s}, "
                f"samples={len(trajs):>7d}, anchors={len(centers):>3d}"
            )

    if len(anchor_list) == 0:
        raise RuntimeError("No anchors were built. Check your data / thresholds.")

    anchors = np.concatenate(anchor_list, axis=0).astype(np.float32)  # [K, T, 4]

    if return_anchor_stats:
        anchor_std = np.concatenate(anchor_std_list, axis=0).astype(np.float32)
        anchor_cluster_counts = np.concatenate(anchor_cluster_count_list, axis=0).astype(np.int64)

        if anchor_std.shape != anchors.shape:
            raise RuntimeError(
                f"anchor_std shape {anchor_std.shape} does not match anchors shape {anchors.shape}"
            )

        return (
            anchors,
            anchor_bucket_names,
            bucket_counts,
            bucket_data,
            anchor_std,
            anchor_cluster_counts,
        )

    return anchors, anchor_bucket_names, bucket_counts, bucket_data


# =========================================================
# visualization
# =========================================================
def visualize_all_anchors(
    anchors: np.ndarray,        # [K, T, 4] normalized incremental
    bucket_names,
    state_mean: np.ndarray,
    state_std: np.ndarray,
    save_path: str,
):
    import matplotlib.pyplot as plt

    anchors_xy_cum = recover_cumulative_xy_from_norm_incremental(
        anchors_norm=anchors,
        state_mean=state_mean,
        state_std=state_std,
    )

    color_map = {
        "stationary": "black",
        "straight": "tab:blue",
        "left_turn": "tab:orange",
        "right_turn": "tab:green",
        "lane_change_left": "tab:red",
        "lane_change_right": "tab:purple",
        "other": "tab:gray",
    }

    plt.figure(figsize=(9, 9))
    for i in range(len(anchors)):
        c = color_map.get(bucket_names[i], None)
        xy = anchors_xy_cum[i]
        plt.plot(xy[:, 0], xy[:, 1], alpha=0.85, color=c)
        plt.text(xy[-1, 0], xy[-1, 1], str(i), fontsize=8, color=c)

    plt.scatter([0], [0], s=80, marker="s", c="k")
    plt.axis("equal")
    plt.grid(True)
    plt.title("Maneuver-aware anchors")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved anchor visualization to: {save_path}")


# =========================================================
# CLI
# =========================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--vis_path",
        type=str,
        default="/home/syk/workspace/Planner/HDP-nuplan/hdp_nuplan/data_process/anchor_traj_20_mini_astd.png",
    )
    parser.add_argument("--max_files", type=int, default=None)
    parser.add_argument("--max_samples_per_bucket", type=int, default=100000)

    parser.add_argument(
        "--data_root",
        type=str,
        default="/home/syk/workspace/Planner/dataset/nuplan/preprocess_mini",
    )
    parser.add_argument(
        "--list_json",
        type=str,
        default="/home/syk/workspace/Planner/HDP-nuplan/preprocess_mini.json",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="/home/syk/workspace/Planner/HDP-nuplan/hdp_nuplan/data_process/anchor_traj_16_2_astd.pt",
    )
    parser.add_argument("--seed", type=int, default=3407)

    parser.add_argument(
        "--anchor_mode",
        type=str,
        default="k16",
        choices=["k8", "k16", "k20", "k32", "k64", "k128", "custom"],
    )
    parser.add_argument("--custom_quota_json", type=str, default=None)

    # GMN / MeanFuser-style std saving.
    # Default is False, so old behavior is preserved.
    parser.add_argument("--save_anchor_std", default=True)
    parser.add_argument("--anchor_std_min", type=float, default=1e-3)
    parser.add_argument("--anchor_std_max", type=float, default=0.2)
    parser.add_argument("--anchor_std_scale", type=float, default=0.7)

    args = parser.parse_args()

    # state normalizer from current config
    state_mean = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    state_std = np.array([0.5, 0.5, 1.0, 1.0], dtype=np.float32)

    if args.anchor_mode == "k8":
        quota_dict = {
            "stationary": 1,
            "straight": 2,
            "left_turn": 1,
            "right_turn": 1,
            "lane_change_left": 1,
            "lane_change_right": 1,
        }

    elif args.anchor_mode == "k16":
        quota_dict = {
            "stationary": 2,
            "straight": 4,
            "left_turn": 3,
            "right_turn": 3,
            "lane_change_left": 2,
            "lane_change_right": 2,
        }

    elif args.anchor_mode == "k20":
        quota_dict = {
            "stationary": 2,
            "straight": 4,
            "left_turn": 4,
            "right_turn": 4,
            "lane_change_left": 3,
            "lane_change_right": 3,
        }

    elif args.anchor_mode == "k32":
        quota_dict = {
            "stationary": 2,
            "straight": 8,
            "left_turn": 6,
            "right_turn": 6,
            "lane_change_left": 4,
            "lane_change_right": 4,
            "other": 2,
        }

    elif args.anchor_mode == "k64":
        quota_dict = {
            "stationary": 6,
            "straight": 16,
            "left_turn": 10,
            "right_turn": 10,
            "lane_change_left": 8,
            "lane_change_right": 8,
            "other": 6,
        }

    elif args.anchor_mode == "k128":
        quota_dict = {
            "stationary": 12,
            "straight": 32,
            "left_turn": 20,
            "right_turn": 20,
            "lane_change_left": 16,
            "lane_change_right": 16,
            "other": 12,
        }

    else:
        if args.custom_quota_json is None:
            raise ValueError("custom mode requires --custom_quota_json")
        with open(args.custom_quota_json, "r") as f:
            quota_dict = json.load(f)

    paths = load_npz_paths(
        data_root=args.data_root,
        list_json=args.list_json,
        max_files=args.max_files,
    )

    print(f"Found npz files: {len(paths)}")
    print(f"Anchor mode: {args.anchor_mode}")
    print(f"Quota: {quota_dict}")
    print(f"Save anchor std: {args.save_anchor_std}")

    if args.save_anchor_std:
        (
            anchors,
            bucket_names,
            bucket_counts,
            raw_bucket_data,
            anchor_std,
            anchor_cluster_counts,
        ) = build_maneuver_anchor_bank(
            paths=paths,
            state_mean=state_mean,
            state_std=state_std,
            quota_dict=quota_dict,
            max_samples_per_bucket=args.max_samples_per_bucket,
            seed=args.seed,
            return_anchor_stats=True,
            anchor_std_min=args.anchor_std_min,
            anchor_std_max=args.anchor_std_max,
            anchor_std_scale=args.anchor_std_scale,
        )
    else:
        anchors, bucket_names, bucket_counts, raw_bucket_data = build_maneuver_anchor_bank(
            paths=paths,
            state_mean=state_mean,
            state_std=state_std,
            quota_dict=quota_dict,
            max_samples_per_bucket=args.max_samples_per_bucket,
            seed=args.seed,
            return_anchor_stats=False,
        )
        anchor_std = None
        anchor_cluster_counts = None

    anchors_xy_cum = recover_cumulative_xy_from_norm_incremental(
        anchors_norm=anchors,
        state_mean=state_mean,
        state_std=state_std,
    )

    payload = {
        "anchors": torch.from_numpy(anchors),                    # [K, T, 4], normalized incremental
        "anchors_xy_cum": torch.from_numpy(anchors_xy_cum),      # [K, T, 2], cumulative xy
        "bucket_names": bucket_names,
        "bucket_quota": quota_dict,
        "bucket_counts": bucket_counts,
        "future_len": anchors.shape[1],
        "state_dim": anchors.shape[2],
        "representation": "normalized_incremental_[dx,dy,cos,sin]",
        "anchor_xy_representation": "cumulative_xy",
        "state_mean": torch.from_numpy(state_mean),
        "state_std": torch.from_numpy(state_std),
    }

    if args.save_anchor_std and anchor_std is not None:
        payload.update(
            {
                # Main key used by improved decoder.
                "anchor_std": torch.from_numpy(anchor_std),          # [K, T, 4]

                # MeanFuser-compatible aliases.
                "center_std": torch.from_numpy(anchor_std),          # [K, T, 4]
                "gaussian_std": torch.from_numpy(anchor_std),        # [K, T, 4]

                # Optional diagnostics.
                "anchor_cluster_counts": torch.from_numpy(anchor_cluster_counts),
                "anchor_std_min": float(args.anchor_std_min),
                "anchor_std_max": (
                    None if args.anchor_std_max is None else float(args.anchor_std_max)
                ),
                "anchor_std_scale": float(args.anchor_std_scale),
                "gmn_std_source": "nearest_center_residual_std",
            }
        )

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    torch.save(payload, args.save_path)

    print(f"\nSaved anchors to: {args.save_path}")
    print(f"Total anchors: {len(anchors)}")
    print(f"anchors shape: {anchors.shape}")
    print(f"anchors_xy_cum shape: {anchors_xy_cum.shape}")

    if args.save_anchor_std and anchor_std is not None:
        print(f"anchor_std shape: {anchor_std.shape}")
        print(f"anchor_std mean: {anchor_std.mean():.6f}")
        print(f"anchor_std min:  {anchor_std.min():.6f}")
        print(f"anchor_std max:  {anchor_std.max():.6f}")
        print(f"anchor_cluster_counts: {anchor_cluster_counts.tolist()}")

    visualize_all_anchors(
        anchors=anchors,
        bucket_names=bucket_names,
        state_mean=state_mean,
        state_std=state_std,
        save_path=args.vis_path,
    )


if __name__ == "__main__":
    main()