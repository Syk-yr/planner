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
        axis=-1
    ).astype(np.float32)
    return traj


def xycossin_to_incremental(traj_xycs: np.ndarray) -> np.ndarray:
    """
    traj_xycs: [T, 4] cumulative [x, y, cos, sin]
    return:    [T, 4] incremental [dx, dy, cos, sin]
    """
    traj_inc = np.diff(
        np.concatenate([np.zeros((1, 4), dtype=np.float32), traj_xycs], axis=0),
        axis=0
    )
    traj_inc[:, 2:] = traj_xycs[:, 2:]
    return traj_inc.astype(np.float32)


def normalize_incremental(traj_inc: np.ndarray, state_mean: np.ndarray, state_std: np.ndarray) -> np.ndarray:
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
        num_clusters, trajs.shape[1], trajs.shape[2]
    ).astype(np.float32)
    labels = kmeans.labels_
    return centers, labels


def subsample_bucket(trajs: np.ndarray, max_samples: int, seed: int = 3407):
    if len(trajs) <= max_samples:
        return trajs
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(trajs), size=max_samples, replace=False)
    return trajs[idx]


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
):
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

    for bucket_name, num_clusters in quota_dict.items():
        trajs = bucket_data.get(bucket_name, [])
        if len(trajs) == 0:
            print(f"[WARN] bucket {bucket_name} is empty, skipped.")
            continue

        trajs = np.stack(trajs, axis=0)  # [N, T, 4]
        trajs = subsample_bucket(trajs, max_samples=max_samples_per_bucket, seed=seed)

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

        print(f"[OK] bucket={bucket_name:>18s}, samples={len(trajs):>7d}, anchors={len(centers):>3d}")

    if len(anchor_list) == 0:
        raise RuntimeError("No anchors were built. Check your data / thresholds.")

    anchors = np.concatenate(anchor_list, axis=0).astype(np.float32)  # [K, T, 4]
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
        # "other": "tab:gray",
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
    parser.add_argument("--vis_path", type=str, default="/home/syk/workspace/Planner/HDP-nuplan/hdp_nuplan/data_process/maneuver_anchor_vis_20_mini.png")
    parser.add_argument("--max_files", type=int, default=None)
    parser.add_argument("--max_samples_per_bucket", type=int, default=100000)
    parser.add_argument("--data_root", type=str, default='/home/syk/workspace/Planner/dataset/nuplan/preprocess_mini')
    parser.add_argument("--list_json", type=str, default='/home/syk/workspace/Planner/dataset/nuplan/preprocess_mini.json')
    parser.add_argument("--save_path", type=str, default='/home/syk/workspace/Planner/HDP-nuplan/hdp_nuplan/data_process/anchor_traj_20_mini.pt')
    parser.add_argument("--seed", type=int, default=3407)

    parser.add_argument("--anchor_mode", type=str, default="k20", choices=["k32", "k64", "custom"])
    parser.add_argument("--custom_quota_json", type=str, default=None)

    args = parser.parse_args()

    # state normalizer from current config
    state_mean = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    state_std = np.array([0.5, 0.5, 1.0, 1.0], dtype=np.float32)

    if args.anchor_mode == "k32":
        quota_dict = {
            "stationary": 2,
            "straight": 8,
            "left_turn": 6,
            "right_turn": 6,
            "lane_change_left": 4,
            "lane_change_right": 4,
            "other": 2,
        }
    elif args.anchor_mode == "k16":
        quota_dict = {
            "stationary": 1,
            "straight": 4,
            "left_turn": 3,
            "right_turn": 3,
            "lane_change_left": 2,
            "lane_change_right": 2,
            "other": 1,
        }
    elif args.anchor_mode == "k8":
        quota_dict = {
            "stationary": 1,
            "straight": 2,
            "left_turn": 1,
            "right_turn": 1,
            "lane_change_left": 1,
            "lane_change_right": 1,
        }
    elif args.anchor_mode == "k20":
        quota_dict = {
            "stationary": 2,
            "straight": 4,
            "left_turn": 4,
            "right_turn": 4,
            "lane_change_left": 3,
            "lane_change_right": 3,
            # "other": 0,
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
    # paths = []
    # args.data_root = ['preprocess_1','preprocess_2','preprocess_3','preprocess_4']
    # for p in args.data_root:
    #     paths+=load_npz_paths(
    #         data_root='/home/syk/workspace/Planner/dataset/nuplan/' + p,
    #         list_json='/home/syk/workspace/Planner/dataset/nuplan/' + p + '.json',
    #         max_files=args.max_files,
    #     )
    print(f"Found npz files: {len(paths)}")

    anchors, bucket_names, bucket_counts, raw_bucket_data = build_maneuver_anchor_bank(
        paths=paths,
        state_mean=state_mean,
        state_std=state_std,
        quota_dict=quota_dict,
        max_samples_per_bucket=args.max_samples_per_bucket,
        seed=args.seed,
    )

    anchors_xy_cum = recover_cumulative_xy_from_norm_incremental(
        anchors_norm=anchors,
        state_mean=state_mean,
        state_std=state_std,
    )

    payload = {
        "anchors": torch.from_numpy(anchors),                    # [K, T, 4], normalized incremental
        "anchors_xy_cum": torch.from_numpy(anchors_xy_cum),     # [K, T, 2], cumulative xy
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

    torch.save(payload, args.save_path)

    print(f"\nSaved anchors to: {args.save_path}")
    print(f"Total anchors: {len(anchors)}")
    print(f"anchors shape: {anchors.shape}")
    print(f"anchors_xy_cum shape: {anchors_xy_cum.shape}")

    visualize_all_anchors(
        anchors=anchors,
        bucket_names=bucket_names,
        state_mean=state_mean,
        state_std=state_std,
        save_path=args.vis_path,
    )


if __name__ == "__main__":
    main()