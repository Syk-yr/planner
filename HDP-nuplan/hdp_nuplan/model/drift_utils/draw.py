import os
import math
import numpy as np
import matplotlib.pyplot as plt


def _to_numpy(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return x


import os
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon


def _to_numpy(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return x


def _normalize_heading(cs: np.ndarray, eps: float = 1e-6):
    norm = np.linalg.norm(cs, axis=-1, keepdims=True)
    return cs / np.clip(norm, eps, None)


def _box_corners_from_center(rect: np.ndarray) -> np.ndarray:
    """
    rect: [6] = [x, y, cos_h, sin_h, l, w]
    return: [4, 2]
    """
    x, y, cos_h, sin_h, l, w = rect
    rot = np.array([[cos_h, -sin_h], [sin_h, cos_h]], dtype=np.float32)

    local = np.array([
        [ l / 2,  w / 2],
        [-l / 2,  w / 2],
        [-l / 2, -w / 2],
        [ l / 2, -w / 2],
    ], dtype=np.float32)

    pts = local @ rot.T
    pts[:, 0] += x
    pts[:, 1] += y
    return pts


def _draw_oriented_box(ax, rect, edgecolor="gray", facecolor="none", linewidth=1.0, alpha=0.8, zorder=3):
    """
    rect: [6] = [x, y, cos_h, sin_h, l, w]
    """
    pts = _box_corners_from_center(rect)
    poly = Polygon(
        pts,
        closed=True,
        fill=(facecolor != "none"),
        edgecolor=edgecolor,
        facecolor=facecolor if facecolor != "none" else "none",
        linewidth=linewidth,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(poly)

    # heading arrow
    x, y, cos_h, sin_h, l, w = rect
    ax.arrow(
        x, y,
        0.5 * l * cos_h,
        0.5 * l * sin_h,
        head_width=max(0.15, 0.08 * w),
        head_length=max(0.20, 0.12 * l),
        fc=edgecolor,
        ec=edgecolor,
        alpha=alpha,
        linewidth=0.8,
        length_includes_head=True,
        zorder=zorder + 0.1,
    )


def visualize_pred_world_all(
    outputs: dict,
    inputs: dict,
    save_path: str,
    token: str = "",
    map_name: str = "",
    ego_length: float = 5.2,
    ego_width: float = 2.3,
    max_candidates: int = 8,
    draw_gt: bool = True,
    draw_neighbors_future: bool = False,
    figsize=(8, 8),
):
    """
    outputs:
        {
            "prediction":      [B, T, 4]
            "prediction_all":  [B, K, T, 4]
            "candidate_scores":[B, K]
            "best_idx":        [B]
        }

    inputs:
        {
            "route_lanes":            [B, P, V, D]
            "ego_current_state":      [B, ...]
            "ego_agent_future":       [B, T, 4] optional
            "ego_past":               [B, Tp, 4 or >=2] optional
            "neighbor_agents_past":   [B, N, Tp, D] optional
            "neighbor_agents_future": [B, N, T, 4] optional
            "static_objects":         [B, M, D] optional
        }
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    pred_best = _to_numpy(outputs["prediction"])          # [B, T, 4]
    pred_all = _to_numpy(outputs["prediction_all"])       # [B, K, T, 4]
    scores = _to_numpy(outputs.get("candidate_scores"))   # [B, K]
    best_idx = _to_numpy(outputs.get("best_idx"))         # [B]

    route_lanes = _to_numpy(inputs.get("route_lanes"))
    ego_future = _to_numpy(inputs.get("ego_agent_future"))
    ego_past = _to_numpy(inputs.get("ego_past"))
    ego_current_state = _to_numpy(inputs.get("ego_current_state"))
    neighbor_past = _to_numpy(inputs.get("neighbor_agents_past"))
    neighbor_future = _to_numpy(inputs.get("neighbor_agents_future"))
    static_objects = _to_numpy(inputs.get("static_objects"))

    B = pred_best.shape[0]
    cmap = plt.cm.Blues

    for b in range(B):
        fig, ax = plt.subplots(1, 1, figsize=figsize)

        # --------------------------------------------------
        # 1) route: gray
        # --------------------------------------------------
        if route_lanes is not None:
            lanes_b = route_lanes[b]  # [P, V, D]
            for lane in lanes_b:
                valid = np.any(np.abs(lane[..., :4]) > 1e-6, axis=-1)
                pts = lane[valid, :2]
                if len(pts) >= 2:
                    ax.plot(
                        pts[:, 0], pts[:, 1],
                        color="lightgray",
                        linewidth=1.0,
                        alpha=0.95,
                        zorder=1,
                    )

        # --------------------------------------------------
        # 2) static objects
        # --------------------------------------------------
        if static_objects is not None:
            obj_b = static_objects[b]
            valid = np.any(np.abs(obj_b[..., :2]) > 1e-6, axis=-1)
            pts = obj_b[valid, :2]
            if len(pts) > 0:
                ax.scatter(
                    pts[:, 0], pts[:, 1],
                    color="dimgray",
                    s=18,
                    marker="x",
                    alpha=0.8,
                    zorder=2,
                )

        # --------------------------------------------------
        # 3) ego past
        # --------------------------------------------------
        if ego_past is not None:
            past_b = ego_past[b]
            valid = np.any(np.abs(past_b[..., :2]) > 1e-6, axis=-1)
            pts = past_b[valid, :2]
            if len(pts) >= 1:
                ax.plot(
                    pts[:, 0], pts[:, 1],
                    color="black",
                    linewidth=2.0,
                    alpha=0.8,
                    zorder=4,
                    label="ego past",
                )
                ax.scatter(pts[-1, 0], pts[-1, 1], color="black", s=22, zorder=5)

        # --------------------------------------------------
        # 4) ego current box
        # --------------------------------------------------
        if ego_current_state is not None:
            ego_cur = ego_current_state[b]
            if ego_cur.shape[0] >= 4:
                cos_h, sin_h = ego_cur[2], ego_cur[3]
                cs = _normalize_heading(np.array([[cos_h, sin_h]], dtype=np.float32))[0]
                rect = np.array([
                    ego_cur[0], ego_cur[1], cs[0], cs[1], ego_length, ego_width
                ], dtype=np.float32)
                _draw_oriented_box(
                    ax, rect,
                    edgecolor="black",
                    facecolor="none",
                    linewidth=1.4,
                    alpha=0.9,
                    zorder=5,
                )

        # --------------------------------------------------
        # 5) neighbor boxes from current state
        # --------------------------------------------------
        if neighbor_past is not None:
            nbr_b = neighbor_past[b]  # [N, Tp, D]
            for n in range(nbr_b.shape[0]):
                traj = nbr_b[n]
                valid_t = np.any(np.abs(traj[..., :4]) > 1e-6, axis=-1)
                if not np.any(valid_t):
                    continue

                pts = traj[valid_t, :2]
                ax.plot(
                    pts[:, 0], pts[:, 1],
                    color="gray",
                    linewidth=1.0,
                    alpha=0.5,
                    zorder=2,
                )

                cur = traj[valid_t][-1]
                if cur.shape[0] >= 8:
                    cs = _normalize_heading(cur[2:4][None])[0]
                    # 按你前面的数据定义：[7,6] 近似是 length,width
                    l = max(float(cur[7]), 0.1)
                    w = max(float(cur[6]), 0.1)
                    rect = np.array([cur[0], cur[1], cs[0], cs[1], l, w], dtype=np.float32)
                    _draw_oriented_box(
                        ax, rect,
                        edgecolor="gray",
                        facecolor="none",
                        linewidth=1.0,
                        alpha=0.7,
                        zorder=3,
                    )
                else:
                    ax.scatter(cur[0], cur[1], color="gray", s=12, alpha=0.8, zorder=3)

        # --------------------------------------------------
        # 6) candidate trajectories: blue gradient
        # --------------------------------------------------
        K = min(pred_all.shape[1], max_candidates)
        for k in range(K):
            traj = pred_all[b, k, :, :2]
            is_best = (best_idx is not None and int(best_idx[b]) == k)

            if is_best:
                continue

            # 蓝色渐变：分数更好/序号更靠前的更深
            alpha = 0.25 + 0.5 * (1.0 - k / max(K - 1, 1))
            color = cmap(0.45 + 0.45 * (1.0 - k / max(K - 1, 1)))

            ax.plot(
                traj[:, 0], traj[:, 1],
                color=color,
                linewidth=1.4,
                alpha=alpha,
                zorder=4,
            )
            ax.scatter(
                traj[-1, 0], traj[-1, 1],
                color=color,
                s=12,
                alpha=alpha,
                zorder=4,
            )

            if scores is not None:
                ax.text(
                    traj[-1, 0], traj[-1, 1],
                    f"{k}:{scores[b, k]:.2f}",
                    fontsize=8,
                    color=color,
                    alpha=0.95,
                    zorder=5,
                )

        # --------------------------------------------------
        # 7) selected trajectory: thick red
        # --------------------------------------------------
        best_traj = pred_best[b, :, :2]
        ax.plot(
            best_traj[:, 0], best_traj[:, 1],
            color="red",
            linewidth=3.2,
            alpha=1.0,
            zorder=7,
            label="selected",
        )
        ax.scatter(
            best_traj[-1, 0], best_traj[-1, 1],
            color="red",
            s=28,
            zorder=8,
        )

        # 在选中轨迹终点再标一个 best score
        if best_idx is not None and scores is not None:
            k_best = int(best_idx[b])
            ax.text(
                best_traj[-1, 0], best_traj[-1, 1],
                f"best {k_best}:{scores[b, k_best]:.2f}",
                fontsize=9,
                color="red",
                weight="bold",
                zorder=8,
            )

        # --------------------------------------------------
        # 8) GT future: green dashed
        # --------------------------------------------------
        if draw_gt and ego_future is not None:
            gt = ego_future[b, :, :2]
            ax.plot(
                gt[:, 0], gt[:, 1],
                color="green",
                linewidth=2.0,
                linestyle="--",
                alpha=0.95,
                zorder=6,
                label="GT",
            )
            ax.scatter(gt[-1, 0], gt[-1, 1], color="green", s=20, zorder=6)

        # --------------------------------------------------
        # 9) optional neighbor future
        # --------------------------------------------------
        if draw_neighbors_future and neighbor_future is not None:
            nbr_fut_b = neighbor_future[b]
            for n in range(nbr_fut_b.shape[0]):
                traj = nbr_fut_b[n]
                valid = np.any(np.abs(traj[..., :2]) > 1e-6, axis=-1)
                pts = traj[valid, :2]
                if len(pts) >= 1:
                    ax.plot(
                        pts[:, 0], pts[:, 1],
                        color="orange",
                        linewidth=1.0,
                        linestyle=":",
                        alpha=0.6,
                        zorder=2,
                    )

        title = f"map={map_name} | token={token}"
        if best_idx is not None:
            title += f" | best={int(best_idx[b])}"
        ax.set_title(title)

        ax.set_aspect("equal")
        ax.grid(True, alpha=0.2)
        ax.legend(loc="best", fontsize=8)

        plt.tight_layout()

        if B == 1:
            save_file = save_path
        else:
            root, ext = os.path.splitext(save_path)
            save_file = f"{root}_b{b}{ext}"

        plt.savefig(save_file, dpi=160, bbox_inches="tight")
        plt.close(fig)
    
idx = 0
def draw(inputs,output,idx = 0):
    vis_name = f"{inputs.get('map_name', 'unknown')}_{inputs.get('token', 'unknown')}_{idx}.png"
    vis_path = os.path.join("/home/syk/workspace/Planner/HDP-nuplan/hdp_nuplan/model/drift_utils/candidate_vis", vis_name)

    visualize_pred_world_all(
        outputs={
            "prediction": output['prediction'].detach().cpu(),
            "prediction_all": output['prediction_all'].detach().cpu(),
            "candidate_scores": output['candidate_scores'].detach().cpu(),
            "best_idx": output['best_idx'].detach().cpu(),
        },
        inputs={
            "route_lanes": inputs["route_lanes"].detach().cpu(),
            "ego_current_state": inputs["ego_current_state"].detach().cpu(),
            "ego_agent_future": inputs["ego_agent_future"].detach().cpu() if "ego_agent_future" in inputs else None,
            "neighbor_agents_past": inputs["neighbor_agents_past"].detach().cpu() if "neighbor_agents_past" in inputs else None,
            "neighbor_agents_future": inputs["neighbor_agents_future"].detach().cpu() if "neighbor_agents_future" in inputs else None,
            "static_objects": inputs["static_objects"].detach().cpu() if "static_objects" in inputs else None,
            "ego_past": inputs["ego_past"].detach().cpu() if "ego_past" in inputs else None,
        },
        save_path=vis_path,
        token=str(inputs.get("token", "")),
        map_name=str(inputs.get("map_name", "")),
        ego_length=5.2,
        ego_width=2.3,
        max_candidates=8,
        draw_gt=True,
        draw_neighbors_future=False,
    )
    return idx + 1