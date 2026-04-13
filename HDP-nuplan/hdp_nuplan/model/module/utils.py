import torch
import torch.nn.functional as F
import math
from typing import List, Tuple, Dict

EGO_WIDTH = 2.297
EGO_FRONT_LEHGTH=4.049
EGO_REAR_LEHGTH=1.127
EGO_LEHGTH=5.176
ego_radius = ((EGO_LEHGTH / 2) ** 2 + (EGO_WIDTH / 2) ** 2) ** 0.5

def build_segment_starts(future_len: int, action_len: int, action_overlap: int) -> List[int]:
    assert action_len > 0
    assert 0 <= action_overlap < action_len

    if future_len <= action_len:
        return [0]

    delta = action_len - action_overlap
    starts = list(range(0, future_len - action_len + 1, delta))

    tail_start = future_len - action_len
    if starts[-1] != tail_start:
        starts.append(tail_start)

    return starts


def segmentize_trajectory(traj: torch.Tensor, action_len: int, action_overlap: int) -> Tuple[torch.Tensor, List[int]]:
    """
    traj: [B, T, D]
    return:
        segments: [B, P, L, D]
        starts:   List[int]
    """
    B, T, D = traj.shape
    starts = build_segment_starts(T, action_len, action_overlap)
    segments = [traj[:, s:s + action_len, :].unsqueeze(1) for s in starts]
    segments = torch.cat(segments, dim=1)
    return segments, starts


def assemble_segments(segments: torch.Tensor, future_len: int, starts: List[int]) -> torch.Tensor:
    """
    segments: [B, P, L, D]
    return:
        full_traj: [B, T, D]
    """
    B, P, L, D = segments.shape
    device = segments.device
    dtype = segments.dtype

    full = torch.zeros(B, future_len, D, device=device, dtype=dtype)
    cnt = torch.zeros(B, future_len, 1, device=device, dtype=dtype)

    for i, s in enumerate(starts):
        full[:, s:s + L, :] += segments[:, i, :, :]
        cnt[:, s:s + L, :] += 1.0

    full = full / cnt.clamp_min(1.0)
    return full


def segment_consistency_loss(pred_segments: torch.Tensor, starts: List[int]) -> torch.Tensor:
    """
    pred_segments: [B, P, L, D]
    对相邻 segment 的 overlap 区域做一致性约束
    """
    B, P, L, D = pred_segments.shape
    losses = []

    for i in range(P - 1):
        s0 = starts[i]
        s1 = starts[i + 1]
        overlap = s0 + L - s1
        if overlap > 0:
            left = pred_segments[:, i, -overlap:, :]
            right = pred_segments[:, i + 1, :overlap, :]
            losses.append(F.mse_loss(left, right, reduction="mean"))

    if len(losses) == 0:
        return pred_segments.new_tensor(0.0)

    return torch.stack(losses).mean()


def segmentize_actor_trajectory(
    traj: torch.Tensor,   # [B, A, T, D]
    action_len: int,
    action_overlap: int,
) -> Tuple[torch.Tensor, List[int]]:
    B, A, T, D = traj.shape
    starts = build_segment_starts(T, action_len, action_overlap)
    segs = [traj[:, :, s:s + action_len, :].unsqueeze(2) for s in starts]   # [B,A,1,L,D]
    segs = torch.cat(segs, dim=2)  # [B,A,P,L,D]
    return segs, starts

def assemble_actor_segments(
    segments: torch.Tensor,   # [B, A, P, L, D]
    future_len: int,
    starts: List[int],
) -> torch.Tensor:
    B, A, P, L, D = segments.shape
    full = torch.zeros(B, A, future_len, D, device=segments.device, dtype=segments.dtype)
    cnt = torch.zeros(B, A, future_len, 1, device=segments.device, dtype=segments.dtype)

    for i, s in enumerate(starts):
        full[:, :, s:s + L, :] += segments[:, :, i, :, :]
        cnt[:, :, s:s + L, :] += 1.0

    return full / cnt.clamp_min(1.0)

def actor_segment_consistency_loss(
    pred_segments: torch.Tensor,   # [B, A, P, L, D]
    starts: List[int],
    actor_valid_mask: torch.Tensor = None,   # [B, A], optional
) -> torch.Tensor:
    B, A, P, L, D = pred_segments.shape
    losses = []

    for i in range(P - 1):
        s0 = starts[i]
        s1 = starts[i + 1]
        overlap = s0 + L - s1
        if overlap <= 0:
            continue

        left = pred_segments[:, :, i, -overlap:, :]
        right = pred_segments[:, :, i + 1, :overlap, :]
        diff = (left - right) ** 2  # [B,A,overlap,D]

        if actor_valid_mask is not None:
            w = actor_valid_mask[:, :, None, None].float()
            diff = diff * w
            denom = w.sum().clamp_min(1.0) * overlap * D
            losses.append(diff.sum() / denom)
        else:
            losses.append(diff.mean())

    if len(losses) == 0:
        return pred_segments.new_tensor(0.0)

    return torch.stack(losses).mean()


def build_segment_center_sincos_pe(
    num_segments: int,
    hidden_dim: int,
    action_len: int,
    action_overlap: int,
    device: torch.device,
) -> torch.Tensor:
    """
    [1, P, H], using segment-center timestep like Flow's action token PE.
    """
    step = action_len - action_overlap
    centers = torch.arange(num_segments, device=device, dtype=torch.float32) * step + action_len / 2.0

    half = hidden_dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, device=device, dtype=torch.float32) / max(half, 1)
    )
    args = centers[:, None] * freqs[None, :] # [P, H/2]
    pe = torch.cat([torch.cos(args), torch.sin(args)], dim=-1) # [P, H]

    if hidden_dim % 2 == 1:
        pe = torch.cat([pe, torch.zeros(num_segments, 1, device=device, dtype=pe.dtype)], dim=-1)

    return pe.unsqueeze(0)  # [1, P, H]


def assemble_segments_linear(
    segments: torch.Tensor,
    future_len: int,
    starts,
    action_overlap: int,
) -> torch.Tensor:
    """
    Linear weighted assembling for overlap smoothing.

    Args:
        segments: [B, P, L, D]
        future_len: int
        starts: list[int]
        action_overlap: int

    Returns:
        out: [B, T, D]
    """
    B, P, L, D = segments.shape
    device = segments.device
    dtype = segments.dtype

    out = torch.zeros(B, future_len, D, device=device, dtype=dtype)
    wsum = torch.zeros(B, future_len, 1, device=device, dtype=dtype)

    for i, s in enumerate(starts):
        e = min(s + L, future_len)
        valid_len = e - s
        seg = segments[:, i, :valid_len, :]  # [B, valid_len, D]

        w = torch.ones(valid_len, device=device, dtype=dtype)

        if action_overlap > 0:
            # left overlap: ramp up
            if i > 0:
                left = min(action_overlap, valid_len)
                if left > 1:
                    w[:left] = torch.linspace(0.0, 1.0, left, device=device, dtype=dtype)
                else:
                    w[:left] = 1.0

            # right overlap: ramp down
            if i < P - 1:
                right = min(action_overlap, valid_len)
                if right > 1:
                    tail = torch.linspace(1.0, 0.0, right, device=device, dtype=dtype)
                else:
                    tail = torch.ones(right, device=device, dtype=dtype)
                w[-right:] = torch.minimum(w[-right:], tail)

        out[:, s:e, :] += seg * w[None, :, None]
        wsum[:, s:e, :] += w[None, :, None]

    out = out / wsum.clamp_min(1e-6)
    return out


ego_size = [EGO_LEHGTH, EGO_WIDTH]

COG_TO_REAR = 1.67
CLIP_DISTANCE = 1.0
INFLATION = 1.0

RERANK_WEIGHT = {"rerank_dt":0.1,
                "rerank_route_weight":1.0,
                "rerank_final_route_weight":1.0,
                "rerank_collision_inflation":0.2,
                "rerank_collision_overlap_weight":2.0,
                "rerank_acc_weight":0.2,
                "rerank_jerk_weight":0.05,
                "rerank_collision_weight":2.0,
                "rerank_progress_weight":0.05,
                "rerank_collision_margin":0.5}

def batch_signed_distance_rect(rect1, rect2):
    '''
    rect1: [B, 4, 2]
    rect2: [B, 4, 2]
    
    return [B] (signed distance between two rectangles)
    '''
    B, _, _ = rect1.shape
    norm_vec = torch.stack([rect1[:, 0] - rect1[:, 1], 
                             rect1[:, 1] - rect1[:, 2], 
                             rect2[:, 0] - rect2[:, 1], 
                             rect2[:, 1] - rect2[:, 2]], dim=1) # [B, 4, 2]
    norm_vec = norm_vec / torch.norm(norm_vec, dim=2, keepdim=True)
    
    proj1 = torch.einsum('bij,bkj->bik', norm_vec, rect1) # [B, 4, 2] * [B, 4, 2] -> [B, 4, 4]
    proj1_min, proj1_max = proj1.min(dim=2)[0], proj1.max(dim=2)[0] # [B, 4] [B, 4]
    
    proj2 = torch.einsum('bij,bkj->bik', norm_vec, rect2) # [B, 4, 2] * [B, 4, 2] -> [B, 4, 4]
    proj2_min, proj2_max = proj2.min(dim=2)[0], proj2.max(dim=2)[0] # [B, 4] [B, 4]
    
    overlap = torch.cat([proj1_min - proj2_max, proj2_min - proj1_max], dim=1) # [B, 8]
    
    positive_distance = torch.where(overlap < 0, 1e5, overlap)
    
    is_overlap = (overlap < 0).all(dim=1)
    distance = torch.where(is_overlap, overlap.max(dim=1).values, positive_distance.min(dim=1).values)   
    
    return distance

def center_rect_to_points(rect):
    '''
    rect: [B, 6] (x, y, cos_h, sin_h, l, w)
    
    return [B, 4, 2] (4 points of the rectangle)
    '''
    
    B, _ = rect.shape
    xy, cos_h, sin_h, lw = rect[:, :2], rect[:, 2], rect[:, 3], rect[:, 4:]
    
    rot = torch.stack([cos_h, -sin_h, sin_h, cos_h], dim=1).reshape(-1, 2, 2) # [B, 2, 2]
    lw = torch.einsum('bj,ij->bij', lw, torch.tensor([[1., 1], [-1, 1], [-1, -1], [1, -1]], device=lw.device) / 2) # [B, 2] * [4, 2] -> [B, 4, 2]
    lw = torch.einsum('bij,bkj->bik', lw, rot) # [B, 4, 2] * [B, 2, 2] -> [B, 4, 2]
    
    rect = xy[:, None, :] + lw # [B, 4, 2]
    
    return rect


def route_scores(pred_world: torch.Tensor, route_lanes: torch.Tensor):
    """
    pred_world: [B, K, T, 4]
    route_lanes: [B, P, V, D]
    returns:
        route_mean_score: [B, K]
        route_final_score: [B, K]
    """
    B, K, T, _ = pred_world.shape
    route_pts = route_lanes[..., :2]                              # [B, P, V, 2]
    route_valid = torch.any(route_lanes[..., :4] != 0, dim=-1)   # [B, P, V]

    route_mean_score = pred_world.new_zeros(B, K)
    route_final_score = pred_world.new_zeros(B, K)

    for b in range(B):
        pts_b = route_pts[b][route_valid[b]]   # [M, 2]
        if pts_b.numel() == 0:
            continue

        traj_xy = pred_world[b, :, :, :2].reshape(K * T, 2)      # [K*T, 2]
        dist = torch.cdist(traj_xy, pts_b)                       # [K*T, M]
        min_dist = dist.min(dim=-1).values.reshape(K, T)         # [K, T]

        route_mean_score[b] = min_dist.mean(dim=-1)
        route_final_score[b] = min_dist[:, -1]

    return route_mean_score, route_final_score

def smoothness_scores(pred_world: torch.Tensor):
    """
    pred_world: [B, K, T, 4]
    returns:
        acc_score: [B, K]
        jerk_score: [B, K]
        progress_score: [B, K]
    """
    xy = pred_world[..., :2]  # [B, K, T, 2]

    d1 = xy[:, :, 1:] - xy[:, :, :-1]                      # velocity proxy
    progress_score = d1.norm(dim=-1).sum(dim=-1)          # [B, K]

    if d1.shape[2] < 2:
        acc_score = progress_score.new_zeros(progress_score.shape)
        jerk_score = progress_score.new_zeros(progress_score.shape)
        return acc_score, jerk_score, progress_score

    d2 = d1[:, :, 1:] - d1[:, :, :-1]                     # acceleration proxy
    acc_score = d2.norm(dim=-1).mean(dim=-1)

    if d2.shape[2] < 2:
        jerk_score = acc_score.new_zeros(acc_score.shape)
        return acc_score, jerk_score, progress_score

    d3 = d2[:, :, 1:] - d2[:, :, :-1]                     # jerk proxy
    jerk_score = d3.norm(dim=-1).mean(dim=-1)

    return acc_score, jerk_score, progress_score

def collision_scores_center_proxy(pred_world: torch.Tensor, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Fast center-distance collision proxy.
    pred_world: [B, K, T, 4]
    return:    [B, K], lower is better
    """
    B, K, T, _ = pred_world.shape
    device = pred_world.device
    dtype = pred_world.dtype

    T_collision = min(T, int(50))
    if T_collision <= 0:
        return pred_world.new_zeros(B, K)

    neighbors = inputs["neighbor_agents_past"][:, :10, -1]  # [B, N, D]self._predicted_neighbor_num
    if neighbors.numel() == 0:
        return pred_world.new_zeros(B, K)

    nbr_valid = torch.any(neighbors[..., :4] != 0, dim=-1)   # [B, N]
    if not nbr_valid.any():
        return pred_world.new_zeros(B, K)

    nbr_xy = neighbors[..., :2]                              # [B, N, 2]
    nbr_vel = neighbors[..., 4:6]                            # [B, N, 2]
    nbr_lw = neighbors[..., [7, 6]].clamp_min(0.1)           # [B, N, 2]
    nbr_radius = torch.sqrt((nbr_lw[..., 0] / 2) ** 2 + (nbr_lw[..., 1] / 2) ** 2)

    t_vec = (
        torch.arange(1, T_collision + 1, device=device, dtype=dtype) * RERANK_WEIGHT['rerank_dt']
    )  # [Tc]

    nbr_future_xy = nbr_xy[:, :, None, :] + nbr_vel[:, :, None, :] * t_vec[None, None, :, None]  # [B, N, Tc, 2]
    ego_xy = pred_world[:, :, :T_collision, :2][:, :, None, :, :]                                  # [B, K, 1, Tc, 2]

    dist = torch.norm(ego_xy - nbr_future_xy[:, None], dim=-1)                                     # [B, K, N, Tc]
    safe_dist = ego_radius + nbr_radius[:, None, :, None] + RERANK_WEIGHT['rerank_collision_margin']

    penalty = F.relu(safe_dist - dist) / max(RERANK_WEIGHT['rerank_collision_margin'], 1e-6)                   # [B, K, N, Tc]
    valid_mask = nbr_valid[:, None, :, None].expand_as(penalty)
    penalty = penalty.masked_fill(~valid_mask, 0.0)

    time_weights = torch.exp(
        -torch.arange(T_collision, device=device, dtype=dtype) / max(T_collision / 3.0, 1.0)
    )  # [Tc]
    penalty = penalty * time_weights.view(1, 1, 1, T_collision)

    return penalty.max(dim=2).values.mean(dim=-1)   # [B, K]

def collision_scores_rect(pred_world: torch.Tensor, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Rectangle-based collision score.
    pred_world: [B, K, T, 4]
    return:    [B, K], lower is better
    """
    B, K, T, _ = pred_world.shape
    device = pred_world.device
    dtype = pred_world.dtype

    T_collision = min(T, int(30))
    if T_collision <= 0:
        return pred_world.new_zeros(B, K)

    neighbors = inputs["neighbor_agents_past"][:, :10, -1]  # [B, N, D]
    if neighbors.numel() == 0:
        return pred_world.new_zeros(B, K)

    N = neighbors.shape[1]
    neighbor_valid = torch.any(neighbors[..., :4] != 0, dim=-1)  # [B, N]
    if not neighbor_valid.any():
        return pred_world.new_zeros(B, K)

    ego_pred = pred_world[:, :, :T_collision, :].clone()  # [B, K, Tc, 4]
    ego_heading = ego_pred[..., 2:4]
    ego_heading = ego_heading / ego_heading.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    ego_pred[..., 2:4] = ego_heading

    ego_pred[..., 0] = ego_pred[..., 0] + ego_pred[..., 2] * COG_TO_REAR
    ego_pred[..., 1] = ego_pred[..., 1] + ego_pred[..., 3] * COG_TO_REAR

    ego_lw = torch.tensor(
        [EGO_LEHGTH, EGO_WIDTH],
        device=device, dtype=dtype
    ).view(1, 1, 1, 2).expand(B, K, T_collision, 2)
    ego_lw = ego_lw + RERANK_WEIGHT['rerank_collision_inflation']
    ego_rect_center = torch.cat([ego_pred, ego_lw], dim=-1)  # [B, K, Tc, 6]

    nbr_xy = neighbors[..., :2]
    nbr_cs = neighbors[..., 2:4]
    nbr_cs = nbr_cs / nbr_cs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    nbr_vel = neighbors[..., 4:6]
    nbr_lw = neighbors[..., [7, 6]].clamp_min(0.1) + RERANK_WEIGHT['rerank_collision_inflation']

    t_vec = (
        torch.arange(1, T_collision + 1, device=device, dtype=dtype) * RERANK_WEIGHT['rerank_dt']
    )

    nbr_future_xy = nbr_xy[:, :, None, :] + nbr_vel[:, :, None, :] * t_vec[None, None, :, None]
    nbr_future_cs = nbr_cs[:, :, None, :].expand(B, N, T_collision, 2)
    nbr_future_lw = nbr_lw[:, :, None, :].expand(B, N, T_collision, 2)
    nbr_rect_center = torch.cat([nbr_future_xy, nbr_future_cs, nbr_future_lw], dim=-1)  # [B, N, Tc, 6]

    ego_rect_expand = ego_rect_center[:, :, None, :, :].expand(B, K, N, T_collision, 6)
    nbr_rect_expand = nbr_rect_center[:, None, :, :, :].expand(B, K, N, T_collision, 6)

    valid_mask = neighbor_valid[:, None, :, None].expand(B, K, N, T_collision)
    if not valid_mask.any():
        return pred_world.new_zeros(B, K)

    ego_rect_valid = ego_rect_expand[valid_mask].reshape(-1, 6)
    nbr_rect_valid = nbr_rect_expand[valid_mask].reshape(-1, 6)

    ego_pts = center_rect_to_points(ego_rect_valid)
    nbr_pts = center_rect_to_points(nbr_rect_valid)

    signed_dist = batch_signed_distance_rect(ego_pts, nbr_pts)

    dist_full = pred_world.new_full((B, K, N, T_collision), 1e3)
    dist_full[valid_mask] = signed_dist

    margin = float(RERANK_WEIGHT['rerank_collision_margin'])
    near_penalty = F.relu(margin - dist_full) / max(margin, 1e-6)
    overlap_penalty = F.relu(-dist_full) / max(margin, 1e-6)

    penalty = near_penalty + RERANK_WEIGHT['rerank_collision_overlap_weight'] * overlap_penalty

    time_weights = torch.exp(
        -torch.arange(T_collision, device=device, dtype=dtype) / max(T_collision / 3.0, 1.0)
    )
    penalty = penalty * time_weights.view(1, 1, 1, T_collision)

    per_t = penalty.max(dim=2).values
    return per_t.mean(dim=-1)  # [B, K]


def rerank_candidates(pred_world_all: torch.Tensor, inputs: Dict[str, torch.Tensor]):
    """
    Two-stage rerank:
      1) cheap center-proxy collision for all K
      2) precise rectangle collision only for top-M candidates

    pred_world_all: [B, K, T, 4]
    return:
      scores: [B, K], lower is better
      aux:    dict of score terms
    """
    B, K, T, _ = pred_world_all.shape
    device = pred_world_all.device

    # base scores shared by all candidates
    route_mean, route_final = route_scores(pred_world_all, inputs["route_lanes"])
    acc_score, jerk_score, progress_score = smoothness_scores(pred_world_all)

    # ------------------------------------------------------------------
    # Stage 1: cheap collision proxy for all K
    # ------------------------------------------------------------------
    collision_proxy = collision_scores_center_proxy(pred_world_all, inputs)  # [B, K]

    stage1_scores = (
        RERANK_WEIGHT['rerank_route_weight'] * route_mean
        + RERANK_WEIGHT['rerank_final_route_weight']  * route_final
        + RERANK_WEIGHT['rerank_acc_weight']  * acc_score
        + RERANK_WEIGHT['rerank_jerk_weight']  * jerk_score
        + RERANK_WEIGHT['rerank_collision_weight']  * collision_proxy
        - RERANK_WEIGHT['rerank_progress_weight']  * progress_score
    )  # [B, K]

    M = min(3, K)
    topm_idx = torch.topk(stage1_scores, k=M, dim=1, largest=False).indices  # [B, M]

    # gather top-M candidates
    gather_idx = topm_idx[:, :, None, None].expand(B, M, T, 4)
    pred_topm = torch.gather(pred_world_all, dim=1, index=gather_idx)          # [B, M, T, 4]

    # ------------------------------------------------------------------
    # Stage 2: precise rectangle collision only on top-M
    # ------------------------------------------------------------------
    collision_rect_topm = collision_scores_rect(pred_topm, inputs)        # [B, M]

    route_mean_topm = torch.gather(route_mean, 1, topm_idx)
    route_final_topm = torch.gather(route_final, 1, topm_idx)
    acc_topm = torch.gather(acc_score, 1, topm_idx)
    jerk_topm = torch.gather(jerk_score, 1, topm_idx)
    progress_topm = torch.gather(progress_score, 1, topm_idx)

    stage2_scores_topm = (
        RERANK_WEIGHT['rerank_route_weight'] * route_mean_topm
        + RERANK_WEIGHT['rerank_final_route_weight']  * route_final_topm
        + RERANK_WEIGHT['rerank_acc_weight']  * acc_topm
        + RERANK_WEIGHT['rerank_jerk_weight']  * jerk_topm
        + RERANK_WEIGHT['rerank_collision_weight']  * collision_rect_topm
        - RERANK_WEIGHT['rerank_progress_weight']  * progress_topm
    )  # [B, M]

    # final scores:
    # keep stage1 score for non-topM, replace topM by stage2 refined score
    final_scores = stage1_scores.clone()
    final_scores.scatter_(1, topm_idx, stage2_scores_topm)

    aux = {
        "route_mean": route_mean,
        "route_final": route_final,
        "acc_score": acc_score,
        "jerk_score": jerk_score,
        "progress_score": progress_score,
        "collision_proxy": collision_proxy,
        "topm_idx": topm_idx,
        "stage1_scores": stage1_scores,
        "stage2_scores_topm": stage2_scores_topm,
    }
    return final_scores, aux