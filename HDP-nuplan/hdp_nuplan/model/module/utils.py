import torch
import torch.nn.functional as F
import math
from typing import List, Tuple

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