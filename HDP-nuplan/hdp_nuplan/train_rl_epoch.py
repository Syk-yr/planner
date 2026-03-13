# train_rl_epoch.py
from typing import Dict, Any, Tuple
from tqdm import tqdm
import torch
from torch import nn

from hdp_nuplan.utils.data_augmentation import StatePerturbation
from hdp_nuplan.utils.train_utils import get_epoch_mean_loss
from hdp_nuplan.utils import ddp
from hdp_nuplan.loss import diffusion_rl_loss_func


def repeat_interleave_inputs(inputs: Dict[str, torch.Tensor], k: int) -> Dict[str, torch.Tensor]:
    repeated = {}
    for key, value in inputs.items():
        if torch.is_tensor(value):
            repeated[key] = value.repeat_interleave(k, dim=0)
        else:
            repeated[key] = value
    return repeated


def reward_to_weight(
    rewards: torch.Tensor,
    beta: float = 1.0,
    eps: float = 1e-6,
    clamp_max: float = 20.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    rewards: [B, K]
    returns:
      normalized_adv: [B, K]
      weights: [B, K]
      valid_mask: [B]  # False if all K rewards are nearly identical
    """
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    valid_mask = (std.squeeze(-1) > eps)

    adv = (rewards - mean) / (std + eps)
    adv = torch.clamp(adv, min=-clamp_max, max=clamp_max)
    weights = torch.exp(beta * adv)

    # invalid groups -> uniform weights, later excluded or downweighted
    if (~valid_mask).any():
        weights = weights.clone()
        weights[~valid_mask] = 1.0

    return adv, weights, valid_mask


def sample_k_trajectories(
    model: nn.Module,
    inputs: Dict[str, torch.Tensor],
    k: int,
    args,
) -> torch.Tensor:
    """
    Placeholder sampler.

    Expected return:
        traj_samples: [B, K, T, 4]
    with channel convention matching planner output:
        (x, y, cos_h, sin_h) or velocity-space prediction that can be integrated.

    You should replace the body with your actual decoder sampling API.
    """
    model.eval()
    trajs = []

    with torch.no_grad():
        for _ in range(k):
            # Current planner inference path is model(inputs) -> decoder_outputs
            # planner.py shows outputs['prediction'][0, 0] is used at inference. :contentReference[oaicite:9]{index=9}
            _, outputs = model(inputs)

            if "prediction" not in outputs:
                raise KeyError(
                    "decoder_outputs must contain 'prediction' for RL rollout sampling."
                )

            pred = outputs["prediction"]

            # normalize to [B, T, 4]
            if pred.ndim == 4:
                # e.g. [B, 1, T, 4]
                pred = pred[:, 0]
            elif pred.ndim != 3:
                raise ValueError(f"Unexpected prediction shape: {pred.shape}")

            trajs.append(pred)

    model.train()
    return torch.stack(trajs, dim=1)  # [B, K, T, 4]


def compute_collision_penalty(
    ego_xy: torch.Tensor,
    neighbors_xy: torch.Tensor,
    neighbors_mask: torch.Tensor,
    collision_radius: float = 2.5,
) -> torch.Tensor:
    """
    Simple placeholder collision metric using center distance.
    ego_xy: [B, K, T, 2]
    neighbors_xy: [B, N, T, 2]
    neighbors_mask: [B, N, T] True means padded / invalid
    returns:
        penalty: [B, K], negative or zero
    """
    B, K, T, _ = ego_xy.shape
    N = neighbors_xy.shape[1]

    ego_xy = ego_xy.unsqueeze(2)          # [B, K, 1, T, 2]
    nei_xy = neighbors_xy.unsqueeze(1)    # [B, 1, N, T, 2]

    dist = torch.norm(ego_xy - nei_xy, dim=-1)  # [B, K, N, T]

    valid = (~neighbors_mask).unsqueeze(1)      # [B, 1, N, T]
    collision = (dist < collision_radius) & valid
    any_collision = collision.any(dim=-1).any(dim=-1)  # [B, K]

    penalty = torch.zeros_like(any_collision, dtype=ego_xy.dtype)
    penalty[any_collision] = -1.0
    return penalty


def compute_progress_reward(
    ego_xy: torch.Tensor,
) -> torch.Tensor:
    """
    Very simple forward-progress proxy: final displacement from first point.
    ego_xy: [B, K, T, 2]
    returns [B, K]
    """
    disp = torch.norm(ego_xy[:, :, -1] - ego_xy[:, :, 0], dim=-1)
    return 0.1 * disp


def compute_smoothness_penalty(
    ego_xy: torch.Tensor,
) -> torch.Tensor:
    """
    Penalize jerk-ish behavior via second-order finite diff.
    ego_xy: [B, K, T, 2]
    returns [B, K]
    """
    vel = ego_xy[:, :, 1:] - ego_xy[:, :, :-1]
    acc = vel[:, :, 1:] - vel[:, :, :-1]
    jerk_like = acc.abs().sum(dim=-1).mean(dim=-1)
    return -0.01 * jerk_like


def evaluate_rewards(
    traj_samples: torch.Tensor,
    neighbors_future: torch.Tensor,
    neighbor_future_mask: torch.Tensor,
    args,
) -> Dict[str, torch.Tensor]:
    """
    traj_samples: [B, K, T, 4]
    neighbors_future: [B, N, T, 4]   # already ego-centric, heading -> cos/sin
    neighbor_future_mask: [B, N, T]
    """
    ego_xy = traj_samples[..., :2]
    neighbors_xy = neighbors_future[..., :2]

    collision_reward = compute_collision_penalty(
        ego_xy=ego_xy,
        neighbors_xy=neighbors_xy,
        neighbors_mask=neighbor_future_mask,
        collision_radius=getattr(args, "rl_collision_radius", 2.5),
    )
    progress_reward = compute_progress_reward(ego_xy)
    smoothness_reward = compute_smoothness_penalty(ego_xy)

    total_reward = collision_reward + progress_reward + smoothness_reward

    return {
        "reward_total": total_reward,              # [B, K]
        "reward_collision": collision_reward,
        "reward_progress": progress_reward,
        "reward_smoothness": smoothness_reward,
    }


def train_rl_epoch(data_loader, model, optimizer, args, ema, aug: StatePerturbation = None):
    epoch_loss = []

    model.train()

    if args.ddp:
        torch.cuda.synchronize()

    with tqdm(data_loader, desc="RL Training", unit="batch") as data_epoch:
        for batch in data_epoch:
            inputs = {
                "ego_current_state": batch[0].to(args.device),
                "neighbor_agents_past": batch[2].to(args.device),
                "lanes": batch[4].to(args.device),
                "lanes_speed_limit": batch[5].to(args.device),
                "lanes_has_speed_limit": batch[6].to(args.device),
                "route_lanes": batch[7].to(args.device),
                "route_lanes_speed_limit": batch[8].to(args.device),
                "route_lanes_has_speed_limit": batch[9].to(args.device),
                "static_objects": batch[10].to(args.device),
            }

            ego_future = batch[1].to(args.device)
            neighbors_future = batch[3].to(args.device)

            if aug is not None:
                inputs, ego_future, neighbors_future = aug(inputs, ego_future, neighbors_future)

            # heading -> cos/sin, consistent with IL path
            ego_future = torch.cat(
                [
                    ego_future[..., :2],
                    torch.stack([ego_future[..., 2].cos(), ego_future[..., 2].sin()], dim=-1),
                ],
                dim=-1,
            )

            neighbor_future_mask = torch.sum(torch.ne(neighbors_future[..., :3], 0), dim=-1) == 0
            neighbors_future = torch.cat(
                [
                    neighbors_future[..., :2],
                    torch.stack(
                        [neighbors_future[..., 2].cos(), neighbors_future[..., 2].sin()],
                        dim=-1,
                    ),
                ],
                dim=-1,
            )
            neighbors_future[neighbor_future_mask] = 0.0

            inputs = args.observation_normalizer(inputs)

            # ---------------------------------------------------------
            # 1) Sample K trajectories for each scene
            # ---------------------------------------------------------
            k = args.rl_group_size
            traj_samples = sample_k_trajectories(
                model=ddp.get_model(model, args.ddp),
                inputs=inputs,
                k=k,
                args=args,
            )  # [B, K, T, 4]

            # ---------------------------------------------------------
            # 2) Reward evaluation (pseudo closed-loop placeholder)
            # ---------------------------------------------------------
            reward_dict = evaluate_rewards(
                traj_samples=traj_samples,
                neighbors_future=neighbors_future,
                neighbor_future_mask=neighbor_future_mask,
                args=args,
            )
            rewards = reward_dict["reward_total"]  # [B, K]

            # ---------------------------------------------------------
            # 3) Group normalization -> exp(beta * advantage)
            # ---------------------------------------------------------
            adv, weights, valid_mask = reward_to_weight(
                rewards,
                beta=args.rl_beta,
                eps=getattr(args, "rl_adv_eps", 1e-6),
                clamp_max=getattr(args, "rl_adv_clip", 20.0),
            )

            # Optional: skip groups with identical rewards, as in the paper
            # invalid groups carry no preference signal. :contentReference[oaicite:10]{index=10}
            if valid_mask.sum() == 0:
                continue

            B = ego_future.shape[0]

            # ---------------------------------------------------------
            # 4) Flatten B,K -> B*K for weighted diffusion regression
            # ---------------------------------------------------------
            expanded_inputs = repeat_interleave_inputs(inputs, k)

            ego_future_rl = ego_future.repeat_interleave(k, dim=0)
            neighbors_future_rl = neighbors_future.repeat_interleave(k, dim=0)
            neighbor_future_mask_rl = neighbor_future_mask.repeat_interleave(k, dim=0)

            flat_weights = weights.reshape(B * k)
            flat_valid = valid_mask.unsqueeze(1).expand(B, k).reshape(B * k)

            # downweight invalid groups to zero
            flat_weights = flat_weights * flat_valid.float()

            # ---------------------------------------------------------
            # 5) Weighted regression update
            # ---------------------------------------------------------
            optimizer.zero_grad()
            loss = {}

            loss, _ = diffusion_rl_loss_func(
                model=model,
                inputs=expanded_inputs,
                sde=ddp.get_model(model, args.ddp).sde,
                futures=(ego_future_rl, neighbors_future_rl, neighbor_future_mask_rl),
                norm=args.state_normalizer,
                loss=loss,
                model_type=args.diffusion_model_type,
                supervision_type=args.diffusion_supervision_type,
                sample_weights=flat_weights,
                planning_hybrid_loss=args.planning_hybrid_loss,
                bc_coef=getattr(args, "rl_bc_coef", 0.0),
            )

            # logging
            reward_mean = rewards.mean().item()
            reward_max = rewards.max().item()
            reward_min = rewards.min().item()
            valid_ratio = valid_mask.float().mean().item()

            loss["reward_mean"] = torch.tensor(reward_mean, device=args.device)
            loss["reward_max"] = torch.tensor(reward_max, device=args.device)
            loss["reward_min"] = torch.tensor(reward_min, device=args.device)
            loss["valid_group_ratio"] = torch.tensor(valid_ratio, device=args.device)

            loss["loss"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            # paper reports EMA is also used in RL stage. :contentReference[oaicite:11]{index=11}
            ema.update(model)

            if args.ddp:
                torch.cuda.synchronize()

            data_epoch.set_postfix(
                total_loss=f"{loss['loss'].item():.4f}",
                rl_loss=f"{loss['rl_loss'].item():.4f}",
                bc_loss=f"{loss['bc_loss'].item():.4f}",
                reward=f"{reward_mean:.4f}",
                valid=f"{valid_ratio:.2f}",
            )
            epoch_loss.append(loss)

    epoch_mean_loss = get_epoch_mean_loss(epoch_loss)

    if args.ddp:
        epoch_mean_loss = ddp.reduce_and_average_losses(epoch_mean_loss, torch.device(args.device))

    if ddp.get_rank() == 0:
        print(f"epoch rl train loss: {epoch_mean_loss['loss']:.4f}\n")

    return epoch_mean_loss, epoch_mean_loss["loss"]