from tqdm import tqdm
import torch
from torch import nn

from hdp_nuplan.utils.data_augmentation import StatePerturbation
from hdp_nuplan.utils.train_utils import get_mean_loss
from hdp_nuplan.utils import ddp
from hdp_nuplan.loss import drift_loss_func
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler(enabled=True)

def scalarize_loss_dict(loss_dict):
    log_loss = {}

    for k, v in loss_dict.items():
        if torch.is_tensor(v):
            v_detach = v.detach()
            if not torch.is_floating_point(v_detach) and not torch.is_complex(v_detach):
                if v_detach.numel() == 1:
                    log_loss[k] = float(v_detach.item())
                else:
                    log_loss[k] = float(v_detach.float().mean().item())
                continue

            # float tensor
            if v_detach.numel() == 1:
                log_loss[k] = float(v_detach.item())
            else:
                log_loss[k] = float(v_detach.mean().item())

        elif isinstance(v, (int, float)):
            log_loss[k] = float(v)
        else:
            continue

    return log_loss

def train_drift_epoch(data_loader, model, optimizer, args, ema, aug: StatePerturbation = None, scorer=None):
    epoch_loss = []
    if scorer is None:
        model.train()
    else:
        model.eval()
        scorer.train()

    if args.ddp:
        torch.cuda.synchronize()

    with tqdm(data_loader, desc="Training", unit="batch") as data_epoch:
        for batch in data_epoch:
            """
            data structure in batch: Tuple(Tensor)

            ego_current_state,
            ego_future_gt,

            neighbor_agents_past,
            neighbors_future_gt,

            lanes,
            lanes_speed_limit,
            lanes_has_speed_limit,

            route_lanes,
            route_lanes_speed_limit,
            route_lanes_has_speed_limit,

            static_objects,
            """

            inputs = {
                'ego_current_state': batch[0].to(args.device),

                'neighbor_agents_past': batch[2].to(args.device),

                'lanes': batch[4].to(args.device),
                'lanes_speed_limit': batch[5].to(args.device),
                'lanes_has_speed_limit': batch[6].to(args.device),

                'route_lanes': batch[7].to(args.device),
                'route_lanes_speed_limit': batch[8].to(args.device),
                'route_lanes_has_speed_limit': batch[9].to(args.device),

                'static_objects': batch[10].to(args.device)
            }

            ego_future = batch[1].to(args.device)
            neighbors_future = batch[3].to(args.device)

            # Normalize to ego-centric
            if aug is not None:
                inputs, ego_future, neighbors_future = aug(inputs, ego_future, neighbors_future)
            
            ego_current_state_raw = inputs["ego_current_state"].clone()
            neighbor_agents_past_raw = inputs["neighbor_agents_past"].clone()

            # heading -> cos / sin
            ego_future = torch.cat(
                [
                    ego_future[..., :2],
                    torch.stack(
                        [ego_future[..., 2].cos(), ego_future[..., 2].sin()],
                        dim=-1
                    ),
                ],
                dim=-1,
            )
            ego_future = ego_future[:,:args.future_len]
            mask = torch.sum(torch.ne(neighbors_future[..., :3], 0), dim=-1) == 0
            neighbors_future = torch.cat(
                [
                    neighbors_future[..., :2],
                    torch.stack(
                        [neighbors_future[..., 2].cos(), neighbors_future[..., 2].sin()],
                        dim=-1
                    ),
                ],
                dim=-1,
            )
            neighbors_future[mask] = 0.0

            raw_inputs_for_pdm = {
                "ego_current_state": inputs["ego_current_state"].clone(),
                "neighbor_agents_past": inputs["neighbor_agents_past"].clone(),
                "lanes": inputs["lanes"].clone(),
                "lanes_speed_limit": inputs["lanes_speed_limit"].clone(),
                "lanes_has_speed_limit": inputs["lanes_has_speed_limit"].clone(),
                "route_lanes": inputs["route_lanes"].clone(),
                "route_lanes_speed_limit": inputs["route_lanes_speed_limit"].clone(),
                "route_lanes_has_speed_limit": inputs["route_lanes_has_speed_limit"].clone(),
                "static_objects": inputs["static_objects"].clone(),
            }
            
            raw_inputs_for_pdm["neighbors_future"] = neighbors_future.clone()
            raw_inputs_for_pdm["neighbors_future_mask"] = mask.clone()
            raw_inputs_for_pdm["ego_future_gt"] = ego_future.clone()

            inputs = args.observation_normalizer(inputs)
            
            inputs["ego_current_state_raw"] = ego_current_state_raw
            inputs["neighbor_agents_past_raw"] = neighbor_agents_past_raw
            inputs["raw_inputs_for_pdm"] = raw_inputs_for_pdm

            optimizer.zero_grad()
            loss = {}

            loss, decoder_output = drift_loss_func(
                model=model,
                inputs=inputs,
                futures=(ego_future, neighbors_future, mask),
                norm=args.state_normalizer,
                loss=loss,
                epoch = args.epoch,
                scorer=scorer
            )
            if scorer is not None:
                total_loss = loss["loss"].item()
                loss["loss"].backward()
                nn.utils.clip_grad_norm_(scorer.parameters(), 5.0)
                optimizer.step()
                if ema is not None:
                    ema.update(scorer)
                if args.ddp:
                    torch.cuda.synchronize()
                data_epoch.set_postfix(
                    total_loss=f'{total_loss:.4f}',
                )
                epoch_loss.append(scalarize_loss_dict(loss))
            else:
                hybrid_weight = getattr(args, "planning_hybrid_loss", 0.0)
                loss["loss"] = loss["ego_planning_loss"] + hybrid_weight * loss["ego_planning_hybrid_loss"]

                total_loss = loss["loss"].item()

                loss["loss"].backward()

                # debug: print params without gradients
                debug_no_grad = getattr(args, "debug_no_grad", False)
                if debug_no_grad:
                    print("Parameters without gradients:")
                    for name, param in model.named_parameters():
                        if param.grad is None:
                            print(name)

                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                if ema is not None:
                    ema.update(model)

                if args.ddp:
                    torch.cuda.synchronize()

                data_epoch.set_postfix(
                    total_loss=f'{total_loss:.4f}',
                    planning_loss=f'{loss["ego_planning_loss"].item():.4f}',
                    rec_loss=f'{loss["ego_planning_rec_loss"].item():.4f}', # 模型预测的归一化增量轨迹 pred_norm 和 GT 的归一化增量轨迹 gt_norm 之间的 L1 误差。
                    drift_loss=f'{loss["ego_planning_drift_loss"].item():.4f}', # 做分布层面的推送 / transport，对齐生成分布和真实轨迹分布。
                    consistency_loss=f'{loss["ego_planning_consistency_loss"].item():.4f}',
                    hybrid_loss=f'{loss["ego_planning_hybrid_loss"].item():.4f}',
                )
                epoch_loss.append(scalarize_loss_dict(loss))

    epoch_mean_loss = get_mean_loss(epoch_loss)

    if args.ddp:
        epoch_mean_loss = ddp.reduce_and_average_losses(epoch_mean_loss, torch.device(args.device))

    if ddp.get_rank() == 0:
        print(f'epoch train loss: {epoch_mean_loss["loss"]:.4f}\n')

    return epoch_mean_loss, epoch_mean_loss["loss"]
