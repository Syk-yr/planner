"""Camera-only Drift generator and trajectory-conditioned quality selector."""
import torch
from torch import nn
from torch.nn import functional as F

from .drift_decoder.head import DinoDriftHead
from .drift_decoder.loss import matched_trajectory_loss, pose_difference
from .image_encoder.dinov2_lora import FourViewEncoder, reference_state
from .selector import TrajectoryQualitySelector, distillation_loss, nav1_selection_scores, ranking_kl_loss
from .targets import gt_anchor_indices, teacher_positive_bank


class DinoDriftModel(nn.Module):
    def __init__(self, config, initialize_visual=True, legacy=False):
        super().__init__()
        self.config = config
        self.vision = FourViewEncoder(config, official_pretrained=initialize_visual and config.visual_init_mode == "dinov2")
        if initialize_visual and config.visual_init_mode != "dinov2":
            path = config.visual_pretrained_ckpt
            if not path and config.visual_init_mode == config.teacher_type:
                path = config.teacher_checkpoint_path
            self.vision.load_reference(reference_state(path), path)
        self.legacy = legacy
        self.view_embedding = None if legacy else nn.Parameter(torch.zeros(1, 4, 1, config.scene_dim))
        self.decoder = DinoDriftHead(config, legacy)
        if config.use_quality:
            ego_dim = config.ego_dim * (4 if config.full_history_status else 1)
            self.selector = TrajectoryQualitySelector(
                config.scene_dim, ego_dim, num_layers=config.selector_num_layers, legacy=legacy,
                causal_rollout=config.architecture_mode == "crzr", with_future_readout=config.use_future_emb_loss,
            )
        if config.selector_type == "anchor_cls":
            self.anchor_selector = nn.Sequential(nn.LayerNorm(config.hidden_dim), nn.Linear(config.hidden_dim, config.hidden_dim),
                                                 nn.ReLU(), nn.Linear(config.hidden_dim, 1))

    def forward(self, features, targets=None, teacher=None, teacher_selection=False):
        cfg = self.config
        crzr = cfg.architecture_mode == "crzr"
        online_student = cfg.score_student_online(self.training)
        if crzr and targets is not None and self.training and not online_student and (
            cfg.repair_weight > 0 or cfg.rank_loss_weight > 0
        ):
            raise ValueError("CRZR repair and ranking require online_teacher_mode=score_student_only or full_online")
        scene = self.vision(features["image"])
        if self.view_embedding is not None:
            views = scene.reshape(len(scene), 4, -1, scene.shape[-1])
            scene = (views + self.view_embedding.to(scene.dtype)).flatten(1, 2)
        ego = features["ego_status"].flatten(1) if cfg.full_history_status else features["ego_status"][:, -1]
        prior = prior_rollout = None
        if crzr:
            prior = self.decoder.prior.sample_poses(len(scene))
            prior_rollout = self.selector.forward_rollout(prior, scene, ego)
        poses, modes, overlap = self.decoder(scene, ego, features, compute_overlap=targets is not None,
                                             prior_poses=prior, prior_rollout=prior_rollout)
        if cfg.selector_type == "drivor_quality":
            output = self.selector(poses, scene, ego)
        else:
            logits = self.anchor_selector(modes + self.decoder.context(poses[..., :2].detach(), scene, features)).squeeze(-1)
            chosen = logits.argmax(1)
            output = {"selection_scores": logits, "selected_index": chosen,
                      "trajectory": poses[torch.arange(len(poses), device=poses.device), chosen]}
        output["trajectory_candidates"] = poses
        if targets is None:
            if teacher_selection:
                utility = nav1_selection_scores(teacher.score_external_candidates(features, poses))
                chosen = utility.argmax(1)
                output.update(selection_scores=utility, selected_index=chosen,
                              trajectory=poses[torch.arange(len(poses), device=poses.device), chosen])
            return output

        labels = targets
        if cfg.online_native_labels or online_student:
            if teacher is None:
                raise ValueError("Online teacher supervision requires a TeacherAdapter runtime")
            groups = {"prior_candidates": prior} if crzr and online_student else {}
            live_labels = teacher.label(features, native=cfg.online_native_labels,
                                        candidates=poses.detach() if online_student else None, **groups)
            labels = {**targets, **live_labels}
        gt = targets["trajectory"].float()
        with torch.autocast(poses.device.type, enabled=False):
            if cfg.supervision_mode == "gt_only":
                positives, weights = gt[:, None], gt.new_ones(len(gt), 1)
            elif cfg.supervision_mode == "offline_pdm":
                valid = targets["refined_trajectories_valid"].bool()
                positives = torch.cat((gt[:, None], torch.where(valid[..., None, None], targets["refined_trajectories"], gt[:, None])), 1)
                share = valid.float() * (1-cfg.gt_majority_mass) / valid.sum(1, keepdim=True).clamp_min(1)
                weights = torch.cat((1-share.sum(1, keepdim=True), share), 1)
            else:
                positives, weights = teacher_positive_bank(gt, labels, cfg, features["ego_status"][:, -1, 3:5])
            fixed_xy = self.decoder.prior.integrate_xy(self.decoder.prior.mode_bank)
            gt_index = gt_anchor_indices(fixed_xy, gt)
            rec, drift, info, _ = matched_trajectory_loss(poses.float(), positives, weights, gt_idx=gt_index,
                rec_weight=cfg.rec_weight, drift_weight=cfg.drift_weight, temperatures=cfg.temperatures,
                teacher_student_logits=live_labels["student_subscore_logits"] if crzr and online_student else None,
                repair_weight=cfg.repair_weight if crzr else 0., safety_gates=(cfg.gate_nc, cfg.gate_dac, cfg.gate_ttc))
            consistency = overlap.float() * cfg.consistency_weight
            total = rec + drift + consistency
            losses = {"loss_rec": rec.detach(), "loss_drift": drift.detach(), "loss_consistency": consistency.detach(),
                      "support_count": (weights[:, 1:] > 0).sum(1).float().mean(),
                      "gt_only_fraction": (weights[:, 0] == 1).float().mean(), "raw_drift": info["raw"]}
            if crzr:
                total = total + info["loss_repair"]
                losses.update(loss_repair=info["loss_repair"].detach(), repair_active_fraction=info["repair_active_fraction"],
                              repair_mean_weight=info["repair_mean_weight"])
            if cfg.selector_type == "anchor_cls":
                target = F.one_hot(gt_index, cfg.num_modes).float()
                scores = output["selection_scores"].float()
                prob = scores.sigmoid()
                wrong = torch.where(target.bool(), 1.-prob, prob)
                alpha = torch.where(target.bool(), .25, .75)
                focal = (alpha * wrong.square() * F.binary_cross_entropy_with_logits(scores, target, reduction="none")).mean()
                total = total + cfg.anchor_cls_weight * focal
                losses["loss_anchor_cls"] = focal.detach()

        if cfg.use_quality:
            if "teacher_trajectories" not in labels or "teacher_subscore_logits" not in labels:
                raise ValueError("Six-score supervision needs paired native teacher labels (cache or online_teacher)")
            native = self.selector.loss_on_teacher_candidates(labels, scene, ego)
            quality = native
            losses["quality_native"] = native.detach()
            if crzr and online_student:
                prior_bce = distillation_loss(prior_rollout["subscore_logits"], live_labels["prior_subscore_logits"])
                student_bce = distillation_loss(output["subscore_logits"], live_labels["student_subscore_logits"])
                quality = (native + prior_bce + student_bce) / 3
                losses.update(quality_prior=prior_bce.detach(), quality_student=student_bce.detach())
                if cfg.rank_loss_weight:
                    rank = ranking_kl_loss(output["subscore_logits"], live_labels["student_subscore_logits"], cfg.rank_temperature)
                    total = total + cfg.rank_loss_weight * rank
                    losses["loss_rank"] = rank.detach()
            elif not crzr and "student_subscore_logits" in labels:
                if online_student and cfg.selector_type == "drivor_quality":
                    student_logits = output["subscore_logits"]
                else:
                    student_logits = self.selector.predict_logits(labels["student_trajectories"], scene, ego)
                other = distillation_loss(student_logits, labels["student_subscore_logits"])
                quality = .5 * (native + other)
                losses["quality_student"] = other.detach()
            total = total + cfg.quality_weight * quality
            losses["loss_quality"] = quality.detach()
        if crzr and cfg.use_future_emb_loss:
            if "future_emb_2s" not in targets or "future_emb_valid" not in targets:
                raise ValueError("CRZR +2s future supervision requires cached future_emb_2s and future_emb_valid targets")
            future = self.selector.loss_on_gt_future(gt, scene, targets["future_emb_2s"], targets["future_emb_valid"])
            total = total + cfg.future_loss_weight * future
            losses.update(loss_future_2s=future.detach(), future_valid_fraction=targets["future_emb_valid"].float().mean())
        with torch.no_grad():
            ade = (poses[..., :2] - gt[:, None, :, :2]).norm(dim=-1).mean(-1)
            losses.update(
                oracle_ade=ade.amin(1).mean(),
                selected_ade=ade.gather(1, output["selected_index"][:, None]).mean(),
                selected_l1=pose_difference(output["trajectory"], gt).abs().mean(),
                all_mode_ade=ade.mean(),
                worst_mode_ade=ade.amax(1).mean(),
            )
        output["losses"] = dict(loss=total, **losses)
        return output
