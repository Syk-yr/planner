"""Camera-only Drift generator and trajectory-conditioned quality selector."""
import torch
from torch import nn
from torch.nn import functional as F

from .drift_decoder.head import DinoDriftHead
from .drift_decoder.loss import matched_trajectory_loss, pose_difference
from .image_encoder.dinov2_lora import FourViewEncoder, reference_state
from .selector import TrajectoryQualitySelector, distillation_loss, nav1_selection_scores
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
            self.selector = TrajectoryQualitySelector(config.scene_dim, ego_dim, num_layers=config.selector_num_layers, legacy=legacy)
        if config.selector_type == "anchor_cls":
            self.anchor_selector = nn.Sequential(nn.LayerNorm(config.hidden_dim), nn.Linear(config.hidden_dim, config.hidden_dim),
                                                 nn.ReLU(), nn.Linear(config.hidden_dim, 1))

    def forward(self, features, targets=None, teacher=None, teacher_selection=False):
        cfg = self.config
        scene = self.vision(features["image"])
        if self.view_embedding is not None:
            views = scene.reshape(len(scene), 4, -1, scene.shape[-1])
            scene = (views + self.view_embedding.to(scene.dtype)).flatten(1, 2)
        ego = features["ego_status"].flatten(1) if cfg.full_history_status else features["ego_status"][:, -1]
        poses, modes, overlap = self.decoder(scene, ego, features, compute_overlap=targets is not None)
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
        online_student = cfg.score_student_online(self.training)
        if cfg.online_native_labels or online_student:
            labels = {**targets, **teacher.label(features, native=cfg.online_native_labels,
                       candidates=poses.detach() if online_student else None)}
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
                rec_weight=cfg.rec_weight, drift_weight=cfg.drift_weight, temperatures=cfg.temperatures)
            consistency = overlap.float() * cfg.consistency_weight
            total = rec + drift + consistency
            losses = {"loss_rec": rec.detach(), "loss_drift": drift.detach(), "loss_consistency": consistency.detach(),
                      "support_count": (weights[:, 1:] > 0).sum(1).float().mean(),
                      "gt_only_fraction": (weights[:, 0] == 1).float().mean(), "raw_drift": info["raw"]}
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
            if "student_subscore_logits" in labels:
                if online_student and cfg.selector_type == "drivor_quality":
                    student_logits = output["subscore_logits"]
                else:
                    student_logits = self.selector.predict_logits(labels["student_trajectories"], scene, ego)
                other = distillation_loss(student_logits, labels["student_subscore_logits"])
                quality = .5 * (native + other)
                losses["quality_student"] = other.detach()
            total = total + cfg.quality_weight * quality
            losses["loss_quality"] = quality.detach()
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
