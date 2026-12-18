"""Camera-only Drift generator and trajectory-conditioned quality selector."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .drift_decoder.head import DinoDriftHead
from .drift_decoder.loss import matched_trajectory_loss, pose_difference
from .image_encoder.dinov2_lora import FourViewEncoder, reference_state
from .selector import TrajectoryQualitySelector, distillation_loss, nav1_selection_scores, ranking_kl_loss
from .targets import gt_anchor_indices, teacher_positive_bank


FRONTIER_REPLAY_FEATURE_KEYS = ("scene_tokens", "ego_status")
FRONTIER_REPLAY_TARGET_KEYS = (
    "trajectory_candidates",
    "student_subscore_logits",
    "student_teacher_latent",
    "teacher_trajectories",
    "teacher_subscore_logits",
    "native_teacher_latent",
)


def is_frontier_replay_batch(features, targets) -> bool:
    """Return True when pre-extracted FP32 frontier replay tensors are already present."""
    return (
        features is not None
        and targets is not None
        and all(k in features for k in FRONTIER_REPLAY_FEATURE_KEYS)
        and all(k in targets for k in FRONTIER_REPLAY_TARGET_KEYS)
    )


class DinoDriftModel(nn.Module):
    def __init__(self, config, initialize_visual=True, legacy=False, legacy_prefix=False, with_latent_readout=None):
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
            if with_latent_readout is None:
                with_latent_readout = config.architecture_mode == "crzr" and config.latent_distill_weight > 0
            self.selector = TrajectoryQualitySelector(
                config.scene_dim, ego_dim, num_layers=config.selector_num_layers, legacy=legacy,
                causal_rollout=config.architecture_mode == "crzr", with_future_readout=config.use_future_emb_loss,
                legacy_prefix=legacy_prefix, with_latent_readout=with_latent_readout,
                check_finite=config.debug_check_finite,
            )
        if config.selector_type == "anchor_cls":
            self.anchor_selector = nn.Sequential(nn.LayerNorm(config.hidden_dim), nn.Linear(config.hidden_dim, config.hidden_dim),
                                                 nn.ReLU(), nn.Linear(config.hidden_dim, 1))
        if config.freeze_proposal_frontend:
            self.enable_frontier_selector(with_readouts=config.latent_distill_weight > 0)

    def enable_fixed_pool(self):
        self.prior_selector = deepcopy(self.selector)
        self.requires_grad_(False)
        self.selector.requires_grad_(True)
        self.train(self.training)

    def enable_pointwise_frontier_scorer(self, *, load_w4s=False, with_aux=False):
        from .frontier_scorer import build_frontier_scorer
        self.requires_grad_(False)
        self.final_selector = build_frontier_scorer(self.config, load_w4s=load_w4s, with_aux=with_aux)
        self.train(self.training)

    def enable_frontier_selector(self, *, with_readouts):
        self.requires_grad_(False)
        final = TrajectoryQualitySelector(
            self.config.scene_dim, self.decoder.ego_projection.in_features, causal_rollout=True,
            pointwise=True, with_latent_readout=with_readouts, check_finite=self.config.debug_check_finite,
        )
        if hasattr(self, "selector"):
            source = self.selector.state_dict()
            shared = {k: source[k] for k, v in final.state_dict().items()
                      if k in source and source[k].shape == v.shape}
            final.load_state_dict(shared, strict=False)
        self.final_selector = final
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, "final_selector"):
            for name, module in self.named_children():
                if name != "final_selector":
                    module.eval()
        elif hasattr(self, "prior_selector"):
            self.vision.eval()
            self.decoder.eval()
            self.prior_selector.eval()
        elif self.config.freeze_vision:
            self.vision.eval()
        return self

    def scene_inputs(self, features):
        if "scene_tokens" in features:
            scene = features["scene_tokens"]
        else:
            scene = self.vision(features["image"])
            if self.view_embedding is not None:
                views = scene.reshape(len(scene), 4, -1, scene.shape[-1])
                scene = (views + self.view_embedding.to(scene.dtype)).flatten(1, 2)
        history = features["ego_status"]
        return scene, history.flatten(1) if self.config.full_history_status else history[:, -1]

    def generate_candidates(self, features, scene, ego, compute_overlap=False):
        prior = prior_rollout = None
        if self.config.architecture_mode == "crzr":
            prior = self.decoder.prior.sample_poses(len(scene))
            prior_selector = getattr(self, "prior_selector", self.selector)
            prior_rollout = prior_selector.forward_rollout(prior, scene, ego)
        poses, modes, overlap = self.decoder(scene, ego, features, compute_overlap=compute_overlap,
                                             prior_poses=prior, prior_rollout=prior_rollout)
        return poses, modes, overlap, prior, prior_rollout

    @torch.no_grad()
    def fixed_candidates(self, features):
        device = features["image"].device.type if "image" in features else features["scene_tokens"].device.type
        # Ordinary NAVSIM inference runs the source in FP32. PDM replay sources
        # explicitly generate in FP16, so keep their original deployment precision.
        fp16 = device == "cuda" and hasattr(self, "prior_selector")
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=fp16):
            scene, ego = self.scene_inputs(features)
            poses, _, _, prior, _ = self.generate_candidates(features, scene, ego)
        return scene, ego, poses, prior

    def _frontier_forward(self, features, targets, teacher, teacher_selection):
        replay = is_frontier_replay_batch(features, targets)
        if replay:
            scene = features["scene_tokens"].float()
            history = features["ego_status"].float()
            ego = history.flatten(1) if self.config.full_history_status else history[:, -1]
            poses = targets["trajectory_candidates"]
            prior = None
            labels = targets
        else:
            scene, ego, poses, prior = self.fixed_candidates(features)
            scene, ego = scene.float(), ego.float()
            if targets is None and not teacher_selection:
                output = self.final_selector(poses.float(), scene, ego)
                output["trajectory_candidates"] = poses
                if prior is not None:
                    output["prior_candidates"] = prior
                return output
            if teacher is None:
                raise ValueError("Ghost supervision requires a TeacherAdapter runtime")
            cached = self.config.use_cached_teacher_scene
            labels = teacher.label(features, native=False, ghost_candidates=poses,
                                   native_anchors=targets.get("teacher_trajectories") if targets is not None else None,
                                   scene_tokens=features.get("teacher_scene_tokens") if cached else None,
                                   scene_valid=features.get("teacher_scene_valid") if cached else None)

        poses_f = poses.float()
        if targets is None:
            output = self.final_selector(poses_f, scene, ego)
            output["trajectory_candidates"] = poses
            if prior is not None:
                output["prior_candidates"] = prior
            scores = nav1_selection_scores(labels["student_subscore_logits"])
            chosen = scores.argmax(1)
            output.update(selection_scores=scores, selected_index=chosen,
                          trajectory=poses[torch.arange(len(poses), device=poses.device), chosen])
            return output

        from .frontier_loss import _hard_indices, frontier_losses

        hard_count = self.config.hard_negative_count
        hard_output = hard_index = hard_valid = native_u = None
        if hard_count:
            # Pointwise final_selector has zero cross-candidate attention, so evaluating
            # [deploy_20, hard_K_h] in one call shares memory/ego_emb/z_base identically.
            anchors = labels["teacher_trajectories"]
            native_u = nav1_selection_scores(labels["teacher_subscore_logits"].detach().float())
            hard_index, hard_valid = _hard_indices(anchors, native_u, poses_f, hard_count)
            batch_idx = torch.arange(len(poses_f), device=poses_f.device)[:, None]
            hard_poses = anchors[batch_idx, hard_index].float()
            num_deploy = poses_f.shape[1]
            combined = self.final_selector(torch.cat((poses_f, hard_poses), dim=1), scene, ego)
            deploy_logits = combined["subscore_logits"][:, :num_deploy]
            deploy_scores = combined["selection_scores"][:, :num_deploy]
            chosen = deploy_scores.argmax(dim=1)
            output = {
                "subscore_logits": deploy_logits,
                "selection_scores": deploy_scores,
                "selected_index": chosen,
                "trajectory": poses_f[torch.arange(len(poses_f), device=poses_f.device), chosen],
                "z_2s": combined["z_2s"][:, :num_deploy],
                "z_4s": combined["z_4s"][:, :num_deploy],
                "z_base": combined["z_base"],
            }
            hard_output = {
                "subscore_logits": combined["subscore_logits"][:, num_deploy:],
                "z_4s": combined["z_4s"][:, num_deploy:],
                "z_base": combined["z_base"],
            }
        else:
            output = self.final_selector(poses_f, scene, ego)

        output["trajectory_candidates"] = poses
        if prior is not None:
            output["prior_candidates"] = prior
        output["losses"] = frontier_losses(
            self.final_selector, output, poses, scene, ego, labels, self.config,
            hard_output=hard_output, hard_index=hard_index, hard_valid=hard_valid, native_u=native_u,
        )
        return output

    @torch.no_grad()
    def _frontier_context(self, poses, scene, ego):
        from .frontier_scorer import PDM_COLUMNS

        rollout = self.selector.forward_rollout(poses, scene, ego)
        return rollout["z_2s"], rollout["z_4s"], rollout["subscore_logits"][..., PDM_COLUMNS]

    @torch.no_grad()
    def _frontier_ref_scores(self, anchors, poses, scene_w4s, ego):
        refs = getattr(self, "_train_refs", None) or {}
        frozen_w4s = refs.get("frozen_w4s_ref")
        if frozen_w4s is None:
            raise RuntimeError("Frontier training requires frozen_w4s_ref in _train_refs")
        if next(frozen_w4s.parameters()).device != poses.device:
            frozen_w4s.to(poses.device)
        frozen_w4s.eval()
        _, ref_logits, _, ref_latent = frozen_w4s.score_with_anchors(anchors, poses, scene_w4s, ego)
        return ref_logits, ref_latent

    def _frontier_pdm_forward(self, features, targets):
        from .frontier_scorer import expected_pdms, frontier_pdm_loss

        need_base = float(self.final_selector.consensus_weight.item()) < 1.0
        if targets is None:
            scene, ego, poses, prior = self.fixed_candidates(features)
            poses_f, scene_f, ego_f = poses.float(), scene.float(), ego.float()
            base_logits = self._frontier_context(poses_f, scene_f, ego_f)[2] if need_base else None
            output = self.final_selector(poses_f, scene_f, ego_f, base_logits)
            output["trajectory_candidates"] = poses
            if prior is not None:
                output["prior_candidates"] = prior
            return output

        poses = features["trajectory_candidates"].float()
        scene = features["scene_tokens"].float()
        history = features["ego_status"].float()
        ego = history.flatten(1) if self.config.full_history_status else history[:, -1]
        scene_w4s = features["w4s_scene_tokens"].float()
        anchors = features["native_anchors"].float()
        base_logits = self._frontier_context(poses, scene, ego)[2] if need_base else None
        output = self.final_selector(poses, scene, ego, base_logits)
        output["trajectory_candidates"] = poses
        labels = targets["pdm_subscores"].float()
        pdms = targets["pdms"].float()
        ref_logits, ref_latent = self._frontier_ref_scores(anchors, poses, scene_w4s, ego)
        refs = getattr(self, "_train_refs", None) or {}
        ratios = refs.get("prior_shift_ratios") if self.training else None
        loss, loss_bce, loss_prior, loss_regret, loss_sasc, loss_scene, loss_latent = frontier_pdm_loss(
            output["subscore_logits"], labels, pdms, ref_logits,
            wm_latent=output["wm_latent"],
            ref_latent=ref_latent,
            scene_aligned=output["scene_aligned"],
            target_scene=scene_w4s,
            aux_pdms_logits=output.get("aux_logits"),
            is_oos=features.get("is_oos"),
            prior_shift_ratios=ratios,
            prior_weight=self.config.frontier_prior_weight,
            regret_weight=self.config.frontier_regret_weight,
            regret_temperature=self.config.frontier_regret_temperature,
            safe_scene_weight=self.config.frontier_safe_scene_weight,
            sasc_weight=self.config.frontier_sasc_weight,
            distill_weight=self.config.frontier_distill_weight,
        )
        with torch.no_grad():
            rows = torch.arange(len(poses), device=poses.device)
            chosen = output["selected_index"]
            wm_idx = expected_pdms(output["wm_logits"]).argmax(dim=1)
            losses = {
                "loss": loss,
                "loss_bce": loss_bce,
                "loss_prior": loss_prior,
                "loss_regret": loss_regret,
                "loss_sasc": loss_sasc,
                "loss_scene": loss_scene,
                "loss_latent": loss_latent,
                "selected_pdms": pdms[rows, chosen].mean(),
                "wm_pdms": pdms[rows, wm_idx].mean(),
                "oracle_pdms": pdms.amax(dim=1).mean(),
            }
            if "baseline_index" in targets:
                losses["crzr_pdms"] = pdms[rows, targets["baseline_index"].long()].mean()
        output["losses"] = losses
        return output

    def forward(self, features, targets=None, teacher=None, teacher_selection=False):
        cfg = self.config
        if cfg.supervision_mode == "frontier_pdm":
            return self._frontier_pdm_forward(features, targets)
        if cfg.freeze_proposal_frontend:
            return self._frontier_forward(features, targets, teacher, teacher_selection)
        if hasattr(self, "prior_selector"):
            if targets is not None:
                from .pdm_selector import pdm_pool_loss
                return pdm_pool_loss(self.selector, features, targets, cfg, source_selector=self.prior_selector,
                                     eval_source=not self.training)
            scene, ego, poses, prior = self.fixed_candidates(features)
            with torch.autocast(device_type=scene.device.type, dtype=torch.float16, enabled=scene.is_cuda):
                output = self.selector(poses, scene, ego)
            if teacher_selection:
                scores = nav1_selection_scores(teacher.score_external_candidates(features, poses))
                chosen = scores.argmax(1)
                output.update(selection_scores=scores, selected_index=chosen,
                              trajectory=poses[torch.arange(len(poses), device=poses.device), chosen])
            return dict(output, trajectory_candidates=poses, prior_candidates=prior)
        crzr = cfg.architecture_mode == "crzr"
        online_student = cfg.score_student_online(self.training)
        if crzr and targets is not None and self.training and not online_student and (
            cfg.latent_distill_weight > 0 or cfg.rank_loss_weight > 0
        ):
            raise ValueError("CRZR latent distillation and ranking require online student scores during training")
        scene, ego = self.scene_inputs(features)
        poses, modes, overlap, prior, prior_rollout = self.generate_candidates(features, scene, ego, targets is not None)
        if cfg.selector_type == "drivor_quality":
            output = self.selector(poses, scene, ego)
        else:
            logits = self.anchor_selector(modes + self.decoder.context(poses[..., :2].detach(), scene, features)).squeeze(-1)
            chosen = logits.argmax(1)
            output = {"selection_scores": logits, "selected_index": chosen,
                      "trajectory": poses[torch.arange(len(poses), device=poses.device), chosen]}
        output["trajectory_candidates"] = poses
        if crzr:
            output["prior_candidates"] = prior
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
            if cfg.use_cached_teacher_scene and "teacher_scene_tokens" in features:
                groups.update(scene_tokens=features["teacher_scene_tokens"],
                              scene_valid=features["teacher_scene_valid"])
            if crzr and online_student and cfg.latent_distill_weight > 0:
                groups["return_latent"] = True
            live_labels = teacher.label(features, native=cfg.online_native_labels,
                                        candidates=poses.detach() if online_student else None, **groups)
            labels = {**targets, **live_labels}
        gt = targets["trajectory"].float()
        with torch.autocast(poses.device.type, enabled=False):
            if cfg.supervision_mode == "gt_only":
                positives, weights = gt[:, None], gt.new_ones(len(gt), 1)
            elif cfg.supervision_mode == "offline_pdm":
                valid = targets["refined_trajectories_valid"].bool()
                if crzr:
                    valid = valid & (valid.cumsum(1) < cfg.num_modes)
                positives = torch.cat((gt[:, None], torch.where(valid[..., None, None], targets["refined_trajectories"], gt[:, None])), 1)
                share = valid.float() * (1-cfg.gt_majority_mass) / valid.sum(1, keepdim=True).clamp_min(1)
                weights = torch.cat((1-share.sum(1, keepdim=True), share), 1)
            else:
                positives, weights = teacher_positive_bank(gt, labels, cfg, features["ego_status"][:, -1, 3:5])
            gt_index = None
            if not crzr:
                fixed_xy = self.decoder.prior.integrate_xy(self.decoder.prior.mode_bank)
                gt_index = gt_anchor_indices(fixed_xy, gt)
            rec, drift, info, gt_index = matched_trajectory_loss(
                poses.float(), positives, weights, prior=prior, gt_idx=gt_index, relaxed_wta_eps=cfg.relaxed_wta_eps,
                rec_weight=cfg.rec_weight, drift_weight=cfg.drift_weight, temperatures=cfg.temperatures)
            consistency = overlap.float() * cfg.consistency_weight
            total = rec + drift + consistency
            losses = {"loss_rec": rec.detach(), "loss_drift": drift.detach(), "loss_consistency": consistency.detach(),
                      "support_count": (weights[:, 1:] > 0).sum(1).float().mean(),
                      "gt_only_fraction": (weights[:, 0] == 1).float().mean(), "raw_drift": info["raw"]}
            if crzr:
                losses.update(loss_rec_cover=info["loss_rec_cover"], loss_rec_unmatched=info["loss_rec_unmatched"])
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
                if cfg.latent_distill_weight:
                    prior_latent = self.selector.loss_on_teacher_latents(prior_rollout["z_4s"], live_labels["prior_teacher_latent"])
                    final_latent = self.selector.loss_on_teacher_latents(output["z_4s"], live_labels["student_teacher_latent"])
                    latent = (prior_latent + final_latent) / 2
                    total = total + cfg.latent_distill_weight * latent
                    losses["loss_latent_distill"] = latent.detach()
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
            if not crzr or online_student:
                losses["loss_quality"] = quality.detach()
        if crzr and cfg.use_future_emb_loss:
            if "future_emb_2s" not in targets or "future_emb_valid" not in targets:
                raise ValueError("CRZR +2s future supervision requires cached future_emb_2s and future_emb_valid targets")
            future = self.selector.loss_on_gt_future(gt, scene, ego, targets["future_emb_2s"], targets["future_emb_valid"])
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
        total_key = "loss_offline" if crzr and not online_student else "loss"
        output["losses"] = {total_key: total, **losses}
        return output
