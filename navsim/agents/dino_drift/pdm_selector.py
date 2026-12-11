"""Four PDM heads and group ranking on frozen CRZR proposals."""
import torch
from torch.nn import functional as F

from .selector import nav1_selection_scores


def pdm_pool_loss(selector, features, targets, config, *, source_selector=None, eval_source=True):
    scene = features["scene_tokens"].float()
    history = features["ego_status"].float()
    ego = history.flatten(1) if config.full_history_status else history[:, -1]
    poses = targets["trajectory_candidates"]
    final = selector.forward_rollout(poses, scene, ego)
    logits = final["subscore_logits"].float()
    labels = targets["pdm_subscores"].float()
    scores = targets["pdms"].float()
    if labels.shape != logits.shape or scores.shape != logits.shape[:2]:
        raise ValueError("PDM labels must align with the complete group of final candidates")

    # Cache and teacher order: NC, DAC, DDC, TTC, EP, Comfort.
    safety = labels[..., [0, 1, 3]]
    errors = F.binary_cross_entropy_with_logits(logits[..., [0, 1, 3]], safety, reduction="none")
    weights = 1. + (config.pdm_failure_weight - 1.) * (1. - safety)
    safety_loss = (weights * errors).sum((0, 1)) / weights.sum((0, 1))
    valid = (safety[..., 0] * safety[..., 1]) > 0
    ep_error = F.binary_cross_entropy_with_logits(logits[..., 4], labels[..., 4], reduction="none")
    ep_loss = (ep_error * valid).sum() / valid.sum().clamp_min(1)
    total = config.quality_weight * (safety_loss.sum() + ep_loss)
    losses = dict(loss_nc=safety_loss[0], loss_dac=safety_loss[1], loss_ttc=safety_loss[2], loss_ep=ep_loss)

    if config.rank_loss_weight:
        # Comfort contributes to deployment utility. Its direct head target remains the teacher.
        rank_logits = torch.cat((logits[..., :5], logits[..., 5:].detach()), -1)
        temp = config.rank_temperature
        log_q = F.log_softmax(nav1_selection_scores(rank_logits) / temp, dim=1)
        log_p = F.log_softmax(scores.clamp_min(1e-8).log() / temp, dim=1)
        informative = scores.amax(1) > scores.amin(1)
        kl = F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(1)
        rank = (kl * informative).sum() * temp**2 / informative.sum().clamp_min(1)
        total = total + config.rank_loss_weight * rank
        losses["loss_rank_pdm"] = rank
    prior_out = None
    if source_selector is not None and (eval_source or config.pdm_prior_anchor_weight):
        with torch.no_grad():
            prior_out = source_selector(poses, scene, ego)
    if prior_out is not None and config.pdm_prior_anchor_weight:
        prior_safety = prior_out["subscore_logits"].float()[..., [0, 1, 3]].sigmoid()
        anchor = F.binary_cross_entropy_with_logits(logits[..., [0, 1, 3]], prior_safety, reduction="none").sum(-1).mean()
        total = total + config.pdm_prior_anchor_weight * anchor
        losses["loss_prior_anchor"] = anchor
    if config.pdm_aux_weight:
        aux = F.binary_cross_entropy_with_logits(logits[..., [2, 5]], targets["teacher_aux_prob"].float())
        total = total + config.pdm_aux_weight * aux
        losses["loss_teacher_aux"] = aux
    if config.latent_distill_weight:
        prior = selector.forward_rollout(targets["prior_candidates"], scene, ego)
        latent = .5 * (selector.loss_on_teacher_latents(prior["z_4s"], targets["prior_teacher_latent"])
                       + selector.loss_on_teacher_latents(final["z_4s"], targets["student_teacher_latent"]))
        total = total + config.latent_distill_weight * latent
        losses["loss_latent_distill"] = latent
    if config.use_future_emb_loss:
        future = selector.loss_on_gt_future(targets["trajectory"], scene, ego, targets["future_emb_2s"],
                                            targets["future_emb_valid"])
        total = total + config.future_loss_weight * future
        losses["loss_future_2s"] = future

    with torch.no_grad():
        batch = torch.arange(len(poses), device=poses.device)
        chosen = final["selected_index"]
        selected = scores[batch, chosen]
        oracle = scores.amax(1)
        chosen_labels = labels[batch, chosen]
        failed = safety == 0
        false_pass = failed & (logits[..., [0, 1, 3]].sigmoid() > .9)
        final["pdm_failure_counts"] = torch.stack((false_pass.sum((0, 1)), failed.sum((0, 1))))
        losses.update(selected_pdms=selected.mean(), oracle_pdms=oracle.mean(),
                      oracle_regret=(oracle - selected).mean(), candidate_mean_pdms=scores.mean(),
                      avoidable_zero_rate=((selected == 0) & (oracle > 0)).float().mean(),
                      all_zero_rate=(oracle == 0).float().mean(), selected_ep=chosen_labels[:, 4].mean(),
                      selected_nc0=(chosen_labels[:, 0] == 0).float().mean(),
                      selected_dac0=(chosen_labels[:, 1] == 0).float().mean(),
                      selected_ttc0=(chosen_labels[:, 3] == 0).float().mean(),
                      selected_ade=(final["trajectory"][..., :2] - targets["trajectory"][..., :2]).norm(dim=-1).mean())
        if eval_source and prior_out is not None:
            source_index = prior_out["selected_index"]
            source_selected = scores[batch, source_index]
            losses.update(
                source_selected_pdms=source_selected.mean(),
                selected_pdms_gain=(selected - source_selected).mean(),
                source_avoidable_zero_rate=((source_selected == 0) & (oracle > 0)).float().mean(),
            )
    final["losses"] = {"loss": total, **{name: value.detach() for name, value in losses.items()}}
    final["trajectory_candidates"] = poses
    return final
