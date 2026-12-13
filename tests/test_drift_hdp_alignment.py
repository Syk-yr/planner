"""Generator/prior/hybrid parity; the corrected rec objective is intentionally different."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch

root = Path(os.environ.get('HDP_SOURCE_ROOT', Path(__file__).resolve().parents[1]/'HDP-nuplan'))
if not (root/'hdp_nuplan').is_dir():
    raise unittest.SkipTest('Optional nuPlan reference absent; set HDP_SOURCE_ROOT to run source parity')
sys.path.insert(0, str(root))
from hdp_nuplan.model.module.drift_decoder2 import ModeDecoder23 as HDPMode, SegModeDecoder23 as HDPSeg
from hdp_nuplan.utils.normalizer import StateNormalizer
from hdp_nuplan.utils.traj_kinematics import detached_integral as original_integral
import hdp_nuplan.model.drift_utils.matched_loss as original_matched
from navsim.agents.drift.drift_config import DriftConfig
from navsim.agents.drift.drift_modules.drift_head import ModeDecoder23, SegModeDecoder23
from navsim.agents.drift.drift_loss import detached_integral, ego_planning_hybrid_loss, matched_trajectory_loss


def corrected_reference():
    """Fix only the known return-shape defect in the test's reference namespace."""
    code = Path(original_matched.__file__).read_text(encoding='utf-8')
    old = 'return loss_rec, loss_drift, info, assignment[:, 0]'
    if code.count(old) == 0 and code.count('return loss_rec, loss_drift, info, assignment') == 2:
        return original_matched.matched_trajectory_loss
    assert code.count(old) == 2, 'Reference changed; review the parity fixture'
    scope = dict(original_matched.__dict__)
    exec(compile(code.replace(old, 'return loss_rec, loss_drift, info, assignment'),
                 original_matched.__file__, 'exec'), scope)
    return scope['matched_trajectory_loss']


class HDPAlignmentTests(unittest.TestCase):
    def test_both_generators_match_source_forward_and_probe_gradients(self):
        for segmented, src_cls, dst_cls in ((False, HDPMode, ModeDecoder23), (True, HDPSeg, SegModeDecoder23)):
            for refined in (False, True):
                with self.subTest(segmented=segmented, refined=refined):
                    torch.manual_seed(3407)
                    cfg = DriftConfig(image_pretrained=False, is_seg_decoder=segmented)
                    normalizer = StateNormalizer(cfg.state_mean, cfg.state_std)
                    args = dict(vars(cfg), state_normalizer=normalizer, observation_normalizer=None,
                                agent_num=32, static_objects_num=5, lane_num=70, is_mode_decoder=True,
                                residual_drift_loss=False, mode_refine_tau=.2, mode_uniform_weight=.1)
                    source, dest = src_cls(SimpleNamespace(**args)).train(), dst_cls(cfg).train()
                    dest.drift_net.load_state_dict(source.drift_net.state_dict(), strict=True)
                    torch.testing.assert_close(dest.mode_bank, source.mode_bank_full, rtol=0, atol=0)
                    torch.testing.assert_close(dest.mode_bank_std, source.mode_bank_std_full, rtol=0, atol=0)
                    scene = torch.randn(2, 31, 192, requires_grad=True)
                    route = torch.randn(2, 25, 20, 4)
                    gt = source.mode_bank_full[3:5].clone()
                    anchors = dest.mode_bank[None].expand(2,-1,-1,-1)
                    torch.manual_seed(101)
                    source_prior, _, sigma = source._sample_anchor_gaussian_prior(anchors)
                    torch.manual_seed(101)
                    prior = dest._sample_anchor_gaussian_prior(anchors)
                    torch.testing.assert_close(prior, source_prior, rtol=0, atol=0)
                    torch.manual_seed(102)
                    source_bridge, _ = source._build_bridge_prior(source_prior, gt, sigma)
                    torch.manual_seed(102)
                    torch.testing.assert_close(dest._build_bridge_prior(prior, gt), source_bridge, rtol=0, atol=0)
                    positives = torch.stack([gt, source.mode_bank_full[8:10], torch.full_like(gt, float('nan'))], dim=1)
                    valid = torch.tensor([[True, True, False], [True, False, False]])
                    inputs = {'ego_current_state': torch.zeros(2, 10), 'route_lanes': route, 'sampled_trajectories': gt}
                    if refined:
                        inputs.update(refined_trajectories_norm=positives[:,1:], refined_valid_mask=valid[:,1:])
                    torch.manual_seed(190)
                    with patch.object(original_matched, 'matched_trajectory_loss', corrected_reference()):
                        expected = source({'encoding': scene}, inputs)
                    torch.manual_seed(190)
                    actual = dest(scene, route, gt, positives if refined else None, valid if refined else None)
                    torch.testing.assert_close(actual['prediction_all'], source._postprocess_prediction(expected['prediction_all']), rtol=2e-5, atol=2e-5)
                    winner_pred = actual['prediction_for_hybrid'][torch.arange(len(gt)), actual['matched_gt_idx']]
                    torch.testing.assert_close(winner_pred, expected['prediction'], rtol=2e-5, atol=2e-5)
                    torch.testing.assert_close(actual['matched_gt_idx'], expected['matched_gt_idx'])
                    torch.testing.assert_close(actual['loss_consistency'], expected['loss_consistency'])
                    physical_gt = source._postprocess_prediction(gt)
                    inv = normalizer.inverse(expected['prediction'])
                    expected_hybrid = (original_integral(inv[...,:2], 10)-physical_gt[...,:2]).square().sum(-1).mean()
                    hybrid_targets = physical_gt[:, None, :, :3].expand(-1, actual['prediction_for_hybrid'].shape[1], -1, -1)
                    hybrid = ego_planning_hybrid_loss(
                        actual['prediction_for_hybrid'], hybrid_targets, dest.state_mean, dest.state_std,
                        gt_idx=actual['matched_gt_idx'], gt_weight=1.)
                    torch.testing.assert_close(hybrid, expected_hybrid, rtol=2e-5, atol=2e-5)
                    # Compare identical probes, not intentionally changed training losses.
                    probe = torch.randn_like(actual['prediction_all'])
                    expected_physical = source._postprocess_prediction(expected['prediction_all'])
                    ((expected_physical * probe).mean() + .01 * expected_hybrid).backward()
                    expected_scene = scene.grad.clone()
                    scene.grad = None
                    ((actual['prediction_all'] * probe).mean() + .01 * hybrid).backward()
                    torch.testing.assert_close(scene.grad, expected_scene, rtol=1e-3, atol=2e-5)
                    parameters = dict(source.drift_net.named_parameters())
                    for name, p in dest.drift_net.named_parameters():
                        self.assertIsNotNone(p.grad, name)
                        self.assertTrue(torch.isfinite(p.grad).all(), name)
                        torch.testing.assert_close(p.grad, parameters[name].grad, rtol=1e-3, atol=2e-5, msg=name)
                    self.assertEqual(actual['loss_consistency'].item() == 0, not segmented)
                    dest.eval()
                    with torch.no_grad():
                        a, b = dest(scene, route), dest(scene, route, gt*1000)
                    torch.testing.assert_close(a['trajectory_candidates'], b['trajectory_candidates'], rtol=0, atol=0)
                    self.assertEqual(a['trajectory_candidates'].shape, (2,20,8,3))
                    self.assertNotIn('mode_logits', a)

    def test_hybrid_all_mode_matching_and_late_gradient(self):
        batch, modes, steps = 2, 4, 40
        mean, std = torch.zeros(4), torch.tensor([.5, .5, 1., 1.])
        gt = torch.zeros(batch, steps, 4)
        gt[..., 2] = 1.
        refine = gt.clone()
        refine[..., 0] = .2
        positives = torch.stack([gt, refine, torch.full_like(gt, float('nan'))], dim=1)
        pred = refine[:, None].expand(-1, modes, -1, -1).clone()
        pred[..., 0] += .02
        pred[:, 2, :, 0] = .12  # Closest to GT but closer still to refine: GT winner is forced to GT.
        pred.requires_grad_()
        weights = torch.tensor([[.6, .4, 0.], [1., 0., 0.]])
        metric = lambda x, y: (x - y).abs().mean((-1, -2))
        _, _, info, idx = matched_trajectory_loss(pred, positives, weights, metric, drift_weight=0.)
        nearest = info['matched_positive_idx']
        torch.testing.assert_close(idx, torch.tensor([2, 2]))
        self.assertTrue((nearest[torch.arange(batch), idx] == 0).all())
        self.assertTrue((nearest[0, [0, 1, 3]] == 1).all())
        self.assertTrue((nearest[1] == 0).all())
        poses = torch.zeros(batch, 3, steps, 3)
        poses[:, 1, :, 0] = torch.arange(1, steps + 1) * .1
        poses[:, 2] = float('nan')
        targets = poses.gather(1, nearest[..., None, None].expand(-1, -1, steps, 3))
        loss = ego_planning_hybrid_loss(pred, targets, mean, std, gt_idx=idx)
        grad, = torch.autograd.grad(loss, pred)
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(grad).all())
        self.assertTrue((grad.flatten(2).norm(dim=-1) > 0).all())
        self.assertTrue((grad[..., -10:, :2].flatten(2).norm(dim=-1) > 0).all())

    def test_hybrid_gradient_window(self):
        x=torch.randn(2,25,2,dtype=torch.float64,requires_grad=True)
        torch.testing.assert_close(detached_integral(x,10),original_integral(x,10),rtol=0,atol=0)
        detached_integral(x,10)[:,-1].sum().backward()
        self.assertEqual(x.grad[:,:15].abs().sum().item(),0)
        torch.testing.assert_close(x.grad[:,15:],torch.ones_like(x.grad[:,15:]),rtol=0,atol=0)

    def test_optional_conflict_projection(self):
        from navsim.agents.drift import drift_loss
        if not hasattr(drift_loss, "project_drift_conflicts"):
            self.skipTest("This drift_loss version has no conflict projection")
        gradient=torch.tensor([[[1.,2.,0.]]])
        projected=drift_loss.project_drift_conflicts(-gradient,gradient,torch.zeros_like(gradient,dtype=torch.bool))
        self.assertGreaterEqual((projected*gradient).sum().item(),-1e-6)


if __name__ == '__main__': unittest.main()
