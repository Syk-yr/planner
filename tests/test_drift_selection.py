"""DiffusionDrive-compatible mode selection loss and classifier checks."""
import math
import unittest
from types import SimpleNamespace

import torch

from navsim.agents.drift.drift_selection import TrajectorySelectionHead, trajectory_selection_loss
from navsim.agents.diffusiondrive.modules.multimodal_loss import LossComputer


class DriftSelectionTests(unittest.TestCase):
    def test_branch_matches_original_forward_and_feature_gradient(self):
        from navsim.agents.diffusiondrive.transfuser_model_v2 import DiffMotionPlanningRefinementModule

        original = DiffMotionPlanningRefinementModule(embed_dims=16)
        head = TrajectorySelectionHead(16)
        head.branch.load_state_dict(original.plan_cls_branch.state_dict(), strict=True)
        features = torch.randn(2, 20, 16, requires_grad=True)
        logits = head(features)
        _, expected_logits = original(features)
        torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)
        gradient, = torch.autograd.grad(logits.sum(), features, retain_graph=True)
        expected_gradient, = torch.autograd.grad(expected_logits.sum(), features)
        torch.testing.assert_close(gradient, expected_gradient, rtol=0, atol=0)

    def test_matches_original_loss_and_gradient(self):
        generator = torch.Generator().manual_seed(3407)
        anchors = torch.randn(3, 20, 8, 2, generator=generator, requires_grad=True)
        gt = torch.randn(3, 8, 3, generator=generator, requires_grad=True)
        logits = torch.randn(3, 20, generator=generator, requires_grad=True)
        loss, index = trajectory_selection_loss(logits, anchors, gt)
        expected_idx = (anchors.detach() - gt.detach()[:, None, :, :2]).norm(dim=-1).mean(-1).argmin(1)
        torch.testing.assert_close(index, expected_idx)
        original = LossComputer(SimpleNamespace(trajectory_cls_weight=1., trajectory_reg_weight=0.))
        original_loss = original(torch.zeros(3, 20, 8, 3), logits, {'trajectory': gt}, anchors)
        torch.testing.assert_close(loss, original_loss)
        grad, anchor_grad, gt_grad = torch.autograd.grad(loss, (logits, anchors, gt),
                                                         retain_graph=True, allow_unused=True)
        assert anchor_grad is None and gt_grad is None
        expected_grad, = torch.autograd.grad(original_loss, logits)
        torch.testing.assert_close(grad, expected_grad)
        assert torch.isfinite(grad).all() and (grad != 0).all()
        assert anchors.grad is None and gt.grad is None

    def test_classification_branch_and_fixed_anchor_labels(self):
        head = TrajectorySelectionHead(16)
        assert abs(head.branch[-1].bias.item() - math.log(.01/.99)) < 1e-6
        assert [type(layer).__name__ for layer in head.branch] == [
            'Linear', 'ReLU', 'LayerNorm', 'Linear', 'ReLU', 'LayerNorm', 'Linear']
        features = torch.randn(2, 4, 16, requires_grad=True)
        anchors = torch.full((2, 4, 8, 2), 10.)
        anchors[0, 3] = 0.
        anchors[1, 1] = 0.
        gt = torch.zeros(2, 8, 3)
        logits = head(features)
        loss, index = trajectory_selection_loss(logits, anchors, gt)
        assert index.tolist() == [3, 1]
        loss.backward()
        assert features.grad is not None and torch.isfinite(features.grad).all()
        assert (features.grad.flatten(2).norm(dim=-1) > 0).all()
        with self.assertRaises(ValueError):
            trajectory_selection_loss(logits, anchors, torch.full_like(gt, float('nan')))
        with self.assertRaises(ValueError):
            trajectory_selection_loss(logits, anchors[:, :2], gt)


if __name__ == '__main__':
    unittest.main()
