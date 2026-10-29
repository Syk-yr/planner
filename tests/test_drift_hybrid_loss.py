"""All-mode hybrid regression independent of optional HDP source."""
import unittest
import torch
from navsim.agents.drift.drift_loss import detached_integral, ego_planning_hybrid_loss
from navsim.agents.drift.drift_matched_loss import matched_trajectory_loss


class HybridLossTests(unittest.TestCase):
    def test_matching_and_all_mode_gradient(self):
        batch, modes, steps = 2, 4, 40
        mean, std = torch.zeros(4), torch.tensor([.5, .5, 1., 1.])
        gt = torch.zeros(batch, steps, 4)
        gt[..., 2] = 1.
        refine = gt.clone()
        refine[..., 0] = .2
        positives = torch.stack([gt, refine, torch.full_like(gt, float('nan'))], dim=1)
        pred = refine[:, None].expand(-1, modes, -1, -1).clone()
        pred[..., 0] += .02
        pred[:, 2, :, 0] = .12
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

    def test_gt_weight_one_reproduces_previous_loss_and_gradient(self):
        torch.manual_seed(2)
        pred = torch.randn(2, 20, 40, 4, requires_grad=True)
        gt = torch.randn(2, 40, 3)
        idx = torch.tensor([3, 7])
        mean, std = torch.zeros(4), torch.tensor([.5, .5, 1., 1.])
        chosen = pred[torch.arange(2), idx]
        old = (detached_integral((chosen * std + mean)[..., :2], 10) - gt[..., :2]).square().sum(-1).mean()
        new = ego_planning_hybrid_loss(pred, gt[:, None].expand(-1, 20, -1, -1), mean, std, gt_idx=idx, gt_weight=1.)
        a, = torch.autograd.grad(old, pred, retain_graph=True)
        b, = torch.autograd.grad(new, pred)
        torch.testing.assert_close(old, new)
        torch.testing.assert_close(a, b)


if __name__ == '__main__':
    unittest.main()
