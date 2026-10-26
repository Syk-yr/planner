"""Analytical rec gradients, padding invariance and all-mode drift conflicts."""
import unittest
import torch

from navsim.agents.drift.drift_matched_loss import matched_trajectory_loss


def metric(x, y):
    return (x - y).abs().mean((-1, -2))


class SupportRecTests(unittest.TestCase):
    def test_gt_winner_and_every_mode_have_expected_gradients(self):
        gt = torch.zeros(1, 40, 4)
        ref = gt + 2
        pred = torch.stack([gt+.1, ref+.1, gt+4, gt+5], 1).requires_grad_()
        labels = torch.stack([gt, ref], 1).requires_grad_()
        rec, drift, info, winner = matched_trajectory_loss(
            pred, labels, torch.tensor([[.6, .4]]), metric, drift_weight=0.)
        self.assertAlmostEqual(rec.item(), .95*.1 + .05*(.1+.1+2+3)/4, places=6)
        self.assertEqual(winner.tolist(), [0])
        self.assertEqual(drift.item(), 0)
        self.assertEqual(info['rec_supervised_mode_fraction'].item(), 1)
        rec.backward()
        for mode, mass in enumerate((.95+.05/4, .05/4, .05/4, .05/4)):
            torch.testing.assert_close(pred.grad[:, mode], torch.full_like(gt, mass/160))
        self.assertIsNone(labels.grad)

    def test_unused_refine_is_not_forced_and_padding_is_inert(self):
        pred = torch.tensor([.1, .3, .5]).view(1, 3, 1, 1).requires_grad_()
        gt = torch.zeros(1, 1, 1, 1)
        only = matched_trajectory_loss(pred, gt, torch.ones(1, 1), metric, drift_weight=0.)
        far = torch.cat([gt, gt+20, gt+30, gt+40], 1)  # more labels than modes is valid
        with_refine = matched_trajectory_loss(pred, far, torch.tensor([[.6, .2, .1, .1]]), metric, drift_weight=0.)
        torch.testing.assert_close(only[0], with_refine[0])
        self.assertEqual(with_refine[2]['rec_refine_mode_fraction'].item(), 0)
        baseline = matched_trajectory_loss(pred, gt, torch.ones(1, 1), metric)
        padded = matched_trajectory_loss(pred, torch.cat([gt, gt+float('nan')], 1),
                                         torch.tensor([[1., 0.]]), metric)
        for index in (0, 1):
            torch.testing.assert_close(baseline[index], padded[index])
        duplicate = matched_trajectory_loss(pred, torch.cat([gt, gt], 1), torch.tensor([[.6, .4]]), metric, drift_weight=0.)
        torch.testing.assert_close(only[0], duplicate[0])

    def test_far_modes_keep_uniform_rec_gradient(self):
        pred = torch.tensor([.1, 10., 1e6]).view(1, 3, 1, 1).requires_grad_()
        rec, _, _, _ = matched_trajectory_loss(pred, torch.zeros(1, 1, 1, 1), torch.ones(1, 1), metric, drift_weight=0.)
        gradient, = torch.autograd.grad(rec, pred)
        torch.testing.assert_close(gradient[0, 1:], torch.full_like(gradient[0, 1:], .05/3))

    def test_nonfinite_valid_labels_fail_instead_of_becoming_padding(self):
        from navsim.agents.drift.drift_modules.drift_head import ModeDecoder23
        from navsim.agents.drift.drift_config import DriftConfig
        head = ModeDecoder23(DriftConfig(hidden_dim=24, num_heads=4, decoder_depth=1, num_modes=4))
        gt = torch.zeros(1, 40, 4)
        with self.assertRaisesRegex(ValueError, 'Non-finite valid'):
            head._drift_positive_bank(gt, torch.full((1, 1, 40, 4), float('nan')), torch.ones(1, 1, dtype=torch.bool))

    def test_projection_protects_all_rec_modes_and_exact_coordinates(self):
        torch.manual_seed(72)
        pred = torch.randn(2, 6, 4, 4).requires_grad_()
        labels = torch.randn(2, 3, 4, 4)
        weights = torch.tensor([[.6, .4, 0.], [1., 0., 0.]])
        rec, drift, _, _ = matched_trajectory_loss(pred, labels, weights, metric)
        rg, = torch.autograd.grad(rec, pred, retain_graph=True)
        dg, = torch.autograd.grad(drift, pred)
        self.assertTrue(torch.isfinite(dg).all())
        self.assertTrue(((rg * dg).sum((-1, -2)) >= -1e-8).all())
        self.assertTrue((rg.abs().sum((-1, -2)) > 0).all())
        exact = torch.zeros(1, 3, 4, 4, requires_grad=True)
        rec, drift, _, _ = matched_trajectory_loss(exact, torch.zeros(1, 1, 4, 4), torch.ones(1, 1), metric)
        gradient, = torch.autograd.grad(rec+drift, exact)
        torch.testing.assert_close(gradient, torch.zeros_like(gradient))


if __name__ == '__main__':
    unittest.main()
