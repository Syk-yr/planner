"""Select uses fixed Drift anchors with the original DiffusionDrive objective."""
import pytest
import torch

from navsim.agents.drift.drift_config import DriftConfig
from navsim.agents.drift.drift_modules.drift_head import ModeDecoder23, SegModeDecoder23
from navsim.agents.drift.drift_modules.drift_blocks import xycs_to_xyh
from navsim.agents.diffusiondrive.modules.multimodal_loss import LossComputer
from types import SimpleNamespace


@pytest.mark.parametrize("seg", [False, True])
def test_fixed_anchor_labels_and_original_weighted_loss(seg):
    config = DriftConfig(is_seg_decoder=seg, hidden_dim=24, num_heads=4, decoder_depth=1,
                         num_modes=4, image_pretrained=False, drift_weight=0,
                         selection_label_source="anchor")
    head = (SegModeDecoder23 if seg else ModeDecoder23)(config)
    modes = head._expand_mode_bank(1)
    gt = modes[:, 0].clone()
    pred = modes.flip(1).clone().requires_grad_()
    features = torch.randn(1, 4, 24, requires_grad=True)
    target = head._subsample(xycs_to_xyh(head._postprocess_prediction(gt)))
    out = head._train_outputs(modes, pred, gt, mode_features=features, target_poses=target)
    assert out["selection_anchor_oracle_agreement"].item() == 0
    assert out["selection_label_oracle_agreement"].item() == 0
    anchors = head._subsample(xycs_to_xyh(head._postprocess_prediction(modes)))[..., :2]
    original = LossComputer(SimpleNamespace(trajectory_cls_weight=config.trajectory_cls_weight,
                                           trajectory_reg_weight=0.0))
    expected_cls = config.trajectory_weight * original(
        out["trajectory_candidates"], out["mode_logits"], {"trajectory": target}, anchors)
    torch.testing.assert_close(out["loss_selection_cls"], expected_cls.detach())
    generation_loss = head._compute_train_loss(modes, pred, gt)["loss"]
    torch.testing.assert_close(out["loss"], generation_loss + expected_cls)
    assert out["trajectory"].shape == (1, 8, 3)
    selected = out["mode_logits"].argmax(1)
    torch.testing.assert_close(out["trajectory"], out["trajectory_candidates"][torch.arange(1), selected])
    out["loss"].backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.selection_head.parameters())


@pytest.mark.parametrize("source", ["prediction", "invalid"])
def test_rejects_non_anchor_selection_labels(source):
    with pytest.raises(ValueError, match="selection_label_source"):
        DriftConfig(selection_label_source=source)
