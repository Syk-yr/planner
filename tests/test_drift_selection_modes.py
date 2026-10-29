"""Classification labels must follow the configured trajectory source."""
import pytest
import torch

from navsim.agents.drift.drift_config import DriftConfig
from navsim.agents.drift.drift_modules.drift_head import ModeDecoder23, SegModeDecoder23
from navsim.agents.drift.drift_modules.drift_blocks import xycs_to_xyh


@pytest.mark.parametrize("seg", [False, True])
@pytest.mark.parametrize("source", ["anchor", "prediction"])
def test_selection_labels_match_configured_source(seg, source):
    config = DriftConfig(is_seg_decoder=seg, hidden_dim=24, num_heads=4, decoder_depth=1,
                         num_modes=4, image_pretrained=False, drift_weight=0,
                         selection_label_source=source)
    head = (SegModeDecoder23 if seg else ModeDecoder23)(config)
    modes = head._expand_mode_bank(1)
    gt = modes[:, 0].clone()
    pred = modes.flip(1).clone().requires_grad_()
    features = torch.randn(1, 4, 24, requires_grad=True)
    target = head._subsample(xycs_to_xyh(head._postprocess_prediction(gt)))
    out = head._train_outputs(modes, pred, gt, mode_features=features, target_poses=target)
    assert out["selection_anchor_oracle_agreement"].item() == 0
    assert out["selection_label_oracle_agreement"].item() == (1.0 if source == "prediction" else 0.0)
    assert out["trajectory"].shape == (1, 8, 3)
    out["loss"].backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.selection_head.parameters())


def test_invalid_selection_label_source():
    with pytest.raises(ValueError, match="selection_label_source"):
        DriftConfig(selection_label_source="invalid")
