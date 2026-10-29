"""DiffusionDrive-compatible classification of Drift trajectory modes."""
import torch
from torch import nn

from navsim.agents.diffusiondrive.modules.blocks import bias_init_with_prob, linear_relu_ln
from navsim.agents.diffusiondrive.modules.multimodal_loss import py_sigmoid_focal_loss


class TrajectorySelectionHead(nn.Module):
    """Apply the original DiffusionDrive mode-classification branch to [B,M,H]."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.branch = nn.Sequential(
            *linear_relu_ln(hidden_dim, 1, 2),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.constant_(self.branch[-1].bias, bias_init_with_prob(0.01))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != self.branch[0].in_features:
            raise ValueError("Selection features must be [B,M,H] with configured H")
        logits = self.branch(features).squeeze(-1)
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite trajectory-selection logits")
        return logits


def trajectory_selection_loss(logits: torch.Tensor, anchors_xy: torch.Tensor,
                              target_poses: torch.Tensor):
    """Original focal mean and GT-nearest fixed-anchor indices [B].

    anchors_xy [B,M,T,2] are the fixed, unperturbed planning anchors, in
    metres; target_poses [B,T,3] are ego-frame GT poses. The caller applies
    trajectory_cls_weight and the outer trajectory_weight as in DiffusionDrive.
    Labels are detached and derived from mean pointwise XY L2, not predictions.
    """
    if logits.ndim != 2 or min(logits.shape) < 1:
        raise ValueError("Selection logits must be non-empty [B,M]")
    if (anchors_xy.ndim != 4 or anchors_xy.shape[:2] != logits.shape or
            anchors_xy.shape[-1] != 2 or anchors_xy.shape[-2] < 1 or
            target_poses.shape != (logits.shape[0], anchors_xy.shape[-2], 3)):
        raise ValueError("Expected selection anchors [B,M,T,2] and GT poses [B,T,3]")
    if anchors_xy.device != logits.device or target_poses.device != logits.device:
        raise ValueError("Selection logits, anchors and GT must be on the same device")
    with torch.autocast(device_type=logits.device.type, enabled=False):
        if not torch.isfinite(logits).all() or not torch.isfinite(anchors_xy).all() or not torch.isfinite(target_poses).all():
            raise ValueError("Non-finite trajectory-selection inputs")
        with torch.no_grad():
            distance = torch.linalg.vector_norm(
                target_poses.detach().float()[:, None, :, :2] - anchors_xy.detach().float(), dim=-1
            ).mean(dim=-1)
            target_idx = distance.argmin(dim=-1)
            one_hot = torch.zeros_like(logits, dtype=torch.float32).scatter_(1, target_idx[:, None], 1.)
        loss = py_sigmoid_focal_loss(logits.float(), one_hot, gamma=2., alpha=.25, reduction="mean")
        if not torch.isfinite(loss):
            raise ValueError("Non-finite trajectory-selection loss")
        return loss, target_idx
