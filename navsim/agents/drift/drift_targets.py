"""Native NAVSIM poses and the same perception labels as DiffusionDrive."""
from navsim.agents.diffusiondrive.transfuser_features import TransfuserTargetBuilder
from navsim.agents.common.pdm_refined_target import PDMRefinedTargetBuilder

DriftTargetBuilder = TransfuserTargetBuilder


class DriftRefinedTargetBuilder(PDMRefinedTargetBuilder):
    """Reuse validated 2 Hz refine labels, never interpolate human GT."""

    def __init__(self, config, cache_path=None):
        super().__init__(config, cache_path)
        # The common builder already validates native dense teacher labels and
        # their exact correspondence to the 2 Hz poses. No dense target is used.
        self._future_len = self._drift_dt = None
