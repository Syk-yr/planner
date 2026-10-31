"""Native NAVSIM poses and the same target cache names as DiffusionDrive."""
from navsim.agents.diffusiondrive.transfuser_features import TransfuserTargetBuilder
from navsim.agents.common.pdm_refined_target import PDMRefinedTargetBuilder

DriftTargetBuilder = TransfuserTargetBuilder


def DriftRefinedTargetBuilder(config, cache_path=None):
    """Build native 2 Hz refine targets without adding dense Drift targets."""
    builder = PDMRefinedTargetBuilder(config, cache_path)
    builder._future_len = builder._drift_dt = None
    return builder
