"""Identical feature tensors and cache names to DiffusionDrive; no HD-map input."""
from navsim.agents.diffusiondrive.transfuser_features import TransfuserFeatureBuilder

# Preserve the Drift import used by caching entry points.
DriftFeatureBuilder = TransfuserFeatureBuilder
