"""Regression checks for original DiffusionDrive public interfaces."""
from dataclasses import asdict

import torch

from navsim.agents.diffusiondrive.modules.scheduler import WarmupCosLR
from navsim.common.dataclasses import PDMResults, PDMResultsV2
from navsim.evaluate.pdm_score import PDMResults as ScoringResults


def test_original_pdm_result_type():
    assert ScoringResults is PDMResults
    assert list(asdict(PDMResults(*range(7)))) == [
        "no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
        "time_to_collision_within_bound", "comfort", "driving_direction_compliance", "score",
    ]
    assert PDMResultsV2.get_empty_results().pdm_score != PDMResultsV2.get_empty_results().pdm_score


def test_original_scheduler_parameter_group_scaling():
    first, second = torch.nn.Parameter(torch.ones(1)), torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([{"params": [first], "lr_scale": 1.0},
                                 {"params": [second], "lr_scale": 0.5}], lr=0.1)
    scheduler = WarmupCosLR(optimizer, min_lr=0.001, lr=0.1, warmup_epochs=2, epochs=10)
    assert abs(optimizer.param_groups[0]["lr"] - 0.05) < 1e-12
    assert abs(optimizer.param_groups[1]["lr"] - 0.025) < 1e-12
    optimizer.step()
    scheduler.step()
    assert abs(optimizer.param_groups[0]["lr"] - 0.1) < 1e-12
    assert abs(optimizer.param_groups[1]["lr"] - 0.05) < 1e-12
