"""A timing-only controller that stops a nuPlan scenario after a fixed prefix."""

from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import (
    StepSimulationTimeController,
)


class LimitedStepSimulationTimeController(StepSimulationTimeController):
    def __init__(self, scenario: AbstractScenario, max_iterations: int = 91):
        super().__init__(scenario)
        self._max_iterations = int(max_iterations)
        if self._max_iterations < 2:
            raise ValueError("max_iterations must be at least 2")

    def number_of_iterations(self) -> int:
        return min(super().number_of_iterations(), self._max_iterations)
