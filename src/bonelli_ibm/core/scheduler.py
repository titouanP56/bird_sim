"""Multi-scale simulation scheduler orchestrating t=0, 24h, 1h, and 5min loops.

Preserves strict architectural decoupling: never imports ``bonelli_ibm.agents``
or ``bonelli_ibm.environment``, interacting solely through ``core.interfaces``
protocols and ``core.types`` data structures.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from bonelli_ibm.core.config import SimulationConfig
from bonelli_ibm.core.interfaces import (
    AgentProtocol,
    EnvironmentInterface,
    SteppableEnvironmentProtocol,
)
from bonelli_ibm.core.rng import create_rng
from bonelli_ibm.core.types import AgentTelemetry

HOURS_PER_DAY: int = 24


class SimulationScheduler:
    """Multi-scale time orchestrator for Bonelli-IBM simulations.

    Synchronizes the four nested temporal scales defined in
    ``ODD_Env_Dynamique_et_Planification.md``:
      1. Static initialization (``t = 0``).
      2. Daily update (``dt = 24 h``): Julian day progression, ephemeris, seasonal KBI.
      3. Hourly update (``dt = 1 h``): synoptic weather and boundary-layer state.
      4. Behavioral step (``dt = 300 s`` -> 12 steps/hour, 288 steps/day): agent
         perception, FSM decision, movement/foraging, energetics, and telemetry.
    """

    def __init__(
        self,
        sim_config: SimulationConfig,
        environment: EnvironmentInterface,
        agents: Sequence[AgentProtocol],
        rng: np.random.Generator | None = None,
    ) -> None:
        """Initialize the scheduler with validated configuration and injected components.

        Args:
            sim_config: Global simulation timing, seed, and feature-flag settings.
            environment: Environment engine implementing ``EnvironmentInterface``.
            agents: Sequence of autonomous agents satisfying ``AgentProtocol``.
            rng: Optional reproducible NumPy Generator; defaults to ``create_rng(sim_config.seed)``.

        Raises:
            ValueError: If ``dt_hourly_s`` is not an integer multiple of ``dt_behavioral_s``,
                or if ``environment`` / ``agents`` violate their protocol contracts.
        """
        if not isinstance(environment, EnvironmentInterface):
            raise ValueError("environment must satisfy EnvironmentInterface.")
        for agent in agents:
            if not isinstance(agent, AgentProtocol):
                raise ValueError(f"Agent {agent!r} does not satisfy AgentProtocol.")

        steps_ratio = sim_config.dt_hourly_s / sim_config.dt_behavioral_s
        rounded_steps = round(steps_ratio)
        if rounded_steps < 1 or not math.isclose(
            rounded_steps * sim_config.dt_behavioral_s,
            sim_config.dt_hourly_s,
            rel_tol=1e-9,
        ):
            raise ValueError(
                f"dt_hourly_s ({sim_config.dt_hourly_s}) must be an exact positive integer "
                f"multiple of dt_behavioral_s ({sim_config.dt_behavioral_s})."
            )

        self.sim_config = sim_config
        self.environment = environment
        self.agents: list[AgentProtocol] = list(agents)
        self.rng = create_rng(sim_config.seed) if rng is None else rng
        self._steps_per_hour: int = rounded_steps
        self._initialized: bool = False

    def initialize(self) -> None:
        """Execute static initialization at ``t = 0``."""
        if isinstance(self.environment, SteppableEnvironmentProtocol):
            self.environment.initialize()
        self._initialized = True

    def step_daily(self, julian_day: int) -> None:
        """Advance daily environmental dynamics (``dt = 24 h``).

        Args:
            julian_day: Day of year in ``[1, 365]``.
        """
        if not 1 <= julian_day <= 365:
            raise ValueError(f"julian_day must be in [1, 365], got {julian_day}.")
        if isinstance(self.environment, SteppableEnvironmentProtocol):
            self.environment.step_daily(julian_day)

    def step_hourly(self, julian_day: int, hour: int) -> None:
        """Advance hourly synoptic weather and boundary-layer state (``dt = 1 h``).

        Args:
            julian_day: Day of year in ``[1, 365]``.
            hour: Solar hour of day in ``[0, 23]``.
        """
        if not 1 <= julian_day <= 365:
            raise ValueError(f"julian_day must be in [1, 365], got {julian_day}.")
        if not 0 <= hour < HOURS_PER_DAY:
            raise ValueError(f"hour must be in [0, 23], got {hour}.")
        if isinstance(self.environment, SteppableEnvironmentProtocol):
            self.environment.step_hourly(julian_day, hour)

    def step_behavioral(self, t: float, dt: float) -> list[AgentTelemetry]:
        """Execute one behavioral step across all registered agents.

        Args:
            t: Current simulation timestamp in seconds (``>= 0``).
            dt: Behavioral step duration in seconds (``> 0``).

        Returns:
            List of instantaneous ``AgentTelemetry`` snapshots produced at time ``t``.
        """
        if not math.isfinite(t) or t < 0.0:
            raise ValueError(f"t must be finite and >= 0, got {t}.")
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be finite and > 0, got {dt}.")

        return [agent.step(t, dt) for agent in self.agents]

    def run(self) -> list[AgentTelemetry]:
        """Run the full multi-scale simulation across ``sim_config.duration_days``.

        Orchestrates ``initialize()``, then nested ``step_daily()``,
        ``step_hourly()``, and ``step_behavioral()`` loops (``12`` steps/hour,
        ``288`` steps/day at ``dt_behavioral_s = 300 s``).

        Returns:
            Complete ordered list of recorded ``AgentTelemetry`` snapshots.
        """
        self.initialize()

        dt_s = self.sim_config.dt_behavioral_s
        dt_hour_s = self.sim_config.dt_hourly_s
        dt_day_s = self.sim_config.dt_daily_s
        start_day = self.sim_config.start_julian_day

        telemetry_records: list[AgentTelemetry] = []
        for day_offset in range(self.sim_config.duration_days):
            julian_day = ((start_day - 1 + day_offset) % 365) + 1
            self.step_daily(julian_day)

            day_base_t = day_offset * dt_day_s
            for hour in range(HOURS_PER_DAY):
                self.step_hourly(julian_day, hour)
                hour_base_t = day_base_t + hour * dt_hour_s

                for sub_step in range(self._steps_per_hour):
                    t_current = hour_base_t + sub_step * dt_s
                    telemetry_records.extend(self.step_behavioral(t_current, dt_s))

        return telemetry_records
