"""Autonomous territorial raptor agent decoupled via EnvironmentInterface.

Executes the 5-stage behavioral loop (perception -> FSM decision -> movement &
foraging action -> energetics, ``E_max`` clamping & starvation mortality -> telemetry)
under the strict zero-human hypothesis and ADR-04 YAML externalization.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from bonelli_ibm.agents.energetics import (
    compute_digestive_assimilation,
    compute_energy_expenditure,
    compute_flapping_fraction,
)
from bonelli_ibm.agents.foraging import resolve_hunting_attack
from bonelli_ibm.agents.movement import (
    compute_candidate_utilities,
    select_next_cell,
    update_spatial_memory,
)
from bonelli_ibm.agents.state_machine import (
    compute_phenology_phase,
    next_behavioral_state,
    select_flight_mode,
)
from bonelli_ibm.core.config import SpeciesConfig
from bonelli_ibm.core.interfaces import EnvironmentInterface
from bonelli_ibm.core.types import (
    AgentState,
    AgentTelemetry,
    FlightMode,
    OpennessClass,
    PhenologyPhase,
    PreyEncounter,
    PreyPosition,
    Sex,
)

# Exact SI calendar unit conversions (not behavioral parameters).
SECONDS_PER_DAY: float = 86_400.0
SECONDS_PER_HOUR: float = 3_600.0

# Precomputed 8 compass directions around the agent for candidate step rings.
_CANDIDATE_ANGLES_RAD: np.ndarray = np.linspace(0.0, 2.0 * math.pi, num=8, endpoint=False)
_UNIT_COS: np.ndarray = np.cos(_CANDIDATE_ANGLES_RAD)
_UNIT_SIN: np.ndarray = np.sin(_CANDIDATE_ANGLES_RAD)


class RaptorAgent:
    """Individual-based model agent representing an autonomous territorial raptor.

    Depends exclusively on ``EnvironmentInterface`` (never on concrete GIS or
    mock environment classes) and a validated ``SpeciesConfig``.
    """

    def __init__(
        self,
        agent_id: int,
        sex: Sex,
        phenology_phase: PhenologyPhase,
        nest_position: tuple[float, float, float],
        env: EnvironmentInterface,
        config: SpeciesConfig,
        rng: np.random.Generator,
        *,
        territory_id: int = 1,
        age: int = 5,
        experience: int = 3,
        initial_position: tuple[float, float, float] | None = None,
        initial_energy_kj: float = 2_500.0,
        initial_crop_mass_g: float = 0.0,
        domain_bounds_m: tuple[float, float, float, float] = (0.0, 0.0, 20_000.0, 20_000.0),
    ) -> None:
        """Initialize a RaptorAgent with injected environment, config, and RNG.

        Args:
            agent_id: Unique individual identifier.
            sex: Individual sex (``Sex.MALE`` or ``Sex.FEMALE``).
            phenology_phase: Active breeding phenology phase.
            nest_position: Natural nest coordinates ``(x, y, z)`` in meters (EPSG:2154).
            env: Biophysical environment implementing ``EnvironmentInterface``.
            config: Validated species parameter configuration.
            rng: Centralized reproducible NumPy Generator (PCG64).
            territory_id: Occupied breeding territory identifier.
            age: Individual age in years (``>= 1``).
            experience: Territory tenure in years (``>= 0``).
            initial_position: Starting 3D coordinates ``(x, y, z)``; defaults to ``nest_position``.
            initial_energy_kj: Starting internal assimilated energy reserve in kJ (``>= 0``),
                strictly clamped to ``[0.0, E_max]``.
            initial_crop_mass_g: Starting food mass in crop in grams (``[0, max_crop_capacity_g]``).
            domain_bounds_m: Bounding box ``(xmin, ymin, xmax, ymax)`` in meters constraining steps.

        Raises:
            ValueError: If coordinates, bounds, or initial physiological states are invalid.
        """
        if not isinstance(sex, Sex):
            raise ValueError(f"sex must be a Sex enum, got {sex!r}.")
        if not isinstance(phenology_phase, PhenologyPhase):
            raise ValueError(
                f"phenology_phase must be a PhenologyPhase enum, got {phenology_phase!r}."
            )
        if len(nest_position) != 3 or not all(math.isfinite(c) for c in nest_position):
            raise ValueError(f"nest_position must be a finite 3-tuple, got {nest_position!r}.")
        if age < 1:
            raise ValueError(f"age must be >= 1, got {age}.")
        if experience < 0:
            raise ValueError(f"experience must be >= 0, got {experience}.")
        if not math.isfinite(initial_energy_kj) or initial_energy_kj < 0.0:
            raise ValueError(
                f"initial_energy_kj must be finite and >= 0, got {initial_energy_kj}."
            )
        max_crop = config.energetics.max_crop_capacity_g
        if not math.isfinite(initial_crop_mass_g) or not 0.0 <= initial_crop_mass_g <= max_crop:
            raise ValueError(
                f"initial_crop_mass_g must be in [0.0, {max_crop}], got {initial_crop_mass_g}."
            )

        xmin, ymin, xmax, ymax = domain_bounds_m
        if not all(math.isfinite(b) for b in domain_bounds_m) or xmin >= xmax or ymin >= ymax:
            raise ValueError(f"Invalid domain_bounds_m: {domain_bounds_m!r}.")

        start_pos = nest_position if initial_position is None else initial_position
        if len(start_pos) != 3 or not all(math.isfinite(c) for c in start_pos):
            raise ValueError(f"initial_position must be a finite 3-tuple, got {start_pos!r}.")

        self.agent_id = int(agent_id)
        self.territory_id = int(territory_id)
        self.sex = sex
        self.phenology_phase = phenology_phase
        self.breeding_status = phenology_phase is not PhenologyPhase.NON_BREEDING
        self.age = int(age)
        self.experience = int(experience)
        self.nest_position = (
            float(nest_position[0]),
            float(nest_position[1]),
            float(nest_position[2]),
        )
        self.env = env
        self.config = config
        self.rng = rng
        self.domain_bounds_m = (float(xmin), float(ymin), float(xmax), float(ymax))

        self.x = float(np.clip(start_pos[0], xmin, xmax))
        self.y = float(np.clip(start_pos[1], ymin, ymax))
        self.z = float(start_pos[2])
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0

        self.behavioral_state: AgentState = AgentState.ROOSTING
        self.flight_mode: FlightMode = FlightMode.NONE

        # Sex-specific physiological energy cap E_max and starvation survival state.
        self.energy_max_kj: float = float(self.config.energetics.energy_max_kj(self.sex))
        self.energy_reserve_kj: float = float(min(self.energy_max_kj, max(0.0, initial_energy_kj)))
        self.is_alive: bool = self.energy_reserve_kj > 0.0
        self.crop_mass_g: float = float(initial_crop_mass_g)

        # Internal foraging, spatial memory, and daily telemetry accumulators
        self._steps_searching_spot: int = 0
        self._last_attack_succeeded: bool | None = None
        self._spatial_memory: dict[tuple[int, int], float] = {}
        self._current_julian_day: int | None = None

        self.total_attacks: int = 0
        self.total_captures: int = 0

        self._wakeup_roost_xy: tuple[float, float] = (self.x, self.y)
        self._recorded_wakeup_today: bool = False
        self._daily_diurnal_time_s: float = 0.0
        self._daily_flight_time_s: float = 0.0
        self._daily_distance_m: float = 0.0
        self._daily_odba_g: float = 0.0
        self._daily_distances_from_roost: list[float] = []

    def perceive_environment(self, t: float) -> dict[str, Any]:
        """Query local weather, aerology, cell habitat, and territorial context at ``t``.

        Evaluates aerology at nominal soaring altitude when currently grounded so
        wake-up and perched-to-soaring decisions accurately reflect available lift.
        """
        weather = self.env.get_weather(self.x, self.y, t)
        habitat = self.env.get_cell_habitat(self.x, self.y)
        territorial = self.env.get_territorial_context(self.x, self.y, self.territory_id)
        flight_agl_m = self.config.ssf.default_flight_agl_m
        z_probe = max(self.z, float(habitat["elevation"]) + flight_agl_m)
        w_uplift = self.env.get_aerology(self.x, self.y, z_probe, t)
        return {
            "weather": weather,
            "habitat": habitat,
            "territorial": territorial,
            "w_uplift": w_uplift,
        }

    def step(self, t: float, dt: float = 300.0) -> AgentTelemetry:
        """Execute one complete 5-stage behavioral step ``t -> t + dt``.

        Order of execution:
          1. Perception (weather, aerology, habitat, territorial context).
          2. FSM Decision (update ``AgentState`` and ``FlightMode`` with energy/crop hysteresis).
          3. Action (SSF ring movement when flying; Poisson encounter & attack when foraging).
          4. Energetics (expenditure ``Delta E_out``, crop digestion ``Delta E_in``,
             clamping to ``[0.0, E_max]``, and starvation mortality ``is_alive = False``).
          5. Telemetry (build validated ``AgentTelemetry`` snapshot free of ``NaN``/``inf``).

        Args:
            t: Simulation timestamp in seconds (``>= 0``).
            dt: Behavioral step duration in seconds (default ``300.0``, must be ``> 0``).

        Returns:
            Immutable ``AgentTelemetry`` snapshot after updating state.

        Raises:
            ValueError: If ``t < 0``, ``dt <= 0``, or non-finite values are encountered.
        """
        if not math.isfinite(t) or t < 0.0:
            raise ValueError(f"t must be finite and >= 0, got {t}.")
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be finite and > 0, got {dt}.")

        # Dead agents remain permanently frozen on the ground without moving or hunting.
        if not self.is_alive:
            weather = self.env.get_weather(self.x, self.y, t)
            julian_day = int(weather["julian_day"])
            if self._current_julian_day != julian_day:
                self.reset_daily_metrics()
                self._current_julian_day = julian_day
            self.energy_reserve_kj = 0.0
            self.vx = 0.0
            self.vy = 0.0
            self.vz = 0.0
            self.behavioral_state = AgentState.ROOSTING
            self.flight_mode = FlightMode.NONE
            return self.get_telemetry(t=t, julian_day=julian_day)

        # ------------------------------------------------------------------
        # 1. Perception
        # ------------------------------------------------------------------
        perceptions = self.perceive_environment(t)
        weather = perceptions["weather"]
        habitat = perceptions["habitat"]
        territorial = perceptions["territorial"]
        w_uplift_probe = float(perceptions["w_uplift"])

        julian_day = int(weather["julian_day"])
        if self._current_julian_day != julian_day:
            self.reset_daily_metrics()
            self._current_julian_day = julian_day

        solar_hour = (t % SECONDS_PER_DAY) / SECONDS_PER_HOUR
        dist_to_nest_m = math.hypot(
            self.x - self.nest_position[0],
            self.y - self.nest_position[1],
        )
        neighbor_mask: dict[int, float] = territorial["neighbor_k95_mask"]
        max_neighbor_weight = max(neighbor_mask.values(), default=0.0)
        intruder_in_k95 = max_neighbor_weight >= self.config.fsm.intruder_k95_alert_threshold

        # ------------------------------------------------------------------
        # 2. FSM Decision
        # ------------------------------------------------------------------
        previous_state = self.behavioral_state
        new_state = next_behavioral_state(
            current_state=previous_state,
            sex=self.sex,
            breeding_phase=self.phenology_phase,
            solar_hour=solar_hour,
            t_sunrise=float(weather["t_sunrise"]),
            t_sunset=float(weather["t_sunset"]),
            wind_speed_ms=float(weather["wind_speed"]),
            rainfall_mm=float(weather["rainfall"]),
            dist_to_nest_m=dist_to_nest_m,
            prey_detectability=float(habitat["prey_detectability"]),
            prey_detected=False,
            attack_succeeded=self._last_attack_succeeded,
            intruder_in_k95=intruder_in_k95,
            energy_reserve_kj=self.energy_reserve_kj,
            crop_mass_g=self.crop_mass_g,
            steps_searching_spot=self._steps_searching_spot,
            species_config=self.config,
        )
        if previous_state is AgentState.ROOSTING and new_state is not AgentState.ROOSTING:
            if not self._recorded_wakeup_today:
                self._wakeup_roost_xy = (self.x, self.y)
                self._recorded_wakeup_today = True

        if new_state is not AgentState.FORAGING_SEARCH:
            self._steps_searching_spot = 0
        self._last_attack_succeeded = None

        new_flight_mode = select_flight_mode(
            state=new_state,
            w_uplift_ms=w_uplift_probe,
            wind_speed_ms=float(weather["wind_speed"]),
            perch_availability=float(habitat["perch_availability"]),
            species_config=self.config,
            sex=self.sex,
            breeding_phase=self.phenology_phase,
            energy_reserve_kj=self.energy_reserve_kj,
            crop_mass_g=self.crop_mass_g,
        )
        self.behavioral_state = new_state
        self.flight_mode = new_flight_mode

        # ------------------------------------------------------------------
        # 3. Action: Movement & Foraging
        # ------------------------------------------------------------------
        old_x, old_y, old_z = self.x, self.y, self.z
        is_moving_in_flight = self.flight_mode in (
            FlightMode.SOARING_GLIDING,
            FlightMode.FLAPPING,
        ) and self.behavioral_state in (
            AgentState.TRANSIT_SOARING,
            AgentState.FORAGING_SEARCH,
            AgentState.TERRITORIAL_DEFENSE,
        )

        if is_moving_in_flight:
            self._execute_ssf_step(t=t, dt=dt)
        else:
            # Grounded / perched on cliff, nest, kill, or roost
            local_ground_z = float(self.env.get_cell_habitat(self.x, self.y)["elevation"])
            if dist_to_nest_m <= self.config.spatial.nest_buffer_radius_m:
                self.z = max(local_ground_z, self.nest_position[2])
            else:
                self.z = local_ground_z

        # Active prey search and attack resolution when in FORAGING_SEARCH
        if self.behavioral_state is AgentState.FORAGING_SEARCH:
            self._execute_foraging_search(t=t)

        self.vx = (self.x - old_x) / dt
        self.vy = (self.y - old_y) / dt
        self.vz = (self.z - old_z) / dt

        # ------------------------------------------------------------------
        # 4. Energetics, Crop Digestion, E_max Cap & Starvation Mortality
        # ------------------------------------------------------------------
        post_uplift = float(self.env.get_aerology(self.x, self.y, self.z, t))
        alpha_flap: float | None = None
        if self.flight_mode in (FlightMode.SOARING_GLIDING, FlightMode.FLAPPING):
            alpha_flap = compute_flapping_fraction(
                w_uplift_ms=post_uplift,
                wind_speed_ms=float(weather["wind_speed"]),
                rainfall_mm=float(weather["rainfall"]),
                species_config=self.config,
            )

        delta_e_out = compute_energy_expenditure(
            sex=self.sex,
            flight_mode=self.flight_mode,
            species_config=self.config,
            dt_s=dt,
            alpha_flap=alpha_flap,
            temp_c=float(weather["temp_mean"]),
        )
        self.crop_mass_g, delta_e_in = compute_digestive_assimilation(
            crop_mass_g=self.crop_mass_g,
            dt_s=dt,
            species_config=self.config,
        )

        # Strictly clamp internal reserve in [0.0, E_max] and check starvation death.
        updated_energy_kj = self.energy_reserve_kj + delta_e_in - delta_e_out
        self.energy_reserve_kj = float(min(self.energy_max_kj, max(0.0, updated_energy_kj)))
        if self.energy_reserve_kj <= 0.0:
            self.energy_reserve_kj = 0.0
            self.is_alive = False
            self.behavioral_state = AgentState.ROOSTING
            self.flight_mode = FlightMode.NONE
            self.z = float(self.env.get_cell_habitat(self.x, self.y)["elevation"])
            self.vx = 0.0
            self.vy = 0.0
            self.vz = 0.0

        # Update spatial memory on soaring/foraging cells with combined uplift & hunting signal
        if is_moving_in_flight and self.is_alive:
            post_hab = self.env.get_cell_habitat(self.x, self.y)
            reward = 0.5 * float(post_hab["prey_detectability"]) + 0.5 * min(
                1.0, max(0.0, post_uplift / self.config.kinematics.min_sink_rate_ms)
            )
            update_spatial_memory(
                self._spatial_memory,
                self._cell_key(self.x, self.y),
                observed_reward=reward,
                learning_rate=self.config.ssf.memory_learning_rate,
            )

        # ------------------------------------------------------------------
        # 5. Daily Accumulators & Validated Telemetry
        # ------------------------------------------------------------------
        step_distance_m = math.hypot(self.x - old_x, self.y - old_y)
        self._daily_distance_m += step_distance_m
        self._daily_odba_g += delta_e_out / self.config.energetics.odba_to_kj_coeff

        is_diurnal = float(weather["t_sunrise"]) <= solar_hour < float(weather["t_sunset"])
        if is_diurnal:
            self._daily_diurnal_time_s += dt
            if self.flight_mode in (FlightMode.SOARING_GLIDING, FlightMode.FLAPPING):
                self._daily_flight_time_s += dt
            dist_from_roost = math.hypot(
                self.x - self._wakeup_roost_xy[0],
                self.y - self._wakeup_roost_xy[1],
            )
            self._daily_distances_from_roost.append(dist_from_roost)

        return self.get_telemetry(t=t, julian_day=julian_day)

    def update_phenology(self, julian_day: int) -> PhenologyPhase:
        """Update and return the annual breeding phenology phase for ``julian_day``."""
        self.phenology_phase = compute_phenology_phase(
            julian_day=julian_day,
            breeding_status=self.breeding_status,
            species_config=self.config,
        )
        return self.phenology_phase

    def reset_daily_metrics(self) -> None:
        """Reset daily telemetry accumulators at the start of a new Julian day."""
        self._wakeup_roost_xy = (self.x, self.y)
        self._recorded_wakeup_today = False
        self._daily_diurnal_time_s = 0.0
        self._daily_flight_time_s = 0.0
        self._daily_distance_m = 0.0
        self._daily_odba_g = 0.0
        self._daily_distances_from_roost = []

    def get_telemetry(self, t: float, julian_day: int) -> AgentTelemetry:
        """Build an immutable ``AgentTelemetry`` snapshot and verify zero ``NaN``/``inf``."""
        if self._daily_diurnal_time_s > 0.0:
            daily_time_in_flight = min(
                1.0, max(0.0, self._daily_flight_time_s / self._daily_diurnal_time_s)
            )
        else:
            daily_time_in_flight = 0.0

        if self._daily_distances_from_roost:
            daily_range = float(np.median(self._daily_distances_from_roost))
        else:
            daily_range = 0.0

        if self._daily_distance_m > 1e-9:
            net_disp_m = math.hypot(
                self.x - self._wakeup_roost_xy[0],
                self.y - self._wakeup_roost_xy[1],
            )
            daily_straightness = min(1.0, max(0.0, net_disp_m / self._daily_distance_m))
        else:
            daily_straightness = 0.0

        numeric_checks = (
            self.x,
            self.y,
            self.z,
            self.vx,
            self.vy,
            self.vz,
            self.energy_reserve_kj,
            self.crop_mass_g,
            daily_time_in_flight,
            self._daily_distance_m,
            daily_range,
            daily_straightness,
            self._daily_odba_g,
        )
        if not all(math.isfinite(val) for val in numeric_checks):
            raise RuntimeError(f"Non-finite telemetry value detected at t={t}: {numeric_checks}")

        return AgentTelemetry(
            agent_id=self.agent_id,
            territory_id=self.territory_id,
            t=float(t),
            julian_day=int(julian_day),
            x=self.x,
            y=self.y,
            z=self.z,
            vx=self.vx,
            vy=self.vy,
            vz=self.vz,
            behavioral_state=self.behavioral_state,
            flight_mode=self.flight_mode,
            breeding_phase=self.phenology_phase,
            energy_reserve=self.energy_reserve_kj,
            crop_mass=self.crop_mass_g,
            daily_time_in_flight=daily_time_in_flight,
            daily_distance=self._daily_distance_m,
            daily_range=daily_range,
            daily_straightness=daily_straightness,
            daily_odba=self._daily_odba_g,
        )

    # ------------------------------------------------------------------
    # Internal movement & foraging helpers
    # ------------------------------------------------------------------

    def _build_candidate_ring(self, dt: float) -> np.ndarray:
        """Build concentric 2D candidate coordinates clamped to ``self.domain_bounds_m``."""
        cruise_ms = (
            self.config.kinematics.cruise_speed_soaring_ms
            if self.flight_mode is FlightMode.SOARING_GLIDING
            else self.config.kinematics.cruise_speed_flapping_ms
        )
        max_reach_m = cruise_ms * dt

        # Local prospecting uses tighter rings than cross-territory transit soaring (ADR-04).
        ring_fracs = (
            self.config.ssf.foraging_ring_radii_frac
            if self.behavioral_state is AgentState.FORAGING_SEARCH
            else self.config.ssf.transit_ring_radii_frac
        )
        radii = (ring_fracs[0] * max_reach_m, ring_fracs[1] * max_reach_m)

        xmin, ymin, xmax, ymax = self.domain_bounds_m
        xs_list: list[np.ndarray] = []
        ys_list: list[np.ndarray] = []
        for radius_m in radii:
            xs_list.append(np.clip(self.x + radius_m * _UNIT_COS, xmin, xmax))
            ys_list.append(np.clip(self.y + radius_m * _UNIT_SIN, ymin, ymax))

        cand_x = np.concatenate(xs_list)
        cand_y = np.concatenate(ys_list)
        return np.column_stack((cand_x, cand_y))

    def _execute_ssf_step(self, t: float, dt: float) -> None:
        """Evaluate SSF utilities across candidate ring cells and move to selected cell."""
        candidate_coords = self._build_candidate_ring(dt=dt)
        n_cand = candidate_coords.shape[0]
        flight_agl_m = self.config.ssf.default_flight_agl_m

        uplifts = np.empty(n_cand, dtype=np.float64)
        detectabilities = np.empty(n_cand, dtype=np.float64)
        elevations = np.empty(n_cand, dtype=np.float64)
        dist_to_nest_m = np.empty(n_cand, dtype=np.float64)
        neighbor_intensities = np.empty(n_cand, dtype=np.float64)
        memories = np.empty(n_cand, dtype=np.float64)

        nest_x, nest_y, _ = self.nest_position
        for idx in range(n_cand):
            cx = float(candidate_coords[idx, 0])
            cy = float(candidate_coords[idx, 1])
            hab = self.env.get_cell_habitat(cx, cy)
            elev = float(hab["elevation"])
            d_clc = float(hab["prey_detectability"])
            cz = elev + flight_agl_m

            uplifts[idx] = float(self.env.get_aerology(cx, cy, cz, t))
            detectabilities[idx] = d_clc
            elevations[idx] = elev
            dist_to_nest_m[idx] = math.hypot(cx - nest_x, cy - nest_y)

            terr = self.env.get_territorial_context(cx, cy, self.territory_id)
            neighbor_intensities[idx] = max(terr["neighbor_k95_mask"].values(), default=0.0)
            memories[idx] = self._spatial_memory.get(self._cell_key(cx, cy), d_clc)

        utilities = compute_candidate_utilities(
            w_uplift_ms=uplifts,
            prey_detectability=detectabilities,
            dist_to_nest_m=dist_to_nest_m,
            neighbor_k95_intensity=neighbor_intensities,
            species_config=self.config,
            memory_values=memories,
            experience_years=self.experience,
            sex=self.sex,
            breeding_phase=self.phenology_phase,
        )
        chosen_idx = select_next_cell(candidate_coords, utilities, self.rng)
        self.x = float(candidate_coords[chosen_idx, 0])
        self.y = float(candidate_coords[chosen_idx, 1])
        self.z = float(elevations[chosen_idx] + flight_agl_m)

    def _execute_foraging_search(self, t: float) -> None:
        """Sample wild prey encounter and resolve attack via foraging.py when detected."""
        raw_event = self.env.sample_prey_encounter(self.x, self.y, t)
        if not raw_event.get("detected", False):
            self._steps_searching_spot += 1
            return

        self._steps_searching_spot = 0
        encounter = PreyEncounter(
            detected=True,
            species=str(raw_event["species"]),
            mass_g=float(raw_event["mass"]),
            group_size=int(raw_event["group_size"]),
            position=PreyPosition(str(raw_event["position"])),
        )
        local_hab = self.env.get_cell_habitat(self.x, self.y)
        max_open_cover = self.config.foraging.open_habitat_cover_max_pct
        openness = (
            OpennessClass.OPEN
            if float(local_hab["shrub_cover_20m"]) <= max_open_cover
            else OpennessClass.CLOSED
        )
        is_surprise = (
            self.flight_mode is FlightMode.PERCHED
            or float(local_hab["slope"]) >= self.config.ssf.surprise_slope_threshold_deg
        )

        succeeded, captured_mass_g = resolve_hunting_attack(
            encounter=encounter,
            openness_class=openness,
            is_surprise=is_surprise,
            species_config=self.config,
            rng=self.rng,
        )
        self.total_attacks += 1
        cell_key = self._cell_key(self.x, self.y)
        lr = self.config.ssf.memory_learning_rate

        if succeeded:
            self.total_captures += 1
            max_crop = self.config.energetics.max_crop_capacity_g
            self.crop_mass_g = min(max_crop, self.crop_mass_g + captured_mass_g)
            self.behavioral_state = AgentState.FEEDING
            self.flight_mode = FlightMode.PERCHED
            self.z = float(local_hab["elevation"])
            self._last_attack_succeeded = True
            update_spatial_memory(
                self._spatial_memory,
                cell_key,
                observed_reward=1.0,
                learning_rate=lr,
            )
        else:
            self.behavioral_state = AgentState.HUNTING_ATTACK
            self.flight_mode = FlightMode.FLAPPING
            self._last_attack_succeeded = False
            update_spatial_memory(
                self._spatial_memory,
                cell_key,
                observed_reward=0.35,
                learning_rate=lr,
            )

    def _cell_key(self, x: float, y: float) -> tuple[int, int]:
        """Quantize continuous metric coordinates into coarse cognitive memory grid indices."""
        res = self.config.ssf.memory_grid_resolution_m
        return int(x // res), int(y // res)
