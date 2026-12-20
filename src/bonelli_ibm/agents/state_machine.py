"""Pure Finite State Machine (FSM) and phenological transition rules.

Implements the 7-state daily behavioral cycle from
``ODD_Agent_Cycle_Comportemental.md`` under the strict zero-human hypothesis.
All weather cutoffs, energy/crop hysteresis thresholds, and soaring uplift
thresholds are sourced from ``SpeciesConfig.fsm`` (ADR-04), with free spatial
emergence (no hard circular K75% foraging lock).
"""

from __future__ import annotations

import math

from bonelli_ibm.core.config import SpeciesConfig
from bonelli_ibm.core.types import AgentState, FlightMode, PhenologyPhase, Sex


def _require_finite(value: float, name: str) -> None:
    """Raise ValueError if a scalar quantity is NaN or infinite."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}.")


def compute_phenology_phase(
    julian_day: int,
    breeding_status: bool,
    species_config: SpeciesConfig,
    *,
    lay_julian_day: int | None = None,
    incubation_days: int | None = None,
    rearing_days: int | None = None,
    post_fledging_days: int | None = None,
) -> PhenologyPhase:
    """Determine the annual breeding phenology phase for a given Julian day.

    Calendar durations default to ``species_config.fsm`` (ADR-04) and may be
    overridden per territory or pair when simulating laying-date variability.

    Args:
        julian_day: Day of year in ``[1, 365]``.
        breeding_status: True if the pair breeds during the current year.
        species_config: Validated species configuration providing baseline phenology calendar.
        lay_julian_day: Optional override for egg-laying Julian day ``J_lay`` in ``[1, 365]``.
        incubation_days: Optional override for incubation duration in days (``> 0``).
        rearing_days: Optional override for nestling rearing duration in days (``> 0``).
        post_fledging_days: Optional override for post-fledging dependence in days (``> 0``).

    Returns:
        Active ``PhenologyPhase``.

    Raises:
        ValueError: If day indices or phase durations violate valid bounds.
    """
    fsm = species_config.fsm
    eff_lay_day = fsm.lay_julian_day if lay_julian_day is None else lay_julian_day
    eff_inc_days = fsm.incubation_days if incubation_days is None else incubation_days
    eff_rear_days = fsm.rearing_days if rearing_days is None else rearing_days
    eff_fledge_days = fsm.post_fledging_days if post_fledging_days is None else post_fledging_days

    if not 1 <= julian_day <= 365:
        raise ValueError(f"julian_day must be in [1, 365], got {julian_day}.")
    if not 1 <= eff_lay_day <= 365:
        raise ValueError(f"lay_julian_day must be in [1, 365], got {eff_lay_day}.")
    if eff_inc_days <= 0 or eff_rear_days <= 0 or eff_fledge_days <= 0:
        raise ValueError("Phase durations (incubation, rearing, post_fledging) must be > 0.")

    if not breeding_status:
        return PhenologyPhase.NON_BREEDING

    hatch_day = eff_lay_day + eff_inc_days
    fledge_day = hatch_day + eff_rear_days
    end_post_fledging_day = fledge_day + eff_fledge_days

    if julian_day < eff_lay_day:
        return PhenologyPhase.PRE_BREEDING
    if julian_day < hatch_day:
        return PhenologyPhase.INCUBATION
    if julian_day < fledge_day:
        return PhenologyPhase.REARING
    if julian_day < end_post_fledging_day:
        return PhenologyPhase.POST_FLEDGING
    return PhenologyPhase.NON_BREEDING


def next_behavioral_state(
    current_state: AgentState,
    sex: Sex,
    breeding_phase: PhenologyPhase,
    solar_hour: float,
    t_sunrise: float,
    t_sunset: float,
    wind_speed_ms: float,
    rainfall_mm: float,
    dist_to_nest_m: float,
    prey_detectability: float,
    prey_detected: bool,
    attack_succeeded: bool | None,
    intruder_in_k95: bool,
    energy_reserve_kj: float,
    crop_mass_g: float,
    steps_searching_spot: int,
    species_config: SpeciesConfig,
) -> AgentState:
    """Compute the next discrete FSM behavioral state ``Sigma_{t+1}``.

    Enforces four coupled behavioral and physiological rules:
      1. **Strict day/night & storm shelter rule**: immediate transition to
         ``ROOSTING`` whenever ``solar_hour < t_sunrise`` or ``solar_hour >= t_sunset``,
         or during extreme storm/rainfall (``storm_wind_speed_ms``, ``heavy_rainfall_mm``).
      2. **Energy & crop hysteresis**:
         - Hunting trigger (``FORAGING_SEARCH``) requires **both**
           ``energy_reserve_kj < hunt_energy_threshold * E_max`` and
           ``crop_mass_g < hunt_crop_threshold * max_crop_g``.
         - Satiety rest triggers when ``energy_reserve_kj >= satiety_energy_threshold * E_max``
           **or** ``crop_mass_g >= satiety_crop_threshold * max_crop_g``, keeping the
           raptor perched in digestion/rest (``FEEDING`` or ``NEST_ATTENDANCE``).
         - Emergency survival (``energy_reserve_kj < emergency_energy_threshold * E_max``)
           forces foraging search on any non-closed habitat outside extreme storms.
      3. **Free spatial emergence**: no circular ``K75%`` boundary restricts hunting;
         foraging zones emerge freely from ``CPF + D_CLC + spatial memory``.
      4. **Zero deadlock in ``FORAGING_SEARCH``**: abandons barren patches back to
         ``TRANSIT_SOARING`` once ``steps_searching_spot >= give_up_steps``.

    Args:
        current_state: Current ``AgentState`` at time ``t``.
        sex: Individual sex (``MALE`` or ``FEMALE``).
        breeding_phase: Current ``PhenologyPhase``.
        solar_hour: Current solar hour in decimal hours ``[0.0, 24.0]``.
        t_sunrise: Sunrise time in decimal hours ``[0.0, 24.0]``.
        t_sunset: Sunset time in decimal hours ``[0.0, 24.0]``.
        wind_speed_ms: Local horizontal wind speed in m/s (``>= 0``).
        rainfall_mm: Local hourly rainfall in mm (``>= 0``).
        dist_to_nest_m: Euclidean distance to active nest in meters (``>= 0``).
        prey_detectability: Local ``D_CLC`` index in ``[0.0, 1.0]``.
        prey_detected: True if a prey group was detected on this step.
        attack_succeeded: Outcome of a hunting attack when ``current_state == HUNTING_ATTACK``.
        intruder_in_k95: True if a non-partner conspecific is detected inside ``K95%``.
        energy_reserve_kj: Current assimilated internal energy reserve in kJ (``>= 0``).
        crop_mass_g: Current crop food mass in grams (``>= 0``).
        steps_searching_spot: Consecutive search steps on the current spot without detection.
        species_config: Validated species parameters.

    Returns:
        Next ``AgentState``.

    Raises:
        ValueError: If inputs are non-finite or violate physical domains.
    """
    if not isinstance(sex, Sex):
        raise ValueError(f"sex must be a Sex enum, got {sex!r}.")
    if not isinstance(breeding_phase, PhenologyPhase):
        raise ValueError(f"breeding_phase must be a PhenologyPhase enum, got {breeding_phase!r}.")
    if not isinstance(steps_searching_spot, int) or isinstance(steps_searching_spot, bool):
        raise ValueError(f"steps_searching_spot must be an integer, got {steps_searching_spot!r}.")

    for value, name in (
        (solar_hour, "solar_hour"),
        (t_sunrise, "t_sunrise"),
        (t_sunset, "t_sunset"),
        (wind_speed_ms, "wind_speed_ms"),
        (rainfall_mm, "rainfall_mm"),
        (dist_to_nest_m, "dist_to_nest_m"),
        (prey_detectability, "prey_detectability"),
        (energy_reserve_kj, "energy_reserve_kj"),
        (crop_mass_g, "crop_mass_g"),
    ):
        _require_finite(value, name)

    if not 0.0 <= solar_hour <= 24.0:
        raise ValueError(f"solar_hour must be in [0.0, 24.0], got {solar_hour}.")
    if not (0.0 <= t_sunrise < t_sunset <= 24.0):
        raise ValueError(
            f"Expected 0.0 <= t_sunrise < t_sunset <= 24.0, got ({t_sunrise}, {t_sunset})."
        )
    if wind_speed_ms < 0.0:
        raise ValueError(f"wind_speed_ms must be >= 0, got {wind_speed_ms}.")
    if rainfall_mm < 0.0:
        raise ValueError(f"rainfall_mm must be >= 0, got {rainfall_mm}.")
    if dist_to_nest_m < 0.0:
        raise ValueError(f"dist_to_nest_m must be >= 0, got {dist_to_nest_m}.")
    if not 0.0 <= prey_detectability <= 1.0:
        raise ValueError(f"prey_detectability must be in [0.0, 1.0], got {prey_detectability}.")
    if energy_reserve_kj < 0.0:
        raise ValueError(f"energy_reserve_kj must be >= 0, got {energy_reserve_kj}.")
    if crop_mass_g < 0.0:
        raise ValueError(f"crop_mass_g must be >= 0, got {crop_mass_g}.")
    if steps_searching_spot < 0:
        raise ValueError(f"steps_searching_spot must be >= 0, got {steps_searching_spot}.")

    fsm = species_config.fsm

    # 1. Strict day/night cycle and extreme weather shelter override.
    is_daytime = t_sunrise <= solar_hour < t_sunset
    is_extreme_weather = (
        wind_speed_ms >= fsm.storm_wind_speed_ms or rainfall_mm >= fsm.heavy_rainfall_mm
    )
    if not is_daytime or is_extreme_weather:
        return AgentState.ROOSTING

    favorable_spot_thresh = species_config.foraging.favorable_hunting_spot_thresh
    nest_buffer_m = species_config.spatial.nest_buffer_radius_m
    max_crop_g = species_config.energetics.max_crop_capacity_g
    e_max_kj = species_config.energetics.energy_max_kj(sex)
    is_brood_care_phase = breeding_phase in (PhenologyPhase.INCUBATION, PhenologyPhase.REARING)

    # Physiological hysteresis regimes coupled to internal energy reserve E_max and crop capacity.
    is_satiated = (
        energy_reserve_kj >= fsm.satiety_energy_threshold * e_max_kj
        or crop_mass_g >= fsm.satiety_crop_threshold * max_crop_g
    )
    can_trigger_hunt = (
        energy_reserve_kj < fsm.hunt_energy_threshold * e_max_kj
        and crop_mass_g < fsm.hunt_crop_threshold * max_crop_g
    )
    is_emergency = energy_reserve_kj < fsm.emergency_energy_threshold * e_max_kj

    # 2. Territorial defense against conspecific intruders inside K95%.
    if current_state is AgentState.TERRITORIAL_DEFENSE:
        return AgentState.TERRITORIAL_DEFENSE if intruder_in_k95 else AgentState.TRANSIT_SOARING

    if intruder_in_k95 and current_state in (
        AgentState.TRANSIT_SOARING,
        AgentState.FORAGING_SEARCH,
    ):
        return AgentState.TERRITORIAL_DEFENSE

    # 3. Resolve immediate hunting attack outcome before applying resting/satiety gates.
    if current_state is AgentState.HUNTING_ATTACK:
        if bool(attack_succeeded):
            return AgentState.FEEDING
        if is_satiated:
            if is_brood_care_phase and dist_to_nest_m <= nest_buffer_m:
                return AgentState.NEST_ATTENDANCE
            return AgentState.FEEDING
        return AgentState.FORAGING_SEARCH

    # 4. Satiety override: satiated birds never hunt and remain perched (or deliver brood prey).
    if is_satiated:
        if is_brood_care_phase:
            if dist_to_nest_m <= nest_buffer_m:
                return AgentState.NEST_ATTENDANCE
            if crop_mass_g > 0.0 or sex is Sex.FEMALE:
                return AgentState.TRANSIT_SOARING
        return AgentState.FEEDING

    # 5. State-specific diurnal transitions when not satiated.
    spot_huntable = prey_detectability >= favorable_spot_thresh or (
        is_emergency and prey_detectability > 0.0
    )

    if current_state is AgentState.ROOSTING:
        if (
            sex is Sex.FEMALE
            and is_brood_care_phase
            and dist_to_nest_m <= nest_buffer_m
            and not is_emergency
        ):
            return AgentState.NEST_ATTENDANCE
        # Emergency starvation or light/moderate rain at wake-up triggers immediate foraging.
        if can_trigger_hunt and spot_huntable and (is_emergency or rainfall_mm > 0.0):
            return AgentState.FORAGING_SEARCH
        return AgentState.TRANSIT_SOARING

    if current_state is AgentState.NEST_ATTENDANCE:
        if is_emergency and can_trigger_hunt:
            return AgentState.TRANSIT_SOARING
        if (
            sex is Sex.FEMALE
            and breeding_phase is PhenologyPhase.INCUBATION
            and dist_to_nest_m <= nest_buffer_m
            and crop_mass_g > fsm.incubation_crop_threshold * max_crop_g
        ):
            return AgentState.NEST_ATTENDANCE
        return AgentState.TRANSIT_SOARING

    if current_state is AgentState.TRANSIT_SOARING:
        if (
            is_brood_care_phase
            and dist_to_nest_m <= nest_buffer_m
            and (crop_mass_g > 0.0 or (sex is Sex.FEMALE and not is_emergency))
        ):
            return AgentState.NEST_ATTENDANCE
        if can_trigger_hunt and spot_huntable:
            return AgentState.FORAGING_SEARCH
        return AgentState.TRANSIT_SOARING

    if current_state is AgentState.FORAGING_SEARCH:
        if prey_detected:
            return AgentState.HUNTING_ATTACK
        # Give-up guardrail: leave empty or unsuitable patches to avoid stagnation.
        min_detect = 0.0 if is_emergency else favorable_spot_thresh
        habitat_unsuitable = (
            prey_detectability <= 0.0 if is_emergency else prey_detectability < min_detect
        )
        if steps_searching_spot >= fsm.give_up_steps or habitat_unsuitable:
            return AgentState.TRANSIT_SOARING
        return AgentState.FORAGING_SEARCH

    if current_state is AgentState.FEEDING:
        # Deliver food to nest immediately during brood care.
        if is_brood_care_phase and crop_mass_g > 0.0:
            return AgentState.TRANSIT_SOARING
        if can_trigger_hunt and spot_huntable:
            return AgentState.FORAGING_SEARCH
        return AgentState.TRANSIT_SOARING

    raise ValueError(f"Unsupported current_state: {current_state!r}.")


def select_flight_mode(
    state: AgentState,
    w_uplift_ms: float,
    wind_speed_ms: float,
    perch_availability: float,
    species_config: SpeciesConfig,
    *,
    sex: Sex = Sex.MALE,
    breeding_phase: PhenologyPhase = PhenologyPhase.NON_BREEDING,
    energy_reserve_kj: float | None = None,
    crop_mass_g: float = 0.0,
) -> FlightMode:
    """Select the locomotion mode ``M_flight`` for a given behavioral state.

    Couples aerology (``soaring_uplift_threshold_ms``, ``wind_speed_optimal_band_ms``)
    with physiological hysteresis:
      - Satiated birds (``E >= satiety_energy_threshold * E_max`` or
        ``C >= satiety_crop_threshold * C_max``) stay ``FlightMode.PERCHED``
        unless commuting brood prey or defending territory.
      - Emergency starving birds (``E < emergency_energy_threshold * E_max``)
        actively prospect in flight even under mediocre aerology.
      - Non-hungry birds in the hysteresis band ``[70%, 85%)`` wait ``PERCHED``
        when ``w_uplift_ms < soaring_uplift_threshold_ms`` rather than wasting
        ``11x BMR`` in flapping transit at dawn/dusk.

    Args:
        state: Target ``AgentState`` for the current step.
        w_uplift_ms: Local vertical uplift velocity ``w_uplift`` in m/s.
        wind_speed_ms: Local horizontal wind speed in m/s (``>= 0``).
        perch_availability: Natural perch density in perches/ha (``>= 0``).
        species_config: Validated species parameters.
        sex: Individual sex selecting ``E_max``.
        breeding_phase: Current phenological phase (for brood prey delivery).
        energy_reserve_kj: Optional internal assimilated energy reserve in kJ (``>= 0``).
        crop_mass_g: Current crop food mass in grams (``>= 0``).

    Returns:
        Selected ``FlightMode`` (``NONE``, ``PERCHED``, ``SOARING_GLIDING``, or ``FLAPPING``).

    Raises:
        ValueError: If numeric inputs are non-finite or negative where forbidden.
    """
    _require_finite(w_uplift_ms, "w_uplift_ms")
    _require_finite(wind_speed_ms, "wind_speed_ms")
    _require_finite(perch_availability, "perch_availability")
    _require_finite(crop_mass_g, "crop_mass_g")
    if wind_speed_ms < 0.0:
        raise ValueError(f"wind_speed_ms must be >= 0, got {wind_speed_ms}.")
    if perch_availability < 0.0:
        raise ValueError(f"perch_availability must be >= 0, got {perch_availability}.")
    if crop_mass_g < 0.0:
        raise ValueError(f"crop_mass_g must be >= 0, got {crop_mass_g}.")
    if energy_reserve_kj is not None:
        _require_finite(energy_reserve_kj, "energy_reserve_kj")
        if energy_reserve_kj < 0.0:
            raise ValueError(f"energy_reserve_kj must be >= 0, got {energy_reserve_kj}.")

    if state is AgentState.ROOSTING:
        return FlightMode.NONE

    if state in (AgentState.NEST_ATTENDANCE, AgentState.FEEDING):
        return FlightMode.PERCHED

    if state is AgentState.HUNTING_ATTACK:
        return FlightMode.FLAPPING

    fsm = species_config.fsm
    soaring_thresh_ms = fsm.soaring_uplift_threshold_ms
    wind_low_ms, wind_high_ms = species_config.kinematics.wind_speed_optimal_band_ms
    max_crop_g = species_config.energetics.max_crop_capacity_g

    if energy_reserve_kj is not None:
        e_max_kj = species_config.energetics.energy_max_kj(sex)
        is_emergency = energy_reserve_kj < fsm.emergency_energy_threshold * e_max_kj
        is_satiated = (
            energy_reserve_kj >= fsm.satiety_energy_threshold * e_max_kj
            or crop_mass_g >= fsm.satiety_crop_threshold * max_crop_g
        )
        can_trigger_hunt = (
            energy_reserve_kj < fsm.hunt_energy_threshold * e_max_kj
            and crop_mass_g < fsm.hunt_crop_threshold * max_crop_g
        )
    else:
        is_emergency = False
        is_satiated = crop_mass_g >= fsm.satiety_crop_threshold * max_crop_g
        can_trigger_hunt = True

    if state is AgentState.FORAGING_SEARCH:
        if is_satiated:
            return FlightMode.PERCHED
        unfavorable_aerology = (
            w_uplift_ms < soaring_thresh_ms
            or wind_speed_ms < wind_low_ms
            or wind_speed_ms > wind_high_ms
        )
        if unfavorable_aerology and perch_availability > 0.0 and not is_emergency:
            return FlightMode.PERCHED
        return (
            FlightMode.SOARING_GLIDING
            if w_uplift_ms >= soaring_thresh_ms
            else FlightMode.FLAPPING
        )

    if state is AgentState.TERRITORIAL_DEFENSE:
        return (
            FlightMode.SOARING_GLIDING
            if w_uplift_ms >= soaring_thresh_ms
            else FlightMode.FLAPPING
        )

    if state is AgentState.TRANSIT_SOARING:
        is_brood_delivery = (
            breeding_phase in (PhenologyPhase.INCUBATION, PhenologyPhase.REARING)
            and crop_mass_g > 0.0
        )
        if is_satiated and not is_brood_delivery:
            return FlightMode.PERCHED
        if (
            not can_trigger_hunt
            and not is_emergency
            and not is_brood_delivery
            and w_uplift_ms < soaring_thresh_ms
            and perch_availability > 0.0
        ):
            return FlightMode.PERCHED
        return (
            FlightMode.SOARING_GLIDING
            if w_uplift_ms >= soaring_thresh_ms
            else FlightMode.FLAPPING
        )

    raise ValueError(f"Unsupported AgentState: {state!r}.")
