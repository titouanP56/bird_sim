"""Unit tests for the Finite State Machine, hysteresis, and flight-mode rules (Jalon 3.3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from bonelli_ibm.agents.state_machine import (
    compute_phenology_phase,
    next_behavioral_state,
    select_flight_mode,
)
from bonelli_ibm.core.config import SpeciesConfig, load_species_config
from bonelli_ibm.core.types import AgentState, FlightMode, PhenologyPhase, Sex

REPO_ROOT = Path(__file__).resolve().parents[1]
BONELLI_YAML = REPO_ROOT / "configs" / "species" / "bonelli.yaml"


@pytest.fixture(scope="module")
def species_config() -> SpeciesConfig:
    """Load validated Aquila fasciata configuration once per module."""
    return load_species_config(BONELLI_YAML)


def test_day_night_roosting_transitions(species_config: SpeciesConfig) -> None:
    """Agent stays in ROOSTING before sunrise, wakes at sunrise, and roosts at sunset."""
    common = {
        "sex": Sex.MALE,
        "breeding_phase": PhenologyPhase.NON_BREEDING,
        "t_sunrise": 6.0,
        "t_sunset": 19.5,
        "wind_speed_ms": 5.0,
        "rainfall_mm": 0.0,
        "dist_to_nest_m": 0.0,
        "prey_detectability": 1.0,
        "prey_detected": False,
        "attack_succeeded": None,
        "intruder_in_k95": False,
        "energy_reserve_kj": 2_500.0,
        "crop_mass_g": 0.0,
        "steps_searching_spot": 0,
        "species_config": species_config,
    }

    # Pre-dawn -> stays in ROOSTING
    assert (
        next_behavioral_state(current_state=AgentState.ROOSTING, solar_hour=5.5, **common)
        is AgentState.ROOSTING
    )

    # Sunrise -> wakes into TRANSIT_SOARING
    assert (
        next_behavioral_state(current_state=AgentState.ROOSTING, solar_hour=6.0, **common)
        is AgentState.TRANSIT_SOARING
    )

    # Sunset -> returns immediately to ROOSTING from active states
    for active_state in (
        AgentState.TRANSIT_SOARING,
        AgentState.FORAGING_SEARCH,
        AgentState.FEEDING,
        AgentState.NEST_ATTENDANCE,
    ):
        assert (
            next_behavioral_state(current_state=active_state, solar_hour=19.5, **common)
            is AgentState.ROOSTING
        )


def test_foraging_search_escapes_to_roosting_at_night_or_extreme_weather(
    species_config: SpeciesConfig,
) -> None:
    """FORAGING_SEARCH never deadlocks at nightfall, during heavy rain, or in a storm."""
    base = {
        "current_state": AgentState.FORAGING_SEARCH,
        "sex": Sex.MALE,
        "breeding_phase": PhenologyPhase.NON_BREEDING,
        "t_sunrise": 6.0,
        "t_sunset": 19.0,
        "dist_to_nest_m": 1_500.0,
        "prey_detectability": 0.75,
        "prey_detected": False,
        "attack_succeeded": None,
        "intruder_in_k95": False,
        "energy_reserve_kj": 2_500.0,
        "crop_mass_g": 0.0,
        "steps_searching_spot": 1,
        "species_config": species_config,
    }

    # 1. Nightfall override
    assert (
        next_behavioral_state(solar_hour=19.1, wind_speed_ms=5.0, rainfall_mm=0.0, **base)
        is AgentState.ROOSTING
    )

    # 2. Heavy rainfall override read from SpeciesConfig.fsm
    assert (
        next_behavioral_state(
            solar_hour=12.0,
            wind_speed_ms=5.0,
            rainfall_mm=species_config.fsm.heavy_rainfall_mm,
            **base,
        )
        is AgentState.ROOSTING
    )

    # 3. Severe storm wind override read from SpeciesConfig.fsm
    assert (
        next_behavioral_state(
            solar_hour=12.0,
            wind_speed_ms=species_config.fsm.storm_wind_speed_ms,
            rainfall_mm=0.0,
            **base,
        )
        is AgentState.ROOSTING
    )


def test_foraging_search_give_up_guardrail(species_config: SpeciesConfig) -> None:
    """FORAGING_SEARCH returns to TRANSIT_SOARING after give_up_steps without prey."""
    give_up_steps = species_config.fsm.give_up_steps
    kwargs = {
        "current_state": AgentState.FORAGING_SEARCH,
        "sex": Sex.MALE,
        "breeding_phase": PhenologyPhase.NON_BREEDING,
        "solar_hour": 11.0,
        "t_sunrise": 6.0,
        "t_sunset": 19.0,
        "wind_speed_ms": 5.0,
        "rainfall_mm": 0.0,
        "dist_to_nest_m": 1_200.0,
        "prey_detectability": 0.75,
        "prey_detected": False,
        "attack_succeeded": None,
        "intruder_in_k95": False,
        "energy_reserve_kj": 2_500.0,
        "crop_mass_g": 0.0,
        "species_config": species_config,
    }

    # Below give-up threshold -> keep searching
    assert (
        next_behavioral_state(steps_searching_spot=give_up_steps - 1, **kwargs)
        is AgentState.FORAGING_SEARCH
    )

    # Reached give-up threshold -> abandon patch into TRANSIT_SOARING
    assert (
        next_behavioral_state(steps_searching_spot=give_up_steps, **kwargs)
        is AgentState.TRANSIT_SOARING
    )


def test_foraging_possible_beyond_former_k75_radius_on_open_habitat(
    species_config: SpeciesConfig,
) -> None:
    """No circular K75% lock blocks FORAGING_SEARCH far from nest on open habitat."""
    # Old circular K75% radius for 24.30 km^2 was ~2_781 m; test at 12_000 m (> 4x radius).
    state_far = next_behavioral_state(
        current_state=AgentState.TRANSIT_SOARING,
        sex=Sex.MALE,
        breeding_phase=PhenologyPhase.NON_BREEDING,
        solar_hour=11.0,
        t_sunrise=6.0,
        t_sunset=19.0,
        wind_speed_ms=5.0,
        rainfall_mm=0.0,
        dist_to_nest_m=12_000.0,
        prey_detectability=0.75,
        prey_detected=False,
        attack_succeeded=None,
        intruder_in_k95=False,
        energy_reserve_kj=2_500.0,
        crop_mass_g=0.0,
        steps_searching_spot=0,
        species_config=species_config,
    )
    assert state_far is AgentState.FORAGING_SEARCH


def test_energy_and_crop_hysteresis_and_emergency_survival(
    species_config: SpeciesConfig,
) -> None:
    """Satiated eagle (>=85% E_max) stays perched even if crop drops; <25% forces search."""
    e_max_male = species_config.energetics.energy_max_kj(Sex.MALE)
    max_crop = species_config.energetics.max_crop_capacity_g
    base = {
        "sex": Sex.MALE,
        "breeding_phase": PhenologyPhase.NON_BREEDING,
        "solar_hour": 12.0,
        "t_sunrise": 6.0,
        "t_sunset": 19.0,
        "wind_speed_ms": 5.0,
        "rainfall_mm": 0.0,
        "dist_to_nest_m": 2_000.0,
        "prey_detectability": 0.85,
        "prey_detected": False,
        "attack_succeeded": None,
        "intruder_in_k95": False,
        "steps_searching_spot": 0,
        "species_config": species_config,
    }

    # 1. Satiated by energy (>= 85% E_max) with nearly empty crop (5% < 35%) -> NEVER hunts,
    #    stays in FEEDING / FlightMode.PERCHED (or NEST_ATTENDANCE in reproduction).
    satiated_e = 0.88 * e_max_male
    low_crop = 0.05 * max_crop
    for start_state in (AgentState.FEEDING, AgentState.TRANSIT_SOARING, AgentState.ROOSTING):
        next_st = next_behavioral_state(
            current_state=start_state,
            energy_reserve_kj=satiated_e,
            crop_mass_g=low_crop,
            **base,
        )
        assert next_st is AgentState.FEEDING
        mode = select_flight_mode(
            state=next_st,
            w_uplift_ms=1.5,
            wind_speed_ms=5.0,
            perch_availability=4.0,
            species_config=species_config,
            sex=Sex.MALE,
            energy_reserve_kj=satiated_e,
            crop_mass_g=low_crop,
        )
        assert mode is FlightMode.PERCHED

    # Satiated at nest during brood care -> NEST_ATTENDANCE (FlightMode.PERCHED)
    nest_satiated = next_behavioral_state(
        current_state=AgentState.TRANSIT_SOARING,
        sex=Sex.FEMALE,
        breeding_phase=PhenologyPhase.REARING,
        solar_hour=12.0,
        t_sunrise=6.0,
        t_sunset=19.0,
        wind_speed_ms=5.0,
        rainfall_mm=0.0,
        dist_to_nest_m=10.0,
        prey_detectability=0.85,
        prey_detected=False,
        attack_succeeded=None,
        intruder_in_k95=False,
        energy_reserve_kj=0.90 * species_config.energetics.energy_max_kj(Sex.FEMALE),
        crop_mass_g=0.0,
        steps_searching_spot=0,
        species_config=species_config,
    )
    assert nest_satiated is AgentState.NEST_ATTENDANCE

    # 2. Hysteresis deadband: E in [70%, 85%) with empty crop -> does NOT trigger hunt
    assert (
        next_behavioral_state(
            current_state=AgentState.TRANSIT_SOARING,
            energy_reserve_kj=0.78 * e_max_male,
            crop_mass_g=0.0,
            **base,
        )
        is AgentState.TRANSIT_SOARING
    )

    # Low energy (< 70%) BUT crop >= 35% -> does NOT trigger hunt either (requires BOTH)
    assert (
        next_behavioral_state(
            current_state=AgentState.TRANSIT_SOARING,
            energy_reserve_kj=0.50 * e_max_male,
            crop_mass_g=0.40 * max_crop,
            **base,
        )
        is AgentState.TRANSIT_SOARING
    )

    # Both E < 70% AND crop < 35% -> triggers FORAGING_SEARCH
    assert (
        next_behavioral_state(
            current_state=AgentState.TRANSIT_SOARING,
            energy_reserve_kj=0.65 * e_max_male,
            crop_mass_g=0.20 * max_crop,
            **base,
        )
        is AgentState.FORAGING_SEARCH
    )

    # 3. Emergency survival (< 25% E_max): forces FORAGING_SEARCH even on mediocre habitat
    #    (D_CLC = 0.25 < favorable_hunting_spot_thresh) and actively prospects in mediocre aerology.
    emergency_e = 0.15 * e_max_male
    em_state = next_behavioral_state(
        current_state=AgentState.TRANSIT_SOARING,
        sex=Sex.MALE,
        breeding_phase=PhenologyPhase.NON_BREEDING,
        solar_hour=12.0,
        t_sunrise=6.0,
        t_sunset=19.0,
        wind_speed_ms=11.0,
        rainfall_mm=1.5,
        dist_to_nest_m=3_000.0,
        prey_detectability=0.25,
        prey_detected=False,
        attack_succeeded=None,
        intruder_in_k95=False,
        energy_reserve_kj=emergency_e,
        crop_mass_g=0.0,
        steps_searching_spot=0,
        species_config=species_config,
    )
    assert em_state is AgentState.FORAGING_SEARCH
    em_mode = select_flight_mode(
        state=em_state,
        w_uplift_ms=0.2,
        wind_speed_ms=11.0,
        perch_availability=10.0,
        species_config=species_config,
        sex=Sex.MALE,
        energy_reserve_kj=emergency_e,
        crop_mass_g=0.0,
    )
    assert em_mode is FlightMode.FLAPPING


def test_fsm_thresholds_read_from_species_config(species_config: SpeciesConfig) -> None:
    """FSM transitions and soaring switch dynamically obey modified SpeciesConfig.fsm (ADR-04)."""
    custom_fsm = species_config.fsm.model_copy(
        update={
            "storm_wind_speed_ms": 16.0,
            "soaring_uplift_threshold_ms": 1.25,
            "give_up_steps": 2,
        }
    )
    custom_cfg = species_config.model_copy(update={"fsm": custom_fsm})

    # Wind 17.0 m/s is below default 20.0 m/s, but >= custom 16.0 m/s -> forces ROOSTING
    assert (
        next_behavioral_state(
            current_state=AgentState.TRANSIT_SOARING,
            sex=Sex.MALE,
            breeding_phase=PhenologyPhase.NON_BREEDING,
            solar_hour=12.0,
            t_sunrise=6.0,
            t_sunset=19.0,
            wind_speed_ms=17.0,
            rainfall_mm=0.0,
            dist_to_nest_m=1_000.0,
            prey_detectability=0.75,
            prey_detected=False,
            attack_succeeded=None,
            intruder_in_k95=False,
            energy_reserve_kj=2_500.0,
            crop_mass_g=0.0,
            steps_searching_spot=0,
            species_config=custom_cfg,
        )
        is AgentState.ROOSTING
    )

    # Uplift 1.0 m/s is >= default 0.75 m/s (SOARING_GLIDING), but < custom 1.25 m/s -> FLAPPING
    assert (
        select_flight_mode(
            state=AgentState.TRANSIT_SOARING,
            w_uplift_ms=1.0,
            wind_speed_ms=5.0,
            perch_availability=4.0,
            species_config=species_config,
        )
        is FlightMode.SOARING_GLIDING
    )
    assert (
        select_flight_mode(
            state=AgentState.TRANSIT_SOARING,
            w_uplift_ms=1.0,
            wind_speed_ms=5.0,
            perch_availability=4.0,
            species_config=custom_cfg,
        )
        is FlightMode.FLAPPING
    )


def test_foraging_search_switches_to_perched_mode_in_unfavorable_aerology(
    species_config: SpeciesConfig,
) -> None:
    """Poor uplift or out-of-band wind with perches > 0 selects FlightMode.PERCHED."""
    # Weak uplift (< soaring_uplift_threshold_ms) with available perches -> sit-and-wait PERCHED
    assert (
        select_flight_mode(
            state=AgentState.FORAGING_SEARCH,
            w_uplift_ms=0.2,
            wind_speed_ms=5.0,
            perch_availability=4.0,
            species_config=species_config,
        )
        is FlightMode.PERCHED
    )

    # Strong Mistral (> 7.5 m/s) even with uplift, when perches exist -> PERCHED
    assert (
        select_flight_mode(
            state=AgentState.FORAGING_SEARCH,
            w_uplift_ms=1.5,
            wind_speed_ms=14.0,
            perch_availability=25.0,
            species_config=species_config,
        )
        is FlightMode.PERCHED
    )

    # Weak uplift WITHOUT perches (perch_availability == 0) -> must flap
    assert (
        select_flight_mode(
            state=AgentState.FORAGING_SEARCH,
            w_uplift_ms=0.2,
            wind_speed_ms=5.0,
            perch_availability=0.0,
            species_config=species_config,
        )
        is FlightMode.FLAPPING
    )

    # Favorable uplift and optimal wind -> SOARING_GLIDING search
    assert (
        select_flight_mode(
            state=AgentState.FORAGING_SEARCH,
            w_uplift_ms=1.8,
            wind_speed_ms=5.0,
            perch_availability=4.0,
            species_config=species_config,
        )
        is FlightMode.SOARING_GLIDING
    )


def test_attack_feeding_territorial_and_female_incubation_transitions(
    species_config: SpeciesConfig,
) -> None:
    """Verify remaining FSM transitions: attack/feeding, territorial defense, female nest care."""
    base = {
        "solar_hour": 10.0,
        "t_sunrise": 6.0,
        "t_sunset": 19.0,
        "wind_speed_ms": 5.0,
        "rainfall_mm": 0.0,
        "prey_detectability": 0.75,
        "energy_reserve_kj": 2_500.0,
        "crop_mass_g": 100.0,
        "steps_searching_spot": 0,
        "species_config": species_config,
    }

    # Prey detected in FORAGING_SEARCH -> HUNTING_ATTACK
    assert (
        next_behavioral_state(
            current_state=AgentState.FORAGING_SEARCH,
            sex=Sex.MALE,
            breeding_phase=PhenologyPhase.NON_BREEDING,
            dist_to_nest_m=1_000.0,
            prey_detected=True,
            attack_succeeded=None,
            intruder_in_k95=False,
            **base,
        )
        is AgentState.HUNTING_ATTACK
    )

    # HUNTING_ATTACK -> FEEDING on success, FORAGING_SEARCH on failure
    assert (
        next_behavioral_state(
            current_state=AgentState.HUNTING_ATTACK,
            sex=Sex.MALE,
            breeding_phase=PhenologyPhase.NON_BREEDING,
            dist_to_nest_m=1_000.0,
            prey_detected=False,
            attack_succeeded=True,
            intruder_in_k95=False,
            **base,
        )
        is AgentState.FEEDING
    )
    assert (
        next_behavioral_state(
            current_state=AgentState.HUNTING_ATTACK,
            sex=Sex.MALE,
            breeding_phase=PhenologyPhase.NON_BREEDING,
            dist_to_nest_m=1_000.0,
            prey_detected=False,
            attack_succeeded=False,
            intruder_in_k95=False,
            **base,
        )
        is AgentState.FORAGING_SEARCH
    )

    # Conspecific intruder in K95% -> TERRITORIAL_DEFENSE, then TRANSIT_SOARING once repelled
    assert (
        next_behavioral_state(
            current_state=AgentState.TRANSIT_SOARING,
            sex=Sex.MALE,
            breeding_phase=PhenologyPhase.NON_BREEDING,
            dist_to_nest_m=3_000.0,
            prey_detected=False,
            attack_succeeded=None,
            intruder_in_k95=True,
            **base,
        )
        is AgentState.TERRITORIAL_DEFENSE
    )
    assert (
        next_behavioral_state(
            current_state=AgentState.TERRITORIAL_DEFENSE,
            sex=Sex.MALE,
            breeding_phase=PhenologyPhase.NON_BREEDING,
            dist_to_nest_m=3_000.0,
            prey_detected=False,
            attack_succeeded=None,
            intruder_in_k95=False,
            **base,
        )
        is AgentState.TRANSIT_SOARING
    )

    # Incubating female waking at nest enters NEST_ATTENDANCE
    assert (
        next_behavioral_state(
            current_state=AgentState.ROOSTING,
            sex=Sex.FEMALE,
            breeding_phase=PhenologyPhase.INCUBATION,
            dist_to_nest_m=5.0,
            prey_detected=False,
            attack_succeeded=None,
            intruder_in_k95=False,
            **base,
        )
        is AgentState.NEST_ATTENDANCE
    )


def test_phenology_calendar_and_invalid_inputs(species_config: SpeciesConfig) -> None:
    """compute_phenology_phase covers full annual calendar and validates inputs."""
    assert (
        compute_phenology_phase(10, breeding_status=False, species_config=species_config)
        is PhenologyPhase.NON_BREEDING
    )
    assert (
        compute_phenology_phase(
            20, breeding_status=True, species_config=species_config, lay_julian_day=55
        )
        is PhenologyPhase.PRE_BREEDING
    )
    assert (
        compute_phenology_phase(
            70, breeding_status=True, species_config=species_config, lay_julian_day=55
        )
        is PhenologyPhase.INCUBATION
    )
    assert (
        compute_phenology_phase(
            120, breeding_status=True, species_config=species_config, lay_julian_day=55
        )
        is PhenologyPhase.REARING
    )
    assert (
        compute_phenology_phase(
            180, breeding_status=True, species_config=species_config, lay_julian_day=55
        )
        is PhenologyPhase.POST_FLEDGING
    )
    assert (
        compute_phenology_phase(
            300, breeding_status=True, species_config=species_config, lay_julian_day=55
        )
        is PhenologyPhase.NON_BREEDING
    )

    with pytest.raises(ValueError, match="julian_day"):
        compute_phenology_phase(0, breeding_status=True, species_config=species_config)
    with pytest.raises(ValueError, match="wind_speed_ms"):
        select_flight_mode(AgentState.TRANSIT_SOARING, 1.0, -1.0, 2.0, species_config)
