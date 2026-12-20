"""Architectural decoupling checks and integration tests for SimulationScheduler & RaptorAgent."""

from __future__ import annotations

import ast
import math
from collections import Counter
from dataclasses import fields
from pathlib import Path

import pytest

from bonelli_ibm.agents.raptor import RaptorAgent
from bonelli_ibm.core.config import (
    EnvironmentConfig,
    SimulationConfig,
    SpeciesConfig,
    load_environment_config,
    load_species_config,
)
from bonelli_ibm.core.rng import create_rng
from bonelli_ibm.core.scheduler import SimulationScheduler
from bonelli_ibm.core.types import AgentState, AgentTelemetry, FlightMode, PhenologyPhase, Sex
from bonelli_ibm.environment.mock_env import MockEnvironment

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = REPO_ROOT / "src" / "bonelli_ibm" / "core"
BONELLI_YAML = REPO_ROOT / "configs" / "species" / "bonelli.yaml"
ALPILLES_YAML = REPO_ROOT / "configs" / "environments" / "alpilles.yaml"

CENTRAL_NEST_POS = (10_000.0, 10_000.0, 250.0)


@pytest.fixture(scope="module")
def species_config() -> SpeciesConfig:
    """Load validated Aquila fasciata configuration."""
    return load_species_config(BONELLI_YAML)


@pytest.fixture(scope="module")
def env_config() -> EnvironmentConfig:
    """Load validated Alpilles environment configuration."""
    return load_environment_config(ALPILLES_YAML)


def test_core_package_never_imports_agents_or_environment() -> None:
    """Enforce strict architectural decoupling: core/ must never import agents/ or environment/."""
    forbidden_prefixes = ("bonelli_ibm.agents", "bonelli_ibm.environment")
    py_files = sorted(CORE_DIR.glob("*.py"))
    assert len(py_files) >= 5

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"Forbidden import '{alias.name}' in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"Forbidden from-import '{node.module}' in {py_file.name}"
                )


def _run_48h_simulation(
    species_config: SpeciesConfig,
    env_config: EnvironmentConfig,
    seed: int,
    start_julian_day: int = 160,
) -> tuple[list[AgentTelemetry], RaptorAgent]:
    """Run a 48-hour (576 steps of 300 s) simulation of 1 NON_BREEDING male on MockEnvironment."""
    rng = create_rng(seed)
    sim_cfg = SimulationConfig(
        seed=seed,
        start_julian_day=start_julian_day,
        duration_days=2,
        dt_behavioral_s=300.0,
        dt_hourly_s=3_600.0,
        dt_daily_s=86_400.0,
        warmup_years=0,
    )
    env = MockEnvironment(
        env_config=env_config,
        rng=rng,
        start_julian_day=start_julian_day,
    )
    agent = RaptorAgent(
        agent_id=1,
        sex=Sex.MALE,
        phenology_phase=PhenologyPhase.NON_BREEDING,
        nest_position=CENTRAL_NEST_POS,
        env=env,
        config=species_config,
        rng=rng,
        initial_energy_kj=2_500.0,
    )
    scheduler = SimulationScheduler(
        sim_config=sim_cfg,
        environment=env,
        agents=[agent],
        rng=rng,
    )
    records = scheduler.run()
    return records, agent


def test_48h_simulation_telemetry_integrity_and_diurnal_activity(
    species_config: SpeciesConfig,
    env_config: EnvironmentConfig,
) -> None:
    """48h run yields 576 finite telemetry records, bounded energy, and majority soaring flight."""
    records, agent = _run_48h_simulation(species_config, env_config, seed=42)

    # 48 h * 12 steps/h = 576 records
    assert len(records) == 576
    assert records[0].t == pytest.approx(0.0)
    assert records[-1].t == pytest.approx(575 * 300.0)
    assert {rec.julian_day for rec in records} == {160, 161}
    assert agent.is_alive is True

    telemetry_fields = fields(AgentTelemetry)
    for rec in records:
        for fld in telemetry_fields:
            val = getattr(rec, fld.name)
            if isinstance(val, float):
                assert math.isfinite(val), f"Non-finite {fld.name}={val} at t={rec.t}"
        assert 0.0 <= rec.x <= MockEnvironment.DOMAIN_SIZE_M
        assert 0.0 <= rec.y <= MockEnvironment.DOMAIN_SIZE_M
        assert 0.0 <= rec.energy_reserve <= agent.energy_max_kj
        assert 0.0 <= rec.crop_mass <= species_config.energetics.max_crop_capacity_g
        assert 0.0 <= rec.daily_time_in_flight <= 1.0
        assert 0.0 <= rec.daily_straightness <= 1.0
        assert rec.daily_distance >= 0.0
        assert rec.daily_odba >= 0.0

    # Strict nocturnal ROOSTING around 01:00-03:00 on both simulated nights
    night_records = [rec for rec in records if (rec.t % 86_400.0) / 3_600.0 < 4.0]
    assert len(night_records) > 0
    assert all(rec.behavioral_state is AgentState.ROOSTING for rec in night_records)
    assert all(rec.flight_mode is FlightMode.NONE for rec in night_records)

    # Real diurnal activity, displacement, foraging behavior, and soaring dominance over flapping
    visited_states = {rec.behavioral_state for rec in records}
    assert AgentState.ROOSTING in visited_states
    assert AgentState.TRANSIT_SOARING in visited_states
    assert AgentState.FORAGING_SEARCH in visited_states

    mode_counts = Counter(rec.flight_mode for rec in records)
    assert mode_counts[FlightMode.SOARING_GLIDING] > mode_counts[FlightMode.FLAPPING]

    max_daily_distance = max(rec.daily_distance for rec in records)
    assert max_daily_distance > 1_000.0
    assert agent.total_attacks >= 1


def test_energy_capped_at_e_max_and_starvation_mortality_freezes_agent(
    species_config: SpeciesConfig,
    env_config: EnvironmentConfig,
) -> None:
    """Energy clamps strictly to sex-specific E_max; reaching <= 0 kills and freezes the agent."""
    rng = create_rng(123)
    env = MockEnvironment(
        env_config=env_config,
        rng=rng,
        start_julian_day=160,
        base_prey_density=0.0,
    )

    # 1. Strict E_max ceiling during crop digestion for both male (6000 kJ) and female (7200 kJ)
    for sex, expected_e_max in ((Sex.MALE, 6_000.0), (Sex.FEMALE, 7_200.0)):
        bird = RaptorAgent(
            agent_id=10,
            sex=sex,
            phenology_phase=PhenologyPhase.NON_BREEDING,
            nest_position=CENTRAL_NEST_POS,
            env=env,
            config=species_config,
            rng=create_rng(10),
            initial_energy_kj=expected_e_max - 5.0,
            initial_crop_mass_g=450.0,
        )
        assert bird.energy_max_kj == pytest.approx(expected_e_max)
        for step_idx in range(12):
            rec = bird.step(t=12.0 * 3_600.0 + step_idx * 300.0, dt=300.0)
            assert 0.0 <= rec.energy_reserve <= expected_e_max
        assert bird.energy_reserve_kj == pytest.approx(expected_e_max)
        assert bird.is_alive is True

    # 2. Starvation mortality when energy_reserve_kj drops to <= 0.0
    starving = RaptorAgent(
        agent_id=99,
        sex=Sex.MALE,
        phenology_phase=PhenologyPhase.NON_BREEDING,
        nest_position=CENTRAL_NEST_POS,
        env=env,
        config=species_config,
        rng=create_rng(99),
        initial_energy_kj=1.0,
        initial_crop_mass_g=0.0,
    )
    assert starving.is_alive is True

    # One daytime step expends > 1.0 kJ -> reaches 0.0 kJ and dies
    first_rec = starving.step(t=12.0 * 3_600.0, dt=300.0)
    assert starving.is_alive is False
    assert starving.energy_reserve_kj == 0.0
    assert first_rec.energy_reserve == 0.0
    death_pos = (starving.x, starving.y, starving.z)
    attacks_at_death = starving.total_attacks

    # Subsequent steps keep the dead agent completely frozen (zero displacement, zero hunting)
    for step_idx in range(1, 20):
        rec = starving.step(t=12.0 * 3_600.0 + step_idx * 300.0, dt=300.0)
        assert starving.is_alive is False
        assert (rec.x, rec.y, rec.z) == death_pos
        assert (rec.vx, rec.vy, rec.vz) == (0.0, 0.0, 0.0)
        assert rec.energy_reserve == 0.0
        assert rec.behavioral_state is AgentState.ROOSTING
        assert rec.flight_mode is FlightMode.NONE
        assert starving.total_attacks == attacks_at_death


def test_raptor_forages_beyond_former_k75_radius_on_open_habitat(
    species_config: SpeciesConfig,
    env_config: EnvironmentConfig,
) -> None:
    """Hungry agent placed 8 km from nest (far outside old ~2.78 km K75) hunts on open grassland."""
    rng = create_rng(321)
    env = MockEnvironment(
        env_config=env_config,
        rng=rng,
        start_julian_day=160,
        base_prey_density=2.5,
    )
    far_open_pos = (10_000.0, 2_000.0, 80.0)  # 8.0 km south of nest on D_CLC=1.0 dry grassland
    agent = RaptorAgent(
        agent_id=2,
        sex=Sex.MALE,
        phenology_phase=PhenologyPhase.NON_BREEDING,
        nest_position=CENTRAL_NEST_POS,
        initial_position=far_open_pos,
        env=env,
        config=species_config,
        rng=rng,
        initial_energy_kj=2_500.0,
    )
    assert not hasattr(agent, "_k75_radius_m")

    visited_states: set[AgentState] = set()
    for step_idx in range(15):
        rec = agent.step(t=10.0 * 3_600.0 + step_idx * 300.0, dt=300.0)
        visited_states.add(rec.behavioral_state)
        dist_km = math.hypot(rec.x - CENTRAL_NEST_POS[0], rec.y - CENTRAL_NEST_POS[1]) / 1_000.0
        assert dist_km > 4.0

    assert AgentState.FORAGING_SEARCH in visited_states or AgentState.FEEDING in visited_states
    assert agent.total_attacks >= 1


def test_48h_simulation_strict_reproducibility(
    species_config: SpeciesConfig,
    env_config: EnvironmentConfig,
) -> None:
    """Identical seed yields bit-for-bit identical 48h telemetry trajectories."""
    records_a, _ = _run_48h_simulation(species_config, env_config, seed=2026)
    records_b, _ = _run_48h_simulation(species_config, env_config, seed=2026)
    records_c, _ = _run_48h_simulation(species_config, env_config, seed=7777)

    assert records_a == records_b
    assert records_a != records_c


def test_scheduler_rejects_invalid_timestep_ratio_and_calendar_bounds(
    env_config: EnvironmentConfig,
) -> None:
    """SimulationScheduler validates hourly/behavioral step ratio and step_daily/hourly bounds."""
    env = MockEnvironment(env_config, create_rng(1))
    bad_sim_cfg = SimulationConfig(dt_behavioral_s=350.0, dt_hourly_s=3_600.0)
    with pytest.raises(ValueError, match="multiple"):
        SimulationScheduler(sim_config=bad_sim_cfg, environment=env, agents=[])

    scheduler = SimulationScheduler(
        sim_config=SimulationConfig(duration_days=1),
        environment=env,
        agents=[],
    )
    with pytest.raises(ValueError, match="julian_day"):
        scheduler.step_daily(366)
    with pytest.raises(ValueError, match="hour"):
        scheduler.step_hourly(1, 24)
