"""End-to-end MVP integration tests and biological sanity checks (Jalon 3.4)."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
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
from bonelli_ibm.io.exporter import (
    DAILY_METRICS_COLUMNS,
    REQUIRED_TELEMETRY_COLUMNS,
    compute_daily_metrics,
    export_simulation,
    telemetry_to_dataframe,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BONELLI_YAML = REPO_ROOT / "configs" / "species" / "bonelli.yaml"
ALPILLES_YAML = REPO_ROOT / "configs" / "environments" / "alpilles.yaml"
EXPORTER_FILE = REPO_ROOT / "src" / "bonelli_ibm" / "io" / "exporter.py"

CENTRAL_NEST_POS = (10_000.0, 10_000.0, 250.0)
CENTRAL_NEST_XY = (10_000.0, 10_000.0)


@pytest.fixture(scope="module")
def species_config() -> SpeciesConfig:
    """Load validated Aquila fasciata configuration once per module."""
    return load_species_config(BONELLI_YAML)


@pytest.fixture(scope="module")
def env_config() -> EnvironmentConfig:
    """Load validated Alpilles environment configuration once per module."""
    return load_environment_config(ALPILLES_YAML)


def _run_mvp_simulation(
    species_config: SpeciesConfig,
    env_config: EnvironmentConfig,
    *,
    duration_days: int,
    seed: int,
    sex: Sex = Sex.MALE,
    phase: PhenologyPhase = PhenologyPhase.NON_BREEDING,
    start_julian_day: int = 160,
    initial_energy_kj: float = 2_500.0,
) -> tuple[list[AgentTelemetry], RaptorAgent, MockEnvironment]:
    """Run a reproducible multi-day MVP simulation on MockEnvironment."""
    rng = create_rng(seed)
    sim_cfg = SimulationConfig(
        seed=seed,
        start_julian_day=start_julian_day,
        duration_days=duration_days,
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
        sex=sex,
        phenology_phase=phase,
        nest_position=CENTRAL_NEST_POS,
        env=env,
        config=species_config,
        rng=rng,
        initial_energy_kj=initial_energy_kj,
    )
    scheduler = SimulationScheduler(
        sim_config=sim_cfg,
        environment=env,
        agents=[agent],
        rng=rng,
    )
    records = scheduler.run()
    return records, agent, env


def test_exporter_strict_architectural_decoupling() -> None:
    """io/exporter.py never imports plotly, agents/, or environment/ implementations."""
    forbidden_prefixes = ("plotly", "bonelli_ibm.agents", "bonelli_ibm.environment")
    tree = ast.parse(EXPORTER_FILE.read_text(encoding="utf-8"), filename=str(EXPORTER_FILE))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_prefixes)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith(forbidden_prefixes)


def test_strict_reproducibility_7_days_bit_for_bit(
    species_config: SpeciesConfig,
    env_config: EnvironmentConfig,
) -> None:
    """Test 1: Two 7-day simulations with the same seed yield identical DataFrames."""
    records_a, _, _ = _run_mvp_simulation(species_config, env_config, duration_days=7, seed=42)
    records_b, _, _ = _run_mvp_simulation(species_config, env_config, duration_days=7, seed=42)
    records_c, _, _ = _run_mvp_simulation(species_config, env_config, duration_days=7, seed=99)

    df_a = telemetry_to_dataframe(records_a)
    df_b = telemetry_to_dataframe(records_b)
    df_c = telemetry_to_dataframe(records_c)

    daily_a = compute_daily_metrics(df_a, nest_position=CENTRAL_NEST_XY)
    daily_b = compute_daily_metrics(df_b, nest_position=CENTRAL_NEST_XY)

    pd.testing.assert_frame_equal(df_a, df_b, check_exact=True)
    pd.testing.assert_frame_equal(daily_a, daily_b, check_exact=True)
    assert not df_a["x"].equals(df_c["x"])


def test_circadian_rhythm_7_days_nocturnal_roosting_and_diurnal_activity(
    species_config: SpeciesConfig,
    env_config: EnvironmentConfig,
) -> None:
    """Test 2: 100% of nocturnal steps are ROOSTING/NONE; real diurnal activity occurs."""
    records, _, env = _run_mvp_simulation(species_config, env_config, duration_days=7, seed=42)
    assert len(records) == 7 * 288

    nocturnal_steps = 0
    diurnal_active_steps = 0
    for rec in records:
        weather = env.get_weather(rec.x, rec.y, rec.t)
        solar_hour = (rec.t % 86_400.0) / 3_600.0
        is_night = solar_hour < weather["t_sunrise"] or solar_hour >= weather["t_sunset"]
        if is_night:
            nocturnal_steps += 1
            assert rec.behavioral_state is AgentState.ROOSTING
            assert rec.flight_mode is FlightMode.NONE
        elif rec.behavioral_state is not AgentState.ROOSTING:
            diurnal_active_steps += 1

    assert nocturnal_steps > 0
    assert diurnal_active_steps > 0

    df = telemetry_to_dataframe(records)
    daily_df = compute_daily_metrics(df, nest_position=CENTRAL_NEST_XY)
    assert len(daily_df) == 7
    assert float(daily_df["tau_flight"].mean()) > 0.0
    assert float(daily_df["distance_total_km"].sum()) > 10.0


def test_energetic_viability_14_days_non_breeding_male(
    species_config: SpeciesConfig,
    env_config: EnvironmentConfig,
) -> None:
    """Test 3: Over 14 days, male survives, captures >= 1 prey, and energy stays in (0, E_max]."""
    records, agent, _ = _run_mvp_simulation(
        species_config,
        env_config,
        duration_days=14,
        seed=42,
        sex=Sex.MALE,
        phase=PhenologyPhase.NON_BREEDING,
    )
    e_max_male = species_config.energetics.energy_max_kj(Sex.MALE)
    df = telemetry_to_dataframe(records)
    daily_df = compute_daily_metrics(df, nest_position=CENTRAL_NEST_XY)

    assert agent.is_alive is True
    assert bool(daily_df["is_alive_end"].all()) is True
    assert agent.total_captures >= 1
    assert int(daily_df["captures"].sum()) == agent.total_captures
    assert (df["energy_reserve"] > 0.0).all()
    assert (df["energy_reserve"] <= e_max_male).all()


def test_export_simulation_parquet_and_csv_integrity(
    species_config: SpeciesConfig,
    env_config: EnvironmentConfig,
    tmp_path: Path,
) -> None:
    """Test 4: export_simulation writes valid Parquet/CSV files with bounded metrics & zero NaN."""
    records, agent, _ = _run_mvp_simulation(species_config, env_config, duration_days=3, seed=42)
    out_dir = tmp_path / "nested" / "mvp_exports"
    created = export_simulation(
        records=records,
        output_dir=out_dir,
        nest_position=CENTRAL_NEST_XY,
        export_csv=True,
    )

    assert set(created.keys()) == {
        "telemetry_parquet",
        "daily_metrics_parquet",
        "telemetry_csv",
        "daily_metrics_csv",
    }
    for path in created.values():
        assert path.exists() and path.stat().st_size > 0

    tel_pq = pd.read_parquet(created["telemetry_parquet"])
    tel_csv = pd.read_csv(created["telemetry_csv"])
    day_pq = pd.read_parquet(created["daily_metrics_parquet"])
    day_csv = pd.read_csv(created["daily_metrics_csv"])

    assert tuple(tel_pq.columns) == REQUIRED_TELEMETRY_COLUMNS
    assert tuple(tel_csv.columns) == REQUIRED_TELEMETRY_COLUMNS
    assert tuple(day_pq.columns) == DAILY_METRICS_COLUMNS
    assert tuple(day_csv.columns) == DAILY_METRICS_COLUMNS

    for frame in (tel_pq, tel_csv, day_pq, day_csv):
        assert not frame.isna().any().any()

    assert len(tel_pq) == 3 * 288
    assert len(day_pq) == 3
    assert int(day_pq["captures"].sum()) == agent.total_captures

    for metrics_df in (day_pq, day_csv):
        assert ((metrics_df["tau_flight"] >= 0.0) & (metrics_df["tau_flight"] <= 1.0)).all()
        assert ((metrics_df["soaring_ratio"] >= 0.0) & (metrics_df["soaring_ratio"] <= 1.0)).all()
        assert ((metrics_df["st_day"] >= 0.0) & (metrics_df["st_day"] <= 1.0)).all()
        assert (metrics_df["r_day_km"] >= 0.0).all()
        assert (metrics_df["distance_total_km"] >= 0.0).all()

    # Defensive validation: empty records must raise ValueError
    with pytest.raises(ValueError, match="empty"):
        telemetry_to_dataframe([])
    with pytest.raises(ValueError, match="empty"):
        export_simulation([], out_dir, CENTRAL_NEST_XY)
