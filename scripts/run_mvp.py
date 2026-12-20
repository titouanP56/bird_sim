"""CLI entry point for running Bonelli-IBM MVP simulations and exporting results.

Runs a reproducible multi-day simulation of a territorial ``RaptorAgent`` over
``MockEnvironment``, exports Parquet (and optional CSV) telemetry and daily
GPS-validation metrics via ``bonelli_ibm.io.exporter``, and prints a structured
terminal summary.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from bonelli_ibm.agents.raptor import RaptorAgent
from bonelli_ibm.core.config import (
    SimulationConfig,
    load_environment_config,
    load_species_config,
)
from bonelli_ibm.core.rng import create_rng
from bonelli_ibm.core.scheduler import SimulationScheduler
from bonelli_ibm.core.types import PhenologyPhase, Sex
from bonelli_ibm.environment.mock_env import MockEnvironment
from bonelli_ibm.io.exporter import (
    compute_daily_metrics,
    export_simulation,
    telemetry_to_dataframe,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPECIES_YAML = REPO_ROOT / "configs" / "species" / "bonelli.yaml"
DEFAULT_ENV_YAML = REPO_ROOT / "configs" / "environments" / "alpilles.yaml"
DEFAULT_OUTPUT_DIR = Path("outputs/mvp")
DEFAULT_START_JULIAN_DAY = 160
DEFAULT_INITIAL_ENERGY_KJ = 2_500.0


def parse_args() -> argparse.Namespace:
    """Parse and validate CLI arguments for the MVP simulation runner."""
    parser = argparse.ArgumentParser(
        description=(
            "Run a Bonelli-IBM MVP simulation on MockEnvironment and export "
            "telemetry + daily GPS-validation metrics."
        )
    )
    parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="Number of simulated days (default: 30).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic PCG64 RNG seed (default: 42).",
    )
    parser.add_argument(
        "--sex",
        type=str.upper,
        choices=[s.value for s in Sex],
        default=Sex.MALE.value,
        help="Individual sex: MALE or FEMALE (default: MALE).",
    )
    parser.add_argument(
        "--phase",
        type=str.upper,
        choices=[p.value for p in PhenologyPhase],
        default=PhenologyPhase.NON_BREEDING.value,
        help="Breeding phenology phase (default: NON_BREEDING).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for Parquet/CSV files (default: outputs/mvp).",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Also export telemetry.csv and daily_metrics.csv alongside Parquet files.",
    )
    args = parser.parse_args()
    if args.days < 1:
        parser.error("--days must be >= 1.")
    if args.seed < 0:
        parser.error("--seed must be >= 0.")
    return args


def main() -> None:
    """Load YAML configs, execute the MVP simulation, export outputs, and print summary."""
    args = parse_args()
    species_cfg = load_species_config(DEFAULT_SPECIES_YAML)
    env_cfg = load_environment_config(DEFAULT_ENV_YAML)

    sex = Sex(args.sex)
    phase = PhenologyPhase(args.phase)
    rng = create_rng(args.seed)

    sim_cfg = SimulationConfig(
        seed=args.seed,
        start_julian_day=DEFAULT_START_JULIAN_DAY,
        duration_days=args.days,
        dt_behavioral_s=300.0,
        dt_hourly_s=3_600.0,
        dt_daily_s=86_400.0,
        warmup_years=0,
    )
    env = MockEnvironment(
        env_config=env_cfg,
        rng=rng,
        start_julian_day=DEFAULT_START_JULIAN_DAY,
    )
    nest_position = env.get_territorial_context(10_000.0, 10_000.0, territory_id=1)["nest_sites"][0]
    nest_xy = (float(nest_position[0]), float(nest_position[1]))

    agent = RaptorAgent(
        agent_id=1,
        sex=sex,
        phenology_phase=phase,
        nest_position=nest_position,
        env=env,
        config=species_cfg,
        rng=rng,
        initial_energy_kj=DEFAULT_INITIAL_ENERGY_KJ,
    )
    scheduler = SimulationScheduler(
        sim_config=sim_cfg,
        environment=env,
        agents=[agent],
        rng=rng,
    )

    t0 = time.perf_counter()
    records = scheduler.run()
    sim_elapsed_s = time.perf_counter() - t0
    projected_365d_s = sim_elapsed_s * (365.0 / args.days)

    created_files = export_simulation(
        records=records,
        output_dir=args.output_dir,
        nest_position=nest_xy,
        export_csv=args.csv,
    )

    telemetry_df = telemetry_to_dataframe(records)
    daily_df = compute_daily_metrics(telemetry_df, nest_position=nest_xy)

    energy_min_kj = float(telemetry_df["energy_reserve"].min())
    energy_max_kj = float(telemetry_df["energy_reserve"].max())
    energy_end_kj = float(telemetry_df["energy_reserve"].iloc[-1])

    tau_mean = float(daily_df["tau_flight"].mean())
    soaring_mean = float(daily_df["soaring_ratio"].mean())
    r_day_mean = float(daily_df["r_day_km"].mean())
    st_day_mean = float(daily_df["st_day"].mean())
    dist_day_mean = float(daily_df["distance_total_km"].mean())
    daily_captures_sum = int(daily_df["captures"].sum())

    print("=" * 78)
    print(
        f"bonelli-ibm MVP | {args.days} j ({len(records)} pas) | "
        f"sex={sex.value} | phase={phase.value} | seed={args.seed}"
    )
    print("=" * 78)
    print(
        f"Temps de calcul : {sim_elapsed_s:.3f} s "
        f"(projection linéaire 365 j : {projected_365d_s:.2f} s)"
    )
    print(
        f"Survie & Énergie : is_alive={agent.is_alive} | "
        f"E_max={agent.energy_max_kj:.1f} kJ | "
        f"min={energy_min_kj:.1f} kJ | max={energy_max_kj:.1f} kJ | fin={energy_end_kj:.1f} kJ"
    )
    print(
        f"Chasse (proies sauvages) : attaques={agent.total_attacks} | "
        f"captures={agent.total_captures} (somme journalière={daily_captures_sum})"
    )
    print(
        f"Moyennes journalières ({len(daily_df)} j) : "
        f"tau_flight={tau_mean:.3f} | soaring_ratio={soaring_mean:.3f} | "
        f"r_day_km={r_day_mean:.2f} km | st_day={st_day_mean:.3f} | "
        f"distance_total_km={dist_day_mean:.2f} km"
    )
    print("Fichiers exportés :")
    for key, path in created_files.items():
        print(f"  - {key}: {path.resolve()}")
    print("=" * 78)


if __name__ == "__main__":
    main()
