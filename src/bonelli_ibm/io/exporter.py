"""Parquet and CSV exporters for simulation telemetry and daily GPS-validation summaries.

Strictly decoupled from concrete agent or environment implementations: depends
solely on ``bonelli_ibm.core.types``, ``numpy``, ``pandas``, and ``pyarrow``,
under the strict zero-human hypothesis.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from bonelli_ibm.core.types import AgentState, AgentTelemetry, FlightMode

# Exact SI unit conversions (not behavioral parameters).
SECONDS_PER_DAY: float = 86_400.0
METERS_PER_KILOMETER: float = 1_000.0
_CAPTURE_CROP_EPS_G: float = 1e-6

REQUIRED_TELEMETRY_COLUMNS: tuple[str, ...] = (
    "agent_id",
    "territory_id",
    "t",
    "julian_day",
    "x",
    "y",
    "z",
    "vx",
    "vy",
    "vz",
    "behavioral_state",
    "flight_mode",
    "breeding_phase",
    "energy_reserve",
    "crop_mass",
    "daily_time_in_flight",
    "daily_distance",
    "daily_range",
    "daily_straightness",
    "daily_odba",
)

DAILY_METRICS_COLUMNS: tuple[str, ...] = (
    "agent_id",
    "day",
    "julian_day",
    "tau_flight",
    "soaring_ratio",
    "r_day_km",
    "st_day",
    "distance_total_km",
    "captures",
    "energy_end_kj",
    "energy_min_kj",
    "energy_max_kj",
    "is_alive_end",
)


def _validate_nest_position(nest_position: tuple[float, float]) -> tuple[float, float]:
    """Validate a 2D metric nest coordinate pair ``(x, y)``."""
    if len(nest_position) != 2:
        raise ValueError(
            f"nest_position must be a 2-tuple (x, y) in meters, got length {len(nest_position)}."
        )
    nest_x, nest_y = float(nest_position[0]), float(nest_position[1])
    if not (math.isfinite(nest_x) and math.isfinite(nest_y)):
        raise ValueError(f"nest_position coordinates must be finite, got {nest_position!r}.")
    return nest_x, nest_y


def telemetry_to_dataframe(records: Sequence[AgentTelemetry]) -> pd.DataFrame:
    """Convert a sequence of ``AgentTelemetry`` snapshots into a strictly typed DataFrame.

    Serializes ``StrEnum`` fields (``behavioral_state``, ``flight_mode``,
    ``breeding_phase``) to clean strings and checks that all numeric columns
    are free of ``NaN`` or infinite values.

    Args:
        records: Non-empty sequence of immutable ``AgentTelemetry`` snapshots.

    Returns:
        Pandas ``DataFrame`` with explicit dtypes matching ``AgentTelemetry`` fields.

    Raises:
        ValueError: If ``records`` is empty or contains non-finite numeric values.
    """
    if len(records) == 0:
        raise ValueError("records must not be empty.")

    data: dict[str, list[object]] = {
        "agent_id": [int(r.agent_id) for r in records],
        "territory_id": [int(r.territory_id) for r in records],
        "t": [float(r.t) for r in records],
        "julian_day": [int(r.julian_day) for r in records],
        "x": [float(r.x) for r in records],
        "y": [float(r.y) for r in records],
        "z": [float(r.z) for r in records],
        "vx": [float(r.vx) for r in records],
        "vy": [float(r.vy) for r in records],
        "vz": [float(r.vz) for r in records],
        "behavioral_state": [str(r.behavioral_state.value) for r in records],
        "flight_mode": [str(r.flight_mode.value) for r in records],
        "breeding_phase": [str(r.breeding_phase.value) for r in records],
        "energy_reserve": [float(r.energy_reserve) for r in records],
        "crop_mass": [float(r.crop_mass) for r in records],
        "daily_time_in_flight": [float(r.daily_time_in_flight) for r in records],
        "daily_distance": [float(r.daily_distance) for r in records],
        "daily_range": [float(r.daily_range) for r in records],
        "daily_straightness": [float(r.daily_straightness) for r in records],
        "daily_odba": [float(r.daily_odba) for r in records],
    }

    df = pd.DataFrame(data)
    int_cols = ("agent_id", "territory_id", "julian_day")
    str_cols = ("behavioral_state", "flight_mode", "breeding_phase")
    float_cols = tuple(c for c in REQUIRED_TELEMETRY_COLUMNS if c not in int_cols + str_cols)

    for col in int_cols:
        df[col] = df[col].astype(np.int64)
    for col in float_cols:
        df[col] = df[col].astype(np.float64)
        if not np.all(np.isfinite(df[col].to_numpy(dtype=np.float64))):
            raise ValueError(f"Telemetry column '{col}' contains NaN or non-finite values.")
    for col in str_cols:
        df[col] = df[col].astype(str)

    return df


def compute_daily_metrics(
    df: pd.DataFrame,
    nest_position: tuple[float, float],
) -> pd.DataFrame:
    """Aggregate daily GPS-validation and energetic metrics per ``(agent_id, day)``.

    Produces daily indicators aligned with ``Cibles_Validation_GPS.md``:
      - ``tau_flight``: diurnal flight proportion in ``[0.0, 1.0]`` (steps in
        ``SOARING_GLIDING`` or ``FLAPPING`` divided by non-``ROOSTING`` steps).
      - ``soaring_ratio``: fraction of active flight steps spent in ``SOARING_GLIDING``
        (``0.0`` when no flight occurred during the day).
      - ``r_day_km``: maximum Euclidean distance from the nest reached during the day (km).
      - ``st_day``: daily straightness index ``net_displacement / cumulative_distance``
        in ``[0.0, 1.0]`` (``0.0`` when displacement is zero).
      - ``distance_total_km``: cumulative 2D step length traveled during the day (km).
      - ``captures``: number of prey capture events detected during the day
        (positive step-to-step crop mass replenishment).
      - ``energy_end_kj``, ``energy_min_kj``, ``energy_max_kj``, ``is_alive_end``.

    Args:
        df: Telemetry DataFrame produced by ``telemetry_to_dataframe``.
        nest_position: Active nest 2D metric coordinates ``(x, y)`` in meters.

    Returns:
        DataFrame with one row per ``(agent_id, day)`` sorted chronologically.

    Raises:
        ValueError: If ``df`` is empty, missing required columns, or ``nest_position`` is invalid.
    """
    if df.empty:
        raise ValueError("Input telemetry DataFrame must not be empty.")

    required_cols = {
        "agent_id",
        "t",
        "julian_day",
        "x",
        "y",
        "behavioral_state",
        "flight_mode",
        "energy_reserve",
        "crop_mass",
    }
    missing = sorted(required_cols.difference(df.columns))
    if missing:
        raise ValueError(f"Telemetry DataFrame is missing required columns: {missing}.")

    nest_x, nest_y = _validate_nest_position(nest_position)

    work = df.sort_values(["agent_id", "t"], kind="mergesort").copy()
    work["day"] = np.floor(work["t"].to_numpy(dtype=np.float64) / SECONDS_PER_DAY).astype(np.int64)
    # Crop mass only increases on a successful wild-prey capture; all other steps digest or stay 0.
    work["_capture_event"] = (
        work.groupby("agent_id", sort=False)["crop_mass"].diff().fillna(0.0) > _CAPTURE_CROP_EPS_G
    )

    roosting_val = AgentState.ROOSTING.value
    soaring_val = FlightMode.SOARING_GLIDING.value
    flapping_val = FlightMode.FLAPPING.value

    rows: list[dict[str, object]] = []
    for (agent_id, day), group in work.groupby(["agent_id", "day"], sort=True):
        xs = group["x"].to_numpy(dtype=np.float64)
        ys = group["y"].to_numpy(dtype=np.float64)
        energies = group["energy_reserve"].to_numpy(dtype=np.float64)
        states = group["behavioral_state"].to_numpy()
        modes = group["flight_mode"].to_numpy()

        is_diurnal = states != roosting_val
        is_soaring = modes == soaring_val
        is_flapping = modes == flapping_val
        is_flight = is_soaring | is_flapping

        n_diurnal = int(np.sum(is_diurnal))
        n_flight_diurnal = int(np.sum(is_diurnal & is_flight))
        tau_flight = (
            float(np.clip(n_flight_diurnal / n_diurnal, 0.0, 1.0)) if n_diurnal > 0 else 0.0
        )

        n_soaring = int(np.sum(is_soaring))
        n_flight_total = int(np.sum(is_flight))
        soaring_ratio = (
            float(np.clip(n_soaring / n_flight_total, 0.0, 1.0)) if n_flight_total > 0 else 0.0
        )

        dist_to_nest_m = np.hypot(xs - nest_x, ys - nest_y)
        r_day_km = float(np.max(dist_to_nest_m) / METERS_PER_KILOMETER)

        if xs.size > 1:
            step_lengths_m = np.hypot(np.diff(xs), np.diff(ys))
            dist_total_m = float(np.sum(step_lengths_m))
            net_disp_m = float(math.hypot(float(xs[-1] - xs[0]), float(ys[-1] - ys[0])))
        else:
            dist_total_m = 0.0
            net_disp_m = 0.0

        distance_total_km = dist_total_m / METERS_PER_KILOMETER
        st_day = float(np.clip(net_disp_m / dist_total_m, 0.0, 1.0)) if dist_total_m > 1e-9 else 0.0

        captures = int(group["_capture_event"].sum())
        energy_end_kj = float(energies[-1])
        energy_min_kj = float(np.min(energies))
        energy_max_kj = float(np.max(energies))
        is_alive_end = bool(energy_end_kj > 0.0)
        julian_day = int(group["julian_day"].iloc[0])

        rows.append(
            {
                "agent_id": int(agent_id),
                "day": int(day),
                "julian_day": julian_day,
                "tau_flight": tau_flight,
                "soaring_ratio": soaring_ratio,
                "r_day_km": r_day_km,
                "st_day": st_day,
                "distance_total_km": distance_total_km,
                "captures": captures,
                "energy_end_kj": energy_end_kj,
                "energy_min_kj": energy_min_kj,
                "energy_max_kj": energy_max_kj,
                "is_alive_end": is_alive_end,
            }
        )

    daily_df = pd.DataFrame(rows, columns=list(DAILY_METRICS_COLUMNS))
    for col in ("agent_id", "day", "julian_day", "captures"):
        daily_df[col] = daily_df[col].astype(np.int64)
    for col in (
        "tau_flight",
        "soaring_ratio",
        "r_day_km",
        "st_day",
        "distance_total_km",
        "energy_end_kj",
        "energy_min_kj",
        "energy_max_kj",
    ):
        daily_df[col] = daily_df[col].astype(np.float64)
    daily_df["is_alive_end"] = daily_df["is_alive_end"].astype(bool)

    return daily_df


def export_simulation(
    records: Sequence[AgentTelemetry],
    output_dir: str | Path,
    nest_position: tuple[float, float],
    export_csv: bool = False,
) -> dict[str, Path]:
    """Export telemetry and daily GPS-validation metrics to Parquet (and optionally CSV).

    Automatically creates ``output_dir`` and any missing parent directories.

    Args:
        records: Non-empty sequence of ``AgentTelemetry`` snapshots.
        output_dir: Destination directory for output files.
        nest_position: Active nest 2D metric coordinates ``(x, y)`` in meters.
        export_csv: If True, also writes ``telemetry.csv`` and ``daily_metrics.csv``.

    Returns:
        Dictionary mapping logical output keys (``telemetry_parquet``,
        ``daily_metrics_parquet``, and optionally ``telemetry_csv``,
        ``daily_metrics_csv``) to the created ``Path`` objects.

    Raises:
        ValueError: If ``records`` is empty or ``nest_position`` is invalid.
    """
    telemetry_df = telemetry_to_dataframe(records)
    daily_df = compute_daily_metrics(telemetry_df, nest_position=nest_position)

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    telemetry_parquet = target_dir / "telemetry.parquet"
    daily_parquet = target_dir / "daily_metrics.parquet"
    telemetry_df.to_parquet(telemetry_parquet, engine="pyarrow", index=False)
    daily_df.to_parquet(daily_parquet, engine="pyarrow", index=False)

    created: dict[str, Path] = {
        "telemetry_parquet": telemetry_parquet,
        "daily_metrics_parquet": daily_parquet,
    }

    if export_csv:
        telemetry_csv = target_dir / "telemetry.csv"
        daily_csv = target_dir / "daily_metrics.csv"
        telemetry_df.to_csv(telemetry_csv, index=False)
        daily_df.to_csv(daily_csv, index=False)
        created["telemetry_csv"] = telemetry_csv
        created["daily_metrics_csv"] = daily_csv

    return created


class SimulationExporter:
    """Object-oriented facade wrapping ``telemetry_to_dataframe`` and Parquet/CSV exporters."""

    def __init__(self, output_dir: str | Path) -> None:
        """Initialize the exporter targeting ``output_dir``.

        Args:
            output_dir: Directory where Parquet/CSV output files will be written.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def telemetry_to_dataframe(self, records: Sequence[AgentTelemetry]) -> pd.DataFrame:
        """Convert a sequence of ``AgentTelemetry`` snapshots into a typed DataFrame."""
        return telemetry_to_dataframe(records)

    def export_telemetry_parquet(
        self,
        records: Sequence[AgentTelemetry],
        filename: str = "telemetry.parquet",
    ) -> Path:
        """Write full trajectory telemetry to a Parquet file inside ``output_dir``."""
        df = telemetry_to_dataframe(records)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / filename
        df.to_parquet(path, engine="pyarrow", index=False)
        return path

    def export_telemetry_csv(
        self,
        records: Sequence[AgentTelemetry],
        filename: str = "telemetry.csv",
    ) -> Path:
        """Write trajectory telemetry to a CSV file inside ``output_dir``."""
        df = telemetry_to_dataframe(records)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / filename
        df.to_csv(path, index=False)
        return path

    def export_daily_summary_parquet(
        self,
        records: Sequence[AgentTelemetry],
        nest_position: tuple[float, float],
        filename: str = "daily_metrics.parquet",
    ) -> Path:
        """Aggregate and export daily GPS-validation metrics to Parquet."""
        telemetry_df = telemetry_to_dataframe(records)
        daily_df = compute_daily_metrics(telemetry_df, nest_position=nest_position)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / filename
        daily_df.to_parquet(path, engine="pyarrow", index=False)
        return path
