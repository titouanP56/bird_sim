"""Interactive Plotly dashboard for a RaptorAgent flight simulation on MockEnvironment.

Strictly decoupled from ``src/bonelli_ibm/`` (no Plotly imports in core modules)
and respects the zero-human hypothesis (biophysical layers and wild prey only).
"""

from __future__ import annotations

import argparse
import math
import webbrowser
from collections import Counter
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from bonelli_ibm.agents.raptor import RaptorAgent
from bonelli_ibm.core.config import (
    SimulationConfig,
    load_environment_config,
    load_species_config,
)
from bonelli_ibm.core.rng import create_rng
from bonelli_ibm.core.scheduler import SimulationScheduler
from bonelli_ibm.core.types import AgentState, AgentTelemetry, FlightMode, PhenologyPhase, Sex
from bonelli_ibm.environment.mock_env import MockEnvironment

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPECIES_YAML = REPO_ROOT / "configs" / "species" / "bonelli.yaml"
DEFAULT_ENV_YAML = REPO_ROOT / "configs" / "environments" / "alpilles.yaml"
DEFAULT_OUTPUT = Path("outputs/viz/flight_3_3.html")

DOMAIN_SIZE_M = 20_000.0
DEFAULT_START_JULIAN_DAY = 160
DEFAULT_INITIAL_ENERGY_KJ = 2_500.0
SECONDS_PER_HOUR = 3_600.0
SECONDS_PER_DAY = 86_400.0

STATE_COLORS: dict[AgentState, str] = {
    AgentState.ROOSTING: "#475569",
    AgentState.NEST_ATTENDANCE: "#ec4899",
    AgentState.TRANSIT_SOARING: "#2563eb",
    AgentState.FORAGING_SEARCH: "#f59e0b",
    AgentState.HUNTING_ATTACK: "#dc2626",
    AgentState.FEEDING: "#16a34a",
    AgentState.TERRITORIAL_DEFENSE: "#7c3aed",
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run a RaptorAgent simulation on MockEnvironment and plot interactive results."
    )
    parser.add_argument(
        "--days",
        type=int,
        default=2,
        help="Number of simulated days (default: 2, i.e. 48 h / 576 steps).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed (default: 42).",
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
        "--step",
        type=float,
        default=200.0,
        help="Background habitat grid sampling step in meters (default: 200.0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output HTML file path (default: outputs/viz/flight_3_3.html).",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not automatically open the generated HTML file in a web browser.",
    )
    args = parser.parse_args()
    if args.days < 1:
        parser.error("--days must be >= 1.")
    if args.seed < 0:
        parser.error("--seed must be >= 0.")
    if args.step <= 0.0:
        parser.error("--step must be strictly positive.")
    return args


def sample_background_layers(
    env: MockEnvironment,
    step_m: float,
    territory_id: int = 1,
) -> dict[str, np.ndarray | list[tuple[float, float, float]]]:
    """Sample D_CLC background, neighbor K95% mask, and natural nest sites."""
    xs = np.arange(0.0, DOMAIN_SIZE_M + 0.5 * step_m, step_m, dtype=np.float64)
    ys = np.arange(0.0, DOMAIN_SIZE_M + 0.5 * step_m, step_m, dtype=np.float64)
    ny, nx = len(ys), len(xs)

    d_clc = np.empty((ny, nx), dtype=np.float64)
    neighbor_mask = np.zeros((ny, nx), dtype=np.float64)

    for iy, y in enumerate(ys):
        y_f = float(y)
        for ix, x in enumerate(xs):
            x_f = float(x)
            d_clc[iy, ix] = env.get_cell_habitat(x_f, y_f)["prey_detectability"]
            ctx = env.get_territorial_context(x_f, y_f, territory_id=territory_id)
            if ctx["neighbor_k95_mask"]:
                neighbor_mask[iy, ix] = max(ctx["neighbor_k95_mask"].values())

    nest_sites = env.get_territorial_context(10_000.0, 10_000.0, territory_id=territory_id)[
        "nest_sites"
    ]
    return {
        "xs": xs,
        "ys": ys,
        "d_clc": d_clc,
        "neighbor_mask": neighbor_mask,
        "nest_sites": nest_sites,
    }


def compute_night_intervals_hours(
    env: MockEnvironment,
    nest_xy: tuple[float, float],
    duration_days: int,
) -> list[tuple[float, float]]:
    """Compute [start_h, end_h] nocturnal intervals across all simulated days."""
    intervals: list[tuple[float, float]] = []
    nx, ny = nest_xy
    for day_idx in range(duration_days):
        day_start_h = day_idx * 24.0
        weather = env.get_weather(nx, ny, day_idx * SECONDS_PER_DAY)
        t_sunrise = float(weather["t_sunrise"])
        t_sunset = float(weather["t_sunset"])
        intervals.append((day_start_h, day_start_h + t_sunrise))
        intervals.append((day_start_h + t_sunset, day_start_h + 24.0))
    return intervals


def build_figure(
    records: list[AgentTelemetry],
    background: dict[str, np.ndarray | list[tuple[float, float, float]]],
    night_intervals: list[tuple[float, float]],
    nest_position: tuple[float, float, float],
    sex: Sex,
    phase: PhenologyPhase,
    seed: int,
) -> go.Figure:
    """Build the 2x2 interactive Plotly dashboard for trajectory and behavioral telemetry."""
    xs = background["xs"]
    ys = background["ys"]
    d_clc = background["d_clc"]
    neighbor_mask = background["neighbor_mask"]
    nest_sites = background["nest_sites"]

    assert isinstance(xs, np.ndarray)
    assert isinstance(ys, np.ndarray)
    assert isinstance(d_clc, np.ndarray)
    assert isinstance(neighbor_mask, np.ndarray)
    assert isinstance(nest_sites, list)

    t_hours = np.array([rec.t / SECONDS_PER_HOUR for rec in records], dtype=np.float64)
    traj_x = np.array([rec.x for rec in records], dtype=np.float64)
    traj_y = np.array([rec.y for rec in records], dtype=np.float64)
    traj_z = np.array([rec.z for rec in records], dtype=np.float64)
    energies = np.array([rec.energy_reserve for rec in records], dtype=np.float64)
    crops = np.array([rec.crop_mass for rec in records], dtype=np.float64)

    nest_x, nest_y, _ = nest_position
    dist_to_nest_km = np.hypot(traj_x - nest_x, traj_y - nest_y) / 1_000.0

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "1. Carte 2D (D_CLC) & Trajectoire par AgentState",
            "2. Budget énergétique (kJ) & Jabot (g)",
            "3. Altitude (m) & Distance au nid (km)",
            "4. Répartition du temps — États FSM & Modes de vol (%)",
        ),
        specs=[
            [{"type": "xy"}, {"secondary_y": True}],
            [{"secondary_y": True}, {"type": "xy"}],
        ],
        horizontal_spacing=0.14,
        vertical_spacing=0.15,
    )

    # ------------------------------------------------------------------
    # Panel 1: 2D Map & Trajectory
    # ------------------------------------------------------------------
    fig.add_trace(
        go.Heatmap(
            x=xs,
            y=ys,
            z=d_clc,
            zmin=0.0,
            zmax=1.0,
            colorscale="YlGn",
            opacity=0.45,
            colorbar={
                "title": "D_CLC",
                "x": 0.43,
                "y": 0.79,
                "len": 0.37,
                "thickness": 12,
            },
            hovertemplate="x: %{x:.0f} m<br>y: %{y:.0f} m<br>D_CLC: %{z:.2f}<extra></extra>",
            name="D_CLC",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Contour(
            x=xs,
            y=ys,
            z=neighbor_mask,
            showscale=False,
            contours={"start": 0.05, "end": 1.0, "size": 0.25, "coloring": "fill"},
            colorscale=[
                [0.0, "rgba(138, 43, 226, 0.0)"],
                [0.05, "rgba(138, 43, 226, 0.16)"],
                [1.0, "rgba(138, 43, 226, 0.42)"],
            ],
            line={"color": "rgba(138, 43, 226, 0.8)", "width": 1.2},
            hoverinfo="skip",
            name="Territoire voisin (K95%)",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=traj_x,
            y=traj_y,
            mode="lines",
            line={"color": "rgba(30, 41, 59, 0.42)", "width": 1.3},
            hoverinfo="skip",
            name="Trajectoire",
            showlegend=True,
        ),
        row=1,
        col=1,
    )

    # State-colored scatter points with rich telemetry hover
    for state in AgentState:
        indices = [idx for idx, rec in enumerate(records) if rec.behavioral_state is state]
        if not indices:
            continue
        custom = [
            [
                t_hours[idx],
                records[idx].behavioral_state.value,
                records[idx].flight_mode.value,
                records[idx].z,
                records[idx].energy_reserve,
                records[idx].crop_mass,
            ]
            for idx in indices
        ]
        fig.add_trace(
            go.Scatter(
                x=traj_x[indices],
                y=traj_y[indices],
                mode="markers",
                marker={
                    "size": 6,
                    "color": STATE_COLORS[state],
                    "line": {"color": "white", "width": 0.5},
                },
                customdata=custom,
                hovertemplate=(
                    "Heure: %{customdata[0]:.2f} h<br>"
                    "État: %{customdata[1]}<br>"
                    "Vol: %{customdata[2]}<br>"
                    "Altitude: %{customdata[3]:.1f} m<br>"
                    "Énergie: %{customdata[4]:.1f} kJ<br>"
                    "Jabot: %{customdata[5]:.1f} g<extra></extra>"
                ),
                name=state.value,
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=[site[0] for site in nest_sites],
            y=[site[1] for site in nest_sites],
            mode="markers",
            marker={
                "symbol": "star",
                "size": 15,
                "color": "red",
                "line": {"color": "white", "width": 1.4},
            },
            customdata=[site[2] for site in nest_sites],
            hovertemplate=(
                "Nid naturel<br>x: %{x:.0f} m<br>y: %{y:.0f} m<br>"
                "z: %{customdata:.1f} m<extra></extra>"
            ),
            name="Nids naturels",
        ),
        row=1,
        col=1,
    )

    fig.update_xaxes(
        title_text="Est x (m)",
        range=[0.0, DOMAIN_SIZE_M],
        constrain="domain",
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Nord y (m)",
        range=[0.0, DOMAIN_SIZE_M],
        scaleanchor="x",
        scaleratio=1,
        constrain="domain",
        row=1,
        col=1,
    )

    # ------------------------------------------------------------------
    # Panel 2: Energy Reserve & Crop Mass over Time
    # ------------------------------------------------------------------
    fig.add_trace(
        go.Scatter(
            x=t_hours,
            y=energies,
            mode="lines",
            line={"color": "#0284c7", "width": 2.2},
            name="Énergie stockée (kJ)",
            hovertemplate="Heure: %{x:.2f} h<br>Énergie: %{y:.1f} kJ<extra></extra>",
        ),
        row=1,
        col=2,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=t_hours,
            y=crops,
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(234, 88, 12, 0.22)",
            line={"color": "#ea580c", "width": 1.8},
            name="Masse du jabot (g)",
            hovertemplate="Heure: %{x:.2f} h<br>Jabot: %{y:.1f} g<extra></extra>",
        ),
        row=1,
        col=2,
        secondary_y=True,
    )
    fig.update_xaxes(title_text="Temps simulé (h)", row=1, col=2)
    fig.update_yaxes(title_text="Énergie (kJ)", row=1, col=2, secondary_y=False)
    fig.update_yaxes(title_text="Jabot (g)", row=1, col=2, secondary_y=True)

    # ------------------------------------------------------------------
    # Panel 3: Altitude & Distance to Nest over Time
    # ------------------------------------------------------------------
    fig.add_trace(
        go.Scatter(
            x=t_hours,
            y=traj_z,
            mode="lines",
            line={"color": "#0f766e", "width": 2.0},
            name="Altitude z (m asl)",
            hovertemplate="Heure: %{x:.2f} h<br>Altitude: %{y:.1f} m<extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=t_hours,
            y=dist_to_nest_km,
            mode="lines",
            line={"color": "#9333ea", "width": 1.8, "dash": "dot"},
            name="Distance au nid (km)",
            hovertemplate="Heure: %{x:.2f} h<br>Distance nid: %{y:.2f} km<extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=True,
    )
    fig.update_xaxes(title_text="Temps simulé (h)", row=2, col=1)
    fig.update_yaxes(title_text="Altitude (m asl)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Distance au nid (km)", row=2, col=1, secondary_y=True)

    # Shaded grey nocturnal bands on time-series panels (Panels 2 & 3)
    for start_h, end_h in night_intervals:
        for row, col in ((1, 2), (2, 1)):
            fig.add_vrect(
                x0=start_h,
                x1=end_h,
                fillcolor="rgba(100, 116, 139, 0.16)",
                line_width=0,
                layer="below",
                row=row,
                col=col,
            )

    # ------------------------------------------------------------------
    # Panel 4: Time Budget (AgentState & FlightMode percentages)
    # ------------------------------------------------------------------
    total_steps = max(len(records), 1)
    state_counts = Counter(rec.behavioral_state for rec in records)
    mode_counts = Counter(rec.flight_mode for rec in records)

    state_labels = [s.value for s in AgentState if state_counts[s] > 0]
    state_pcts = [100.0 * state_counts[s] / total_steps for s in AgentState if state_counts[s] > 0]
    state_bar_colors = [STATE_COLORS[s] for s in AgentState if state_counts[s] > 0]

    mode_labels = [f"MODE:{m.value}" for m in FlightMode if mode_counts[m] > 0]
    mode_pcts = [100.0 * mode_counts[m] / total_steps for m in FlightMode if mode_counts[m] > 0]

    fig.add_trace(
        go.Bar(
            x=state_labels,
            y=state_pcts,
            text=[f"{pct:.1f}%" for pct in state_pcts],
            textposition="outside",
            marker_color=state_bar_colors,
            name="États FSM (%)",
            showlegend=False,
        ),
        row=2,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            x=mode_labels,
            y=mode_pcts,
            text=[f"{pct:.1f}%" for pct in mode_pcts],
            textposition="outside",
            marker_color="#64748b",
            opacity=0.82,
            name="Modes de vol (%)",
            showlegend=False,
        ),
        row=2,
        col=2,
    )
    fig.update_xaxes(title_text="Catégorie (États FSM | Modes de vol)", tickangle=-25, row=2, col=2)
    fig.update_yaxes(title_text="Part du temps (%)", range=[0.0, 100.0], row=2, col=2)

    total_hours = len(records) * 300.0 / SECONDS_PER_HOUR
    fig.update_layout(
        title={
            "text": (
                f"bonelli-ibm — Vol simulé ({total_hours:.0f} h, {sex.value}, "
                f"{phase.value}, seed={seed})"
            ),
            "x": 0.5,
        },
        height=980,
        width=1440,
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.11,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 65, "r": 75, "t": 90, "b": 135},
    )
    return fig


def main() -> None:
    """Run in-memory simulation, write interactive HTML dashboard, and print summary."""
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
    nest_sites = env.get_territorial_context(10_000.0, 10_000.0, territory_id=1)["nest_sites"]
    nest_position = nest_sites[0]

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
    records = scheduler.run()

    background = sample_background_layers(env, step_m=args.step, territory_id=agent.territory_id)
    night_intervals = compute_night_intervals_hours(
        env,
        nest_xy=(nest_position[0], nest_position[1]),
        duration_days=args.days,
    )
    fig = build_figure(
        records=records,
        background=background,
        night_intervals=night_intervals,
        nest_position=nest_position,
        sex=sex,
        phase=phase,
        seed=args.seed,
    )

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path), include_plotlyjs=True, auto_open=False)

    max_dist_nest_km = max(
        math.hypot(rec.x - nest_position[0], rec.y - nest_position[1]) / 1_000.0
        for rec in records
    )
    energies_kj = [rec.energy_reserve for rec in records]
    min_energy_kj = min(energies_kj)
    max_energy_kj = max(energies_kj)
    end_energy_kj = records[-1].energy_reserve
    total_steps = max(len(records), 1)
    mode_counts = Counter(rec.flight_mode for rec in records)
    state_counts = Counter(rec.behavioral_state for rec in records)
    soaring_pct = 100.0 * mode_counts[FlightMode.SOARING_GLIDING] / total_steps
    flapping_pct = 100.0 * mode_counts[FlightMode.FLAPPING] / total_steps
    perched_pct = 100.0 * mode_counts[FlightMode.PERCHED] / total_steps
    none_pct = 100.0 * mode_counts[FlightMode.NONE] / total_steps

    print(f"Dashboard généré : {output_path.resolve()}")
    print(
        f"Résumé ({len(records)} pas / {args.days} j | vivant={agent.is_alive}) | "
        f"Distance max au nid : {max_dist_nest_km:.2f} km | "
        f"Attaques : {agent.total_attacks} | Captures : {agent.total_captures}"
    )
    print(
        f"Énergie (E_max={agent.energy_max_kj:.1f} kJ) : "
        f"init={DEFAULT_INITIAL_ENERGY_KJ:.1f} kJ | "
        f"min={min_energy_kj:.1f} kJ | max={max_energy_kj:.1f} kJ | fin={end_energy_kj:.1f} kJ"
    )
    print(
        f"Modes de vol (% 24h) : SOARING_GLIDING={soaring_pct:.1f}% | "
        f"FLAPPING={flapping_pct:.1f}% | PERCHED={perched_pct:.1f}% | NONE={none_pct:.1f}%"
    )
    states_summary = " | ".join(
        f"{s.value}={100.0 * state_counts[s] / total_steps:.1f}%"
        for s in AgentState
        if state_counts[s] > 0
    )
    print(f"États FSM (% 24h) : {states_summary}")

    if not args.no_open:
        webbrowser.open(output_path.resolve().as_uri())


if __name__ == "__main__":
    main()
