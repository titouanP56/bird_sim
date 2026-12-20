"""Interactive Plotly visualization of the synthetic MockEnvironment landscape.

Strictly decoupled from ``src/bonelli_ibm/`` (no Plotly imports in core modules)
and respects the zero-human hypothesis (biophysical layers only).
"""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from bonelli_ibm.core.config import load_environment_config
from bonelli_ibm.core.rng import create_rng
from bonelli_ibm.environment.mock_env import MockEnvironment

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_YAML = REPO_ROOT / "configs" / "environments" / "alpilles.yaml"
DEFAULT_OUTPUT = Path("outputs/viz/mock_map.html")

DOMAIN_SIZE_M = 20_000.0
AGL_FLIGHT_HEIGHT_M = 100.0
SOLAR_NOON_S = 12.0 * 3_600.0
SUMMER_JULIAN_DAY = 172
CALM_WIND_MS = 5.0
MISTRAL_WIND_MS = 15.0
MISTRAL_WIND_DIR_DEG = 335.0


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate an interactive 2x2 Plotly map of MockEnvironment."
    )
    parser.add_argument(
        "--step",
        type=float,
        default=200.0,
        help="Grid sampling step in meters (default: 200.0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output HTML file path (default: outputs/viz/mock_map.html).",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not automatically open the generated HTML file in a web browser.",
    )
    args = parser.parse_args()
    if args.step <= 0.0:
        parser.error("--step must be strictly positive.")
    return args


def sample_mock_environment(
    env: MockEnvironment,
    step_m: float,
    territory_id: int = 1,
) -> dict[str, np.ndarray | list[tuple[float, float, float]]]:
    """Sample topography, habitat, territorial mask, and aerology grids via EnvironmentInterface."""
    xs = np.arange(0.0, DOMAIN_SIZE_M + 0.5 * step_m, step_m, dtype=np.float64)
    ys = np.arange(0.0, DOMAIN_SIZE_M + 0.5 * step_m, step_m, dtype=np.float64)
    ny, nx = len(ys), len(xs)

    elevation = np.empty((ny, nx), dtype=np.float64)
    prey_detectability = np.empty((ny, nx), dtype=np.float64)
    shrub_cover = np.empty((ny, nx), dtype=np.float64)
    perch_availability = np.empty((ny, nx), dtype=np.float64)
    neighbor_mask = np.zeros((ny, nx), dtype=np.float64)
    w_calm = np.empty((ny, nx), dtype=np.float64)
    w_mistral = np.empty((ny, nx), dtype=np.float64)

    # 1. Static habitat, topography, and territorial overlap mask
    for iy, y in enumerate(ys):
        y_f = float(y)
        for ix, x in enumerate(xs):
            x_f = float(x)
            hab = env.get_cell_habitat(x_f, y_f)
            elevation[iy, ix] = hab["elevation"]
            prey_detectability[iy, ix] = hab["prey_detectability"]
            shrub_cover[iy, ix] = hab["shrub_cover_20m"]
            perch_availability[iy, ix] = hab["perch_availability"]

            ctx = env.get_territorial_context(x_f, y_f, territory_id=territory_id)
            if ctx["neighbor_k95_mask"]:
                neighbor_mask[iy, ix] = max(ctx["neighbor_k95_mask"].values())

    nest_sites = env.get_territorial_context(10_000.0, 10_000.0, territory_id=territory_id)[
        "nest_sites"
    ]

    # 2. Aerology under calm midday conditions (moderate N-NW wind, thermals active)
    env.set_weather_override(
        wind_speed=CALM_WIND_MS,
        wind_dir_deg=MISTRAL_WIND_DIR_DEG,
        rainfall=0.0,
    )
    for iy, y in enumerate(ys):
        y_f = float(y)
        for ix, x in enumerate(xs):
            z_flight = float(elevation[iy, ix]) + AGL_FLIGHT_HEIGHT_M
            w_calm[iy, ix] = env.get_aerology(float(x), y_f, z_flight, SOLAR_NOON_S)

    # 3. Aerology under strong Mistral (> 12.87 m/s, thermal cutoff w_th = 0)
    env.set_weather_override(
        wind_speed=MISTRAL_WIND_MS,
        wind_dir_deg=MISTRAL_WIND_DIR_DEG,
        rainfall=0.0,
    )
    for iy, y in enumerate(ys):
        y_f = float(y)
        for ix, x in enumerate(xs):
            z_flight = float(elevation[iy, ix]) + AGL_FLIGHT_HEIGHT_M
            w_mistral[iy, ix] = env.get_aerology(float(x), y_f, z_flight, SOLAR_NOON_S)

    env.clear_weather_override()

    return {
        "xs": xs,
        "ys": ys,
        "elevation": elevation,
        "prey_detectability": prey_detectability,
        "shrub_cover": shrub_cover,
        "perch_availability": perch_availability,
        "neighbor_mask": neighbor_mask,
        "nest_sites": nest_sites,
        "w_calm": w_calm,
        "w_mistral": w_mistral,
    }


def build_figure(data: dict[str, np.ndarray | list[tuple[float, float, float]]]) -> go.Figure:
    """Build the 2x2 interactive Plotly figure with 1:1 metric axes."""
    xs = data["xs"]
    ys = data["ys"]
    elevation = data["elevation"]
    prey_detectability = data["prey_detectability"]
    shrub_cover = data["shrub_cover"]
    perch_availability = data["perch_availability"]
    neighbor_mask = data["neighbor_mask"]
    nest_sites = data["nest_sites"]
    w_calm = data["w_calm"]
    w_mistral = data["w_mistral"]

    assert isinstance(xs, np.ndarray)
    assert isinstance(ys, np.ndarray)
    assert isinstance(elevation, np.ndarray)
    assert isinstance(prey_detectability, np.ndarray)
    assert isinstance(shrub_cover, np.ndarray)
    assert isinstance(perch_availability, np.ndarray)
    assert isinstance(neighbor_mask, np.ndarray)
    assert isinstance(w_calm, np.ndarray)
    assert isinstance(w_mistral, np.ndarray)
    assert isinstance(nest_sites, list)

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "1. Topographie, Nids & Territoire voisin (K95%)",
            "2. Habitat & Chasse (D_CLC)",
            (
                f"3. Aérologie — Temps calme ({CALM_WIND_MS:.0f} m/s, "
                f"+{AGL_FLIGHT_HEIGHT_M:.0f} m AGL)"
            ),
            (
                f"4. Aérologie — Mistral fort ({MISTRAL_WIND_MS:.0f} m/s N-NW, "
                f"+{AGL_FLIGHT_HEIGHT_M:.0f} m AGL)"
            ),
        ),
        horizontal_spacing=0.14,
        vertical_spacing=0.12,
    )

    # Panel 1: Elevation heatmap + neighbor K95% overlay + nest stars
    fig.add_trace(
        go.Heatmap(
            x=xs,
            y=ys,
            z=elevation,
            colorscale="Earth",
            colorbar={
                "title": "Altitude (m)",
                "x": 0.44,
                "y": 0.78,
                "len": 0.40,
                "thickness": 14,
            },
            hovertemplate="x: %{x:.0f} m<br>y: %{y:.0f} m<br>Altitude: %{z:.1f} m<extra></extra>",
            name="Altitude",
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
            contours={
                "start": 0.05,
                "end": 1.0,
                "size": 0.25,
                "coloring": "fill",
            },
            colorscale=[
                [0.0, "rgba(138, 43, 226, 0.0)"],
                [0.05, "rgba(138, 43, 226, 0.18)"],
                [1.0, "rgba(138, 43, 226, 0.48)"],
            ],
            line={"color": "rgba(138, 43, 226, 0.85)", "width": 1.5},
            hovertemplate=(
                "x: %{x:.0f} m<br>y: %{y:.0f} m<br>"
                "Chevauchement voisin K95%: %{z:.2f}<extra></extra>"
            ),
            name="Territoire voisin (K95%)",
        ),
        row=1,
        col=1,
    )

    nest_xs = [site[0] for site in nest_sites]
    nest_ys = [site[1] for site in nest_sites]
    nest_zs = [site[2] for site in nest_sites]
    fig.add_trace(
        go.Scatter(
            x=nest_xs,
            y=nest_ys,
            mode="markers",
            marker={
                "symbol": "star",
                "size": 15,
                "color": "red",
                "line": {"color": "white", "width": 1.5},
            },
            customdata=nest_zs,
            hovertemplate=(
                "Nid naturel<br>x: %{x:.0f} m<br>y: %{y:.0f} m<br>"
                "z: %{customdata:.1f} m<extra></extra>"
            ),
            name="Nids naturels",
            showlegend=True,
        ),
        row=1,
        col=1,
    )

    # Panel 2: Habitat & prey detectability D_CLC with shrub_cover_20m and perch_availability hover
    habitat_custom = np.stack([shrub_cover, perch_availability], axis=-1)
    fig.add_trace(
        go.Heatmap(
            x=xs,
            y=ys,
            z=prey_detectability,
            zmin=0.0,
            zmax=1.0,
            colorscale="RdYlGn",
            customdata=habitat_custom,
            colorbar={
                "title": "D_CLC",
                "x": 1.01,
                "y": 0.78,
                "len": 0.40,
                "thickness": 14,
            },
            hovertemplate=(
                "x: %{x:.0f} m<br>y: %{y:.0f} m<br>"
                "D_CLC: %{z:.2f}<br>"
                "Couvert arbustif (20 m): %{customdata[0]:.1f} %<br>"
                "Perchoirs: %{customdata[1]:.1f} /ha<extra></extra>"
            ),
            name="D_CLC",
        ),
        row=1,
        col=2,
    )

    # Shared symmetric diverging range centered on 0 for aerology panels
    w_max = float(max(np.max(np.abs(w_calm)), np.max(np.abs(w_mistral)), 1.0))

    # Panel 3: Calm aerology
    fig.add_trace(
        go.Heatmap(
            x=xs,
            y=ys,
            z=w_calm,
            zmin=-w_max,
            zmax=w_max,
            zmid=0.0,
            colorscale="RdBu_r",
            colorbar={
                "title": "w_uplift (m/s)",
                "x": 0.44,
                "y": 0.21,
                "len": 0.40,
                "thickness": 14,
            },
            hovertemplate="x: %{x:.0f} m<br>y: %{y:.0f} m<br>w_uplift: %{z:.2f} m/s<extra></extra>",
            name="Aérologie calme",
        ),
        row=2,
        col=1,
    )

    # Panel 4: Strong Mistral aerology (> 12.87 m/s)
    fig.add_trace(
        go.Heatmap(
            x=xs,
            y=ys,
            z=w_mistral,
            zmin=-w_max,
            zmax=w_max,
            zmid=0.0,
            colorscale="RdBu_r",
            colorbar={
                "title": "w_uplift (m/s)",
                "x": 1.01,
                "y": 0.21,
                "len": 0.40,
                "thickness": 14,
            },
            hovertemplate="x: %{x:.0f} m<br>y: %{y:.0f} m<br>w_uplift: %{z:.2f} m/s<extra></extra>",
            name="Aérologie Mistral",
        ),
        row=2,
        col=2,
    )

    # Enforce 1:1 metric aspect ratio and axis labels on every subplot
    axis_pairs = (
        (1, 1, "x"),
        (1, 2, "x2"),
        (2, 1, "x3"),
        (2, 2, "x4"),
    )
    for row, col, x_anchor in axis_pairs:
        fig.update_xaxes(
            title_text="Est x (m)",
            range=[0.0, DOMAIN_SIZE_M],
            constrain="domain",
            row=row,
            col=col,
        )
        fig.update_yaxes(
            title_text="Nord y (m)",
            range=[0.0, DOMAIN_SIZE_M],
            scaleanchor=x_anchor,
            scaleratio=1,
            constrain="domain",
            row=row,
            col=col,
        )

    fig.update_layout(
        title={
            "text": (
                "MockEnvironment (bonelli-ibm) — Paysage synthétique 20 km × 20 km "
                "(Midi solaire, Jour julien 172)"
            ),
            "x": 0.5,
        },
        height=950,
        width=1250,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.04, "xanchor": "right", "x": 1.0},
        margin={"l": 60, "r": 70, "t": 95, "b": 55},
    )
    return fig


def main() -> None:
    """Entry point for generating and optionally opening the MockEnvironment Plotly map."""
    args = parse_args()
    env_config = load_environment_config(DEFAULT_ENV_YAML)
    env = MockEnvironment(env_config, create_rng(42), start_julian_day=SUMMER_JULIAN_DAY)

    sampled = sample_mock_environment(env, step_m=args.step)
    fig = build_figure(sampled)

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path), include_plotlyjs=True, auto_open=False)
    print(f"Carte interactive générée : {output_path.resolve()}")

    if not args.no_open:
        webbrowser.open(output_path.resolve().as_uri())


if __name__ == "__main__":
    main()
