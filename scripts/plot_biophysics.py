"""Interactive Plotly dashboard visualizing the v1 biophysical submodels (Jalon 3.2).

Strictly decoupled from ``src/bonelli_ibm/`` (all Plotly imports live in ``scripts/``).
Visualizes pure functions from ``energetics.py``, ``foraging.py``, and ``movement.py``.
"""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from bonelli_ibm.agents.energetics import (
    compute_digestive_assimilation,
    compute_energy_expenditure,
    compute_flapping_fraction,
)
from bonelli_ibm.agents.foraging import resolve_hunting_attack
from bonelli_ibm.agents.movement import (
    compute_candidate_utilities,
    compute_softmax_probabilities,
)
from bonelli_ibm.core.config import load_species_config
from bonelli_ibm.core.rng import create_rng
from bonelli_ibm.core.types import (
    FlightMode,
    OpennessClass,
    PhenologyPhase,
    PreyEncounter,
    PreyPosition,
    Sex,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPECIES_YAML = REPO_ROOT / "configs" / "species" / "bonelli.yaml"
DEFAULT_OUTPUT = Path("outputs/viz/biophysics.html")
DEFAULT_DT_S = 300.0


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate an interactive Plotly dashboard of v1 biophysical submodels."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output HTML file path (default: outputs/viz/biophysics.html).",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not automatically open the generated HTML file in a web browser.",
    )
    return parser.parse_args()


def build_figure() -> go.Figure:
    """Build a 2x3 interactive Plotly figure covering energetics, foraging, and movement."""
    cfg = load_species_config(DEFAULT_SPECIES_YAML)

    fig = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=(
            "1. Fraction de vol battu (alpha_flap)",
            "2. Dépense par mode (kJ / 300 s)",
            "3. Digestion d'un jabot plein (450 g)",
            "4. Convergence attaques v1 (Bernoulli)",
            "5. Utilité SSF vs distance au nid",
            "6. Probabilités Softmax (5 cellules)",
        ),
        specs=[
            [{"type": "xy"}, {"type": "xy"}, {"secondary_y": True}],
            [{"type": "xy"}, {"type": "xy"}, {"type": "xy"}],
        ],
        horizontal_spacing=0.08,
        vertical_spacing=0.14,
    )

    # 1. Flapping fraction vs vertical uplift
    uplifts = np.linspace(-1.0, 2.0, 121)
    for label, wind_ms, rain_mm, color in (
        ("Calme optimal (5 m/s, 0 mm)", 5.0, 0.0, "#1f77b4"),
        ("Mistral fort (15 m/s, 0 mm)", 15.0, 0.0, "#d62728"),
        ("Pluie (5 m/s, 5 mm)", 5.0, 5.0, "#2ca02c"),
    ):
        alphas = [
            compute_flapping_fraction(float(w), wind_ms, rain_mm, cfg) for w in uplifts
        ]
        fig.add_trace(
            go.Scatter(
                x=uplifts,
                y=alphas,
                mode="lines",
                name=label,
                line={"color": color, "width": 2.2},
            ),
            row=1,
            col=1,
        )
    fig.update_xaxes(title_text="w_uplift (m/s)", row=1, col=1)
    fig.update_yaxes(title_text="alpha_flap [0, 1]", range=[-0.05, 1.05], row=1, col=1)

    # 2. Energy expenditure by flight mode & sex
    modes = [
        FlightMode.NONE,
        FlightMode.PERCHED,
        FlightMode.SOARING_GLIDING,
        FlightMode.FLAPPING,
    ]
    mode_labels = ["NONE", "PERCHED", "SOARING", "FLAPPING"]
    for sex, label, color in (
        (Sex.MALE, "Mâle (BMR 650 kJ/j)", "#3b82f6"),
        (Sex.FEMALE, "Femelle (BMR 780 kJ/j)", "#ec4899"),
    ):
        energies = [
            compute_energy_expenditure(sex, mode, cfg, dt_s=DEFAULT_DT_S) for mode in modes
        ]
        fig.add_trace(
            go.Bar(
                x=mode_labels,
                y=energies,
                name=label,
                marker_color=color,
            ),
            row=1,
            col=2,
        )
    fig.update_xaxes(title_text="FlightMode", row=1, col=2)
    fig.update_yaxes(title_text="ΔE_out (kJ / 300 s)", row=1, col=2)

    # 3. Crop digestion trajectory from full crop (450 g) over 9 hours
    crop_g = cfg.energetics.max_crop_capacity_g
    cum_energy_kj = 0.0
    hours = [0.0]
    crops = [crop_g]
    energies_cum = [0.0]
    for step in range(1, 109):  # 108 * 300 s = 9 h
        crop_g, e_in = compute_digestive_assimilation(crop_g, DEFAULT_DT_S, cfg)
        cum_energy_kj += e_in
        hours.append((step * DEFAULT_DT_S) / 3_600.0)
        crops.append(crop_g)
        energies_cum.append(cum_energy_kj)

    fig.add_trace(
        go.Scatter(
            x=hours,
            y=crops,
            mode="lines",
            name="Masse jabot (g)",
            line={"color": "#ff7f0e", "width": 2.2},
        ),
        row=1,
        col=3,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=energies_cum,
            mode="lines",
            name="Énergie assimilée (kJ)",
            line={"color": "#9467bd", "width": 2.2, "dash": "dash"},
        ),
        row=1,
        col=3,
        secondary_y=True,
    )
    fig.update_xaxes(title_text="Temps (h)", row=1, col=3)
    fig.update_yaxes(title_text="Jabot (g)", row=1, col=3, secondary_y=False)
    fig.update_yaxes(title_text="Énergie cumulée (kJ)", row=1, col=3, secondary_y=True)

    # 4. Empirical convergence of v1 Bernoulli attack model (baseline = 0.282)
    rng = create_rng(42)
    encounter = PreyEncounter(
        detected=True,
        species="oryctolagus_cuniculus",
        mass_g=900.0,
        group_size=2,
        position=PreyPosition.SOIL,
    )
    n_trials = 2_000
    running_successes = 0
    trial_idx = np.arange(1, n_trials + 1)
    running_rate = np.empty(n_trials, dtype=np.float64)
    for i in range(n_trials):
        succeeded, _ = resolve_hunting_attack(
            encounter, OpennessClass.OPEN, True, cfg, rng
        )
        running_successes += int(succeeded)
        running_rate[i] = running_successes / (i + 1)

    fig.add_trace(
        go.Scatter(
            x=trial_idx[::10],
            y=running_rate[::10],
            mode="lines",
            name="Taux empirique v1",
            line={"color": "#0ea5e9", "width": 2.0},
        ),
        row=2,
        col=1,
    )
    baseline = cfg.foraging.baseline_attack_success_prob
    fig.add_trace(
        go.Scatter(
            x=[1, n_trials],
            y=[baseline, baseline],
            mode="lines",
            name=f"Cible ({baseline:.3f})",
            line={"color": "#ef4444", "width": 1.8, "dash": "dot"},
        ),
        row=2,
        col=1,
    )
    fig.update_xaxes(title_text="Nombre d'attaques", row=2, col=1)
    fig.update_yaxes(title_text="P_succ cumulée", range=[0.1, 0.5], row=2, col=1)

    # 5. SSF utility vs distance to nest (km)
    distances_m = np.linspace(0.0, 20_000.0, 81)
    distances_km = distances_m / 1_000.0
    ones = np.ones_like(distances_m)
    zeros = np.zeros_like(distances_m)
    for sex, phase, label, color in (
        (Sex.FEMALE, PhenologyPhase.INCUBATION, "Femelle INCUBATION", "#e11d48"),
        (Sex.MALE, PhenologyPhase.INCUBATION, "Mâle INCUBATION", "#2563eb"),
        (Sex.FEMALE, PhenologyPhase.NON_BREEDING, "NON_BREEDING", "#16a34a"),
    ):
        u_vals = compute_candidate_utilities(
            w_uplift_ms=ones,
            prey_detectability=0.75 * ones,
            dist_to_nest_m=distances_m,
            neighbor_k95_intensity=zeros,
            species_config=cfg,
            sex=sex,
            breeding_phase=phase,
        )
        fig.add_trace(
            go.Scatter(
                x=distances_km,
                y=u_vals,
                mode="lines",
                name=label,
                line={"color": color, "width": 2.2},
            ),
            row=2,
            col=2,
        )
    fig.update_xaxes(title_text="Distance au nid (km)", row=2, col=2)
    fig.update_yaxes(title_text="Utilité U(c')", row=2, col=2)

    # 6. Softmax probabilities across 5 illustrative candidate cells
    cell_labels = [
        "Crête ascendante",
        "Plaine ouverte",
        "Proche du nid",
        "Forêt fermée",
        "Voisin K95%",
    ]
    utilities = compute_candidate_utilities(
        w_uplift_ms=np.array([2.2, 0.8, 0.6, 0.4, 1.0]),
        prey_detectability=np.array([1.0, 1.0, 0.75, 0.0, 0.75]),
        dist_to_nest_m=np.array([3_000.0, 5_000.0, 500.0, 5_000.0, 5_000.0]),
        neighbor_k95_intensity=np.array([0.0, 0.0, 0.0, 0.0, 0.9]),
        species_config=cfg,
        sex=Sex.MALE,
        breeding_phase=PhenologyPhase.REARING,
    )
    probs = compute_softmax_probabilities(utilities)
    fig.add_trace(
        go.Bar(
            x=cell_labels,
            y=probs,
            text=[f"{p:.2f}" for p in probs],
            textposition="auto",
            marker_color=["#f59e0b", "#10b981", "#3b82f6", "#6b7280", "#8b5cf6"],
            name="P(c' | c)",
            showlegend=False,
        ),
        row=2,
        col=3,
    )
    fig.update_xaxes(title_text="Cellule candidate", row=2, col=3)
    fig.update_yaxes(title_text="Probabilité Softmax", range=[0.0, 1.0], row=2, col=3)

    fig.update_layout(
        title={
            "text": (
                "bonelli-ibm — Sous-modèles biophysiques v1 "
                "(Énergétique, Chasse, Mouvement SSF)"
            ),
            "x": 0.5,
        },
        barmode="group",
        height=880,
        width=1420,
        legend={"orientation": "h", "yanchor": "top", "y": -0.09, "xanchor": "center", "x": 0.5},
        margin={"l": 60, "r": 60, "t": 90, "b": 115},
    )
    return fig


def main() -> None:
    """Entry point for generating and optionally opening the biophysics dashboard."""
    args = parse_args()
    fig = build_figure()

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path), include_plotlyjs=True, auto_open=False)
    print(f"Dashboard interactif généré : {output_path.resolve()}")

    if not args.no_open:
        webbrowser.open(output_path.resolve().as_uri())


if __name__ == "__main__":
    main()
