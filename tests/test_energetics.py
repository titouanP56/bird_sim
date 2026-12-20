"""Unit tests for pure biophysical energetics submodels (Jalon 3.2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from bonelli_ibm.agents.energetics import (
    SECONDS_PER_DAY,
    compute_breeding_probabilities,
    compute_digestive_assimilation,
    compute_energy_expenditure,
    compute_flapping_fraction,
)
from bonelli_ibm.core.config import SpeciesConfig, load_species_config
from bonelli_ibm.core.types import FlightMode, Sex

REPO_ROOT = Path(__file__).resolve().parents[1]
BONELLI_YAML = REPO_ROOT / "configs" / "species" / "bonelli.yaml"


@pytest.fixture(scope="module")
def species_config() -> SpeciesConfig:
    """Load validated Aquila fasciata species configuration once per module."""
    return load_species_config(BONELLI_YAML)


@pytest.mark.parametrize(
    ("w_uplift_ms", "wind_speed_ms", "rainfall_mm"),
    [
        (-10.0, 5.0, 0.0),
        (20.0, 5.0, 0.0),
        (-10.0, 25.0, 30.0),
        (20.0, 0.0, 0.0),
        (0.0, 5.0, 0.0),
        (0.425, 5.0, 0.0),
        (0.85, 5.0, 0.0),
        (1.5, 18.0, 10.0),
    ],
)
def test_alpha_flap_always_bounded_in_unit_interval(
    species_config: SpeciesConfig,
    w_uplift_ms: float,
    wind_speed_ms: float,
    rainfall_mm: float,
) -> None:
    """alpha_flap stays strictly within [0.0, 1.0] even under extreme weather and uplift."""
    alpha = compute_flapping_fraction(
        w_uplift_ms=w_uplift_ms,
        wind_speed_ms=wind_speed_ms,
        rainfall_mm=rainfall_mm,
        species_config=species_config,
    )
    assert 0.0 <= alpha <= 1.0


def test_alpha_flap_weather_and_uplift_sensitivity(species_config: SpeciesConfig) -> None:
    """Strong uplift reduces flapping; rain and out-of-band wind increase flapping."""
    w_sink = species_config.kinematics.min_sink_rate_ms

    # Pure soaring when uplift matches sink rate in optimal calm dry wind
    assert compute_flapping_fraction(w_sink, 5.0, 0.0, species_config) == pytest.approx(0.0)
    # Full flapping when uplift is zero
    assert compute_flapping_fraction(0.0, 5.0, 0.0, species_config) == pytest.approx(1.0)
    # Half sink rate -> 0.5 flapping fraction
    alpha_mid = compute_flapping_fraction(0.5 * w_sink, 5.0, 0.0, species_config)
    assert alpha_mid == pytest.approx(0.5)

    # Rain increases flapping fraction
    alpha_rain = compute_flapping_fraction(0.5 * w_sink, 5.0, 4.0, species_config)
    assert alpha_rain > alpha_mid

    # Wind outside optimal band [2.5, 7.5] increases flapping fraction
    alpha_mistral = compute_flapping_fraction(0.5 * w_sink, 15.0, 0.0, species_config)
    assert alpha_mistral > alpha_mid


def test_energy_expenditure_mode_ordering_and_sexual_dimorphism(
    species_config: SpeciesConfig,
) -> None:
    """FLAPPING > SOARING_GLIDING > PERCHED > NONE, and female > male for each mode."""
    dt_s = 300.0
    for sex in (Sex.MALE, Sex.FEMALE):
        e_none = compute_energy_expenditure(sex, FlightMode.NONE, species_config, dt_s=dt_s)
        e_perched = compute_energy_expenditure(sex, FlightMode.PERCHED, species_config, dt_s=dt_s)
        e_soaring = compute_energy_expenditure(
            sex, FlightMode.SOARING_GLIDING, species_config, dt_s=dt_s
        )
        e_flapping = compute_energy_expenditure(sex, FlightMode.FLAPPING, species_config, dt_s=dt_s)

        assert 0.0 < e_none < e_perched < e_soaring < e_flapping

        # Blended alpha_flap = 0.5 falls strictly halfway between soaring and flapping
        e_blended = compute_energy_expenditure(
            sex, FlightMode.SOARING_GLIDING, species_config, dt_s=dt_s, alpha_flap=0.5
        )
        assert e_blended == pytest.approx(0.5 * (e_soaring + e_flapping))

    # Reversed sexual dimorphism: female BMR > male BMR
    e_male_flap = compute_energy_expenditure(Sex.MALE, FlightMode.FLAPPING, species_config)
    e_female_flap = compute_energy_expenditure(Sex.FEMALE, FlightMode.FLAPPING, species_config)
    assert e_female_flap > e_male_flap

    expected_male_flap = (
        species_config.energetics.bmr_male_kj_day
        * (300.0 / SECONDS_PER_DAY)
        * species_config.energetics.cost_flapping_mult_bmr
    )
    assert e_male_flap == pytest.approx(expected_male_flap)


def test_digestive_assimilation_empty_nearly_empty_and_full_crop(
    species_config: SpeciesConfig,
) -> None:
    """Crop digestion never yields negative mass and assimilates exact expected energy."""
    dt_s = 300.0
    energetics = species_config.energetics
    max_step_digested_g = energetics.digestive_rate_g_s * dt_s  # 0.015 * 300 = 4.5 g
    kj_per_g = energetics.assimilation_efficiency * energetics.energy_density_prey_kj_g

    # 1. Empty crop (0.0 g)
    rem_empty, e_empty = compute_digestive_assimilation(0.0, dt_s, species_config)
    assert rem_empty == 0.0
    assert e_empty == 0.0

    # 2. Nearly empty crop (< r_dig * dt) -> drains cleanly to 0.0, never negative
    nearly_empty_g = 1.2
    assert nearly_empty_g < max_step_digested_g
    rem_near, e_near = compute_digestive_assimilation(nearly_empty_g, dt_s, species_config)
    assert rem_near == 0.0
    assert e_near == pytest.approx(nearly_empty_g * kj_per_g)

    # 3. Full crop -> digests exactly r_dig * dt
    full_crop_g = energetics.max_crop_capacity_g
    rem_full, e_full = compute_digestive_assimilation(full_crop_g, dt_s, species_config)
    assert rem_full == pytest.approx(full_crop_g - max_step_digested_g)
    assert rem_full >= 0.0
    assert e_full == pytest.approx(max_step_digested_g * kj_per_g)


def test_energetics_invalid_inputs_raise_value_error(species_config: SpeciesConfig) -> None:
    """Defensive validation rejects non-positive dt, negative masses, and invalid weather."""
    with pytest.raises(ValueError, match="dt_s"):
        compute_energy_expenditure(Sex.MALE, FlightMode.PERCHED, species_config, dt_s=0.0)
    with pytest.raises(ValueError, match="dt_s"):
        compute_energy_expenditure(Sex.MALE, FlightMode.PERCHED, species_config, dt_s=-10.0)
    with pytest.raises(ValueError, match="alpha_flap"):
        compute_energy_expenditure(
            Sex.MALE, FlightMode.SOARING_GLIDING, species_config, alpha_flap=1.2
        )

    with pytest.raises(ValueError, match="crop_mass_g"):
        compute_digestive_assimilation(-0.1, 300.0, species_config)
    with pytest.raises(ValueError, match="dt_s"):
        compute_digestive_assimilation(50.0, 0.0, species_config)

    with pytest.raises(ValueError, match="wind_speed_ms"):
        compute_flapping_fraction(1.0, -2.0, 0.0, species_config)
    with pytest.raises(ValueError, match="rainfall_mm"):
        compute_flapping_fraction(1.0, 5.0, -1.0, species_config)
    with pytest.raises(ValueError, match="finite"):
        compute_flapping_fraction(float("nan"), 5.0, 0.0, species_config)


def test_breeding_probabilities_recruitment_and_heat_stress() -> None:
    """Recruitment penalties and excessive rearing T_max reduce breeding probabilities."""
    p_b_exp, p_h_exp, p_f_exp = compute_breeding_probabilities(False, False, 28.0)
    p_b_new, p_h_new, p_f_new = compute_breeding_probabilities(True, True, 28.0)
    _, _, p_f_hot = compute_breeding_probabilities(False, False, 34.0)

    for prob in (p_b_exp, p_h_exp, p_f_exp, p_b_new, p_h_new, p_f_new, p_f_hot):
        assert 0.0 <= prob <= 1.0

    assert p_b_exp > p_b_new
    assert p_h_exp > p_h_new
    assert p_f_exp > p_f_new
    assert p_f_exp > p_f_hot
