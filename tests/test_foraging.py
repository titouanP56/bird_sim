"""Unit tests for pure foraging and hunting attack submodels (Jalon 3.2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from bonelli_ibm.agents.foraging import (
    compute_attack_success_probability,
    resolve_hunting_attack,
)
from bonelli_ibm.core.config import SpeciesConfig, load_species_config
from bonelli_ibm.core.rng import create_rng
from bonelli_ibm.core.types import OpennessClass, PreyEncounter, PreyPosition

REPO_ROOT = Path(__file__).resolve().parents[1]
BONELLI_YAML = REPO_ROOT / "configs" / "species" / "bonelli.yaml"


@pytest.fixture(scope="module")
def species_config() -> SpeciesConfig:
    """Load validated Aquila fasciata species configuration once per module."""
    return load_species_config(BONELLI_YAML)


def _sample_rabbit_encounter() -> PreyEncounter:
    """Create a representative wild rabbit encounter."""
    return PreyEncounter(
        detected=True,
        species="oryctolagus_cuniculus",
        mass_g=900.0,
        group_size=2,
        position=PreyPosition.SOIL,
    )


def test_v1_attack_success_converges_to_baseline_probability(
    species_config: SpeciesConfig,
) -> None:
    """Over 10,000 Bernoulli trials in v1, capture rate converges around 0.282."""
    assert species_config.features.use_glmm_attack is False
    encounter = _sample_rabbit_encounter()
    rng = create_rng(2026)

    n_trials = 10_000
    successes = 0
    for _ in range(n_trials):
        succeeded, captured_mass_g = resolve_hunting_attack(
            encounter=encounter,
            openness_class=OpennessClass.OPEN,
            is_surprise=True,
            species_config=species_config,
            rng=rng,
        )
        if succeeded:
            successes += 1
            assert captured_mass_g == pytest.approx(encounter.mass_g)
        else:
            assert captured_mass_g == 0.0

    empirical_rate = successes / n_trials
    expected_rate = species_config.foraging.baseline_attack_success_prob
    assert expected_rate == pytest.approx(0.282)
    # Standard error for N=10_000 at p=0.282 is ~0.0045; 0.015 corresponds to > 3 sigma.
    assert empirical_rate == pytest.approx(expected_rate, abs=0.015)


def test_v1_attack_reproducibility_with_same_seed(species_config: SpeciesConfig) -> None:
    """Identical RNG seeds produce identical attack outcome sequences."""
    encounter = _sample_rabbit_encounter()
    rng_a = create_rng(42)
    rng_b = create_rng(42)
    rng_c = create_rng(999)

    seq_a = [
        resolve_hunting_attack(encounter, OpennessClass.OPEN, False, species_config, rng_a)
        for _ in range(100)
    ]
    seq_b = [
        resolve_hunting_attack(encounter, OpennessClass.OPEN, False, species_config, rng_b)
        for _ in range(100)
    ]
    seq_c = [
        resolve_hunting_attack(encounter, OpennessClass.OPEN, False, species_config, rng_c)
        for _ in range(100)
    ]

    assert seq_a == seq_b
    assert seq_a != seq_c


def test_glmm_feature_flag_raises_not_implemented_error(species_config: SpeciesConfig) -> None:
    """Setting use_glmm_attack=True raises NotImplementedError scheduled for v2."""
    v2_config = species_config.model_copy(
        update={"features": species_config.features.model_copy(update={"use_glmm_attack": True})}
    )
    encounter = _sample_rabbit_encounter()

    with pytest.raises(NotImplementedError, match="GLMM attack model is scheduled for v2"):
        compute_attack_success_probability(
            group_size=2,
            openness_class=OpennessClass.OPEN,
            prey_position=PreyPosition.SOIL,
            is_surprise=True,
            species_config=v2_config,
        )

    with pytest.raises(NotImplementedError, match="GLMM attack model is scheduled for v2"):
        resolve_hunting_attack(
            encounter=encounter,
            openness_class=OpennessClass.OPEN,
            is_surprise=True,
            species_config=v2_config,
            rng=create_rng(42),
        )


def test_foraging_handles_undetected_and_invalid_inputs(species_config: SpeciesConfig) -> None:
    """Undetected encounters return (False, 0.0); invalid inputs raise ValueError."""
    no_prey = PreyEncounter(detected=False)
    succeeded, mass_g = resolve_hunting_attack(
        encounter=no_prey,
        openness_class=OpennessClass.OPEN,
        is_surprise=False,
        species_config=species_config,
        rng=create_rng(1),
    )
    assert succeeded is False
    assert mass_g == 0.0

    with pytest.raises(ValueError, match="group_size"):
        compute_attack_success_probability(
            group_size=0,
            openness_class=OpennessClass.OPEN,
            prey_position=PreyPosition.SOIL,
            is_surprise=False,
            species_config=species_config,
        )

    bad_mass = PreyEncounter(
        detected=True,
        species="rabbit",
        mass_g=-50.0,
        group_size=1,
        position=PreyPosition.SOIL,
    )
    with pytest.raises(ValueError, match="mass_g"):
        resolve_hunting_attack(
            encounter=bad_mass,
            openness_class=OpennessClass.OPEN,
            is_surprise=False,
            species_config=species_config,
            rng=create_rng(1),
        )
