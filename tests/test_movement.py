"""Unit tests for pure Step-Selection Function (SSF) movement submodels (Jalon 3.2 & 3.3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bonelli_ibm.agents.movement import (
    compute_candidate_utilities,
    compute_cell_utility,
    compute_softmax_probabilities,
    select_next_cell,
    update_spatial_memory,
)
from bonelli_ibm.core.config import SpeciesConfig, load_species_config
from bonelli_ibm.core.rng import create_rng
from bonelli_ibm.core.types import PhenologyPhase, Sex

REPO_ROOT = Path(__file__).resolve().parents[1]
BONELLI_YAML = REPO_ROOT / "configs" / "species" / "bonelli.yaml"


@pytest.fixture(scope="module")
def species_config() -> SpeciesConfig:
    """Load validated Aquila fasciata species configuration once per module."""
    return load_species_config(BONELLI_YAML)


def test_softmax_numerical_stability_at_50km_and_extreme_scores(
    species_config: SpeciesConfig,
) -> None:
    """Softmax remains finite and sums to 1.0 even at 50 km nest distance or extreme scores."""
    dist_m = np.array([50_000.0, 50_200.0, 49_800.0, 51_000.0])
    uplift = np.array([0.5, 1.2, 0.0, 2.0])
    detectability = np.array([0.75, 0.75, 0.5, 1.0])
    neighbor = np.array([0.0, 0.0, 0.5, 0.0])

    utilities = compute_candidate_utilities(
        w_uplift_ms=uplift,
        prey_detectability=detectability,
        dist_to_nest_m=dist_m,
        neighbor_k95_intensity=neighbor,
        species_config=species_config,
        sex=Sex.FEMALE,
        breeding_phase=PhenologyPhase.INCUBATION,
    )
    probs = compute_softmax_probabilities(utilities)

    assert np.all(np.isfinite(utilities))
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.isclose(np.sum(probs), 1.0)

    # Extreme raw scores (would overflow/underflow naive np.exp without max shift)
    for extreme_scores in (
        np.array([-50_000.0, -50_001.0, -49_999.5]),
        np.array([10_000.0, 10_002.0, 9_998.0]),
    ):
        extreme_probs = compute_softmax_probabilities(extreme_scores)
        assert np.all(np.isfinite(extreme_probs))
        assert np.isclose(np.sum(extreme_probs), 1.0)


def test_distance_is_converted_to_kilometers_in_candidate_utilities(
    species_config: SpeciesConfig,
) -> None:
    """Candidate utilities convert dist_to_nest_m to kilometers before applying CPF penalty."""
    w_uplift_ms = 1.7
    d_clc = 0.75
    dist_m = 50_000.0
    neighbor = 0.25

    vec_u = compute_candidate_utilities(
        w_uplift_ms=np.array([w_uplift_ms]),
        prey_detectability=np.array([d_clc]),
        dist_to_nest_m=np.array([dist_m]),
        neighbor_k95_intensity=np.array([neighbor]),
        species_config=species_config,
        experience_years=0,
        sex=Sex.MALE,
        breeding_phase=PhenologyPhase.PRE_BREEDING,
    )
    scalar_u = compute_cell_utility(
        w_uplift_norm=w_uplift_ms / species_config.kinematics.min_sink_rate_ms,
        apparent_habitat_quality=d_clc,
        memory_value=0.0,
        experience_years=0,
        dist_to_nest_km=dist_m / 1_000.0,
        neighbor_k95_intensity=neighbor,
        sex=Sex.MALE,
        breeding_phase=PhenologyPhase.PRE_BREEDING,
        species_config=species_config,
    )

    assert vec_u[0] == pytest.approx(scalar_u)


def test_directional_preferences_uplift_detectability_nest_and_neighbor(
    species_config: SpeciesConfig,
) -> None:
    """Higher uplift/detectability increase probability; neighbor overlap and distance penalize."""
    base_dist = np.array([5_000.0, 5_000.0])
    zeros = np.array([0.0, 0.0])

    # 1. Better uplift -> strictly higher probability
    u_uplift = compute_candidate_utilities(
        w_uplift_ms=np.array([0.2, 2.0]),
        prey_detectability=np.array([0.75, 0.75]),
        dist_to_nest_m=base_dist,
        neighbor_k95_intensity=zeros,
        species_config=species_config,
    )
    p_uplift = compute_softmax_probabilities(u_uplift)
    assert p_uplift[1] > p_uplift[0]

    # 2. Better prey detectability -> strictly higher probability
    u_hunt = compute_candidate_utilities(
        w_uplift_ms=np.array([1.0, 1.0]),
        prey_detectability=np.array([0.0, 1.0]),
        dist_to_nest_m=base_dist,
        neighbor_k95_intensity=zeros,
        species_config=species_config,
    )
    p_hunt = compute_softmax_probabilities(u_hunt)
    assert p_hunt[1] > p_hunt[0]

    # 3. Neighbor K95% overlap -> strictly lower probability (territorial repulsion)
    u_terr = compute_candidate_utilities(
        w_uplift_ms=np.array([1.0, 1.0]),
        prey_detectability=np.array([0.75, 0.75]),
        dist_to_nest_m=base_dist,
        neighbor_k95_intensity=np.array([0.0, 0.9]),
        species_config=species_config,
    )
    p_terr = compute_softmax_probabilities(u_terr)
    assert p_terr[0] > p_terr[1]

    # 4. Closer to nest -> strictly higher probability, amplified for incubating female
    u_female_inc = compute_candidate_utilities(
        w_uplift_ms=np.array([1.0, 1.0]),
        prey_detectability=np.array([0.75, 0.75]),
        dist_to_nest_m=np.array([1_000.0, 10_000.0]),
        neighbor_k95_intensity=zeros,
        species_config=species_config,
        sex=Sex.FEMALE,
        breeding_phase=PhenologyPhase.INCUBATION,
    )
    u_female_non_breed = compute_candidate_utilities(
        w_uplift_ms=np.array([1.0, 1.0]),
        prey_detectability=np.array([0.75, 0.75]),
        dist_to_nest_m=np.array([1_000.0, 10_000.0]),
        neighbor_k95_intensity=zeros,
        species_config=species_config,
        sex=Sex.FEMALE,
        breeding_phase=PhenologyPhase.NON_BREEDING,
    )
    p_inc = compute_softmax_probabilities(u_female_inc)
    p_non = compute_softmax_probabilities(u_female_non_breed)
    assert p_inc[0] > p_inc[1]
    assert p_inc[0] > p_non[0]


def test_ssf_weights_and_cpf_multipliers_read_from_species_config(
    species_config: SpeciesConfig,
) -> None:
    """SSF utilities dynamically reflect weights and CPF multipliers from SpeciesConfig (ADR-04)."""
    custom_female_mults = species_config.ssf.cpf_multipliers.female.model_copy(
        update={"INCUBATION": 10.0}
    )
    custom_mults = species_config.ssf.cpf_multipliers.model_copy(
        update={"female": custom_female_mults}
    )
    custom_ssf = species_config.ssf.model_copy(
        update={
            "w_uplift": 0.0,
            "w_hunt": 5.0,
            "w_cpf": 1.0,
            "w_territorial": 9.0,
            "k_memory": 0.0,
            "cpf_multipliers": custom_mults,
        }
    )
    custom_cfg = species_config.model_copy(update={"ssf": custom_ssf})

    # With w_uplift=0, k_memory=0, w_hunt=5, w_cpf=1 * 10.0 = 10/km, w_terr=9:
    # U = 0 + 5 * 0.8 - 10.0 * 2.0 - 9.0 * 0.5 = 4.0 - 20.0 - 4.5 = -20.5
    vec_u = compute_candidate_utilities(
        w_uplift_ms=np.array([3.5]),
        prey_detectability=np.array([0.8]),
        dist_to_nest_m=np.array([2_000.0]),
        neighbor_k95_intensity=np.array([0.5]),
        species_config=custom_cfg,
        memory_values=np.array([0.1]),
        experience_years=5,
        sex=Sex.FEMALE,
        breeding_phase=PhenologyPhase.INCUBATION,
    )
    scalar_u = compute_cell_utility(
        w_uplift_norm=3.5 / custom_cfg.kinematics.min_sink_rate_ms,
        apparent_habitat_quality=0.8,
        memory_value=0.1,
        experience_years=5,
        dist_to_nest_km=2.0,
        neighbor_k95_intensity=0.5,
        sex=Sex.FEMALE,
        breeding_phase=PhenologyPhase.INCUBATION,
        species_config=custom_cfg,
    )

    assert vec_u[0] == pytest.approx(-20.5)
    assert scalar_u == pytest.approx(-20.5)


def test_select_next_cell_reproducibility_with_same_seed(
    species_config: SpeciesConfig,
) -> None:
    """Identical seed selects the exact same sequence of candidate indices."""
    coords = np.array(
        [
            [10_000.0, 10_000.0],
            [10_500.0, 10_000.0],
            [10_000.0, 10_500.0],
            [9_500.0, 10_000.0],
            [10_000.0, 9_500.0],
        ]
    )
    utilities = compute_candidate_utilities(
        w_uplift_ms=np.array([0.5, 1.0, 1.5, 0.2, 0.8]),
        prey_detectability=np.array([0.75, 1.0, 0.5, 0.75, 0.75]),
        dist_to_nest_m=np.array([500.0, 800.0, 600.0, 700.0, 550.0]),
        neighbor_k95_intensity=np.array([0.0, 0.0, 0.2, 0.0, 0.0]),
        species_config=species_config,
    )

    rng_a = create_rng(777)
    rng_b = create_rng(777)
    rng_c = create_rng(888)

    choices_a = [select_next_cell(coords, utilities, rng_a) for _ in range(100)]
    choices_b = [select_next_cell(coords, utilities, rng_b) for _ in range(100)]
    choices_c = [select_next_cell(coords, utilities, rng_c) for _ in range(100)]

    assert choices_a == choices_b
    assert choices_a != choices_c
    assert all(0 <= idx < len(coords) for idx in choices_a)


def test_movement_invalid_inputs_raise_value_error(species_config: SpeciesConfig) -> None:
    """Defensive validation rejects empty arrays, shape mismatches, and out-of-range inputs."""
    with pytest.raises(ValueError, match="empty"):
        compute_softmax_probabilities(np.array([]))
    with pytest.raises(ValueError, match="non-finite"):
        compute_softmax_probabilities(np.array([1.0, np.nan]))

    with pytest.raises(ValueError, match="same length"):
        compute_candidate_utilities(
            w_uplift_ms=np.array([1.0, 2.0]),
            prey_detectability=np.array([0.5]),
            dist_to_nest_m=np.array([1_000.0, 2_000.0]),
            neighbor_k95_intensity=np.array([0.0, 0.0]),
            species_config=species_config,
        )

    with pytest.raises(ValueError, match="non-negative"):
        compute_candidate_utilities(
            w_uplift_ms=np.array([1.0]),
            prey_detectability=np.array([0.5]),
            dist_to_nest_m=np.array([-100.0]),
            neighbor_k95_intensity=np.array([0.0]),
            species_config=species_config,
        )

    coords = np.array([[0.0, 0.0], [100.0, 0.0]])
    with pytest.raises(ValueError, match="shape"):
        select_next_cell(coords, np.array([1.0]), create_rng(1))


def test_update_spatial_memory_ema_and_validation() -> None:
    """update_spatial_memory performs exponential moving average and validates learning_rate."""
    memory: dict[tuple[int, int], float] = {}
    first = update_spatial_memory(memory, (10, 20), observed_reward=1.0, learning_rate=0.25)
    assert first == pytest.approx(0.25)
    assert memory[(10, 20)] == pytest.approx(0.25)

    second = update_spatial_memory(memory, (10, 20), observed_reward=1.0, learning_rate=0.25)
    assert second == pytest.approx(0.4375)

    with pytest.raises(ValueError, match="learning_rate"):
        update_spatial_memory(memory, (10, 20), observed_reward=1.0, learning_rate=0.0)
