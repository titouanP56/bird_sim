"""Pure Step-Selection Function (SSF) movement and spatial memory submodels.

Strictly respects the zero-human hypothesis (no anthropogenic disturbance terms)
and converts metric nest distances to kilometers before computing cell utilities.
"""

from __future__ import annotations

import math

import numpy as np

from bonelli_ibm.core.config import SpeciesConfig
from bonelli_ibm.core.types import PhenologyPhase, Sex

METERS_PER_KILOMETER: float = 1_000.0

# Default v1 Step-Selection Function weights (ODD §2.1, zero-human 4-term utility)
DEFAULT_W_UPLIFT: float = 1.0
DEFAULT_W_HUNT: float = 2.0
DEFAULT_W_CPF: float = 0.25
DEFAULT_W_TERRITORIAL: float = 4.0
DEFAULT_K_MEMORY: float = 0.5


def _cpf_phase_multiplier(sex: Sex, breeding_phase: PhenologyPhase) -> float:
    """Return the phenology- and sex-dependent Central Place Forager scaling factor.

    Per ODD §2.1, nest-distance penalty is strongest for females during
    ``INCUBATION`` and ``REARING`` and relaxed during ``NON_BREEDING``.
    """
    if not isinstance(sex, Sex):
        raise ValueError(f"sex must be a Sex enum value, got {sex!r}.")
    if not isinstance(breeding_phase, PhenologyPhase):
        raise ValueError(
            f"breeding_phase must be a PhenologyPhase enum value, got {breeding_phase!r}."
        )

    if breeding_phase is PhenologyPhase.NON_BREEDING:
        return 0.5
    if breeding_phase is PhenologyPhase.INCUBATION:
        return 2.0 if sex is Sex.FEMALE else 1.2
    if breeding_phase is PhenologyPhase.REARING:
        return 1.8 if sex is Sex.FEMALE else 1.2
    return 1.0


def compute_cell_utility(
    w_uplift_norm: float,
    apparent_habitat_quality: float,
    memory_value: float,
    experience_years: int,
    dist_to_nest_km: float,
    neighbor_k95_intensity: float,
    sex: Sex,
    breeding_phase: PhenologyPhase,
    w_up: float = DEFAULT_W_UPLIFT,
    w_hunt: float = DEFAULT_W_HUNT,
    w_cpf: float = DEFAULT_W_CPF,
    w_terr: float = DEFAULT_W_TERRITORIAL,
    k_mem: float = DEFAULT_K_MEMORY,
) -> float:
    """Evaluate the local Step-Selection Function utility score ``U(c')``.

    Implements the zero-human 4-term mechanistic utility equation (ODD §2.1):
        ``U(c') = w_up * w_uplift_norm
                  + w_hunt * [(1 - lambda_Exp) * H_apparent + lambda_Exp * M(c')]
                  - w_cpf_eff * d_km(c', p_nest)
                  - w_terr * I_neighbor(c')``
    with ``lambda_Exp = 1 - exp(-k_mem * Exp)``.

    Important:
        ``dist_to_nest_km`` MUST be expressed in **kilometers** (not meters)
        so that the Central Place Forager penalty remains on the same order of
        magnitude as the other terms of ``U(c')``.

    Args:
        w_uplift_norm: Normalized vertical uplift gradient for candidate cell ``c'``.
        apparent_habitat_quality: Immediate foraging attractiveness ``H_apparent(c')``
            combining ``D_CLC`` and seasonal ``KBI`` stability.
        memory_value: Stored cognitive attractiveness ``M(c')`` from spatial memory.
        experience_years: Years of territory tenure ``Exp >= 0``.
        dist_to_nest_km: Distance from candidate cell ``c'`` to active nest in **kilometers**
            (must be ``>= 0``).
        neighbor_k95_intensity: Membership weight ``I_neighbor(c')`` in ``[0.0, 1.0]`` for
            neighboring pairs' ``K95%`` home ranges.
        sex: Individual sex modulating the Central Place Forager constraint.
        breeding_phase: Current phenological phase modulating the CPF weight.
        w_up: Weight of vertical uplift attraction.
        w_hunt: Weight of foraging quality and spatial memory.
        w_cpf: Base weight of Central Place Forager distance penalty (per km).
        w_terr: Weight of territorial exclusion penalty.
        k_mem: Learning rate controlling how quickly ``lambda_Exp`` approaches 1 (``>= 0``).

    Returns:
        Scalar utility score ``U(c')``.

    Raises:
        ValueError: If numeric inputs are non-finite or violate physical domains.
    """
    for value, name in (
        (w_uplift_norm, "w_uplift_norm"),
        (apparent_habitat_quality, "apparent_habitat_quality"),
        (memory_value, "memory_value"),
        (dist_to_nest_km, "dist_to_nest_km"),
        (neighbor_k95_intensity, "neighbor_k95_intensity"),
        (w_up, "w_up"),
        (w_hunt, "w_hunt"),
        (w_cpf, "w_cpf"),
        (w_terr, "w_terr"),
        (k_mem, "k_mem"),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value}.")

    if experience_years < 0:
        raise ValueError(f"experience_years must be >= 0, got {experience_years}.")
    if dist_to_nest_km < 0.0:
        raise ValueError(f"dist_to_nest_km must be >= 0, got {dist_to_nest_km}.")
    if not 0.0 <= neighbor_k95_intensity <= 1.0:
        raise ValueError(
            f"neighbor_k95_intensity must be in [0.0, 1.0], got {neighbor_k95_intensity}."
        )
    if k_mem < 0.0:
        raise ValueError(f"k_mem must be >= 0, got {k_mem}.")

    # Memory weight grows asymptotically toward 1.0 with territory experience.
    lambda_exp = 1.0 - math.exp(-k_mem * experience_years)
    foraging_term = (1.0 - lambda_exp) * apparent_habitat_quality + lambda_exp * memory_value
    effective_w_cpf = w_cpf * _cpf_phase_multiplier(sex, breeding_phase)

    utility = (
        w_up * w_uplift_norm
        + w_hunt * foraging_term
        - effective_w_cpf * dist_to_nest_km
        - w_terr * neighbor_k95_intensity
    )
    return float(utility)


def compute_candidate_utilities(
    w_uplift_ms: np.ndarray,
    prey_detectability: np.ndarray,
    dist_to_nest_m: np.ndarray,
    neighbor_k95_intensity: np.ndarray,
    species_config: SpeciesConfig,
    *,
    memory_values: np.ndarray | None = None,
    experience_years: int = 0,
    sex: Sex = Sex.MALE,
    breeding_phase: PhenologyPhase = PhenologyPhase.NON_BREEDING,
    w_up: float = DEFAULT_W_UPLIFT,
    w_hunt: float = DEFAULT_W_HUNT,
    w_cpf: float = DEFAULT_W_CPF,
    w_terr: float = DEFAULT_W_TERRITORIAL,
    k_mem: float = DEFAULT_K_MEMORY,
) -> np.ndarray:
    """Compute vectorized SSF utility scores ``U(c')`` across ``N`` candidate cells.

    Converts ``dist_to_nest_m`` from meters to **kilometers** (``dist_to_nest_m / 1000.0``)
    and normalizes ``w_uplift_ms`` by ``species_config.kinematics.min_sink_rate_ms``
    so all four zero-human utility components remain well-scaled.

    Args:
        w_uplift_ms: 1D array ``(N,)`` of candidate vertical air velocities in m/s.
        prey_detectability: 1D array ``(N,)`` of candidate ``D_CLC`` values in ``[0, 1]``.
        dist_to_nest_m: 1D array ``(N,)`` of Euclidean distances to the active nest in **meters**.
        neighbor_k95_intensity: 1D array ``(N,)`` of neighboring ``K95%`` weights in ``[0, 1]``.
        species_config: Validated species configuration.
        memory_values: Optional 1D array ``(N,)`` of spatial memory scores ``M(c')``.
            Defaults to zeros when omitted.
        experience_years: Years of territory tenure ``Exp >= 0``.
        sex: Individual sex modulating the Central Place Forager penalty.
        breeding_phase: Current phenological phase modulating the CPF penalty.
        w_up: Weight of normalized vertical uplift attraction.
        w_hunt: Weight of hunting detectability and spatial memory.
        w_cpf: Base weight of Central Place Forager penalty (per kilometer).
        w_terr: Weight of neighboring territory exclusion penalty.
        k_mem: Spatial memory learning rate (``>= 0``).

    Returns:
        1D ``float64`` NumPy array of shape ``(N,)`` containing ``U(c')`` values.

    Raises:
        ValueError: If candidate arrays are empty, not 1D, have mismatched lengths,
            contain non-finite values, or violate physical bounds.
    """
    uplift_arr = np.asarray(w_uplift_ms, dtype=np.float64)
    detect_arr = np.asarray(prey_detectability, dtype=np.float64)
    dist_m_arr = np.asarray(dist_to_nest_m, dtype=np.float64)
    neighbor_arr = np.asarray(neighbor_k95_intensity, dtype=np.float64)

    for arr, name in (
        (uplift_arr, "w_uplift_ms"),
        (detect_arr, "prey_detectability"),
        (dist_m_arr, "dist_to_nest_m"),
        (neighbor_arr, "neighbor_k95_intensity"),
    ):
        if arr.ndim != 1:
            raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
        if arr.size == 0:
            raise ValueError(f"{name} must not be empty.")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values.")

    n_candidates = uplift_arr.size
    if not (detect_arr.size == dist_m_arr.size == neighbor_arr.size == n_candidates):
        raise ValueError(
            "All candidate arrays must have the same length, got "
            f"({uplift_arr.size}, {detect_arr.size}, {dist_m_arr.size}, {neighbor_arr.size})."
        )

    if memory_values is None:
        memory_arr = np.zeros(n_candidates, dtype=np.float64)
    else:
        memory_arr = np.asarray(memory_values, dtype=np.float64)
        if memory_arr.ndim != 1 or memory_arr.size != n_candidates:
            raise ValueError(
                f"memory_values must have shape ({n_candidates},), got {memory_arr.shape}."
            )
        if not np.all(np.isfinite(memory_arr)):
            raise ValueError("memory_values contains non-finite values.")

    if np.any(dist_m_arr < 0.0):
        raise ValueError("dist_to_nest_m must contain only non-negative distances.")
    if np.any((detect_arr < 0.0) | (detect_arr > 1.0)):
        raise ValueError("prey_detectability must lie within [0.0, 1.0].")
    if np.any((neighbor_arr < 0.0) | (neighbor_arr > 1.0)):
        raise ValueError("neighbor_k95_intensity must lie within [0.0, 1.0].")
    if experience_years < 0:
        raise ValueError(f"experience_years must be >= 0, got {experience_years}.")
    if k_mem < 0.0 or not math.isfinite(k_mem):
        raise ValueError(f"k_mem must be finite and >= 0, got {k_mem}.")

    # Normalize vertical uplift by minimal gliding sink rate to keep dimensionless scaling.
    w_uplift_norm = uplift_arr / species_config.kinematics.min_sink_rate_ms

    # CRITICAL UNIT CONVERSION: express nest distance in kilometers before scoring U(c').
    dist_to_nest_km = dist_m_arr / METERS_PER_KILOMETER

    lambda_exp = 1.0 - math.exp(-k_mem * experience_years)
    foraging_term = (1.0 - lambda_exp) * detect_arr + lambda_exp * memory_arr
    effective_w_cpf = w_cpf * _cpf_phase_multiplier(sex, breeding_phase)

    utilities = (
        w_up * w_uplift_norm
        + w_hunt * foraging_term
        - effective_w_cpf * dist_to_nest_km
        - w_terr * neighbor_arr
    )
    return utilities.astype(np.float64, copy=False)


def compute_softmax_probabilities(utilities: np.ndarray) -> np.ndarray:
    """Compute numerically stable Softmax selection probabilities ``P(c' | c)``.

    Subtracts ``np.max(utilities)`` before exponentiation so the largest shifted
    exponent is ``0.0``, guaranteeing ``exp(0) = 1`` and preventing floating-point
    overflow, underflow, or ``NaN`` even for extreme utility magnitudes.

    Args:
        utilities: 1D array of shape ``(N,)`` containing finite scalar utility scores.

    Returns:
        1D ``float64`` NumPy array of shape ``(N,)`` with probabilities in
        ``[0.0, 1.0]`` summing to ``1.0``.

    Raises:
        ValueError: If ``utilities`` is not 1D, is empty, or contains ``NaN``/``inf``.
    """
    scores = np.asarray(utilities, dtype=np.float64)
    if scores.ndim != 1:
        raise ValueError(f"utilities must be a 1D array, got shape {scores.shape}.")
    if scores.size == 0:
        raise ValueError("utilities must not be empty.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("utilities contains non-finite values.")

    # Log-sum-exp shift for strict numerical stability.
    shifted_scores = scores - np.max(scores)
    exp_scores = np.exp(shifted_scores)
    probabilities = exp_scores / np.sum(exp_scores)
    return probabilities.astype(np.float64, copy=False)


def select_next_cell(
    candidate_coords: np.ndarray,
    utilities: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Sample a candidate cell index using a numerically stable Softmax kernel.

    Args:
        candidate_coords: Array of shape ``(N, 2)`` or ``(N, 3)`` of reachable cells
            within ``d(c, c') <= v_cruise * dt``.
        utilities: 1D array of shape ``(N,)`` containing ``U(c')`` values.
        rng: Centralized reproducible NumPy Generator (PCG64).

    Returns:
        Selected candidate index in ``[0, N - 1]``.

    Raises:
        ValueError: If ``candidate_coords`` is empty or not shape ``(N, 2)``/``(N, 3)``,
            or if ``utilities`` does not match ``N`` or contains non-finite values.
    """
    coords = np.asarray(candidate_coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] not in (2, 3):
        raise ValueError(
            f"candidate_coords must have shape (N, 2) or (N, 3), got {coords.shape}."
        )
    if coords.shape[0] == 0:
        raise ValueError("candidate_coords must not be empty.")
    if not np.all(np.isfinite(coords)):
        raise ValueError("candidate_coords contains non-finite values.")

    scores = np.asarray(utilities, dtype=np.float64)
    if scores.ndim != 1 or scores.shape[0] != coords.shape[0]:
        raise ValueError(
            f"utilities must have shape ({coords.shape[0]},), got {scores.shape}."
        )

    probabilities = compute_softmax_probabilities(scores)
    return int(rng.choice(coords.shape[0], p=probabilities))


def update_spatial_memory(
    spatial_memory: dict[tuple[int, int], float],
    cell_index: tuple[int, int],
    observed_reward: float,
    learning_rate: float,
) -> float:
    """Update cognitive map attractiveness ``M(i, j)`` after visiting a cell.

    Applies an exponential moving average:
        ``M_new = (1 - lr) * M_old + lr * observed_reward``

    Args:
        spatial_memory: Mutable mapping from grid cell ``(i, j)`` to memory score.
        cell_index: Visited grid cell coordinates ``(i, j)``.
        observed_reward: Combined foraging success and uplift reward signal.
        learning_rate: Exponential moving average update weight in ``(0.0, 1.0]``.

    Returns:
        Updated memory value for ``cell_index``.

    Raises:
        ValueError: If ``observed_reward`` is non-finite or ``learning_rate`` is
            not in ``(0.0, 1.0]``.
    """
    if not math.isfinite(observed_reward):
        raise ValueError(f"observed_reward must be finite, got {observed_reward}.")
    if not math.isfinite(learning_rate) or not 0.0 < learning_rate <= 1.0:
        raise ValueError(f"learning_rate must be in (0.0, 1.0], got {learning_rate}.")

    previous_value = spatial_memory.get(cell_index, 0.0)
    updated_value = float((1.0 - learning_rate) * previous_value + learning_rate * observed_reward)
    spatial_memory[cell_index] = updated_value
    return updated_value
