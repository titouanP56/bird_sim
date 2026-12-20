"""Pure foraging and hunting attack success submodels (v1 baseline & v2 GLMM).

All stochastic draws rely strictly on the injected ``numpy.random.Generator``
(never Python's global ``random`` module) and exclude anthropogenic variables.
"""

from __future__ import annotations

import math

import numpy as np

from bonelli_ibm.core.config import SpeciesConfig
from bonelli_ibm.core.types import OpennessClass, PreyEncounter, PreyPosition

_MIN_PREY_GROUP_SIZE: int = 1
_MAX_PREY_GROUP_SIZE: int = 50


def compute_attack_success_probability(
    group_size: int,
    openness_class: OpennessClass,
    prey_position: PreyPosition,
    is_surprise: bool,
    species_config: SpeciesConfig,
) -> float:
    """Compute hunting attack capture probability ``P_succ`` in ``[0.0, 1.0]``.

    In **v1** (``species_config.features.use_glmm_attack == False``), returns
    the empirical baseline probability ``baseline_attack_success_prob`` (0.282).

    In **v2** (``species_config.features.use_glmm_attack == True``), explicitly
    raises ``NotImplementedError`` until the Martínez et al. (2014) GLMM is
    activated in v2.

    Args:
        group_size: Prey group size ``G`` in ``[1, 50]``.
        openness_class: Local 20 m habitat openness (``OpennessClass.OPEN`` or ``CLOSED``).
        prey_position: Initial prey position (``PreyPosition.SOIL`` or ``AIR``).
        is_surprise: True if launched by surprise using relief masking or a perch.
        species_config: Validated species configuration.

    Returns:
        Capture probability ``P_succ`` in ``[0.0, 1.0]``.

    Raises:
        NotImplementedError: If ``species_config.features.use_glmm_attack`` is True.
        ValueError: If ``group_size`` is outside ``[1, 50]`` or enum arguments are invalid.
    """
    if species_config.features.use_glmm_attack:
        raise NotImplementedError("GLMM attack model is scheduled for v2")

    if not isinstance(group_size, int) or isinstance(group_size, bool):
        raise ValueError(f"group_size must be an integer, got {group_size!r}.")
    if not _MIN_PREY_GROUP_SIZE <= group_size <= _MAX_PREY_GROUP_SIZE:
        raise ValueError(
            f"group_size must be in [{_MIN_PREY_GROUP_SIZE}, {_MAX_PREY_GROUP_SIZE}], "
            f"got {group_size}."
        )
    if not isinstance(openness_class, OpennessClass):
        raise ValueError(f"openness_class must be an OpennessClass, got {openness_class!r}.")
    if not isinstance(prey_position, PreyPosition):
        raise ValueError(f"prey_position must be a PreyPosition, got {prey_position!r}.")

    del is_surprise  # Unused in v1 fixed-probability baseline; consumed by v2 GLMM.
    return float(species_config.foraging.baseline_attack_success_prob)


def resolve_hunting_attack(
    encounter: PreyEncounter,
    openness_class: OpennessClass,
    is_surprise: bool,
    species_config: SpeciesConfig,
    rng: np.random.Generator,
) -> tuple[bool, float]:
    """Perform a Bernoulli draw for a hunting attack and return captured biomass.

    In **v1** (``use_glmm_attack == False``), draws capture success from a
    Bernoulli trial with probability ``baseline_attack_success_prob`` using the
    injected ``rng``.

    Args:
        encounter: Detected ``PreyEncounter`` event (wild prey only).
        openness_class: Local 20 m habitat openness around the prey.
        is_surprise: True if the attack is conducted by surprise.
        species_config: Validated species configuration.
        rng: Centralized reproducible NumPy Generator (PCG64).

    Returns:
        Tuple ``(succeeded, captured_mass_g)`` where ``captured_mass_g`` equals
        ``encounter.mass_g`` on capture success and ``0.0`` upon failure or when
        no prey was detected.

    Raises:
        NotImplementedError: If ``species_config.features.use_glmm_attack`` is True.
        ValueError: If ``encounter.mass_g`` is negative/non-finite or if a
            detected encounter is missing valid ``position`` or positive mass.
    """
    if species_config.features.use_glmm_attack:
        raise NotImplementedError("GLMM attack model is scheduled for v2")

    if not math.isfinite(encounter.mass_g) or encounter.mass_g < 0.0:
        raise ValueError(f"encounter.mass_g must be finite and >= 0, got {encounter.mass_g}.")

    if not encounter.detected:
        return False, 0.0

    if encounter.mass_g <= 0.0:
        raise ValueError(
            f"Detected encounter must have strictly positive mass_g, got {encounter.mass_g}."
        )
    if encounter.position is None:
        raise ValueError("Detected encounter must define a non-None prey position.")

    success_prob = compute_attack_success_probability(
        group_size=encounter.group_size,
        openness_class=openness_class,
        prey_position=encounter.position,
        is_surprise=is_surprise,
        species_config=species_config,
    )

    # Pure Bernoulli draw via injected PCG64 generator (never global random).
    succeeded = bool(rng.random() < success_prob)
    captured_mass_g = float(encounter.mass_g) if succeeded else 0.0
    return succeeded, captured_mass_g
