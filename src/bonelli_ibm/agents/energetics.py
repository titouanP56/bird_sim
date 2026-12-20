"""Pure biophysical functions for flight energetics, digestion, and breeding fitness.

All functions in this module are pure (side-effect free) and strictly adhere to
the zero-human hypothesis (biophysical and meteorological variables only).
"""

from __future__ import annotations

import math

from bonelli_ibm.core.config import SpeciesConfig
from bonelli_ibm.core.types import FlightMode, Sex

SECONDS_PER_DAY: float = 86_400.0
DEFAULT_GAMMA_RAIN_PER_MM: float = 0.05
DEFAULT_GAMMA_WIND_OUT_OF_BAND: float = 0.15

# Logistic demography baselines and recruitment betas (ODD §1.4)
_LOGIT_BREED_BASE: float = math.log(0.95 / 0.05)  # Baseline p_breed = 0.95 (experienced pair)
_BETA_BREED_NEW_MALE: float = -1.13
_BETA_BREED_NEW_FEMALE: float = -1.98
_BETA_BREED_BOTH_NEW: float = -3.03

_LOGIT_HATCH_BASE: float = math.log(0.88 / 0.12)  # Experienced pair hatching baseline
_BETA_HATCH_NEW_MALE: float = -1.62
_BETA_HATCH_NEW_FEMALE: float = -0.98

_LOGIT_FLEDGE_BASE: float = math.log(0.92 / 0.08)  # Experienced pair fledging baseline
_BETA_FLEDGE_NEW_FEMALE: float = -1.29
_BETA_FLEDGE_TEMP_MAX: float = -0.48
_REARING_TMAX_REF_C: float = 28.5  # June reference T_max in Alpilles (°C)


def _require_finite(value: float, name: str) -> None:
    """Raise ValueError if a scalar physical quantity is NaN or infinite."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}.")


def _sigmoid(logit_value: float) -> float:
    """Evaluate the numerically stable logistic sigmoid in ``[0.0, 1.0]``."""
    if logit_value >= 0.0:
        exp_neg = math.exp(-logit_value)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(logit_value)
    return exp_pos / (1.0 + exp_pos)


def compute_flapping_fraction(
    w_uplift_ms: float,
    wind_speed_ms: float,
    rainfall_mm: float,
    species_config: SpeciesConfig,
    gamma_rain: float = DEFAULT_GAMMA_RAIN_PER_MM,
    gamma_wind: float = DEFAULT_GAMMA_WIND_OUT_OF_BAND,
) -> float:
    """Compute the fraction of flight spent flapping ``alpha_flap`` in ``[0.0, 1.0]``.

    Implements ODD §1.1:
        ``alpha_flap = clip(1 - w_uplift / w_sink_min
                            + gamma_rain * rainfall_mm
                            + gamma_wind * I(wind_speed not in optimal_band),
                            0.0, 1.0)``

    When vertical uplift equals or exceeds the species minimum sink rate under
    dry optimal-wind conditions, the raptor can soar continuously (``alpha_flap = 0``).
    Rainfall and winds outside the optimal band increase the flapping requirement.

    Args:
        w_uplift_ms: Total vertical air velocity ``w_uplift`` in m/s (may be negative).
        wind_speed_ms: Local horizontal wind speed ``W_t`` in m/s (must be ``>= 0``).
        rainfall_mm: Local hourly rainfall ``Rain_t`` in mm (must be ``>= 0``).
        species_config: Validated species configuration providing ``min_sink_rate_ms``
            and ``wind_speed_optimal_band_ms``.
        gamma_rain: Sensitivity coefficient for rainfall flapping penalty (1/mm, ``>= 0``).
        gamma_wind: Penalty added when wind speed lies outside the optimal band (``>= 0``).

    Returns:
        Flapping flight fraction ``alpha_flap`` strictly bounded to ``[0.0, 1.0]``.

    Raises:
        ValueError: If any input is non-finite or if ``wind_speed_ms``, ``rainfall_mm``,
            ``gamma_rain``, or ``gamma_wind`` is negative.
    """
    _require_finite(w_uplift_ms, "w_uplift_ms")
    _require_finite(wind_speed_ms, "wind_speed_ms")
    _require_finite(rainfall_mm, "rainfall_mm")
    _require_finite(gamma_rain, "gamma_rain")
    _require_finite(gamma_wind, "gamma_wind")

    if wind_speed_ms < 0.0:
        raise ValueError(f"wind_speed_ms must be >= 0, got {wind_speed_ms}.")
    if rainfall_mm < 0.0:
        raise ValueError(f"rainfall_mm must be >= 0, got {rainfall_mm}.")
    if gamma_rain < 0.0:
        raise ValueError(f"gamma_rain must be >= 0, got {gamma_rain}.")
    if gamma_wind < 0.0:
        raise ValueError(f"gamma_wind must be >= 0, got {gamma_wind}.")

    min_sink_rate_ms = species_config.kinematics.min_sink_rate_ms
    wind_band_low_ms, wind_band_high_ms = species_config.kinematics.wind_speed_optimal_band_ms

    # Deficit of aerodynamic lift relative to minimal gliding sink rate.
    lift_deficit = 1.0 - (w_uplift_ms / min_sink_rate_ms)
    wind_out_of_band = (
        1.0 if (wind_speed_ms < wind_band_low_ms or wind_speed_ms > wind_band_high_ms) else 0.0
    )
    raw_alpha = lift_deficit + gamma_rain * rainfall_mm + gamma_wind * wind_out_of_band

    # Strict clipping to [0.0, 1.0] even under extreme updrafts or downdrafts.
    return float(min(max(raw_alpha, 0.0), 1.0))


def compute_energy_expenditure(
    sex: Sex,
    flight_mode: FlightMode,
    species_config: SpeciesConfig,
    dt_s: float = 300.0,
    alpha_flap: float | None = None,
    temp_c: float = 20.0,
) -> float:
    """Compute instantaneous energy expenditure ``Delta E_out`` (kJ) over ``dt_s``.

    Implements ODD §1.1 using sex-specific basal metabolic rate (BMR) scaled to
    ``dt_s / 86400`` and locomotion multipliers from ``species_config.energetics``.
    When ``flight_mode`` is ``SOARING_GLIDING`` or ``FLAPPING`` and ``alpha_flap``
    is provided, the energetic multiplier smoothly blends soaring and flapping
    costs: ``(1 - alpha_flap) * c_soar + alpha_flap * c_flap``.

    Args:
        sex: Individual sex (``Sex.MALE`` or ``Sex.FEMALE``), selecting the
            corresponding BMR (reversed sexual dimorphism).
        flight_mode: Active locomotion mode (``NONE``, ``PERCHED``,
            ``SOARING_GLIDING``, or ``FLAPPING``).
        species_config: Validated species configuration.
        dt_s: Time step duration in seconds (default ``300.0`` s, must be ``> 0``).
        alpha_flap: Optional continuous flapping fraction in ``[0.0, 1.0]`` for
            blended flight steps. If ``None``, ``SOARING_GLIDING`` uses ``0.0``
            and ``FLAPPING`` uses ``1.0``.
        temp_c: Ambient air temperature in degrees Celsius (kept for v2
            thermoregulation extension; v1 assumes ``E_thermo = 0.0`` kJ).

    Returns:
        Energy expended over ``dt_s`` in kJ (strictly positive).

    Raises:
        ValueError: If ``dt_s <= 0``, ``temp_c`` is non-finite, ``alpha_flap`` is
            outside ``[0.0, 1.0]``, or ``sex`` / ``flight_mode`` is unrecognized.
    """
    _require_finite(dt_s, "dt_s")
    _require_finite(temp_c, "temp_c")
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be strictly positive, got {dt_s}.")

    if alpha_flap is not None:
        _require_finite(alpha_flap, "alpha_flap")
        if not 0.0 <= alpha_flap <= 1.0:
            raise ValueError(f"alpha_flap must be in [0.0, 1.0], got {alpha_flap}.")

    energetics = species_config.energetics
    if sex is Sex.MALE:
        bmr_kj_day = energetics.bmr_male_kj_day
    elif sex is Sex.FEMALE:
        bmr_kj_day = energetics.bmr_female_kj_day
    else:
        raise ValueError(f"Unsupported sex value: {sex!r}.")

    if flight_mode is FlightMode.NONE:
        # Basal nocturnal roosting metabolism (1.0 x BMR).
        activity_multiplier = 1.0
    elif flight_mode is FlightMode.PERCHED:
        activity_multiplier = energetics.cost_perched_mult_bmr
    elif flight_mode is FlightMode.SOARING_GLIDING:
        effective_alpha = 0.0 if alpha_flap is None else alpha_flap
        activity_multiplier = (
            (1.0 - effective_alpha) * energetics.cost_soaring_mult_bmr
            + effective_alpha * energetics.cost_flapping_mult_bmr
        )
    elif flight_mode is FlightMode.FLAPPING:
        effective_alpha = 1.0 if alpha_flap is None else alpha_flap
        activity_multiplier = (
            (1.0 - effective_alpha) * energetics.cost_soaring_mult_bmr
            + effective_alpha * energetics.cost_flapping_mult_bmr
        )
    else:
        raise ValueError(f"Unsupported flight_mode value: {flight_mode!r}.")

    # Convert daily BMR (kJ/day) to the behavioral timestep duration dt_s (s).
    step_fraction_of_day = dt_s / SECONDS_PER_DAY
    # v1 baseline: thermoregulation cost E_thermo(T_t) is set to 0.0 kJ.
    thermoregulation_kj = 0.0
    return float(bmr_kj_day * step_fraction_of_day * activity_multiplier + thermoregulation_kj)


def compute_digestive_assimilation(
    crop_mass_g: float,
    dt_s: float,
    species_config: SpeciesConfig,
) -> tuple[float, float]:
    """Compute remaining crop mass and assimilated energy ``Delta E_in`` (kJ) over ``dt_s``.

    Implements ODD §1.3:
        ``Delta m_dig = min(C, r_dig * dt)``
        ``C_new = max(0.0, C - Delta m_dig)``
        ``Delta E_in = Delta m_dig * epsilon_assim * e_prey``

    Args:
        crop_mass_g: Current food mass stored in the crop ``C_t`` in grams (``>= 0``).
        dt_s: Time step duration in seconds (must be ``> 0``).
        species_config: Validated species configuration providing ``digestive_rate_g_s``,
            ``assimilation_efficiency``, and ``energy_density_prey_kj_g``.

    Returns:
        Tuple ``(remaining_crop_mass_g, assimilated_energy_kj)`` where
        ``remaining_crop_mass_g >= 0.0`` and ``assimilated_energy_kj >= 0.0``.

    Raises:
        ValueError: If ``crop_mass_g < 0``, ``dt_s <= 0``, or either input is non-finite.
    """
    _require_finite(crop_mass_g, "crop_mass_g")
    _require_finite(dt_s, "dt_s")
    if crop_mass_g < 0.0:
        raise ValueError(f"crop_mass_g must be >= 0, got {crop_mass_g}.")
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be strictly positive, got {dt_s}.")

    energetics = species_config.energetics
    max_digestible_mass_g = energetics.digestive_rate_g_s * dt_s
    digested_mass_g = min(crop_mass_g, max_digestible_mass_g)
    # Guard against floating-point subtraction drift below zero.
    remaining_crop_mass_g = max(0.0, crop_mass_g - digested_mass_g)
    assimilated_energy_kj = (
        digested_mass_g * energetics.assimilation_efficiency * energetics.energy_density_prey_kj_g
    )
    return float(remaining_crop_mass_g), float(assimilated_energy_kj)


def compute_breeding_probabilities(
    is_new_male: bool,
    is_new_female: bool,
    rearing_temp_max_c: float,
) -> tuple[float, float, float]:
    """Compute annual breeding, hatching, and fledging probabilities (ODD §1.4).

    Captures territory recruitment penalties (new male, new female, or both) and
    thermal heat stress on nestlings during rearing (``beta_Tmax = -0.48``).

    Args:
        is_new_male: True if the territorial male is newly recruited (``Exp == 0``).
        is_new_female: True if the territorial female is newly recruited (``Exp == 0``).
        rearing_temp_max_c: Mean/peak maximum air temperature during rearing (°C).

    Returns:
        Tuple ``(p_breed, p_hatch, p_fledge)`` with each probability in ``[0.0, 1.0]``.

    Raises:
        ValueError: If ``rearing_temp_max_c`` is not finite.
    """
    _require_finite(rearing_temp_max_c, "rearing_temp_max_c")

    if is_new_male and is_new_female:
        breed_logit = _LOGIT_BREED_BASE + _BETA_BREED_BOTH_NEW
    elif is_new_male:
        breed_logit = _LOGIT_BREED_BASE + _BETA_BREED_NEW_MALE
    elif is_new_female:
        breed_logit = _LOGIT_BREED_BASE + _BETA_BREED_NEW_FEMALE
    else:
        breed_logit = _LOGIT_BREED_BASE

    hatch_logit = (
        _LOGIT_HATCH_BASE
        + (_BETA_HATCH_NEW_MALE if is_new_male else 0.0)
        + (_BETA_HATCH_NEW_FEMALE if is_new_female else 0.0)
    )

    # Apply heat stress penalty when rearing T_max exceeds reference Mediterranean June T_max.
    excess_temp_c = max(0.0, rearing_temp_max_c - _REARING_TMAX_REF_C)
    fledge_logit = (
        _LOGIT_FLEDGE_BASE
        + (_BETA_FLEDGE_NEW_FEMALE if is_new_female else 0.0)
        + _BETA_FLEDGE_TEMP_MAX * excess_temp_c
    )

    return _sigmoid(breed_logit), _sigmoid(hatch_logit), _sigmoid(fledge_logit)
