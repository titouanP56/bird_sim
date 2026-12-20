"""Synthetic GIS-free environment for rapid MVP testing and unit tests (ADR-03).

Implements ``EnvironmentInterface`` over a controlled 20 km x 20 km metric
landscape under the strict zero-human hypothesis (no anthropogenic disturbance,
no electrical infrastructure, no game-release restocking).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from bonelli_ibm.core.config import EnvironmentConfig, PreyGuildConfig

_MONTH_KEYS: tuple[str, ...] = (
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "oct",
    "nov",
    "dec",
)
_MONTH_START_DAYS: tuple[int, ...] = (1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335)


class MockEnvironment:
    """Lightweight synthetic environment implementing ``EnvironmentInterface``.

    Spatial layout (20 km x 20 km metric domain, ``x, y in [0, 20_000]`` m):
      - East-West limestone ridge/cliff centered along ``y = 9_900`` m with a
        steep north-facing escarpment passing through ``(10_000, 10_000)`` at
        250 m elevation, generating strong orographic uplift under N-NW winds.
      - Central natural nest site at ``(10_000.0, 10_000.0, 250.0)``.
      - Open hunting zones (``D_CLC >= 0.5``, ``0% <= shrub_cover_20m < 70%``,
        ``perch_availability > 0``): rocky ridge, dry grassland, garrigue, and
        extensive agrosystems.
      - Closed forest zone (``x <= 10_000`` and ``y >= 14_000``):
        ``D_CLC == 0.0``, ``shrub_cover_20m >= 70%``, zero prey detection.
      - Neighboring territory K95% overlap mask along the eastern border
        (``x > 16_000`` m).
    """

    DOMAIN_SIZE_M: float = 20_000.0
    RIDGE_PEAK_Y_M: float = 9_900.0
    RIDGE_BASE_ELEVATION_M: float = 80.0
    RIDGE_HEIGHT_M: float = 250.0
    RIDGE_SIGMA_Y_M: float = 161.0235
    OROGRAPHIC_DECAY_SCALE_M: float = 300.0
    PEAK_THERMAL_VELOCITY_MS: float = 1.5
    NEIGHBOR_BORDER_START_X_M: float = 16_000.0
    NEIGHBOR_BORDER_FULL_X_M: float = 18_000.0

    def __init__(
        self,
        env_config: EnvironmentConfig,
        rng: np.random.Generator,
        *,
        start_julian_day: int = 1,
        base_prey_density: float = 0.25,
        wind_speed_override: float | None = None,
        wind_dir_deg_override: float | None = None,
        rainfall_override: float | None = None,
        temp_offset_c: float = 0.0,
    ) -> None:
        """Initialize the synthetic environment from validated configuration.

        Args:
            env_config: Validated environment configuration.
            rng: Centralized reproducible NumPy Generator (PCG64).
            start_julian_day: Initial Julian day of year in ``[1, 365]``.
            base_prey_density: Baseline Poisson encounter rate per step at ``D_CLC = 1.0``.
            wind_speed_override: Optional constant wind speed override in m/s (e.g. Mistral).
            wind_dir_deg_override: Optional constant meteorological wind direction in deg [0, 360).
            rainfall_override: Optional constant hourly rainfall override in mm.
            temp_offset_c: Optional additive temperature offset in degrees Celsius.
        """
        if not 1 <= start_julian_day <= 365:
            raise ValueError(f"start_julian_day must be in [1, 365], got {start_julian_day}.")
        if base_prey_density < 0.0:
            raise ValueError(f"base_prey_density must be >= 0, got {base_prey_density}.")
        if wind_speed_override is not None and wind_speed_override < 0.0:
            raise ValueError(f"wind_speed_override must be >= 0, got {wind_speed_override}.")
        if rainfall_override is not None and rainfall_override < 0.0:
            raise ValueError(f"rainfall_override must be >= 0, got {rainfall_override}.")

        self.env_config = env_config
        self.rng = rng
        self.start_julian_day = start_julian_day
        self.base_prey_density = base_prey_density

        self._wind_speed_override = wind_speed_override
        self._wind_dir_deg_override = wind_dir_deg_override
        self._rainfall_override = rainfall_override
        self._temp_offset_c = temp_offset_c

        self._current_julian_day: int = start_julian_day
        self._current_hour: int = 12
        self._current_kbi: float = 450.0
        self._nest_sites: list[tuple[float, float, float]] = []
        self._prey_guilds: list[tuple[str, PreyGuildConfig]] = []

        self.initialize()

    def initialize(self) -> None:
        """Prepare synthetic spatial topology, default nest sites, and wild prey guilds."""
        self._nest_sites = [
            (10_000.0, 10_000.0, 250.0),
            (10_400.0, 10_000.0, 250.0),
        ]
        guilds = self.env_config.prey_guilds
        self._prey_guilds = [
            ("oryctolagus_cuniculus", guilds.oryctolagus_cuniculus),
            ("alectoris_rufa", guilds.alectoris_rufa),
            ("timon_lepidus", guilds.timon_lepidus),
            ("secondary_avifauna", guilds.secondary_avifauna),
        ]
        self.step_daily(self.start_julian_day)

    def set_weather_override(
        self,
        *,
        wind_speed: float | None = None,
        wind_dir_deg: float | None = None,
        rainfall: float | None = None,
        temp_offset_c: float | None = None,
    ) -> None:
        """Force specific meteorological conditions for deterministic scenario testing.

        Passing ``None`` for a parameter leaves its current override unchanged.
        Use ``clear_weather_override()`` to revert to climatological defaults.
        """
        if wind_speed is not None:
            if wind_speed < 0.0:
                raise ValueError(f"wind_speed must be >= 0, got {wind_speed}.")
            self._wind_speed_override = float(wind_speed)
        if wind_dir_deg is not None:
            self._wind_dir_deg_override = float(wind_dir_deg) % 360.0
        if rainfall is not None:
            if rainfall < 0.0:
                raise ValueError(f"rainfall must be >= 0, got {rainfall}.")
            self._rainfall_override = float(rainfall)
        if temp_offset_c is not None:
            self._temp_offset_c = float(temp_offset_c)

    def clear_weather_override(self) -> None:
        """Reset all weather overrides back to baseline synthetic climatology."""
        self._wind_speed_override = None
        self._wind_dir_deg_override = None
        self._rainfall_override = None
        self._temp_offset_c = 0.0

    def step_daily(self, julian_day: int) -> None:
        """Update synthetic solar ephemeris and seasonal KBI for ``julian_day``.

        Args:
            julian_day: Day of year in ``[1, 365]``.
        """
        if not 1 <= julian_day <= 365:
            raise ValueError(f"julian_day must be in [1, 365], got {julian_day}.")
        self._current_julian_day = julian_day
        kbi_ranges = self.env_config.prey_guilds.kbi_seasonal_range_g_km
        if 60 <= julian_day < 152:
            low, high = kbi_ranges.breeding_mar
        elif 152 <= julian_day < 244:
            low, high = kbi_ranges.post_fledging_jun
        else:
            low, high = kbi_ranges.non_breeding_nov
        self._current_kbi = 0.5 * (low + high)

    def step_hourly(self, julian_day: int, hour: int) -> None:
        """Update synthetic synoptic hour state for ``julian_day`` and ``hour``.

        Args:
            julian_day: Day of year in ``[1, 365]``.
            hour: Solar hour in ``[0, 23]``.
        """
        if not 1 <= julian_day <= 365:
            raise ValueError(f"julian_day must be in [1, 365], got {julian_day}.")
        if not 0 <= hour <= 23:
            raise ValueError(f"hour must be in [0, 23], got {hour}.")
        if julian_day != self._current_julian_day:
            self.step_daily(julian_day)
        self._current_hour = hour

    def get_weather(self, x: float, y: float, t: float) -> dict[str, float]:
        """Return synthetic local meteorological forcing and ephemeris at (x, y, t).

        Args:
            x: Easting coordinate in meters (EPSG:2154).
            y: Northing coordinate in meters (EPSG:2154).
            t: Simulation time in seconds.

        Returns:
            Dictionary of meteorological and solar ephemeris variables.
        """
        del x, y  # Synoptic weather is spatially uniform across the 20 km x 20 km mock domain.
        julian_day, hour_of_day = self._time_to_calendar(t)
        t_sunrise, t_sunset = self._solar_ephemeris(julian_day)

        month_key = self._julian_day_to_month_key(julian_day)
        _, t_min_base, t_max_base, _, wind_base, wind_dir_base, _ = (
            self.env_config.climatology.monthly_normals[month_key]
        )

        temp_min = float(t_min_base + self._temp_offset_c)
        temp_max = float(t_max_base + self._temp_offset_c)
        # Smooth diurnal cycle: minimum around 03:00, maximum around 15:00.
        diurnal_factor = math.cos(2.0 * math.pi * (hour_of_day - 15.0) / 24.0)
        temp_mean = 0.5 * (temp_min + temp_max) + 0.5 * (temp_max - temp_min) * diurnal_factor

        wind_speed = (
            self._wind_speed_override if self._wind_speed_override is not None else float(wind_base)
        )
        wind_dir_deg = (
            self._wind_dir_deg_override
            if self._wind_dir_deg_override is not None
            else float(wind_dir_base) % 360.0
        )
        rainfall = self._rainfall_override if self._rainfall_override is not None else 0.0

        return {
            "t_sunrise": t_sunrise,
            "t_sunset": t_sunset,
            "julian_day": julian_day,
            "wind_speed": wind_speed,
            "rainfall": rainfall,
            "temp_mean": temp_mean,
            "temp_min": temp_min,
            "temp_max": temp_max,
            "wind_dir_deg": wind_dir_deg,
        }

    def get_aerology(self, x: float, y: float, z: float, t: float) -> float:
        """Return synthetic total vertical uplift ``w_uplift`` (m/s) at (x, y, z, t).

        Combines orographic uplift ``w_oro`` and v1 thermal convection ``w_th``.
        Enforces strict thermal cutoff: ``w_th = 0.0`` when
        ``wind_speed > thermal_cutoff_speed_ms`` (12.87 m/s) or at night.

        Args:
            x: Easting coordinate in meters (EPSG:2154).
            y: Northing coordinate in meters (EPSG:2154).
            z: Altitude above sea level in meters.
            t: Simulation time in seconds.

        Returns:
            Total vertical air velocity ``w_uplift`` in m/s.
        """
        weather = self.get_weather(x, y, t)
        habitat = self.get_cell_habitat(x, y)
        h_agl = max(0.0, z - habitat["elevation"])

        # 1. Orographic uplift w_oro (windward deflection along terrain slope)
        slope_rad = math.radians(habitat["slope"])
        aspect_rad = math.radians(habitat["aspect"])
        wind_dir_rad = math.radians(weather["wind_dir_deg"])
        w_oro_surface = (
            weather["wind_speed"] * math.sin(slope_rad) * math.cos(wind_dir_rad - aspect_rad)
        )
        w_oro = max(0.0, w_oro_surface) * math.exp(-h_agl / self.OROGRAPHIC_DECAY_SCALE_M)

        # 2. Thermal convection w_th (v1 global w* with strict Mistral/night cutoff)
        _, hour_of_day = self._time_to_calendar(t)
        cutoff = self.env_config.climatology.mistral_regime.thermal_cutoff_speed_ms
        is_daytime = weather["t_sunrise"] < hour_of_day < weather["t_sunset"]

        if weather["wind_speed"] > cutoff or not is_daytime or weather["rainfall"] > 0.0:
            w_th = 0.0
        else:
            day_length = weather["t_sunset"] - weather["t_sunrise"]
            solar_phase = math.sin(math.pi * (hour_of_day - weather["t_sunrise"]) / day_length)
            z_i = self.env_config.climatology.mistral_regime.pbl_height_zi_convective_m
            if h_agl >= z_i:
                w_th = 0.0
            else:
                # Allen (2006) trapezoidal convective mixed-layer profile: thermals reach
                # full convective velocity (~1.0-1.5 m/s in sunny calm midday) above the
                # surface layer (~0.06 * z_i ~= 108 m AGL) and taper near the PBL top z_i.
                z_norm = max(0.0, h_agl / z_i)
                if z_norm < 0.06:
                    vertical_profile = 0.35 + 0.65 * (z_norm / 0.06)
                elif z_norm <= 0.80:
                    vertical_profile = 1.0
                else:
                    vertical_profile = (1.0 - z_norm) / 0.20
                w_th = self.PEAK_THERMAL_VELOCITY_MS * solar_phase * vertical_profile

        return float(w_oro + w_th)

    def get_cell_habitat(self, x: float, y: float) -> dict[str, float]:
        """Return synthetic topographic, habitat, and trophic attributes at (x, y).

        Args:
            x: Easting coordinate in meters (EPSG:2154).
            y: Northing coordinate in meters (EPSG:2154).

        Returns:
            Dictionary of local cell habitat attributes.
        """
        elevation, slope, aspect = self._compute_topography(y)

        # Zone 1: East-West rocky ridge / cliff escarpment (open bare rock, 0% shrub cover)
        if 9_600.0 <= y <= 10_400.0:
            prey_detectability = 1.0
            shrub_cover_20m = 0.0
            perch_availability = 25.0
        # Zone 2: Closed forest block (NW quadrant: pinède / chênaie dense)
        elif x <= 10_000.0 and y >= 14_000.0:
            prey_detectability = 0.0
            shrub_cover_20m = 85.0
            perch_availability = 20.0
        # Zone 3: Dry grassland (southern piedmont)
        elif y < 6_000.0:
            prey_detectability = 1.0
            shrub_cover_20m = 12.0
            perch_availability = 0.5
        # Zone 4: Extensive agrosystems (west-central plain)
        elif x <= 10_000.0 and 10_400.0 < y < 14_000.0:
            prey_detectability = 0.5
            shrub_cover_20m = 30.0
            perch_availability = 8.0
        # Zone 5: Open garrigue (mid-south and NE quadrant)
        else:
            prey_detectability = 0.75
            shrub_cover_20m = 45.0
            perch_availability = 4.0

        return {
            "elevation": elevation,
            "slope": slope,
            "aspect": aspect,
            "prey_detectability": prey_detectability,
            "shrub_cover_20m": shrub_cover_20m,
            "perch_availability": perch_availability,
            "kbi_biomass": self._current_kbi,
        }

    def sample_prey_encounter(self, x: float, y: float, t: float) -> dict[str, Any]:
        """Draw a synthetic wild-prey encounter event at (x, y, t).

        Uses an inhomogeneous Poisson process driven by local ``D_CLC`` and
        ``base_prey_density``, strictly drawing from the injected ``self.rng``.
        Always returns ``detected=False`` on closed habitats (``D_CLC == 0``).

        Args:
            x: Easting coordinate in meters (EPSG:2154).
            y: Northing coordinate in meters (EPSG:2154).
            t: Simulation time in seconds.

        Returns:
            Dictionary describing whether a prey group was detected and its attributes.
        """
        habitat = self.get_cell_habitat(x, y)
        d_clc = habitat["prey_detectability"]
        if d_clc <= 0.0 or self.base_prey_density <= 0.0:
            return {
                "detected": False,
                "species": None,
                "mass": 0.0,
                "group_size": 0,
                "position": None,
            }

        rate = self.base_prey_density * d_clc
        n_encounters = int(self.rng.poisson(rate))
        if n_encounters <= 0:
            return {
                "detected": False,
                "species": None,
                "mass": 0.0,
                "group_size": 0,
                "position": None,
            }

        julian_day, _ = self._time_to_calendar(t)
        species_name, guild = self._draw_wild_prey_guild(julian_day)
        return {
            "detected": True,
            "species": species_name,
            "mass": float(guild.mean_body_mass_g),
            "group_size": int(guild.group_size_G),
            "position": str(guild.initial_position),
        }

    def get_territorial_context(
        self, x: float, y: float, territory_id: int
    ) -> dict[str, Any]:
        """Return synthetic natural nest sites and neighboring K95% mask.

        Args:
            x: Easting coordinate in meters (EPSG:2154).
            y: Northing coordinate in meters (EPSG:2154).
            territory_id: Territory identifier of the querying agent.

        Returns:
            Dictionary with keys ``nest_sites`` and ``neighbor_k95_mask``.
        """
        del y
        neighbor_id = 2 if territory_id != 2 else 1
        neighbor_k95_mask: dict[int, float] = {}
        if x > self.NEIGHBOR_BORDER_START_X_M:
            span = self.NEIGHBOR_BORDER_FULL_X_M - self.NEIGHBOR_BORDER_START_X_M
            weight = float(np.clip((x - self.NEIGHBOR_BORDER_START_X_M) / span, 0.0, 1.0))
            if weight > 0.0:
                neighbor_k95_mask[neighbor_id] = weight

        return {
            "nest_sites": list(self._nest_sites),
            "neighbor_k95_mask": neighbor_k95_mask,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_topography(self, y: float) -> tuple[float, float, float]:
        """Compute synthetic elevation (m), slope (deg), and aspect (deg) for the E-W ridge."""
        dy = y - self.RIDGE_PEAK_Y_M
        sigma_sq = self.RIDGE_SIGMA_Y_M**2
        gauss = math.exp(-(dy * dy) / sigma_sq)
        elevation = self.RIDGE_BASE_ELEVATION_M + self.RIDGE_HEIGHT_M * gauss

        # Analytical derivative dz/dy of the E-W ridge (dz/dx = 0)
        dz_dy = -2.0 * (dy / sigma_sq) * (self.RIDGE_HEIGHT_M * gauss)
        slope_deg = math.degrees(math.atan(abs(dz_dy)))
        if abs(dz_dy) < 1e-6:
            aspect_deg = 0.0
        elif dz_dy < 0.0:
            # Elevation decreases going north -> north-facing slope
            aspect_deg = 0.0
        else:
            # Elevation increases going north -> south-facing slope
            aspect_deg = 180.0

        return float(elevation), float(slope_deg), float(aspect_deg)

    def _time_to_calendar(self, t: float) -> tuple[int, float]:
        """Convert simulation timestamp ``t`` (s) into ``(julian_day, hour_of_day)``."""
        day_offset = int(math.floor(t / 86_400.0))
        julian_day = ((self.start_julian_day - 1 + day_offset) % 365) + 1
        hour_of_day = (t % 86_400.0) / 3_600.0
        return julian_day, hour_of_day

    @staticmethod
    def _solar_ephemeris(julian_day: int) -> tuple[float, float]:
        """Compute smooth seasonal sunrise/sunset times in decimal hours for ~43.7 deg N."""
        day_length = 12.2 + 3.2 * math.sin(2.0 * math.pi * (julian_day - 80) / 365.0)
        t_sunrise = 12.0 - 0.5 * day_length
        t_sunset = 12.0 + 0.5 * day_length
        return float(t_sunrise), float(t_sunset)

    @staticmethod
    def _julian_day_to_month_key(julian_day: int) -> str:
        """Map a Julian day in ``[1, 365]`` to its 3-letter month key."""
        month_idx = 0
        for idx, start_day in enumerate(_MONTH_START_DAYS):
            if julian_day >= start_day:
                month_idx = idx
            else:
                break
        return _MONTH_KEYS[month_idx]

    def _draw_wild_prey_guild(self, julian_day: int) -> tuple[str, PreyGuildConfig]:
        """Select one active wild prey guild weighted by spatial density via ``self.rng``."""
        weights = np.empty(len(self._prey_guilds), dtype=np.float64)
        for idx, (_, guild) in enumerate(self._prey_guilds):
            if self._is_hibernating(guild, julian_day):
                weights[idx] = 0.0
            else:
                weights[idx] = guild.spatial_density_ind_ha

        total_weight = float(weights.sum())
        if total_weight <= 0.0:
            probs = np.full(len(self._prey_guilds), 1.0 / len(self._prey_guilds), dtype=np.float64)
        else:
            probs = weights / total_weight

        chosen_idx = int(self.rng.choice(len(self._prey_guilds), p=probs))
        return self._prey_guilds[chosen_idx]

    @staticmethod
    def _is_hibernating(guild: PreyGuildConfig, julian_day: int) -> bool:
        """Return True if ``julian_day`` falls within the guild's hibernation window."""
        start = guild.hibernation_start_julian_day
        end = guild.hibernation_end_julian_day
        if start is None or end is None:
            return False
        if start <= end:
            return start <= julian_day <= end
        # Wrap-around winter hibernation (e.g. Nov day 305 -> Mar day 75)
        return julian_day >= start or julian_day <= end
