"""Unit tests for MockEnvironment (Jalon 3.1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from bonelli_ibm.core.config import EnvironmentConfig, load_environment_config
from bonelli_ibm.core.interfaces import EnvironmentInterface
from bonelli_ibm.core.rng import create_rng
from bonelli_ibm.environment.mock_env import MockEnvironment

REPO_ROOT = Path(__file__).resolve().parents[1]
ALPILLES_YAML = REPO_ROOT / "configs" / "environments" / "alpilles.yaml"

# Representative coordinates on the 20 km x 20 km synthetic landscape
NEST_XY = (10_000.0, 10_000.0)
OPEN_GRASSLAND_XY = (10_000.0, 3_000.0)
OPEN_GARRIGUE_XY = (14_000.0, 14_000.0)
OPEN_AGRO_XY = (5_000.0, 12_000.0)
CLOSED_FOREST_XY = (5_000.0, 16_000.0)
NEIGHBOR_BORDER_XY = (18_500.0, 10_000.0)

NOON_S = 12.0 * 3_600.0
MIDNIGHT_S = 2.0 * 3_600.0


@pytest.fixture(scope="module")
def env_config() -> EnvironmentConfig:
    """Load the validated Alpilles environment configuration once per module."""
    return load_environment_config(ALPILLES_YAML)


def test_mock_environment_implements_protocol(env_config: EnvironmentConfig) -> None:
    """MockEnvironment satisfies runtime EnvironmentInterface contract."""
    env = MockEnvironment(env_config, create_rng(42))
    assert isinstance(env, EnvironmentInterface)


def test_get_weather_types_keys_bounds_and_overrides(env_config: EnvironmentConfig) -> None:
    """get_weather returns expected keys, physical bounds, and supports weather forcing."""
    env = MockEnvironment(env_config, create_rng(42), start_julian_day=172)

    weather_noon = env.get_weather(*OPEN_GRASSLAND_XY, NOON_S)
    expected_keys = {
        "t_sunrise",
        "t_sunset",
        "julian_day",
        "wind_speed",
        "rainfall",
        "temp_mean",
        "temp_min",
        "temp_max",
    }
    assert expected_keys.issubset(weather_noon.keys())
    assert isinstance(weather_noon["julian_day"], int)
    assert weather_noon["julian_day"] == 172
    assert 0.0 <= weather_noon["t_sunrise"] < 12.0 < weather_noon["t_sunset"] <= 24.0
    assert weather_noon["wind_speed"] >= 0.0
    assert weather_noon["rainfall"] == 0.0
    assert weather_noon["temp_min"] <= weather_noon["temp_mean"] <= weather_noon["temp_max"]

    # Diurnal vs nocturnal temperature coherence
    weather_night = env.get_weather(*OPEN_GRASSLAND_XY, MIDNIGHT_S)
    assert weather_night["temp_mean"] < weather_noon["temp_mean"]

    # Weather override mechanism: Mistral + rainfall
    env.set_weather_override(wind_speed=15.0, rainfall=4.5)
    weather_forced = env.get_weather(*OPEN_GRASSLAND_XY, NOON_S)
    assert weather_forced["wind_speed"] == pytest.approx(15.0)
    assert weather_forced["rainfall"] == pytest.approx(4.5)

    env.clear_weather_override()
    weather_reset = env.get_weather(*OPEN_GRASSLAND_XY, NOON_S)
    assert weather_reset["wind_speed"] < 12.87
    assert weather_reset["rainfall"] == 0.0


def test_get_cell_habitat_open_vs_closed_and_ridge(env_config: EnvironmentConfig) -> None:
    """get_cell_habitat exposes valid bounds across ridge, open hunting spots, and closed forest."""
    env = MockEnvironment(env_config, create_rng(42))
    expected_keys = {
        "elevation",
        "slope",
        "aspect",
        "prey_detectability",
        "shrub_cover_20m",
        "perch_availability",
        "kbi_biomass",
    }

    # Rocky ridge / cliff at central nest
    ridge = env.get_cell_habitat(*NEST_XY)
    assert set(ridge.keys()) == expected_keys
    assert ridge["elevation"] == pytest.approx(250.0, abs=1.0)
    assert ridge["slope"] > 25.0
    assert 0.0 <= ridge["aspect"] < 360.0
    assert ridge["prey_detectability"] >= 0.5
    assert 0.0 <= ridge["shrub_cover_20m"] < 70.0
    assert ridge["shrub_cover_20m"] == 0.0
    assert ridge["perch_availability"] > 0.0
    assert ridge["kbi_biomass"] >= 0.0

    # Open hunting zones (grassland, garrigue, agrosystems)
    for coords in (OPEN_GRASSLAND_XY, OPEN_GARRIGUE_XY, OPEN_AGRO_XY):
        hab = env.get_cell_habitat(*coords)
        assert set(hab.keys()) == expected_keys
        assert 0.0 <= hab["slope"] <= 90.0
        assert 0.0 <= hab["aspect"] < 360.0
        assert hab["prey_detectability"] >= 0.5
        assert 0.0 <= hab["shrub_cover_20m"] < 70.0
        assert hab["perch_availability"] > 0.0

    # Closed forest zone
    forest = env.get_cell_habitat(*CLOSED_FOREST_XY)
    assert set(forest.keys()) == expected_keys
    assert forest["prey_detectability"] == 0.0
    assert forest["shrub_cover_20m"] >= 70.0
    assert forest["shrub_cover_20m"] <= 100.0


def test_get_aerology_thermal_cutoff_and_orographic_uplift(env_config: EnvironmentConfig) -> None:
    """Thermals cut off strictly when wind_speed > 12.87 m/s or at night; ridge yields w_oro."""
    env = MockEnvironment(env_config, create_rng(42), start_julian_day=172)
    flat_elev = env.get_cell_habitat(*OPEN_GRASSLAND_XY)["elevation"]
    z_flight = flat_elev + 250.0

    # 1. Calm daytime over flat plain -> w_oro == 0, w_th > 0
    env.set_weather_override(wind_speed=5.0, rainfall=0.0)
    w_calm_day = env.get_aerology(*OPEN_GRASSLAND_XY, z_flight, NOON_S)
    assert isinstance(w_calm_day, float)
    assert w_calm_day > 0.0

    # 2. Exactly at threshold (12.87 m/s) -> thermals still active (cutoff is strictly > 12.87)
    env.set_weather_override(wind_speed=12.87, rainfall=0.0)
    w_at_threshold = env.get_aerology(*OPEN_GRASSLAND_XY, z_flight, NOON_S)
    assert w_at_threshold > 0.0

    # 3. Strong Mistral (> 12.87 m/s) over flat plain -> w_th == 0.0, total uplift == 0.0
    env.set_weather_override(wind_speed=12.88, rainfall=0.0)
    w_mistral_flat = env.get_aerology(*OPEN_GRASSLAND_XY, z_flight, NOON_S)
    assert w_mistral_flat == 0.0

    # 4. Nighttime over flat plain -> w_th == 0.0
    env.set_weather_override(wind_speed=5.0, rainfall=0.0)
    w_night_flat = env.get_aerology(*OPEN_GRASSLAND_XY, z_flight, MIDNIGHT_S)
    assert w_night_flat == 0.0

    # 5. Strong Mistral over north-facing ridge escarpment -> w_th == 0.0 but w_oro > 0.0
    env.set_weather_override(wind_speed=14.0, wind_dir_deg=335.0, rainfall=0.0)
    w_mistral_ridge = env.get_aerology(*NEST_XY, 300.0, NOON_S)
    assert w_mistral_ridge > 0.0


def test_sample_prey_encounter_open_vs_closed_and_bounds(env_config: EnvironmentConfig) -> None:
    """Closed forest yields zero detections; open zone yields valid wild prey encounters."""
    env = MockEnvironment(
        env_config,
        create_rng(123),
        start_julian_day=172,
        base_prey_density=1.5,
    )

    # Closed forest (D_CLC == 0.0) must never detect prey
    for step in range(100):
        event = env.sample_prey_encounter(*CLOSED_FOREST_XY, NOON_S + step * 300.0)
        assert event["detected"] is False
        assert event["species"] is None
        assert event["mass"] == 0.0
        assert event["group_size"] == 0
        assert event["position"] is None

    # Open hunting zone (D_CLC == 1.0) produces valid wild prey encounters
    detections = []
    for step in range(100):
        event = env.sample_prey_encounter(*OPEN_GRASSLAND_XY, NOON_S + step * 300.0)
        assert isinstance(event["detected"], bool)
        if event["detected"]:
            detections.append(event)
            assert isinstance(event["species"], str) and len(event["species"]) > 0
            assert isinstance(event["mass"], float) and event["mass"] > 0.0
            assert isinstance(event["group_size"], int) and 1 <= event["group_size"] <= 50
            assert event["position"] in ("SOIL", "AIR")

    assert len(detections) > 0


def test_sample_prey_encounter_reproducibility(env_config: EnvironmentConfig) -> None:
    """Identical RNG seed yields bit-for-bit identical prey encounter sequences."""
    kwargs = {"start_julian_day": 150, "base_prey_density": 0.8}
    env_a = MockEnvironment(env_config, create_rng(2026), **kwargs)
    env_b = MockEnvironment(env_config, create_rng(2026), **kwargs)
    env_c = MockEnvironment(env_config, create_rng(9999), **kwargs)

    seq_a = [env_a.sample_prey_encounter(*OPEN_GARRIGUE_XY, NOON_S + i * 300.0) for i in range(60)]
    seq_b = [env_b.sample_prey_encounter(*OPEN_GARRIGUE_XY, NOON_S + i * 300.0) for i in range(60)]
    seq_c = [env_c.sample_prey_encounter(*OPEN_GARRIGUE_XY, NOON_S + i * 300.0) for i in range(60)]

    assert seq_a == seq_b
    assert seq_a != seq_c


def test_get_territorial_context_nests_and_neighbor_mask(env_config: EnvironmentConfig) -> None:
    """get_territorial_context returns central nest sites and eastern neighbor K95% mask."""
    env = MockEnvironment(env_config, create_rng(42))

    # Core territory around central nest: no neighbor overlap
    ctx_core = env.get_territorial_context(*NEST_XY, territory_id=1)
    assert "nest_sites" in ctx_core
    assert "neighbor_k95_mask" in ctx_core
    assert (10_000.0, 10_000.0, 250.0) in ctx_core["nest_sites"]
    assert ctx_core["neighbor_k95_mask"] == {}

    # Eastern border: positive neighbor K95% overlap weight in (0, 1]
    ctx_border = env.get_territorial_context(*NEIGHBOR_BORDER_XY, territory_id=1)
    mask = ctx_border["neighbor_k95_mask"]
    assert len(mask) >= 1
    for neighbor_id, weight in mask.items():
        assert isinstance(neighbor_id, int)
        assert neighbor_id != 1
        assert isinstance(weight, float)
        assert 0.0 < weight <= 1.0


def test_step_daily_and_step_hourly_update_state(env_config: EnvironmentConfig) -> None:
    """step_daily updates seasonal KBI and validates bounds for step_daily/step_hourly."""
    env = MockEnvironment(env_config, create_rng(42))

    env.step_daily(170)  # June post-fledging peak
    kbi_jun = env.get_cell_habitat(*OPEN_GRASSLAND_XY)["kbi_biomass"]
    env.step_daily(320)  # November non-breeding
    kbi_nov = env.get_cell_habitat(*OPEN_GRASSLAND_XY)["kbi_biomass"]
    assert kbi_jun > kbi_nov > 0.0

    env.step_hourly(170, 14)

    with pytest.raises(ValueError):
        env.step_daily(0)
    with pytest.raises(ValueError):
        env.step_hourly(170, 24)
