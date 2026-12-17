import numpy as np
from examples.predict_example import sample_record
from src.features import extract_engineered_features, NUM_COLS, CAT_COLS, BIN_COLS, time_of_day_band

def test_feature_schema_and_no_outcome_leakage():
    raw = sample_record().assign(number_of_casualties=50, collision_severity=1)
    engineered = extract_engineered_features(raw)
    assert set(engineered.columns) == set(NUM_COLS + CAT_COLS + BIN_COLS)
    assert engineered.shape == (1, 25)
    assert "number_of_casualties" not in engineered
    assert "collision_severity" not in engineered

def test_cyclical_and_interaction_features():
    raw = sample_record().assign(collision_hour=0, collision_month=1, is_weekend=1,
        speed_limit=60, urban_or_rural_area_label="Rural",
        light_conditions_label="Darkness - no lighting")
    row = extract_engineered_features(raw).iloc[0]
    assert np.isclose(row.hour_sin, 0)
    assert np.isclose(row.hour_cos, 1)
    assert np.isclose(row.month_sin, 0)
    assert row.kinetic_energy_proxy == 36
    assert row.speed_x_rural == 60
    assert row.high_speed_unlit == 1
    assert row.is_weekend_night == 1

def test_time_bands():
    assert "Morning Peak" in time_of_day_band(7)
    assert "Evening Peak" in time_of_day_band(18)
    assert "Night" in time_of_day_band(0)
