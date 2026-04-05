"""Tests for the feature engineering pipeline."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    CATEGORY_VALUES,
    EXPECTED_FEATURES,
    RAW_NUMERICAL_FEATURES,
    engineer_features,
)


# ── Output shape and columns ────────────────────────────────────

class TestOutputSchema:
    """Verify that engineer_features always returns the correct schema."""

    def test_single_row_has_44_columns(self, sample_raw_row):
        result = engineer_features(sample_raw_row)
        assert result.shape == (1, 44)

    def test_batch_has_44_columns(self, sample_raw_batch):
        result = engineer_features(sample_raw_batch)
        assert result.shape == (2, 44)

    def test_column_names_match_expected(self, sample_raw_row):
        result = engineer_features(sample_raw_row)
        assert list(result.columns) == EXPECTED_FEATURES

    def test_no_null_values(self, sample_raw_row):
        result = engineer_features(sample_raw_row)
        assert result.isna().sum().sum() == 0


# ── Numerical features ──────────────────────────────────────────

class TestNumericalFeatures:
    """Verify raw numerical columns are passed through unchanged."""

    def test_raw_features_preserved(self, sample_raw_row):
        result = engineer_features(sample_raw_row)
        for col in RAW_NUMERICAL_FEATURES:
            assert result[col].iloc[0] == sample_raw_row[col].iloc[0]


# ── Engineered features ─────────────────────────────────────────

class TestEngineeredFeatures:
    """Verify derived features are computed correctly."""

    def test_lead_time_log(self, sample_raw_row):
        result = engineer_features(sample_raw_row)
        expected = np.log1p(150)
        assert result["lead_time_log"].iloc[0] == pytest.approx(expected)

    def test_lead_time_log_zero(self):
        """lead_time=0 should produce lead_time_log=0 (log1p(0)=0)."""
        row = pd.DataFrame([{
            "no_of_adults": 1, "no_of_children": 0,
            "no_of_weekend_nights": 0, "no_of_week_nights": 1,
            "type_of_meal_plan": "Not Selected",
            "required_car_parking_space": 0,
            "room_type_reserved": "Room_Type 1",
            "lead_time": 0, "arrival_year": 2025,
            "arrival_month": 3, "arrival_date": 1,
            "market_segment_type": "Online",
            "repeated_guest": 0,
            "no_of_previous_cancellations": 0,
            "no_of_previous_bookings_not_canceled": 0,
            "avg_price_per_room": 50.0,
            "no_of_special_requests": 0,
        }])
        result = engineer_features(row)
        assert result["lead_time_log"].iloc[0] == 0.0

    def test_has_prev_cancellation_flag(self, sample_raw_batch):
        result = engineer_features(sample_raw_batch)
        # Row 0 has 3 previous cancellations → flag = 1
        assert result["has_prev_cancellation"].iloc[0] == 1
        # Row 1 has 0 previous cancellations → flag = 0
        assert result["has_prev_cancellation"].iloc[1] == 0

    def test_has_prev_booking_not_canc_flag(self, sample_raw_batch):
        result = engineer_features(sample_raw_batch)
        # Row 0 has 0 previous non-cancelled bookings → flag = 0
        assert result["has_prev_booking_not_canc"].iloc[0] == 0
        # Row 1 has 5 previous non-cancelled bookings → flag = 1
        assert result["has_prev_booking_not_canc"].iloc[1] == 1

    def test_cyclical_features_range(self, sample_raw_batch):
        """Sin and cos values must be in [-1, 1]."""
        result = engineer_features(sample_raw_batch)
        assert result["arrival_sin"].between(-1, 1).all()
        assert result["arrival_cos"].between(-1, 1).all()

    def test_cyclical_features_unit_circle(self, sample_raw_row):
        """sin^2 + cos^2 should equal 1."""
        result = engineer_features(sample_raw_row)
        sin_val = result["arrival_sin"].iloc[0]
        cos_val = result["arrival_cos"].iloc[0]
        assert sin_val**2 + cos_val**2 == pytest.approx(1.0)


# ── One-hot encoding ────────────────────────────────────────────

class TestOneHotEncoding:
    """Verify one-hot columns are correct and mutually exclusive."""

    @pytest.mark.parametrize("cat_col,prefix", [
        ("type_of_meal_plan", "type_of_meal_plan_"),
        ("market_segment_type", "market_segment_type_"),
        ("room_type_reserved", "room_type_reserved_"),
        ("arrival_month", "arrival_month_"),
    ])
    def test_exactly_one_hot_per_category(self, sample_raw_row, cat_col, prefix):
        """Each categorical should have exactly one 1 and the rest 0s."""
        result = engineer_features(sample_raw_row)
        ohe_cols = [c for c in result.columns if c.startswith(prefix)]
        row_values = result[ohe_cols].iloc[0]
        assert row_values.sum() == 1
        assert set(row_values.unique()).issubset({0, 1})

    def test_correct_category_activated(self, sample_raw_row):
        """Meal Plan 1 should activate only 'type_of_meal_plan_Meal Plan 1'."""
        result = engineer_features(sample_raw_row)
        assert result["type_of_meal_plan_Meal Plan 1"].iloc[0] == 1
        assert result["type_of_meal_plan_Meal Plan 2"].iloc[0] == 0
        assert result["type_of_meal_plan_Meal Plan 3"].iloc[0] == 0
        assert result["type_of_meal_plan_Not Selected"].iloc[0] == 0

    def test_month_encoding(self, sample_raw_row):
        """arrival_month=6 should activate only 'arrival_month_6'."""
        result = engineer_features(sample_raw_row)
        for m in range(1, 13):
            expected = 1 if m == 6 else 0
            assert result[f"arrival_month_{m}"].iloc[0] == expected

    def test_all_categories_covered(self):
        """CATEGORY_VALUES should produce the right number of one-hot columns."""
        total_ohe = sum(len(v) for v in CATEGORY_VALUES.values())
        ohe_in_features = [
            c for c in EXPECTED_FEATURES
            if any(c.startswith(f"{cat}_") for cat in CATEGORY_VALUES)
        ]
        assert len(ohe_in_features) == total_ohe == 28
