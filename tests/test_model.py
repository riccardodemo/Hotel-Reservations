"""Tests for model loading and prediction."""

from pathlib import Path

import joblib
import numpy as np
import pytest

from src.preprocessing import EXPECTED_FEATURES, engineer_features

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "xgb_model.joblib"


@pytest.fixture(scope="module")
def model():
    """Load the trained model once for all tests in this module."""
    if not MODEL_PATH.exists():
        pytest.skip("Model artifact not found — run `python -m src.train` first")
    return joblib.load(MODEL_PATH)


# ── Model artifact ──────────────────────────────────────────────

class TestModelArtifact:
    """Verify the saved model is valid and compatible."""

    def test_model_file_exists(self):
        assert MODEL_PATH.exists(), "models/xgb_model.joblib not found"

    def test_model_has_predict_proba(self, model):
        assert hasattr(model, "predict_proba")

    def test_model_expects_44_features(self, model):
        assert model.n_features_in_ == 44


# ── Prediction behaviour ────────────────────────────────────────

class TestPrediction:
    """Verify predictions are well-formed and reasonable."""

    def test_single_row_returns_probability(self, model, sample_raw_row):
        features = engineer_features(sample_raw_row)
        proba = model.predict_proba(features)
        assert proba.shape == (1, 2)

    def test_probability_sums_to_one(self, model, sample_raw_row):
        features = engineer_features(sample_raw_row)
        proba = model.predict_proba(features)[0]
        assert proba.sum() == pytest.approx(1.0)

    def test_probability_in_valid_range(self, model, sample_raw_row):
        features = engineer_features(sample_raw_row)
        proba = model.predict_proba(features)[0, 1]
        assert 0.0 <= proba <= 1.0

    def test_batch_prediction(self, model, sample_raw_batch):
        features = engineer_features(sample_raw_batch)
        proba = model.predict_proba(features)
        assert proba.shape == (2, 2)
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_high_risk_booking(self, model, sample_raw_row):
        """A booking with long lead time and no special requests should
        have a higher cancellation probability than a low-risk one."""
        high_risk = sample_raw_row.copy()
        high_risk["lead_time"] = 400
        high_risk["no_of_special_requests"] = 0
        high_risk["no_of_previous_cancellations"] = 5

        low_risk = sample_raw_row.copy()
        low_risk["lead_time"] = 5
        low_risk["no_of_special_requests"] = 3
        low_risk["no_of_previous_cancellations"] = 0

        p_high = model.predict_proba(engineer_features(high_risk))[0, 1]
        p_low = model.predict_proba(engineer_features(low_risk))[0, 1]
        assert p_high > p_low
