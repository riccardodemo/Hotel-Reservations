"""SHAP-based explainability for hotel cancellation predictions.

This module provides functions to explain individual predictions made by the
XGBoost cancellation model using SHAP (SHapley Additive exPlanations) values.
It translates raw feature contributions into human-readable explanations.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Human-readable labels for all 44 model features
# ---------------------------------------------------------------------------

FEATURE_LABELS: dict[str, str] = {
    # Raw numerical (11)
    "no_of_adults": "Number of adults",
    "no_of_children": "Number of children",
    "no_of_weekend_nights": "Weekend nights",
    "no_of_week_nights": "Week nights",
    "required_car_parking_space": "Car parking requested",
    "arrival_year": "Arrival year",
    "repeated_guest": "Repeat guest",
    "no_of_previous_cancellations": "Previous cancellations",
    "no_of_previous_bookings_not_canceled": "Previous completed bookings",
    "avg_price_per_room": "Average room price",
    "no_of_special_requests": "Number of special requests",
    # Engineered numerical (5)
    "lead_time_log": "Lead time (days in advance)",
    "has_prev_cancellation": "Has previous cancellation",
    "has_prev_booking_not_canc": "Has previous completed booking",
    "arrival_sin": "Arrival seasonality (sine)",
    "arrival_cos": "Arrival seasonality (cosine)",
    "arrival_seasonality": "Arrival seasonality",
    # One-hot: meal plan (4)
    "type_of_meal_plan_Meal Plan 1": "Meal Plan 1 selected",
    "type_of_meal_plan_Meal Plan 2": "Meal Plan 2 selected",
    "type_of_meal_plan_Meal Plan 3": "Meal Plan 3 selected",
    "type_of_meal_plan_Not Selected": "No meal plan selected",
    # One-hot: market segment (5)
    "market_segment_type_Aviation": "Aviation booking channel",
    "market_segment_type_Complementary": "Complementary booking channel",
    "market_segment_type_Corporate": "Corporate booking channel",
    "market_segment_type_Offline": "Offline booking channel",
    "market_segment_type_Online": "Online booking channel",
    # One-hot: room type (7)
    "room_type_reserved_Room_Type 1": "Room Type 1",
    "room_type_reserved_Room_Type 2": "Room Type 2",
    "room_type_reserved_Room_Type 3": "Room Type 3",
    "room_type_reserved_Room_Type 4": "Room Type 4",
    "room_type_reserved_Room_Type 5": "Room Type 5",
    "room_type_reserved_Room_Type 6": "Room Type 6",
    "room_type_reserved_Room_Type 7": "Room Type 7",
    # One-hot: arrival month (12)
    "arrival_month_1": "Arrival in January",
    "arrival_month_2": "Arrival in February",
    "arrival_month_3": "Arrival in March",
    "arrival_month_4": "Arrival in April",
    "arrival_month_5": "Arrival in May",
    "arrival_month_6": "Arrival in June",
    "arrival_month_7": "Arrival in July",
    "arrival_month_8": "Arrival in August",
    "arrival_month_9": "Arrival in September",
    "arrival_month_10": "Arrival in October",
    "arrival_month_11": "Arrival in November",
    "arrival_month_12": "Arrival in December",
}


def _get_label(feature: str) -> str:
    """Return the human-readable label for a feature, with a title-case fallback."""
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").title())


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FeatureContribution:
    """A single feature's contribution to the prediction."""

    feature: str
    """Internal engineered feature name."""
    label: str
    """Human-readable name."""
    shap_value: float
    """Signed SHAP value (positive = increases cancellation risk)."""
    direction: str
    """'increases' or 'decreases' risk."""


@dataclass
class Explanation:
    """Structured SHAP explanation for a single prediction."""

    top_risk_drivers: list[FeatureContribution]
    """Top 5 features pushing toward cancellation (positive SHAP values)."""
    top_protective: list[FeatureContribution]
    """Top 5 features pushing away from cancellation (negative SHAP values)."""
    total_abs_shap: float
    """Sum of absolute SHAP values across ALL 44 features (shared denominator
    for computing each factor's percentage of the total phenomenon)."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def explain_prediction(model: object, features_df: pd.DataFrame) -> Explanation:
    """Explain a single cancellation prediction using SHAP values.

    Parameters
    ----------
    model
        A trained XGBoost classifier (or any tree-based model compatible
        with ``shap.TreeExplainer``).
    features_df : pd.DataFrame
        A single-row DataFrame produced by ``engineer_features()`` containing
        the 44 engineered features.

    Returns
    -------
    Explanation
        Structured result with the top 5 risk drivers and top 5 protective
        factors.
    """
    logger.info("Computing SHAP values for prediction explanation")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(features_df)

    # shap_values shape: (1, 44) — extract the single row
    values: np.ndarray = np.asarray(shap_values).flatten()
    feature_names: list[str] = list(features_df.columns)

    # Pair feature names with their SHAP values
    pairs = list(zip(feature_names, values))

    # Total absolute SHAP across all features — shared denominator so that
    # percentages in both columns add up relative to the full phenomenon.
    total_abs_shap = float(np.sum(np.abs(values)))

    # Merge arrival_sin + arrival_cos into a single "Arrival seasonality"
    # entry. Both are components of the same cyclical day-of-year encoding,
    # and summing SHAP values is valid because SHAP is additive.
    sin_val = dict(pairs).get("arrival_sin", 0.0)
    cos_val = dict(pairs).get("arrival_cos", 0.0)
    pairs = [(n, v) for n, v in pairs if n not in ("arrival_sin", "arrival_cos")]
    pairs.append(("arrival_seasonality", sin_val + cos_val))

    # Minimum threshold: only show features contributing >= 1% of total
    min_abs = total_abs_shap * 0.01 if total_abs_shap > 0 else 0.0

    # Risk drivers: positive SHAP values above threshold, sorted descending
    risk_pairs = sorted(
        [(name, val) for name, val in pairs if val > min_abs],
        key=lambda x: x[1],
        reverse=True,
    )[:5]

    # Protective factors: negative SHAP values below threshold, sorted by most negative first
    protective_pairs = sorted(
        [(name, val) for name, val in pairs if val < -min_abs],
        key=lambda x: x[1],
    )[:5]

    top_risk_drivers = [
        FeatureContribution(
            feature=name,
            label=_get_label(name),
            shap_value=float(val),
            direction="increases",
        )
        for name, val in risk_pairs
    ]

    top_protective = [
        FeatureContribution(
            feature=name,
            label=_get_label(name),
            shap_value=float(val),
            direction="decreases",
        )
        for name, val in protective_pairs
    ]

    logger.info(
        "Explanation computed: %d risk drivers, %d protective factors",
        len(top_risk_drivers),
        len(top_protective),
    )

    return Explanation(
        top_risk_drivers=top_risk_drivers,
        top_protective=top_protective,
        total_abs_shap=total_abs_shap,
    )
