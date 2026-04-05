"""Shared feature engineering for hotel cancellation prediction.

This module is the single source of truth for transforming raw booking data
into the 44-feature vector expected by the XGBoost model. It is used by both
the training script (src/train.py) and the Streamlit app (app.py).
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CATEGORICAL_COLUMNS = [
    "type_of_meal_plan",
    "market_segment_type",
    "room_type_reserved",
    "arrival_month",
]

CATEGORY_VALUES: dict[str, list] = {
    "type_of_meal_plan": ["Meal Plan 1", "Meal Plan 2", "Meal Plan 3", "Not Selected"],
    "market_segment_type": ["Aviation", "Complementary", "Corporate", "Offline", "Online"],
    "room_type_reserved": [f"Room_Type {i}" for i in range(1, 8)],
    "arrival_month": list(range(1, 13)),
}

# Raw numerical features copied directly from the input DataFrame.
RAW_NUMERICAL_FEATURES = [
    "no_of_adults",
    "no_of_children",
    "no_of_weekend_nights",
    "no_of_week_nights",
    "required_car_parking_space",
    "arrival_year",
    "repeated_guest",
    "no_of_previous_cancellations",
    "no_of_previous_bookings_not_canceled",
    "avg_price_per_room",
    "no_of_special_requests",
]

# The exact 44 features the model expects, in order.
EXPECTED_FEATURES: list[str] = [
    # --- raw numerical (11) ---
    *RAW_NUMERICAL_FEATURES,
    # --- engineered numerical (5) ---
    "lead_time_log",
    "has_prev_cancellation",
    "has_prev_booking_not_canc",
    "arrival_sin",
    "arrival_cos",
    # --- one-hot: type_of_meal_plan (4) ---
    "type_of_meal_plan_Meal Plan 1",
    "type_of_meal_plan_Meal Plan 2",
    "type_of_meal_plan_Meal Plan 3",
    "type_of_meal_plan_Not Selected",
    # --- one-hot: market_segment_type (5) ---
    "market_segment_type_Aviation",
    "market_segment_type_Complementary",
    "market_segment_type_Corporate",
    "market_segment_type_Offline",
    "market_segment_type_Online",
    # --- one-hot: room_type_reserved (7) ---
    "room_type_reserved_Room_Type 1",
    "room_type_reserved_Room_Type 2",
    "room_type_reserved_Room_Type 3",
    "room_type_reserved_Room_Type 4",
    "room_type_reserved_Room_Type 5",
    "room_type_reserved_Room_Type 6",
    "room_type_reserved_Room_Type 7",
    # --- one-hot: arrival_month (12) ---
    "arrival_month_1",
    "arrival_month_2",
    "arrival_month_3",
    "arrival_month_4",
    "arrival_month_5",
    "arrival_month_6",
    "arrival_month_7",
    "arrival_month_8",
    "arrival_month_9",
    "arrival_month_10",
    "arrival_month_11",
    "arrival_month_12",
]

assert len(EXPECTED_FEATURES) == 44


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transform a raw booking DataFrame into the 44-feature model input.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain the columns: ``lead_time``, ``arrival_month``,
        ``arrival_date``, all columns in ``RAW_NUMERICAL_FEATURES``, and all
        columns in ``CATEGORICAL_COLUMNS`` (before one-hot encoding).

    Returns
    -------
    pd.DataFrame
        A DataFrame with exactly the 44 columns listed in
        ``EXPECTED_FEATURES``, in order.
    """
    result = pd.DataFrame(index=df.index)

    # --- raw numerical features ---
    for col in RAW_NUMERICAL_FEATURES:
        result[col] = df[col]

    # --- engineered numerical features ---
    result["lead_time_log"] = np.log1p(df["lead_time"])
    result["has_prev_cancellation"] = (df["no_of_previous_cancellations"] > 0).astype(int)
    result["has_prev_booking_not_canc"] = (df["no_of_previous_bookings_not_canceled"] > 0).astype(int)

    day_of_year = pd.to_datetime(
        "2000-" + df["arrival_month"].astype(str) + "-" + df["arrival_date"].astype(str),
        format="%Y-%m-%d",
    ).dt.dayofyear
    result["arrival_sin"] = np.sin(2 * np.pi * day_of_year / 365)
    result["arrival_cos"] = np.cos(2 * np.pi * day_of_year / 365)

    # --- one-hot encoding (explicit, works for both batch and single-row) ---
    for col, categories in CATEGORY_VALUES.items():
        for cat in categories:
            col_name = f"{col}_{cat}"
            result[col_name] = (df[col].astype(str) == str(cat)).astype(int)

    return result[EXPECTED_FEATURES]
