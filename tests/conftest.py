"""Shared fixtures for the test suite."""

import pandas as pd
import pytest


@pytest.fixture()
def sample_raw_row() -> pd.DataFrame:
    """A single valid raw booking row — the minimal input for engineer_features."""
    return pd.DataFrame([{
        "no_of_adults": 2,
        "no_of_children": 0,
        "no_of_weekend_nights": 1,
        "no_of_week_nights": 2,
        "type_of_meal_plan": "Meal Plan 1",
        "required_car_parking_space": 0,
        "room_type_reserved": "Room_Type 4",
        "lead_time": 150,
        "arrival_year": 2025,
        "arrival_month": 6,
        "arrival_date": 15,
        "market_segment_type": "Online",
        "repeated_guest": 0,
        "no_of_previous_cancellations": 0,
        "no_of_previous_bookings_not_canceled": 0,
        "avg_price_per_room": 120.0,
        "no_of_special_requests": 1,
    }])


@pytest.fixture()
def sample_raw_batch() -> pd.DataFrame:
    """Two rows with different categories to test batch processing."""
    return pd.DataFrame([
        {
            "no_of_adults": 2, "no_of_children": 0,
            "no_of_weekend_nights": 1, "no_of_week_nights": 3,
            "type_of_meal_plan": "Meal Plan 1",
            "required_car_parking_space": 0,
            "room_type_reserved": "Room_Type 1",
            "lead_time": 50, "arrival_year": 2024,
            "arrival_month": 1, "arrival_date": 10,
            "market_segment_type": "Online",
            "repeated_guest": 0,
            "no_of_previous_cancellations": 3,
            "no_of_previous_bookings_not_canceled": 0,
            "avg_price_per_room": 85.0,
            "no_of_special_requests": 0,
        },
        {
            "no_of_adults": 1, "no_of_children": 2,
            "no_of_weekend_nights": 2, "no_of_week_nights": 5,
            "type_of_meal_plan": "Not Selected",
            "required_car_parking_space": 1,
            "room_type_reserved": "Room_Type 7",
            "lead_time": 0, "arrival_year": 2025,
            "arrival_month": 12, "arrival_date": 25,
            "market_segment_type": "Corporate",
            "repeated_guest": 1,
            "no_of_previous_cancellations": 0,
            "no_of_previous_bookings_not_canceled": 5,
            "avg_price_per_room": 200.0,
            "no_of_special_requests": 3,
        },
    ])
