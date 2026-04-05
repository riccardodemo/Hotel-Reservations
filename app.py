"""Streamlit app for hotel booking cancellation prediction."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.explain import explain_prediction
from src.preprocessing import CATEGORY_VALUES, engineer_features

# ---------------------------------------------------------------------------
# Config & model loading
# ---------------------------------------------------------------------------
MODEL_PATH = Path(__file__).resolve().parent / "models" / "xgb_model.joblib"

st.set_page_config(
    page_title="Hotel Cancellation Predictor",
    page_icon=":hotel:",
    layout="centered",
)

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Hotel Booking Cancellation Predictor")
st.markdown(
    "Enter the booking details below and click **Predict** to estimate "
    "the probability that the reservation will be cancelled."
)

# ---------------------------------------------------------------------------
# Sidebar — input form
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Booking Details")

    # ── Guest information ─────────────────────────────────────────
    st.subheader("Guest Information")
    no_of_adults = st.number_input("Number of adults", min_value=0, max_value=10, value=2)
    no_of_children = st.number_input("Number of children", min_value=0, max_value=10, value=0)
    repeated_guest = st.selectbox("Repeated guest?", ["No", "Yes"])
    no_of_previous_cancellations = st.number_input(
        "Previous cancellations", min_value=0, max_value=20, value=0,
    )
    no_of_previous_bookings_not_canceled = st.number_input(
        "Previous bookings (not cancelled)", min_value=0, max_value=60, value=0,
    )

    # ── Stay details ──────────────────────────────────────────────
    st.subheader("Stay Details")
    no_of_weekend_nights = st.number_input("Weekend nights", min_value=0, max_value=7, value=1)
    no_of_week_nights = st.number_input("Week nights", min_value=0, max_value=14, value=2)
    type_of_meal_plan = st.selectbox("Meal plan", CATEGORY_VALUES["type_of_meal_plan"])
    room_type_reserved = st.selectbox("Room type", CATEGORY_VALUES["room_type_reserved"])
    required_car_parking_space = st.selectbox("Car parking space?", ["No", "Yes"])
    no_of_special_requests = st.number_input("Special requests", min_value=0, max_value=5, value=0)

    # ── Booking details ───────────────────────────────────────────
    st.subheader("Booking Details")
    lead_time = st.number_input(
        "Lead time (days)", min_value=0, max_value=500, value=100,
        help="Number of days between booking date and arrival date",
    )
    arrival_year = st.number_input("Arrival year", min_value=2017, max_value=2030, value=2025)
    arrival_month = st.selectbox(
        "Arrival month",
        options=list(range(1, 13)),
        format_func=lambda m: MONTH_NAMES[m - 1],
        index=0,
    )
    arrival_date = st.number_input("Arrival day of month", min_value=1, max_value=31, value=15)
    market_segment_type = st.selectbox(
        "Market segment", CATEGORY_VALUES["market_segment_type"],
    )
    avg_price_per_room = st.number_input(
        "Avg. price per room", min_value=0.0, max_value=600.0, value=100.0, step=5.0,
    )

    predict_btn = st.button("Predict", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
if predict_btn:
    # Validate date
    try:
        pd.to_datetime(f"2000-{arrival_month}-{arrival_date}", format="%Y-%m-%d")
    except ValueError:
        st.error(f"Invalid date: {MONTH_NAMES[arrival_month - 1]} {arrival_date} does not exist.")
        st.stop()

    # Build single-row DataFrame with raw features
    row = pd.DataFrame([{
        "no_of_adults": no_of_adults,
        "no_of_children": no_of_children,
        "no_of_weekend_nights": no_of_weekend_nights,
        "no_of_week_nights": no_of_week_nights,
        "type_of_meal_plan": type_of_meal_plan,
        "required_car_parking_space": 1 if required_car_parking_space == "Yes" else 0,
        "room_type_reserved": room_type_reserved,
        "lead_time": lead_time,
        "arrival_year": arrival_year,
        "arrival_month": arrival_month,
        "arrival_date": arrival_date,
        "market_segment_type": market_segment_type,
        "repeated_guest": 1 if repeated_guest == "Yes" else 0,
        "no_of_previous_cancellations": no_of_previous_cancellations,
        "no_of_previous_bookings_not_canceled": no_of_previous_bookings_not_canceled,
        "avg_price_per_room": avg_price_per_room,
        "no_of_special_requests": no_of_special_requests,
    }])

    features = engineer_features(row)
    probability = float(model.predict_proba(features)[0, 1])
    pct = probability * 100

    # ── Display results ───────────────────────────────────────────
    st.divider()

    if pct < 30:
        risk_label = "Low Risk"
        risk_color = "green"
    elif pct < 60:
        risk_label = "Medium Risk"
        risk_color = "orange"
    else:
        risk_label = "High Risk"
        risk_color = "red"

    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="Cancellation Probability", value=f"{pct:.1f}%")
    with col2:
        st.markdown(
            f"### :{risk_color}[{risk_label}]"
        )

    st.progress(probability)

    if pct < 30:
        st.success("This booking has a low probability of cancellation.")
    elif pct < 60:
        st.warning("This booking has a moderate probability of cancellation.")
        st.markdown(
            "#### Suggested Actions\n"
            "- **Send a reminder email** to the guest a few days before "
            "check-in to confirm the reservation.\n"
            "- **Offer flexible rebooking** options to reduce the chance "
            "of a no-show."
        )
    else:
        st.error("This booking has a high probability of cancellation.")
        st.markdown(
            "#### Suggested Actions\n"
            "- **Request a deposit or prepayment** to secure the "
            "reservation.\n"
            "- **Apply a stricter cancellation policy** "
            "(e.g. non-refundable rate).\n"
            "- **Consider overbooking** this room type to offset the "
            "likely cancellation."
        )

    # ── SHAP explanation ─────────────────────────────────────────
    explanation = explain_prediction(model, features)

    st.divider()
    st.subheader("Why this prediction?")
    st.caption(
        "SHAP values show how each booking factor pushes the prediction "
        "toward or away from cancellation."
    )

    # Shared denominator: sum of |SHAP| across ALL 44 features, so bars and
    # percentages in both columns reflect each factor's weight in the total.
    total = explanation.total_abs_shap or 1.0

    col_risk, col_protect = st.columns(2)

    with col_risk:
        st.markdown(":red[**Risk Factors**]")
        if explanation.top_risk_drivers:
            for c in explanation.top_risk_drivers:
                pct = abs(c.shap_value) / total * 100
                st.text(f"{c.label}  —  {pct:.1f}%")
                st.progress(abs(c.shap_value) / total)
        else:
            st.info("No significant factors pushing toward cancellation.")

    with col_protect:
        st.markdown(":green[**Protective Factors**]")
        if explanation.top_protective:
            for c in explanation.top_protective:
                pct = abs(c.shap_value) / total * 100
                st.text(f"{c.label}  —  {pct:.1f}%")
                st.progress(abs(c.shap_value) / total)
        else:
            st.info("No significant factors pushing away from cancellation.")

    with st.expander("How to read this"):
        st.markdown(
            "**SHAP (SHapley Additive exPlanations)** values measure how "
            "much each feature contributes to the model's prediction for "
            "this specific booking.\n\n"
            "- **Risk factors** (red) are features that *increase* the "
            "predicted cancellation probability. Longer bars mean a "
            "stronger push toward cancellation.\n"
            "- **Protective factors** (green) are features that *decrease* "
            "the predicted cancellation probability. Longer bars mean a "
            "stronger push away from cancellation.\n\n"
            "The percentages and bars show each factor's share of the "
            "**total** model influence (risk + protective combined). This "
            "means the two columns are directly comparable — if the risk "
            "percentages are much larger, the model is seeing more reasons "
            "to cancel than not, and vice versa."
        )
