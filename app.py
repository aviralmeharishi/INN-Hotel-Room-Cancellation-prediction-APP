import pickle

import pandas as pd
import streamlit as st

st.set_page_config(page_title="INN Hotel Cancellation Predictor", page_icon="🏨")

# Same column names and order the model was trained on
COLUMNS = [
    "lead_time", "market_segment_type", "no_of_special_requests", "avg_price_per_room",
    "no_of_adults", "no_of_weekend_nights", "required_car_parking_space",
    "no_of_week_nights", "arrival_weekday", "arrival_month", "arrival_day",
]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@st.cache_resource
def load_files():
    with open("final_model_xgb.pkl", "rb") as f:
        model = pickle.load(f)
    with open("transformer.pkl", "rb") as f:
        power_transformer = pickle.load(f)
    return model, power_transformer


def cancel_chance(booking):
    model, power_transformer = load_files()

    # lead time and price were Yeo-Johnson transformed during training
    row = pd.DataFrame([booking], columns=COLUMNS)
    row[["lead_time", "avg_price_per_room"]] = power_transformer.transform(
        row[["lead_time", "avg_price_per_room"]]
    )
    return float(model.predict_proba(row)[:, 1][0])


st.title("🏨 INN Hotel Group")
st.subheader("Will this booking be cancelled?")

col1, col2 = st.columns(2)
with col1:
    lead_time = st.number_input("Lead time (days before arrival)", min_value=0, max_value=500, value=30)
    price = st.number_input("Average price per room", min_value=0.0, max_value=600.0, value=100.0, step=5.0)
    segment = st.selectbox("Booking type", ["Online", "Offline"])
    adults = st.selectbox("Adults", [0, 1, 2, 3, 4], index=2)
    requests = st.selectbox("Special requests", [0, 1, 2, 3, 4, 5])
with col2:
    weekend_nights = st.number_input("Weekend nights", min_value=0, max_value=10, value=1)
    week_nights = st.number_input("Week nights", min_value=0, max_value=20, value=2)
    parking = st.selectbox("Parking space included?", ["No", "Yes"])
    month = st.slider("Arrival month", 1, 12, 7)
    day = st.slider("Arrival day", 1, 31, 15)
    weekday = st.selectbox("Arrival weekday", WEEKDAYS)

if st.button("Predict", type="primary"):
    booking = [
        lead_time,
        1 if segment == "Online" else 0,
        requests,
        price,
        adults,
        weekend_nights,
        1 if parking == "Yes" else 0,
        week_nights,
        WEEKDAYS.index(weekday),
        month,
        day,
    ]
    chance = cancel_chance(booking)

    st.progress(chance)
    if chance > 0.5:
        st.error(f"More likely to be cancelled: {chance:.0%} chance")
    else:
        st.success(f"Less likely to be cancelled: {chance:.0%} chance")
