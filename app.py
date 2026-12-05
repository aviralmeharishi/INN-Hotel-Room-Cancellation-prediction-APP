import pickle

import pandas as pd
import streamlit as st

st.set_page_config(page_title="INN Hotel Cancellation Predictor", page_icon="🏨")

# Same columns, same order as in train_model.py
COLUMNS = [
    "lead_time", "market_segment_type", "no_of_special_requests", "avg_price_per_room",
    "no_of_adults", "no_of_weekend_nights", "required_car_parking_space",
    "no_of_week_nights", "arrival_month",
]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


def cancel_chance(booking):
    row = pd.DataFrame([booking], columns=COLUMNS)
    return float(load_model().predict_proba(row)[:, 1][0])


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
    month = st.selectbox("Arrival month", MONTHS, index=6)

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
        MONTHS.index(month) + 1,
    ]
    chance = cancel_chance(booking)

    st.progress(chance)
    if chance > 0.5:
        st.error(f"More likely to be cancelled: {chance:.0%} chance")
    else:
        st.success(f"Less likely to be cancelled: {chance:.0%} chance")
