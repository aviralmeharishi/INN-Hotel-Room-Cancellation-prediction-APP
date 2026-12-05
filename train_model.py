"""
Trains the cancellation model used by app.py and saves it as model.pkl.

Train on past bookings (Jan 2021 - Jun 2022), check on newer ones (Jul - Sep 2022).
Run:  python train_model.py
"""
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# Arrival day and weekday are left out on purpose: the model was memorising them
# and did worse on the newer bookings. Month stays, since seasons matter.
FEATURES = [
    "lead_time", "market_segment_type", "no_of_special_requests", "avg_price_per_room",
    "no_of_adults", "no_of_weekend_nights", "required_car_parking_space",
    "no_of_week_nights", "arrival_month",
]


def prepare(df):
    df = df.copy()
    df["market_segment_type"] = df["market_segment_type"].map({"Online": 1, "Offline": 0})
    df["arrival_month"] = pd.to_datetime(df["arrival_date"]).dt.month
    x = df[FEATURES]
    y = (df["booking_status"] == "Canceled").astype(int)
    return x, y


x_train, y_train = prepare(pd.read_csv("INNHotelsGroup_pastdata.csv"))
x_test, y_test = prepare(pd.read_csv("INNHotelsGroup_newdata.csv"))

# A shallow-ish forest gives sensible probabilities instead of 0% / 100% everywhere
model = RandomForestClassifier(
    n_estimators=200, max_depth=12, min_samples_leaf=3, n_jobs=-1, random_state=1
)
model.fit(x_train, y_train)

chance = model.predict_proba(x_test)[:, 1]
print(f"Accuracy : {accuracy_score(y_test, chance > 0.5):.3f}")
print(f"F1       : {f1_score(y_test, chance > 0.5):.3f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, chance):.3f}")

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Saved model.pkl")
