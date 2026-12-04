<div align="center">

# 🏨 INN Hotel: Cancellation Predictor

**Type in a booking, get the chance that it will be cancelled.**

### 🚀 [**Open the live app**](https://gij9bnhtqtz6kmfsyp7pyd.streamlit.app/)

</div>

---

## ❓ The problem

INN Hotels loses about **1 in 3 bookings** to cancellations. If the hotel knows which bookings are risky, it can overbook smartly, ask for a deposit or call the guest.

## 🧪 What the app does

You enter 11 details of a booking: lead time, price, booking type, adults, special requests, weekend and week nights, parking, and the arrival month, day and weekday. The model gives back the **probability of cancellation** and a clear verdict.

Try a booking made 5 days ahead with 2 special requests, then one made 250 days ahead with none, and compare the two chances.

## ✨ What drives cancellations

These come from the 27,093 past bookings (Jan 2021 – Jun 2022):

| Factor | Cancellation rate |
|---|---|
| ⏳ Booked 0–30 days ahead | 15% |
| ⏳ Booked more than 180 days ahead | **76%** |
| 🙋 No special requests | 42% |
| 🙋 2 special requests | 13% |
| 🚗 Asked for a parking space | **8%** (vs 33% without) |

Guests who ask for something are invested in the stay. Bookings made far in advance are the riskiest.

## 🧠 How the model was built

- **Model:** XGBoost classifier, trained on 18 months of bookings.
- **Preparation:** lead time and price are Yeo-Johnson transformed (`transformer.pkl`), and the arrival date is split into weekday, month and day.
- **Full story:** the data exploration, statistical tests and the comparison of 11 models are in the [Hotel Cancellation case study](https://github.com/aviralmeharishi/Machine-Learning/tree/main/Hotel%20Cancellation).

> [!NOTE]
> That case study found that a very heavily tuned XGBoost looks great on past data but drops on newer bookings, while a simpler XGBoost or a soft-voting model holds up better. Keep that in mind before using any single score from this model as a promise.

## 📁 Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit app |
| `final_model_xgb.pkl` | The trained XGBoost model |
| `transformer.pkl` | The Yeo-Johnson transformer for lead time and price |
| `INNHotelsGroup_pastdata.csv` | Bookings from Jan 2021 – Jun 2022 (training data) |
| `INNHotelsGroup_newdata.csv` | Bookings from Jul 2022 – Sep 2022 (test data) |

## ▶️ Run it yourself

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

<div align="center">

Built by **[Aviral Meharishi](https://github.com/aviralmeharishi)** · [LinkedIn](https://www.linkedin.com/in/aviralmeharishi)

</div>
