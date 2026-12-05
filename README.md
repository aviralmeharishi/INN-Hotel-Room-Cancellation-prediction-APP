<div align="center">

# 🏨 INN Hotel: Cancellation Predictor

**Type in a booking, get the chance that it will be cancelled.**

### 🚀 [**Open the live app**](https://gij9bnhtqtz6kmfsyp7pyd.streamlit.app/)

<sub>Free hosting puts the app to sleep when nobody uses it. If you see a "Zzzz" page, click the button and it is back in about a minute.</sub>

</div>

---

## ❓ The problem

INN Hotels loses about **1 in 3 bookings** to cancellations. If the hotel knows which bookings are risky, it can overbook smartly, ask for a deposit or call the guest.

## 🧪 What the app does

You enter 9 details of a booking: lead time, price, booking type, adults, special requests, weekend and week nights, parking and the arrival month. The model gives back the **probability of cancellation** and a clear verdict.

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

- **Model:** random forest (200 trees, depth 12), trained on 27,093 bookings from Jan 2021 – Jun 2022.
- **Checked on newer bookings** (Jul – Sep 2022, 3,583 bookings the model never saw):

| Metric | Score |
|---|---|
| Accuracy | 0.843 |
| F1 (cancelled class) | 0.743 |
| ROC-AUC | 0.865 |

- **Why not the earlier XGBoost:** it was tuned hard (learning rate 0.7, depth 9) and gave near 0% or 100% for most bookings. On the newer bookings it scored F1 0.67.
- **Why no arrival day or weekday:** with them the model learned the training dates by heart and did worse on the newer months. Month stays, because seasons matter.
- **Retrain it:** `python train_model.py` prints the scores and saves `model.pkl`.
- **Full story:** the data exploration, statistical tests and the comparison of 11 models are in the [Hotel Cancellation case study](https://github.com/aviralmeharishi/Machine-Learning/tree/main/Hotel%20Cancellation).

## 📁 Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit app |
| `train_model.py` | Trains the model and prints its scores |
| `model.pkl` | The trained random forest |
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
