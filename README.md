# Hotel Booking Cancellation Predictor

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Framework](https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![ML](https://img.shields.io/badge/ML-XGBoost-189FDD?logo=xgboost&logoColor=white)
![Explainability](https://img.shields.io/badge/Explainability-SHAP-8A2BE2)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest&logoColor=white)

An end-to-end machine learning project that predicts hotel booking cancellations and quantifies their economic impact. Built with XGBoost, explained with SHAP, and deployed as an interactive Streamlit web app.

---

## The Problem

Hotel cancellations are a major source of revenue loss in the hospitality industry. In this dataset alone, **32.8% of bookings are cancelled**, leaving hotels with empty rooms and no time to resell them. Without a way to anticipate which bookings are at risk, hotels operate reactively, absorbing the loss after it happens.

This project builds a **predictive model that identifies high-risk bookings before check-in**, enabling hotels to take targeted actions (request deposits, send reminders) and recover a significant portion of otherwise lost revenue.

---

## Key Results

### Model Performance (Test Set — 7,255 unseen bookings)

| Metric | Score |
|---|---|
| **ROC-AUC** | **0.9579** |
| PR-AUC (Average Precision) | 0.9318 |
| F1 Score (Canceled class) | 0.8375 |
| Balanced Accuracy | 0.8840 |
| MCC | 0.7553 |

```
              precision    recall  f1-score   support

Not Canceled     0.93      0.90      0.92      4878
    Canceled     0.81      0.87      0.84      2377

    accuracy                         0.89      7255
```

### Risk Bucket Accuracy

The model assigns each booking to a risk tier. Here's how well the buckets separate actual cancellers on the test set:

| Predicted Risk | Bookings | Actual Cancellation Rate |
|---|---|---|
| Low (< 30%) | 4,042 | **3.8%** |
| Medium (30–59%) | 900 | **27.0%** |
| High (>= 60%) | 2,313 | **85.6%** |

The model effectively separates safe bookings from risky ones — only 3.8% of "Low risk" bookings actually cancel, while 85.6% of "High risk" ones do.

### Economic Impact Simulation

Full analysis in the [economic impact notebook](notebooks/economic_impact_analysis.ipynb).

By applying simple business rules to the model's predictions on the test set, we simulate the financial value of acting on each risk tier. The assumptions used:

| Parameter | Value | Rationale |
|---|---|---|
| Deposit (high risk) | 50% of booking value | Kept by the hotel if the guest cancels |
| Email recovery rate (medium risk) | 15% of would-be cancellers | Fraction nudged into showing up by a reminder |
| Email cost | EUR 0 (negligible) | Automated email platform cost |
| Low risk | No action | — |

**Results on the test set:**

| Action | Bookings Targeted | Revenue Recovered |
|---|---|---|
| **50% deposit** on high-risk bookings | 2,313 | **EUR 353,673** |
| **Reminder email** to medium-risk bookings | 900 | **EUR 12,691** |
| **Total recovered** | 3,213 | **EUR 366,364** |

> **43.5% of total cancellation losses recovered** (EUR 366,364 out of EUR 843,231 lost to cancellations in the test set).

![Economic Impact — % of Total Cancellation Loss Recovered](images/economic_impact_pct.png)

---

## How It Works

### Streamlit Application

The app provides an interactive interface where hotel staff can input booking details and get an instant cancellation risk assessment:

1. **Input** — Enter booking details in the sidebar (guest info, stay details, pricing, booking channel)
2. **Predict** — The app runs the booking through the trained XGBoost model
3. **Risk Assessment** — Displays the cancellation probability with a color-coded risk level (Low / Medium / High)
4. **Actionable Suggestions** — Based on the risk tier, the app recommends specific actions (e.g., request a deposit, send a reminder email)
5. **SHAP Explanation** — Shows which factors are driving the prediction (risk factors vs. protective factors), so staff can understand *why* a booking is flagged

### ML Pipeline

```
Raw booking data (17 features)
        │
        ▼
Feature Engineering (44 features)
  ├── Log transform (lead_time)
  ├── Binary flags (previous cancellations/bookings)
  ├── Cyclical encoding (arrival day → sin/cos)
  └── One-hot encoding (meal plan, market segment, room type, month)
        │
        ▼
XGBoost Classifier (GridSearchCV-tuned)
        │
        ▼
Prediction + SHAP explanation
```

### Model Development Process

Detailed in the [exploration & model selection notebook](notebooks/Exploration_and_Baseline(+final_model).ipynb):

1. **EDA** — Target distribution (67/33 split), feature distributions, correlation analysis (Pearson + Cramer's V)
2. **Feature engineering** — Log transforms, binary flags, cyclical date encoding, one-hot encoding
3. **Baseline** — Logistic Regression (ROC-AUC: 0.86)
4. **Tree models** — Random Forest (0.95) and XGBoost (0.95) with default params
5. **Regularization** — Reduced overfitting gap from 0.04 to 0.005
6. **Hyperparameter tuning** — GridSearchCV (162 candidates x 5 folds = 810 fits)
7. **Final model** — Retrained on train+val, evaluated once on held-out test set (ROC-AUC: **0.9579**)

The [economic impact notebook](notebooks/economic_impact_analysis.ipynb) then simulates the financial value of deploying the model with concrete business assumptions.

---

## Project Structure

```
Hotel Reservations/
├── app.py                          # Streamlit web application
├── requirements.txt                # Python dependencies
├── data/
│   └── Hotel Reservations.csv      # Dataset (Kaggle — see below)
├── images/
│   └── economic_impact_pct.png     # Chart embedded in README
├── models/
│   └── xgb_model.joblib            # Trained model artifact
├── notebooks/
│   ├── Exploration_and_Baseline(+final_model).ipynb   # EDA, feature engineering, model development
│   └── economic_impact_analysis.ipynb                 # Financial impact simulation
├── src/
│   ├── preprocessing.py            # Shared feature engineering pipeline (44 features)
│   ├── train.py                    # Model training script
│   └── explain.py                  # SHAP-based prediction explainability
└── tests/
    ├── conftest.py                 # Shared test fixtures
    ├── test_preprocessing.py       # Feature engineering tests (17 tests)
    └── test_model.py               # Model & prediction tests (8 tests)
```

---

## Setup

```bash
# Clone the repository
git clone https://github.com/riccardodemo/Hotel-Reservations.git
cd Hotel-Reservations

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

### Retrain the model (optional)

```bash
python -m src.train
```

### Run tests

```bash
python -m pytest tests/ -v
```

---

## Tech Stack

- **Python** — pandas, NumPy, scikit-learn
- **XGBoost** — gradient-boosted tree classifier
- **SHAP** — model explainability (TreeExplainer)
- **Streamlit** — interactive web application
- **pytest** — unit and integration tests

## Dataset

[Hotel Reservations Dataset](https://www.kaggle.com/datasets/ahsan81/hotel-reservations-classification-dataset) from Kaggle — 36,275 bookings with 19 features from INN Hotels Group.
