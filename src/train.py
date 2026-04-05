"""Train the XGBoost cancellation-prediction model and save the artifact.

Usage
-----
    python -m src.train

The script reads ``data/Hotel Reservations.csv``, applies the shared
feature-engineering pipeline, trains an XGBClassifier with the best
hyperparameters found via GridSearchCV in the exploration notebook, and
persists the model to ``models/xgb_model.joblib``.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.preprocessing import EXPECTED_FEATURES, engineer_features

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "Hotel Reservations.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "xgb_model.joblib"

# ---------------------------------------------------------------------------
# Best hyperparameters (from GridSearchCV in the notebook)
# ---------------------------------------------------------------------------
BEST_PARAMS = {
    "colsample_bytree": 0.9,
    "learning_rate": 0.1,
    "max_depth": 7,
    "n_estimators": 200,
    "subsample": 0.9,
}


def main() -> None:
    # ── 1. Load data ──────────────────────────────────────────────
    print(f"Loading data from {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH)
    print(f"  Rows: {len(df):,}  Columns: {df.shape[1]}")

    # ── 2. Create target ──────────────────────────────────────────
    y = (df["booking_status"] == "Canceled").astype(int)
    print(f"  Target distribution: {dict(y.value_counts())}")

    # ── 3. Feature engineering ────────────────────────────────────
    X = engineer_features(df)
    assert list(X.columns) == EXPECTED_FEATURES, "Feature mismatch!"
    print(f"  Feature matrix shape: {X.shape}")

    # ── 4. Train / test split ───────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    print(f"\n  Train size: {len(X_train):,}  Test size: {len(X_test):,}")

    scale_pos_weight = float((y_train == 0).sum()) / float((y_train == 1).sum())
    print(f"  scale_pos_weight: {scale_pos_weight:.2f}")

    model = XGBClassifier(
        **BEST_PARAMS,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        verbosity=0,
        eval_metric="auc",
        n_jobs=-1,
    )

    print("  Training XGBoost ...")
    model.fit(X_train, y_train)

    # Evaluate on held-out test set
    y_prob_test = model.predict_proba(X_test)[:, 1]
    auc_test = roc_auc_score(y_test, y_prob_test)
    print(f"  Test ROC-AUC: {auc_test:.4f}")

    # ── 5. Save ───────────────────────────────────────────────────
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
