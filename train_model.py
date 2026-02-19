"""
train_model.py — Train & save the wildlife intrusion classifier
================================================================
Uses a Random Forest with stratified split + 5-fold CV.
Produces ROC curve and feature-importance plots alongside the
saved model artifact.

Run:  python backend/train_model.py
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    RocCurveDisplay,
)
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving PNGs
import matplotlib.pyplot as plt
import joblib
import os

# ── Constants ───────────────────────────────────────────────────────────────
BASELINE_MEAN = 0.7
BASELINE_STD = 0.1
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "synthetic_ecosystem_data.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "intrusion_model.pkl")
PLOT_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")

# Features the model will use (must match FastAPI feature pipeline)
FEATURE_COLS = [
    "vsg",
    "normalized_distance",
    "season",
    "historical_intrusion",
    "ndvi_trend",
    "stress_trend",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived columns used by the model."""
    df = df.copy()
    df["vsd_agri"] = (df["agri_ndvi"] - BASELINE_MEAN) / BASELINE_STD
    df["vsd_forest"] = (df["forest_ndvi"] - BASELINE_MEAN) / BASELINE_STD
    df["vsg"] = df["vsd_agri"] - df["vsd_forest"]
    df["normalized_distance"] = 1 / (1 + df["distance_km"])

    # ── 7-day NDVI trend features ───────────────────────────────────────
    # If the daily columns exist, compute slope; otherwise fall back to 0.
    day_cols = [f"ndvi_day_{d}" for d in range(1, 8)]
    if all(c in df.columns for c in day_cols):
        days = np.arange(7, dtype=float)
        trends = df[day_cols].values
        df["ndvi_trend"] = np.array(
            [np.polyfit(days, trends[i], 1)[0] for i in range(len(df))]
        )
        vsd_trends = (trends - BASELINE_MEAN) / BASELINE_STD
        df["stress_trend"] = np.array(
            [np.polyfit(days, vsd_trends[i], 1)[0] for i in range(len(df))]
        )
    else:
        df["ndvi_trend"] = 0.0
        df["stress_trend"] = 0.0

    return df


def save_plots(model, X_test, y_test, feature_names):
    """Generate ROC curve and feature-importance bar chart."""
    os.makedirs(PLOT_DIR, exist_ok=True)

    # ── ROC Curve ───────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, color="#4a7c59")
    ax.set_title("ROC Curve — Wildlife Intrusion Model")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "roc_curve.png"), dpi=150)
    plt.close(fig)
    print(f"[plot] ROC curve → plots/roc_curve.png")

    # ── Feature Importance ──────────────────────────────────────────────
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(
        [feature_names[i] for i in idx],
        importances[idx],
        color="#6da67a",
        edgecolor="white",
    )
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance — Random Forest")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "feature_importance.png"), dpi=150)
    plt.close(fig)
    print(f"[plot] Feature importance → plots/feature_importance.png")


def main():
    # ── 1. Load data ────────────────────────────────────────────────────
    print("[train] Loading data …")
    df = pd.read_csv(DATA_PATH)
    print(f"       {len(df)} rows loaded.")

    # ── 2. Feature engineering ──────────────────────────────────────────
    df = engineer_features(df)

    X = df[FEATURE_COLS].values
    y = df["intrusion"].values

    # ── 3. Stratified train / test split ────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── 4. Train Random Forest ──────────────────────────────────────────
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # ── 5. Evaluate ─────────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n── Classification Report ──────────────────")
    print(classification_report(y_test, y_pred, target_names=["No Intrusion", "Intrusion"]))

    acc = model.score(X_test, y_test)
    auc = roc_auc_score(y_test, y_proba)
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")

    # ── 6. 5-Fold Stratified Cross-Validation ──────────────────────────
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    print(f"\n  5-Fold CV ROC-AUC : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── 7. Feature importance ranking ──────────────────────────────────
    print("\n── Feature Importance ─────────────────────")
    for name, imp in sorted(
        zip(FEATURE_COLS, model.feature_importances_), key=lambda x: -x[1]
    ):
        print(f"  {name:25s} {imp:.4f}")
    print("────────────────────────────────────────────\n")

    # ── 8. Save model ──────────────────────────────────────────────────
    joblib.dump(model, MODEL_PATH)
    print(f"[train] Model saved → {MODEL_PATH}")

    # ── 9. Save plots ──────────────────────────────────────────────────
    save_plots(model, X_test, y_test, FEATURE_COLS)


if __name__ == "__main__":
    main()
