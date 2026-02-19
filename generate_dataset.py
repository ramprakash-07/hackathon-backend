"""
generate_dataset.py — Create a balanced synthetic ecosystem dataset
====================================================================
Produces 1000 samples with ~50 / 50 intrusion split.  The intrusion
probability is driven by realistic correlations:

  • distance_km   → strong negative effect (closer = more risk)
  • vsg (high)    → increases risk  (vegetation stress pushes animals)
  • historical_intrusion (high) → increases risk
  • season        → mild seasonal effect

Adds 7-day NDVI trend columns (ndvi_day_1 … ndvi_day_7) per sample
so the model can learn temporal stress patterns.

Run:  python backend/generate_dataset.py
"""

import numpy as np
import pandas as pd
import os

# ── Config ──────────────────────────────────────────────────────────────────
N_SAMPLES = 1000
BASELINE_MEAN = 0.7
BASELINE_STD = 0.1
SEED = 42
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "synthetic_ecosystem_data.csv")

np.random.seed(SEED)


def generate():
    # ── Raw features ────────────────────────────────────────────────────
    agri_ndvi = np.random.uniform(0.25, 0.85, N_SAMPLES)
    forest_ndvi = np.random.uniform(0.40, 0.95, N_SAMPLES)
    distance_km = np.random.uniform(0.3, 10.0, N_SAMPLES)
    season = np.random.randint(0, 4, N_SAMPLES)            # 0-3
    historical_intrusion = np.random.randint(0, 6, N_SAMPLES)  # 0-5

    # ── Derived features ────────────────────────────────────────────────
    vsd_agri = (agri_ndvi - BASELINE_MEAN) / BASELINE_STD
    vsd_forest = (forest_ndvi - BASELINE_MEAN) / BASELINE_STD
    vsg = vsd_agri - vsd_forest
    normalized_distance = 1.0 / (1.0 + distance_km)

    # ── 7-day NDVI trend per sample ─────────────────────────────────────
    # Simulate a daily trend: base NDVI ± small daily drift.
    # A negative slope means the crop is deteriorating → more stress.
    ndvi_trends = np.zeros((N_SAMPLES, 7))
    trend_slopes = np.random.normal(0, 0.015, N_SAMPLES)  # daily slope
    for d in range(7):
        noise = np.random.normal(0, 0.01, N_SAMPLES)
        ndvi_trends[:, d] = np.clip(
            agri_ndvi + trend_slopes * (d - 3) + noise, 0, 1
        )

    # ndvi_trend  = slope of the 7-day trend (fitted via polyfit per row)
    days = np.arange(7, dtype=float)
    ndvi_trend = np.array([np.polyfit(days, ndvi_trends[i], 1)[0] for i in range(N_SAMPLES)])

    # stress_trend = slope of VSD over the 7 days
    vsd_trends = (ndvi_trends - BASELINE_MEAN) / BASELINE_STD
    stress_trend = np.array([np.polyfit(days, vsd_trends[i], 1)[0] for i in range(N_SAMPLES)])

    # ── CEII (Composite Ecosystem Impact Index) centred ~ 0 ─────────────
    ceii = (
        0.35 * vsg
        + 0.30 * (normalized_distance * 10 - 1.5)
        + 0.20 * (historical_intrusion - 2.5)
        + 0.15 * (season - 1.5)
    )
    ceii = (ceii - ceii.mean()) / (ceii.std() + 1e-9)  # z-score → centred

    # ── Intrusion label — balanced via logistic probability ─────────────
    # Build a log-odds score from the features with realistic signs:
    logit = (
        -1.8 * distance_km / 10.0           # closer → more risk
        +  0.8 * np.abs(vsg) / 5.0          # high |VSG| → more risk
        +  0.6 * historical_intrusion / 5.0  # past events → more risk
        +  0.3 * (season == 2).astype(float) # summer bump
        -  2.0 * ndvi_trend                  # declining NDVI → more risk
    )
    # Shift the logit so mean probability ≈ 0.5  (balanced classes)
    logit = logit - np.median(logit)
    prob = 1.0 / (1.0 + np.exp(-4.0 * logit))  # sigmoid with gain
    intrusion = (np.random.rand(N_SAMPLES) < prob).astype(int)

    # ── Assemble DataFrame ──────────────────────────────────────────────
    df = pd.DataFrame({
        "agri_ndvi": agri_ndvi,
        "forest_ndvi": forest_ndvi,
        "distance_km": distance_km,
        "season": season,
        "historical_intrusion": historical_intrusion,
        "vsd_agri": vsd_agri,
        "vsd_forest": vsd_forest,
        "vsg": vsg,
        "normalized_distance": normalized_distance,
        "ceii": ceii,
        "ndvi_trend": ndvi_trend,
        "stress_trend": stress_trend,
        "intrusion": intrusion,
    })

    # Append the 7-day NDVI columns
    for d in range(7):
        df[f"ndvi_day_{d + 1}"] = ndvi_trends[:, d]

    # ── Save ────────────────────────────────────────────────────────────
    df.to_csv(OUT_PATH, index=False)
    print(f"[generate] Saved {N_SAMPLES} samples → {OUT_PATH}")

    # ── Print class balance ─────────────────────────────────────────────
    counts = df["intrusion"].value_counts().sort_index()
    print("\n── Class Distribution ─────────────────────")
    print(f"  No intrusion (0) : {counts[0]}  ({counts[0]/N_SAMPLES*100:.1f}%)")
    print(f"  Intrusion    (1) : {counts[1]}  ({counts[1]/N_SAMPLES*100:.1f}%)")
    print(f"  CEII mean        : {df['ceii'].mean():.4f}")
    print(f"  CEII std         : {df['ceii'].std():.4f}")
    print("────────────────────────────────────────────\n")


if __name__ == "__main__":
    generate()
