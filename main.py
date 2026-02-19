"""
main.py — FastAPI backend for the Ecosystem Feedback Interpreter
=================================================================
Loads the trained Random Forest model and exposes a /predict endpoint
that returns both current and projected (next-week) intrusion risk.

Start with:  cd backend && uvicorn main:app --reload
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional
import numpy as np
import joblib
import os

# ── App setup ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Ecosystem Feedback Interpreter API",
    description="Predicts current and projected wildlife intrusion risk.",
    version="0.2.0",
)

# ── CORS — allow the React dev server to call this API ──────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load the trained model once at startup ──────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "intrusion_model.pkl")

try:
    model = joblib.load(MODEL_PATH)
    print(f"[startup] Model loaded from {MODEL_PATH}")
except FileNotFoundError:
    model = None
    print(f"[startup] WARNING — {MODEL_PATH} not found. Run train_model.py first.")

# ── Baseline constants (must match training pipeline) ───────────────────────
BASELINE_MEAN = 0.7
BASELINE_STD = 0.1

# Feature order must match train_model.py FEATURE_COLS
FEATURE_ORDER = [
    "vsg",
    "normalized_distance",
    "season",
    "historical_intrusion",
    "ndvi_trend",
    "stress_trend",
]


# ── Request / response schemas ─────────────────────────────────────────────
class PredictRequest(BaseModel):
    """JSON body the frontend sends."""
    agri_ndvi: float = Field(..., ge=0, le=1, description="Agricultural zone NDVI (0–1)")
    forest_ndvi: float = Field(..., ge=0, le=1, description="Forest zone NDVI (0–1)")
    distance_km: float = Field(..., gt=0, description="Distance from forest edge in km")
    season: int = Field(..., ge=0, le=3, description="Season code: 0-3")
    historical_intrusion: int = Field(..., ge=0, description="Past intrusion count")

    # Optional: 7-day NDVI readings for trend calculation.
    # If omitted, ndvi_trend & stress_trend are set to 0 (no trend info).
    ndvi_week: Optional[List[float]] = Field(
        None,
        min_length=7,
        max_length=7,
        description="7-day crop NDVI readings [day1…day7], each 0–1",
    )

    @field_validator("ndvi_week")
    @classmethod
    def validate_ndvi_week(cls, v):
        if v is not None:
            for i, val in enumerate(v):
                if not 0 <= val <= 1:
                    raise ValueError(f"ndvi_week[{i}] = {val} is out of [0, 1]")
        return v


class PredictResponse(BaseModel):
    """JSON body returned to the frontend."""
    current_risk: float
    next_week_risk: float
    risk_level: str
    next_week_risk_level: str
    crop_health_score: int
    forest_health_score: int
    vsg: float
    normalized_distance: float
    ndvi_trend: float
    stress_trend: float


# ── Helpers ─────────────────────────────────────────────────────────────────
def risk_label(prob: float) -> str:
    if prob >= 0.65:
        return "high"
    if prob >= 0.35:
        return "medium"
    return "low"


def compute_trend(ndvi_week: list) -> tuple:
    """Return (ndvi_trend, stress_trend) from a 7-day series."""
    days = np.arange(7, dtype=float)
    arr = np.asarray(ndvi_week)
    ndvi_trend = float(np.polyfit(days, arr, 1)[0])
    vsd_series = (arr - BASELINE_MEAN) / BASELINE_STD
    stress_trend = float(np.polyfit(days, vsd_series, 1)[0])
    return ndvi_trend, stress_trend


# ── /predict endpoint ──────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """
    Compute derived features → predict current risk.
    Then project features 7 days forward → predict next-week risk.
    """
    if model is None:
        raise HTTPException(503, "Model not loaded. Run train_model.py first.")

    # ── Vegetation Stress Deviation & Gradient ──────────────────────────
    vsd_agri = (req.agri_ndvi - BASELINE_MEAN) / BASELINE_STD
    vsd_forest = (req.forest_ndvi - BASELINE_MEAN) / BASELINE_STD
    vsg = vsd_agri - vsd_forest
    normalized_distance = 1.0 / (1.0 + req.distance_km)

    # ── Trend features ──────────────────────────────────────────────────
    if req.ndvi_week is not None:
        ndvi_trend, stress_trend = compute_trend(req.ndvi_week)
    else:
        ndvi_trend, stress_trend = 0.0, 0.0

    # ── Current prediction ──────────────────────────────────────────────
    features_now = np.array([[
        vsg, normalized_distance, req.season,
        req.historical_intrusion, ndvi_trend, stress_trend,
    ]])
    current_risk = float(model.predict_proba(features_now)[0][1])

    # ── Projected next-week prediction ──────────────────────────────────
    # Extrapolate NDVI forward 7 days using the observed trend slope.
    projected_agri_ndvi = np.clip(req.agri_ndvi + ndvi_trend * 7, 0, 1)
    projected_vsd_agri = (projected_agri_ndvi - BASELINE_MEAN) / BASELINE_STD
    projected_vsg = projected_vsd_agri - vsd_forest  # forest assumed stable

    # Accelerate stress trend slightly to model momentum
    projected_stress_trend = stress_trend * 1.15

    features_future = np.array([[
        projected_vsg, normalized_distance, req.season,
        req.historical_intrusion, ndvi_trend, projected_stress_trend,
    ]])
    next_week_risk = float(model.predict_proba(features_future)[0][1])

    # ── Health scores ───────────────────────────────────────────────────
    crop_health = int(round(req.agri_ndvi * 100))
    forest_health = int(round(req.forest_ndvi * 100))

    return PredictResponse(
        current_risk=round(current_risk, 4),
        next_week_risk=round(next_week_risk, 4),
        risk_level=risk_label(current_risk),
        next_week_risk_level=risk_label(next_week_risk),
        crop_health_score=crop_health,
        forest_health_score=forest_health,
        vsg=round(vsg, 4),
        normalized_distance=round(normalized_distance, 4),
        ndvi_trend=round(ndvi_trend, 6),
        stress_trend=round(stress_trend, 6),
    )


# ── Health-check endpoint ──────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}
