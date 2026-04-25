"""
SafeRoute AI - REST Backend
Phase 3: FastAPI inference API

Provides the /predict_route endpoint for real-time safety predictions
with SHAP explainability.
"""

import os
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load model artifacts
try:
    model = joblib.load(os.path.join(MODEL_DIR, "safety_model.joblib"))
    explainer = joblib.load(os.path.join(MODEL_DIR, "shap_explainer.joblib"))
    feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.joblib"))
    print("✅ Model and SHAP explainer loaded successfully.")
except Exception as e:
    print(f"⚠️  Could not load model artifacts: {e}")
    print("   Run model_trainer.py first!")
    model = None
    explainer = None
    feature_cols = None

# ---------------------------------------------------------------------------
# Import shared data from pipeline
# ---------------------------------------------------------------------------
from data_pipeline import (
    BUS_STOPS,
    POLICE_STATIONS,
    simulate_5g_crs_load,
    get_crime_rate,
    compute_police_proximity,
    compute_lighting_status,
)

# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="SafeRoute AI",
    description="Public Transport Safety Analytics API with Explainable AI",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class RouteRequest(BaseModel):
    origin: str = "HSR Layout BDA Complex"
    destination: str = "Bellandur Eco Space"
    departure_time: str = "18:00"


class StopDetail(BaseModel):
    stop_id: int
    stop_name: str
    latitude: float
    longitude: float
    safety_score: float
    crime_rate: float
    crowd_density: float
    police_proximity: float
    lighting_status: int


class RouteResponse(BaseModel):
    overall_safety_score: float
    safety_grade: str
    route_details: list[StopDetail]
    recommended_alternative: dict
    shap_breakdown: dict
    departure_hour: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "version": "1.0.0",
    }


@app.post("/predict_route", response_model=RouteResponse)
async def predict_route(request: RouteRequest):
    """
    Predict route safety and provide SHAP explainability breakdown.
    """
    if model is None or explainer is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run model_trainer.py first.",
        )

    # Parse hour from departure_time
    try:
        hour = int(request.departure_time.split(":")[0])
        if not (0 <= hour <= 23):
            raise ValueError
    except (ValueError, IndexError):
        raise HTTPException(
            status_code=400,
            detail="departure_time must be in HH:MM format (e.g., '18:00')",
        )

    rng = np.random.default_rng(seed=hour * 100 + 7)

    # Build features for each stop
    stop_details = []
    feature_rows = []

    for _, stop in BUS_STOPS.iterrows():
        crime = get_crime_rate(stop.stop_id, hour, rng)
        crowd = simulate_5g_crs_load(hour, rng)
        police_km = compute_police_proximity(stop.latitude, stop.longitude)
        lighting = compute_lighting_status(stop.latitude, stop.longitude)

        features = {
            "time_of_day": hour,
            "crime_rate": round(crime, 2),
            "5g_crowd_density": round(crowd, 2),
            "police_proximity": round(police_km, 4),
            "lighting_status": lighting,
        }
        feature_rows.append(features)

        stop_details.append({
            "stop_id": stop.stop_id,
            "stop_name": stop.stop_name,
            "latitude": stop.latitude,
            "longitude": stop.longitude,
            "crime_rate": round(crime, 2),
            "crowd_density": round(crowd, 2),
            "police_proximity": round(police_km, 4),
            "lighting_status": lighting,
            "safety_score": 0.0,  # placeholder, filled after prediction
        })

    # Run predictions
    X = pd.DataFrame(feature_rows, columns=feature_cols)
    predictions = model.predict(X)
    predictions = np.clip(predictions, 0, 10)

    for i, pred in enumerate(predictions):
        stop_details[i]["safety_score"] = round(float(pred), 2)

    overall_score = round(float(np.mean(predictions)), 2)

    # Safety grade
    if overall_score > 7:
        grade = "Safe"
    elif overall_score > 4:
        grade = "Moderate"
    else:
        grade = "Unsafe"

    # SHAP values — compute for all stops and average
    shap_values = explainer.shap_values(X)
    avg_shap = np.mean(shap_values, axis=0)
    shap_breakdown = {
        col: round(float(val), 3) for col, val in zip(feature_cols, avg_shap)
    }

    # Recommended alternative
    if overall_score < 7:
        alt_score = round(min(overall_score + np.random.uniform(1.5, 3.0), 10.0), 1)
        recommended = {
            "route": "Via Sarjapur Road – Marathahalli Bridge",
            "estimated_score": alt_score,
            "reason": "Lower crime rate, better lighting, higher pedestrian density",
        }
    else:
        recommended = {
            "route": "Current route is the safest option",
            "estimated_score": overall_score,
            "reason": "No safer alternative needed",
        }

    return RouteResponse(
        overall_safety_score=overall_score,
        safety_grade=grade,
        route_details=[StopDetail(**s) for s in stop_details],
        recommended_alternative=recommended,
        shap_breakdown=shap_breakdown,
        departure_hour=hour,
    )


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
