"""
Model Serving Module
TODO: Implement the endpoints below
"""
import time
import joblib
import json
import numpy as np
import pandas as pd
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

from src.monitoring.drift_detection import log_prediction


app = FastAPI(title="ML Model Serving API", version="1.0.0")

MODEL = None
METADATA = None
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PredictionRequest(BaseModel):
    features: List[float]


class PredictionResponse(BaseModel):
    prediction: int
    confidence: float
    latency: float


@app.on_event("startup")
async def startup_event():
    """Load model on startup.
    TODO: Load model.joblib and metadata.json from models/ directory
    """
    global MODEL, METADATA
    model_path = PROJECT_ROOT / "models" / "model.joblib"
    metadata_path = PROJECT_ROOT / "models" / "metadata.json"
    if not model_path.exists() or not metadata_path.exists():
        MODEL = None
        METADATA = None
        return
    MODEL = joblib.load(model_path)
    with metadata_path.open("r", encoding="utf-8") as file:
        METADATA = json.load(file)


@app.get("/health")
def health_check():
    """Health check endpoint.
    TODO: Return status and model_version
    """
    if MODEL is None:
        return {"status": "not_ready", "model_version": None}
    return {
        "status": "ok",
        "model_version": (METADATA or {}).get("model_version"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Make a prediction.
    TODO: Implement prediction logic
    - Use MODEL.predict() and MODEL.predict_proba()
    - Log the prediction using log_prediction()
    - Return PredictionResponse
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="The model is not loaded. Train the model first.")

    bundle = MODEL if isinstance(MODEL, dict) else {"model": MODEL}
    estimator = bundle.get("model")
    if estimator is None:
        raise HTTPException(status_code=500, detail="The saved model artifact is not valid.")

    feature_names = bundle.get("feature_names")
    if feature_names and len(request.features) != len(feature_names):
        raise HTTPException(
            status_code=422,
            detail=f"Expected {len(feature_names)} features, received {len(request.features)}.",
        )

    start_time = time.perf_counter()
    if feature_names:
        transformed = pd.DataFrame([request.features], columns=feature_names)
    else:
        transformed = np.asarray(request.features, dtype=float).reshape(1, -1)

    scaler = bundle.get("scaler")
    if scaler is not None:
        transformed = scaler.transform(transformed)
        if feature_names:
            transformed = pd.DataFrame(transformed, columns=feature_names)
    selector = bundle.get("selector")
    if selector is not None:
        transformed = selector.transform(transformed)
        selected_names = bundle.get("selected_feature_names")
        if selected_names:
            transformed = pd.DataFrame(transformed, columns=selected_names)

    prediction = int(estimator.predict(transformed)[0])
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(transformed)[0]
        class_index = list(estimator.classes_).index(prediction)
        confidence = float(probabilities[class_index])
    else:
        confidence = 1.0
    latency = float(time.perf_counter() - start_time)

    log_path = PROJECT_ROOT / "experiments" / "logs"
    log_prediction(prediction, confidence, latency, log_path=log_path)
    return PredictionResponse(
        prediction=prediction,
        confidence=confidence,
        latency=latency,
    )
