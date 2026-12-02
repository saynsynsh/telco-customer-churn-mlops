"""
Model Training Module
TODO: Implement the functions below
"""
import os
import json
import joblib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score


def get_model(model_type, params):
    """Get a model instance based on type and parameters.
    TODO: Implement this function
    - model_type: "random_forest", "logistic_regression", or "svm"
    - Return the initialized model
    """
    model_type = str(model_type).lower()
    model_params = dict(params or {})
    if model_type == "random_forest":
        model_params.setdefault("random_state", 42)
        return RandomForestClassifier(**model_params)
    if model_type == "logistic_regression":
        model_params.setdefault("max_iter", 1000)
        return LogisticRegression(**model_params)
    if model_type == "svm":
        model_params.setdefault("probability", True)
        return SVC(**model_params)
    raise ValueError(
        "Unsupported model_type. Choose 'random_forest', 'logistic_regression', or 'svm'."
    )


def train_model(X_train, y_train, model_type, params):
    """Train a model.
    TODO: Implement this function
    - Return the trained model
    """
    model = get_model(model_type, params)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate a trained model.
    TODO: Implement this function
    - Return dict with "accuracy" and "f1_score"
    """
    predictions = model.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1_score": float(f1_score(y_test, predictions, average="binary", zero_division=0)),
    }


def save_model(model, metrics, data_version, model_version, output_dir="models"):
    """Save model and its metadata.
    TODO: Implement this function
    - Save model as model.joblib
    - Save metadata.json with: model_version, created_at, data_version, metric
    """
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model_path = destination / "model.joblib"
    metadata_path = destination / "metadata.json"
    joblib.dump(model, model_path)
    metadata = {
        "model_version": str(model_version),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_version": str(data_version),
        "metric": {key: float(value) for key, value in metrics.items()},
    }
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=4)
    return model_path, metadata_path
