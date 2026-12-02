"""
Monitoring & Drift Detection Module
TODO: Implement the functions below

NOTE: Do NOT store sensitive information in logs.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats


def log_prediction(prediction, confidence, latency, log_path="experiments/logs"):
    """Log a prediction with structured JSON format.
    TODO: Implement this function
    - Create a log entry with: timestamp, latency, prediction, confidence
    - Append to a daily log file (predictions_YYYY-MM-DD.json)
    - Do NOT store sensitive info (user_id, raw features, etc.)
    """
    destination = Path(log_path)
    destination.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    entry = {
        "timestamp": now.isoformat(),
        "latency": float(latency),
        "prediction": int(prediction),
        "confidence": float(confidence),
    }
    log_file = destination / f"predictions_{now.date().isoformat()}.json"
    with log_file.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return log_file


def detect_drift_ks(reference_data, current_data, threshold=0.05):
    """Detect drift using Kolmogorov-Smirnov test.
    TODO: Implement this function
    - Return dict with: method, statistic, p_value, drift_detected
    """
    reference = np.asarray(reference_data, dtype=float).reshape(-1)
    current = np.asarray(current_data, dtype=float).reshape(-1)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if reference.size < 2 or current.size < 2:
        raise ValueError("Both reference_data and current_data need at least two numeric values.")
    if not 0 < float(threshold) < 1:
        raise ValueError("threshold must be between 0 and 1.")
    result = stats.ks_2samp(reference, current, alternative="two-sided", method="auto")
    p_value = float(result.pvalue)
    return {
        "method": "KS Test",
        "statistic": float(result.statistic),
        "p_value": p_value,
        "drift_detected": bool(p_value < float(threshold)),
    }


def detect_drift_mean_shift(reference_data, current_data, threshold=0.3):
    """Detect drift using mean shift detection.
    TODO: Implement this function
    - Return dict with: method, reference_mean, current_mean, drift_detected
    """
    reference = np.asarray(reference_data, dtype=float).reshape(-1)
    current = np.asarray(current_data, dtype=float).reshape(-1)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if reference.size < 2 or current.size < 2:
        raise ValueError("Both reference_data and current_data need at least two numeric values.")
    if float(threshold) < 0:
        raise ValueError("threshold cannot be negative.")
    reference_mean = float(np.mean(reference))
    current_mean = float(np.mean(current))
    reference_std = float(np.std(reference, ddof=1))
    scale = reference_std if reference_std > np.finfo(float).eps else max(abs(reference_mean), 1.0)
    drift_score = float(abs(current_mean - reference_mean) / scale)
    return {
        "method": "Mean Shift",
        "reference_mean": reference_mean,
        "current_mean": current_mean,
        "drift_score": drift_score,
        "threshold": float(threshold),
        "drift_detected": bool(drift_score > float(threshold)),
    }
