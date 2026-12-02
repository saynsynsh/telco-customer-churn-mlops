"""
Training Experiment Script
TODO: Implement the full pipeline below
Read config and run: load data -> features -> train -> evaluate -> save
"""
import os
import sys
from pathlib import Path
import json
import tempfile

import joblib
import mlflow
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_config, load_csv, split_data, create_data_version
from src.features.build_features import scale_features, select_features
from src.models.train_model import train_model, evaluate_model, save_model
from src.monitoring.drift_detection import detect_drift_ks, detect_drift_mean_shift


def _resolve_path(project_root, configured_path):
    path = Path(configured_path)
    return path if path.is_absolute() else project_root / path


def _prepare_features(X_train, y_train, X_test, scaling, feature_selection_k):
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test, method=scaling)
    X_train_selected, X_test_selected, selector = select_features(
        X_train_scaled, y_train, X_test_scaled, k=feature_selection_k
    )
    return X_train_selected, X_test_selected, scaler, selector


def _make_model_bundle(model, scaler, selector, feature_names):
    selected_names = [
        name for name, selected in zip(feature_names, selector.get_support()) if selected
    ]
    return {
        "model": model,
        "scaler": scaler,
        "selector": selector,
        "feature_names": list(feature_names),
        "selected_feature_names": selected_names,
    }


def _write_drift_report(reference_data, current_data, config, output_path):
    monitoring_config = config.get("monitoring", {})
    ks_alpha = float(monitoring_config.get("ks_alpha", 0.05))
    mean_shift_threshold = float(monitoring_config.get("drift_threshold", 0.3))
    feature_results = []

    shared_columns = [
        column for column in reference_data.columns
        if column in current_data.columns and column != config["data"].get("target_column", "churn")
    ]

    for column in shared_columns:
        if not pd.api.types.is_numeric_dtype(reference_data[column]):
            continue
        ks_result = detect_drift_ks(reference_data[column], current_data[column], threshold=ks_alpha)
        mean_result = detect_drift_mean_shift(
            reference_data[column], current_data[column], threshold=mean_shift_threshold
        )
        feature_drift = bool(ks_result["drift_detected"] or mean_result["drift_detected"])
        feature_results.append({
            "feature": column,
            "ks_test": ks_result,
            "mean_shift": mean_result,
            "drift_detected": feature_drift,
            "drift_score": max(ks_result["statistic"], mean_result["drift_score"]),
        })

    affected_features = [item["feature"] for item in feature_results if item["drift_detected"]]
    overall_score = max((item["drift_score"] for item in feature_results), default=0.0)
    drift_detected = bool(affected_features)
    if not drift_detected:
        recommendation = "No clear feature drift was detected. Keep monitoring the incoming data."
        severity = "low"
    elif overall_score >= 1.0:
        recommendation = "Review the affected features and compare recent data with the reference dataset before using the current model for new data."
        severity = "high"
    else:
        recommendation = "Review the affected features and consider retraining the model after checking the quality of the new data."
        severity = "moderate"

    report = {
        "reference_dataset": "dataset_v1.csv",
        "current_dataset": "dataset_v2.csv",
        "ks_alpha": ks_alpha,
        "mean_shift_threshold": mean_shift_threshold,
        "drift_detected": drift_detected,
        "affected_features": affected_features,
        "drift_score": float(overall_score),
        "severity": severity,
        "recommended_action": recommendation,
        "features": feature_results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=4)
    return report


def run_pipeline(config_path="config/config.yaml"):
    """Run the full ML pipeline.
    TODO: Implement the following steps:
    1. Load config from config.yaml
    2. Load data from CSV (or generate sample data if file not found)
    3. Create data version (v1)
    4. Split data into train/test
    5. Scale features
    6. Select features
    7. Train model
    8. Evaluate model
    9. Save model with metadata
    10. Print results
    """
    config_file = _resolve_path(PROJECT_ROOT, config_path)
    config = load_config(config_file)
    data_config = config.get("data", {})
    feature_config = config.get("features", {})
    model_config = config.get("model", {})
    experiment_config = config.get("experiments", {})

    raw_path = _resolve_path(PROJECT_ROOT, data_config.get("raw_path", "data/raw"))
    train_path = raw_path / data_config.get("train_file", "dataset_v1.csv")
    drift_path = raw_path / data_config.get("drift_file", "dataset_v2.csv")
    target_column = data_config.get("target_column", "churn")

    training_data = load_csv(train_path)
    drift_data = load_csv(drift_path)
    data_versions_dir = PROJECT_ROOT / "data_versions"
    create_data_version(training_data, "v1", "Reference dataset used to train and evaluate the model.", data_versions_dir)
    create_data_version(drift_data, "v2", "Second dataset used to check feature drift against v1.", data_versions_dir)

    X_train, X_test, y_train, y_test = split_data(
        training_data,
        target_column=target_column,
        test_size=float(data_config.get("test_size", 0.2)),
        random_state=int(data_config.get("random_state", 42)),
    )
    feature_selection_k = int(feature_config.get("feature_selection_k", 10))
    configured_model_type = str(model_config.get("type", "random_forest"))
    configured_params = dict(model_config.get("params", {}))

    model_specs = [(configured_model_type, configured_params)]
    candidate_params = {
        "random_forest": {
            "n_estimators": 200,
            "class_weight": "balanced",
            "random_state": int(data_config.get("random_state", 42)),
        },
        "logistic_regression": {
            "max_iter": 1000,
            "class_weight": "balanced",
            "random_state": int(data_config.get("random_state", 42)),
        },
        "svm": {
            "C": 1.0,
            "kernel": "rbf",
            "probability": True,
            "class_weight": "balanced",
            "random_state": int(data_config.get("random_state", 42)),
        },
    }
    for candidate in ("random_forest", "logistic_regression", "svm"):
        if candidate != configured_model_type and len(model_specs) < 3:
            model_specs.append((candidate, candidate_params[candidate]))

    tracking_value = experiment_config.get("mlflow_tracking_uri", "mlruns")
    tracking_path = Path(tracking_value)
    tracking_uri = tracking_value if "://" in str(tracking_value) else _resolve_path(PROJECT_ROOT, tracking_path).resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_config.get("experiment_name", "mlops_homework_01"))

    final_bundle = None
    final_metrics = None
    run_results = []
    for model_type, params in model_specs:
        scaling = "none" if model_type == "random_forest" else feature_config.get("scaling", "standard")
        X_train_ready, X_test_ready, scaler, selector = _prepare_features(
            X_train, y_train, X_test, scaling, feature_selection_k
        )
        model = train_model(X_train_ready, y_train, model_type, params)
        metrics = evaluate_model(model, X_test_ready, y_test)
        bundle = _make_model_bundle(model, scaler, selector, X_train.columns)

        with mlflow.start_run(run_name=f"{model_type}_v1"):
            mlflow.log_params({
                "model_type": model_type,
                "data_version": "v1",
                "test_size": float(data_config.get("test_size", 0.2)),
                "random_state": int(data_config.get("random_state", 42)),
                "scaling": scaling,
                "feature_selection_k": feature_selection_k,
            })
            for key, value in params.items():
                mlflow.log_param(f"model_{key}", str(value))
            mlflow.log_metrics(metrics)
            with tempfile.TemporaryDirectory() as temporary_directory:
                artifact_path = Path(temporary_directory) / "model.joblib"
                joblib.dump(bundle, artifact_path)
                mlflow.log_artifact(str(artifact_path), artifact_path="model")

        run_results.append({"model_type": model_type, **metrics})
        if model_type == configured_model_type:
            final_bundle = bundle
            final_metrics = metrics

    if final_bundle is None or final_metrics is None:
        raise RuntimeError("The configured model was not trained successfully.")

    model_version = "1.0.0"
    model_output_dir = PROJECT_ROOT / "models"
    save_model(final_bundle, final_metrics, "v1", model_version, model_output_dir)

    report = _write_drift_report(
        training_data.drop(columns=[target_column]),
        drift_data.drop(columns=[target_column]),
        config,
        PROJECT_ROOT / "experiments" / "drift_report.json",
    )

    results = {
        "training_rows": int(len(training_data)),
        "drift_rows": int(len(drift_data)),
        "selected_model": configured_model_type,
        "metrics": final_metrics,
        "mlflow_runs": run_results,
        "drift_detected": report["drift_detected"],
        "affected_features": report["affected_features"],
        "model_path": str(model_output_dir / "model.joblib"),
    }
    logs_dir = _resolve_path(PROJECT_ROOT, config.get("monitoring", {}).get("log_path", "experiments/logs"))
    logs_dir.mkdir(parents=True, exist_ok=True)
    with (logs_dir / "last_run_summary.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=4)

    print(json.dumps(results, ensure_ascii=False, indent=4))
    return results


if __name__ == "__main__":
    run_pipeline()
