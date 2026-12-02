"""
Data Loading Module
TODO: Implement the functions below
"""
import os
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def load_config(config_path="config/config.yaml"):
    """Load configuration from YAML file.
    TODO: Implement this function
    """
    config_file = Path(config_path)
    if not config_file.is_absolute() and not config_file.exists():
        config_file = Path(__file__).resolve().parents[2] / config_file
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file was not found: {config_file}")
    with config_file.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("The configuration file must contain a YAML mapping.")
    return config


def load_csv(file_path):
    """Load a CSV file into a DataFrame.
    TODO: Implement this function
    - Check if file exists, raise FileNotFoundError if not
    - Return the DataFrame
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"CSV file was not found: {path}")
    data = pd.read_csv(path)
    if data.empty:
        raise ValueError(f"CSV file is empty: {path}")
    return data


def compute_hash(df):
    """Compute SHA-256 hash of a DataFrame for versioning.
    TODO: Implement this function
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("compute_hash expects a pandas DataFrame.")
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    digest.update(json.dumps([str(column) for column in df.columns], ensure_ascii=False).encode("utf-8"))
    digest.update(json.dumps([str(dtype) for dtype in df.dtypes], ensure_ascii=False).encode("utf-8"))
    return digest.hexdigest()


def split_data(df, target_column, test_size=0.2, random_state=42):
    """Split data into train and test sets.
    TODO: Implement this function
    - Use sklearn's train_test_split
    - Return (X_train, X_test, y_train, y_test)
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' does not exist in the dataset.")
    if not 0 < float(test_size) < 1:
        raise ValueError("test_size must be between 0 and 1.")
    X = df.drop(columns=[target_column])
    y = df[target_column]
    if X.empty or y.nunique() < 2:
        raise ValueError("The dataset must contain features and at least two target classes.")
    class_counts = y.value_counts(dropna=False)
    stratify = y if len(class_counts) > 1 and class_counts.min() >= 2 else None
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )


def create_data_version(df, version_id, description, output_dir="data_versions"):
    """Create a versioned snapshot of the data.
    TODO: Implement this function
    - Save metadata to data_versions/metadata.json
    - Metadata should include: version_id, hash, description, n_rows, created_at
    """
    if not version_id:
        raise ValueError("version_id cannot be empty.")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    metadata_path = destination / "metadata.json"

    versions = []
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as file:
            existing = json.load(file)
        if isinstance(existing, list):
            versions = existing
        elif isinstance(existing, dict) and isinstance(existing.get("versions"), list):
            versions = existing["versions"]
        elif isinstance(existing, dict) and "version_id" in existing:
            versions = [existing]

    record = {
        "version_id": str(version_id),
        "hash": compute_hash(df),
        "description": str(description),
        "n_rows": int(len(df)),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    versions = [item for item in versions if item.get("version_id") != str(version_id)]
    versions.append(record)
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump({"versions": versions}, file, ensure_ascii=False, indent=4)
    return record
