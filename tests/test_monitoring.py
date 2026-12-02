"""
Tests for Monitoring Module
TODO: Write pytest tests for the following cases:
"""
import json
import numpy as np

from src.monitoring.drift_detection import (
    detect_drift_ks,
    detect_drift_mean_shift,
    log_prediction,
)


class TestDriftDetection:
    """TODO: Implement tests for drift detection."""

    def test_no_drift_same_distribution(self):
        """Test no drift when reference and current are the same.
        TODO: Pass same data to detect_drift_ks, check drift_detected is False
        """
        data = np.random.default_rng(42).normal(0, 1, 500)
        result = detect_drift_ks(data, data.copy())
        assert result["drift_detected"] is False

    def test_drift_different_distributions(self):
        """Test drift detected for shifted distribution.
        TODO: Pass shifted data to detect_drift_ks, check drift_detected is True
        """
        rng = np.random.default_rng(42)
        reference = rng.normal(0, 1, 500)
        current = rng.normal(2, 1, 500)
        result = detect_drift_ks(reference, current)
        assert result["drift_detected"] is True

    def test_ks_result_structure(self):
        """Test that KS result has correct keys.
        TODO: Check result contains method, statistic, p_value, drift_detected
        """
        result = detect_drift_ks(np.arange(10), np.arange(10) + 1)
        assert {"method", "statistic", "p_value", "drift_detected"}.issubset(result)

    def test_mean_shift_detection(self):
        reference = np.random.default_rng(1).normal(0, 1, 500)
        current = np.random.default_rng(2).normal(2, 1, 500)
        result = detect_drift_mean_shift(reference, current, threshold=0.3)
        assert result["drift_detected"] is True

    def test_prediction_log_does_not_store_features(self, tmp_path):
        log_file = log_prediction(1, 0.87, 0.023, log_path=tmp_path)
        entry = json.loads(log_file.read_text(encoding="utf-8").splitlines()[0])
        assert set(entry) == {"timestamp", "latency", "prediction", "confidence"}
        assert entry["prediction"] == 1
