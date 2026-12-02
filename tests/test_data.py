"""
Tests for Data Loading Module
TODO: Write pytest tests for the following cases:
"""
import pytest
import pandas as pd
import numpy as np

from src.data.load_data import load_csv, split_data, compute_hash


class TestLoadData:
    """TODO: Implement tests for data loading."""

    def test_load_csv_existing_file(self, tmp_path):
        """Test loading an existing CSV file.
        TODO: Create a temp CSV, load it, check shape
        """
        source = pd.DataFrame({"feature": [1, 2, 3], "churn": [0, 1, 0]})
        csv_path = tmp_path / "sample.csv"
        source.to_csv(csv_path, index=False)
        loaded = load_csv(csv_path)
        assert loaded.shape == (3, 2)
        pd.testing.assert_frame_equal(loaded, source)

    def test_load_csv_missing_file(self, tmp_path):
        """Test that FileNotFoundError is raised for missing file.
        TODO: Call load_csv with nonexistent file, expect exception
        """
        with pytest.raises(FileNotFoundError):
            load_csv(tmp_path / "missing.csv")

    def test_compute_hash(self):
        """Test hash computation is deterministic.
        TODO: Compute hash twice on same data, check they match
        """
        data = pd.DataFrame({"feature": [1, 2, 3], "churn": [0, 1, 0]})
        assert compute_hash(data) == compute_hash(data.copy())
        assert compute_hash(data) != compute_hash(data.iloc[::-1].reset_index(drop=True))


class TestSplitData:
    """TODO: Implement tests for data splitting."""

    @staticmethod
    def sample_data():
        return pd.DataFrame({
            "feature_a": np.arange(50),
            "feature_b": np.arange(50) * 2,
            "churn": [0, 1] * 25,
        })

    def test_split_returns_four_elements(self):
        """Test that split_data returns (X_train, X_test, y_train, y_test).
        TODO: Split sample data, check len(result) == 4
        """
        result = split_data(self.sample_data(), "churn")
        assert len(result) == 4

    def test_split_sizes(self):
        """Test that split sizes are correct with test_size=0.2.
        TODO: Check train has 80% and test has 20% of samples
        """
        X_train, X_test, y_train, y_test = split_data(self.sample_data(), "churn", test_size=0.2)
        assert len(X_train) == 40
        assert len(X_test) == 10
        assert len(y_train) == 40
        assert len(y_test) == 10

    def test_split_reproducible(self):
        """Test that splitting is reproducible with same random_state.
        TODO: Split twice with same random_state, check results match
        """
        first = split_data(self.sample_data(), "churn", random_state=17)
        second = split_data(self.sample_data(), "churn", random_state=17)
        for first_part, second_part in zip(first, second):
            if isinstance(first_part, pd.DataFrame):
                pd.testing.assert_frame_equal(first_part, second_part)
            else:
                pd.testing.assert_series_equal(first_part, second_part)

    def test_feature_shape(self):
        X_train, X_test, _, _ = split_data(self.sample_data(), "churn")
        assert X_train.shape[1] == 2
        assert X_test.shape[1] == 2
