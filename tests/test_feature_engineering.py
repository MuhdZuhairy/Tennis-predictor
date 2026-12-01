"""
tests/test_feature_engineering.py
Tests for Module 2 — Feature Engineering (src/feature_engineering.py)
"""
import pathlib
import numpy as np
import pandas as pd
import pytest
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from src.feature_engineering import engineer_features, FEATURE_COLS_EXPECTED

ROOT = pathlib.Path(__file__).parent.parent


@pytest.fixture
def cleaned_sample():
    """Minimal cleaned DataFrame (matches output of clean_data.py)."""
    return pd.DataFrame({
        "Date": pd.to_datetime(["2018-06-01", "2020-07-01", "2022-01-10"]),
        "Series": ["Grand Slam", "Masters 1000", "ATP250"],
        "Court": ["Outdoor", "Outdoor", "Indoor"],
        "Surface": ["Clay", "Hard", "Hard"],
        "Round": ["Semifinals", "Quarterfinals", "1st Round"],
        "Best of": [5, 3, 3],
        "Player_1": ["Nadal R.", "Djokovic N.", "Ruud C."],
        "Player_2": ["Federer R.", "Medvedev D.", "Alcaraz C."],
        "Rank_1": [2.0, 1.0, 5.0],
        "Rank_2": [3.0, 2.0, 1.0],
        "Pts_1": [8000.0, 12000.0, 4500.0],
        "Pts_2": [7000.0, 10000.0, 9000.0],
        "player1_wins": [1, 0, 0],
        "split": ["train", "val", "holdout"],
    })


def test_no_player_name_columns(cleaned_sample):
    result = engineer_features(cleaned_sample)
    for col in ["Player_1", "Player_2"]:
        assert col not in result.columns, f"Player name column '{col}' found in features"


def test_rank_diff_computed_correctly(cleaned_sample):
    result = engineer_features(cleaned_sample)
    expected = cleaned_sample["Rank_1"].values - cleaned_sample["Rank_2"].values
    np.testing.assert_array_almost_equal(result["rank_diff"].values, expected)


def test_all_features_present(cleaned_sample):
    result = engineer_features(cleaned_sample)
    for col in FEATURE_COLS_EXPECTED:
        assert col in result.columns, f"Expected feature '{col}' missing from output"


def test_all_dtypes_numeric(cleaned_sample):
    result = engineer_features(cleaned_sample)
    for col in FEATURE_COLS_EXPECTED:
        assert pd.api.types.is_numeric_dtype(result[col]), f"Column '{col}' is not numeric"


def test_no_missing_values(cleaned_sample):
    result = engineer_features(cleaned_sample)
    missing = result[FEATURE_COLS_EXPECTED].isnull().sum().sum()
    assert missing == 0, f"Feature matrix has {missing} missing values after engineering"


def test_rank_ratio_no_division_by_zero(cleaned_sample):
    # Set Rank_2 to 0 — should not raise ZeroDivisionError
    cleaned_sample.loc[0, "Rank_2"] = 0.0
    result = engineer_features(cleaned_sample)
    assert np.isfinite(result["rank_ratio"].iloc[0])


def test_target_and_split_preserved(cleaned_sample):
    result = engineer_features(cleaned_sample)
    assert "player1_wins" in result.columns
    assert "split" in result.columns


def test_features_parquet_exists():
    parquet = ROOT / "data" / "features.parquet"
    assert parquet.exists(), "data/features.parquet not found — run src/feature_engineering.py first"


def test_features_parquet_shape():
    parquet = ROOT / "data" / "features.parquet"
    df = pd.read_parquet(parquet)
    assert df.shape[0] == 69100, f"Expected 69100 rows, got {df.shape[0]}"
    assert df.shape[1] == 14, f"Expected 14 columns (12 features + target + split), got {df.shape[1]}"
