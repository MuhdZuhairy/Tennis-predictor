"""
tests/test_clean_data.py
Tests for Module 1 — Data Preparation (src/clean_data.py)
"""
import pathlib
import numpy as np
import pandas as pd
import pytest
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from src.clean_data import derive_target, clean_features, assign_splits, SENTINEL

ROOT = pathlib.Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def raw_sample():
    """Minimal raw DataFrame that mirrors the real CSV structure."""
    return pd.DataFrame({
        "Tournament": ["Wimbledon", "US Open"],
        "Date": pd.to_datetime(["2019-07-01", "2021-08-30"]),
        "Series": ["Grand Slam", "Grand Slam"],
        "Court": ["Outdoor", "Outdoor"],
        "Surface": ["Grass", "Hard"],
        "Round": ["Semifinals", "The Final"],
        "Best of": [5, 5],
        "Player_1": ["Federer R.", "Djokovic N."],
        "Player_2": ["Nadal R.", "Medvedev D."],
        "Winner": ["Federer R.", "Medvedev D."],
        "Rank_1": [3, 1],
        "Rank_2": [2, 2],
        "Pts_1": [5000, 12000],
        "Pts_2": [6000, 10000],
        "Odd_1": [1.5, 1.3],
        "Odd_2": [2.5, 3.2],
        "Score": ["6-4 6-4", "6-4 6-7 6-4"],
    })


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_derive_target_correct(raw_sample):
    df = derive_target(raw_sample)
    # Row 0: Winner == Player_1 → 1
    assert df.loc[0, "player1_wins"] == 1
    # Row 1: Winner != Player_1 → 0
    assert df.loc[1, "player1_wins"] == 0


def test_derive_target_binary(raw_sample):
    df = derive_target(raw_sample)
    assert set(df["player1_wins"].unique()).issubset({0, 1})


def test_clean_features_drops_leakage(raw_sample):
    df = derive_target(raw_sample)
    cleaned = clean_features(df)
    for col in ["Odd_1", "Odd_2", "Score", "Winner", "Tournament"]:
        assert col not in cleaned.columns, f"Leakage column '{col}' still present"


def test_clean_features_sentinel_replaced(raw_sample):
    # Inject -1 sentinels
    raw_sample.loc[0, "Pts_1"] = SENTINEL
    raw_sample.loc[1, "Rank_2"] = SENTINEL
    df = derive_target(raw_sample)
    cleaned = clean_features(df)
    assert pd.isna(cleaned.loc[0, "Pts_1"]), "Sentinel -1 not replaced with NaN in Pts_1"
    assert pd.isna(cleaned.loc[1, "Rank_2"]), "Sentinel -1 not replaced with NaN in Rank_2"


def test_assign_splits_coverage(raw_sample):
    df = derive_target(raw_sample)
    cleaned = clean_features(df)
    split_df = assign_splits(cleaned)
    total = len(split_df)
    split_total = split_df["split"].isin(["train", "val", "holdout"]).sum()
    assert total == split_total, "Some rows have an unexpected split label"


def test_assign_splits_year_boundaries(raw_sample):
    df = derive_target(raw_sample)
    cleaned = clean_features(df)
    split_df = assign_splits(cleaned)
    # 2019 row → train
    assert split_df.loc[0, "split"] == "train"
    # 2021 row → holdout
    assert split_df.loc[1, "split"] == "holdout"


def test_cleaned_parquet_exists():
    parquet = ROOT / "data" / "cleaned.parquet"
    assert parquet.exists(), "data/cleaned.parquet not found — run src/clean_data.py first"


def test_cleaned_parquet_no_leakage():
    parquet = ROOT / "data" / "cleaned.parquet"
    df = pd.read_parquet(parquet)
    for col in ["Odd_1", "Odd_2", "Score", "Winner", "Tournament"]:
        assert col not in df.columns
