"""
Module 2 — Feature Engineering
================================
Loads data/cleaned.parquet, engineers ranking-based and match-context features,
encodes categorical columns, and saves the numeric feature matrix to
data/features.parquet.

Feature set (no player names):
  Ranking-based  : rank_diff, rank_ratio, log_rank_diff, pts_diff
  Match context  : surface_enc, court_enc, series_enc, round_enc, best_of

Run:
    python src/feature_engineering.py
"""

import pathlib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).parent.parent
IN_PARQUET = ROOT / "data" / "cleaned.parquet"
OUT_PARQUET = ROOT / "data" / "features.parquet"

# ---------------------------------------------------------------------------
# Encoding maps  (ordinal where natural order exists; numeric label otherwise)
# ---------------------------------------------------------------------------

ROUND_ORDER = {
    "1st Round": 1,
    "2nd Round": 2,
    "3rd Round": 3,
    "4th Round": 4,
    "Round Robin": 2,   # group-stage equivalent (early rounds)
    "Quarterfinals": 5,
    "Semifinals": 6,
    "The Final": 7,
}

# Tournament tier — higher number = more prestigious
SERIES_ORDER = {
    "International": 1,
    "International Gold": 2,
    "ATP250": 3,
    "ATP500": 4,
    "Masters": 5,
    "Masters 1000": 6,
    "Masters Cup": 7,
    "Grand Slam": 8,
}

SURFACE_MAP = {
    "Carpet": 0,
    "Clay": 1,
    "Grass": 2,
    "Hard": 3,
}

COURT_MAP = {
    "Indoor": 0,
    "Outdoor": 1,
}


# Exported constant so tests can import it without duplicating the list
FEATURE_COLS_EXPECTED = [
    "rank_diff",
    "rank_ratio",
    "log_rank_diff",
    "pts_diff",
    "round_enc",
    "series_enc",
    "surface_enc",
    "court_enc",
    "best_of",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform cleaned DataFrame into a numeric feature matrix.
    Player_1 / Player_2 name columns are dropped from the feature set.
    The target (player1_wins) and split column are retained as-is.
    """
    df = df.copy()

    # ---- Impute missing Pts before computing pts_diff ----
    pts1_median = df.loc[df["split"] == "train", "Pts_1"].median()
    pts2_median = df.loc[df["split"] == "train", "Pts_2"].median()
    df["Pts_1"] = df["Pts_1"].fillna(pts1_median)
    df["Pts_2"] = df["Pts_2"].fillna(pts2_median)

    # ---- Impute missing Rank (very few rows) with median ----
    rank1_median = df.loc[df["split"] == "train", "Rank_1"].median()
    rank2_median = df.loc[df["split"] == "train", "Rank_2"].median()
    df["Rank_1"] = df["Rank_1"].fillna(rank1_median)
    df["Rank_2"] = df["Rank_2"].fillna(rank2_median)

    # ---- Ranking-based features ----
    df["rank_diff"] = df["Rank_1"] - df["Rank_2"]
    # Clip ratio denominator to avoid division by zero
    df["rank_ratio"] = df["Rank_1"] / df["Rank_2"].clip(lower=1)
    # Log-rank difference (rankings are always >= 1 after imputation)
    df["log_rank_diff"] = np.log(df["Rank_1"].clip(lower=1)) - np.log(df["Rank_2"].clip(lower=1))
    df["pts_diff"] = df["Pts_1"] - df["Pts_2"]

    # ---- Encode categoricals ----
    df["round_enc"] = df["Round"].map(ROUND_ORDER)
    df["series_enc"] = df["Series"].map(SERIES_ORDER)
    df["surface_enc"] = df["Surface"].map(SURFACE_MAP)
    df["court_enc"] = df["Court"].map(COURT_MAP)

    # ---- Rename Best of for consistency ----
    df = df.rename(columns={"Best of": "best_of"})

    # ---- Select final feature columns (drop raw / name columns) ----
    feature_cols = [
        "rank_diff",
        "rank_ratio",
        "log_rank_diff",
        "pts_diff",
        "round_enc",
        "series_enc",
        "surface_enc",
        "court_enc",
        "best_of",
    ]
    # Keep target and split alongside features
    keep_cols = feature_cols + ["player1_wins", "split"]
    df = df[keep_cols]

    return df


def print_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("FEATURE MATRIX SUMMARY")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print("\nFeature columns and dtypes:")
    feature_cols = [c for c in df.columns if c not in ("player1_wins", "split")]
    print(df[feature_cols].dtypes.to_string())
    print("\nMissing values in feature matrix:")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    print("  None" if missing.empty else missing.to_string())
    print("\nSample statistics:")
    print(df[feature_cols].describe().round(3).to_string())
    print("=" * 60 + "\n")


def main():
    print("Loading cleaned data...")
    df = pd.read_parquet(IN_PARQUET)
    print(f"  Loaded {len(df):,} rows x {len(df.columns)} columns")

    print("Engineering features...")
    features = engineer_features(df)

    print_summary(features)

    OUT_PARQUET.parent.mkdir(exist_ok=True)
    features.to_parquet(OUT_PARQUET, index=False)
    print(f"Saved feature matrix -> {OUT_PARQUET}")
    print(f"Feature columns: {[c for c in features.columns if c not in ('player1_wins','split')]}")


if __name__ == "__main__":
    main()
