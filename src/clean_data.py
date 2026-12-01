"""
Module 1 — Data Preparation
============================
Reads atp_tennis.csv, cleans it, derives the binary target, removes all
leakage columns, replaces -1 sentinels with NaN, assigns time-based splits,
and writes two output files:

  data/cleaned.parquet  — feature matrix + target + split label
  data/player_lookup.csv — player name -> most-recent rank (for the UI)

Run:
    python src/clean_data.py
"""

import pathlib
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).parent.parent
RAW_CSV = ROOT / "atp_tennis.csv"
OUT_PARQUET = ROOT / "data" / "cleaned.parquet"
OUT_LOOKUP = ROOT / "data" / "player_lookup.csv"


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Columns that must never appear in the feature matrix (leakage or post-match)
LEAKAGE_COLS = ["Odd_1", "Odd_2", "Score", "Winner"]

# High-cardinality column replaced by lower-cardinality 'Series'
DROP_COLS = LEAKAGE_COLS + ["Tournament"]

# Sentinel value used in the raw CSV to represent missing numeric data
SENTINEL = -1


def load_raw(path: pathlib.Path) -> pd.DataFrame:
    """Load the raw CSV and parse the Date column."""
    df = pd.read_csv(path, parse_dates=["Date"])
    return df


def derive_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add binary target: 1 if Player_1 wins, 0 if Player_2 wins."""
    df = df.copy()
    df["player1_wins"] = (df["Winner"] == df["Player_1"]).astype(int)
    return df


def build_player_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a player -> latest ATP ranking lookup table for the Streamlit UI.
    Uses the most recent match row for each player (considering both P1 and P2
    slots), keeping the ranking from that match.

    Returns a DataFrame with columns: player_name, latest_rank, latest_pts.
    """
    # Stack Player_1 and Player_2 into a single series with their ranks/pts
    p1 = df[["Date", "Player_1", "Rank_1", "Pts_1"]].rename(
        columns={"Player_1": "player", "Rank_1": "rank", "Pts_1": "pts"}
    )
    p2 = df[["Date", "Player_2", "Rank_2", "Pts_2"]].rename(
        columns={"Player_2": "player", "Rank_2": "rank", "Pts_2": "pts"}
    )
    combined = pd.concat([p1, p2], ignore_index=True)

    # Replace sentinels before aggregation
    combined["rank"] = combined["rank"].replace(SENTINEL, np.nan)
    combined["pts"] = combined["pts"].replace(SENTINEL, np.nan)

    # Keep the most recent non-null rank for each player
    combined = combined.sort_values("Date", ascending=False)
    lookup = (
        combined.dropna(subset=["rank"])
        .groupby("player", as_index=False)
        .first()[["player", "rank", "pts"]]
        .rename(columns={"rank": "latest_rank", "pts": "latest_pts"})
    )
    lookup["latest_rank"] = lookup["latest_rank"].astype(int)
    return lookup.sort_values("latest_rank").reset_index(drop=True)


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove leakage columns, replace -1 sentinels with NaN in numeric columns,
    and keep Player_1 / Player_2 only as reference (not features).
    """
    df = df.copy()

    # Drop leakage and high-cardinality columns
    df = df.drop(columns=DROP_COLS)

    # Replace -1 sentinel in ranking/points columns with NaN
    for col in ["Rank_1", "Rank_2", "Pts_1", "Pts_2"]:
        df[col] = df[col].replace(SENTINEL, np.nan)

    return df


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a 'split' column based on match year:
      train   : year <= 2019
      val     : year == 2020
      holdout : year >= 2021
    """
    df = df.copy()
    year = df["Date"].dt.year
    df["split"] = "holdout"
    df.loc[year <= 2019, "split"] = "train"
    df.loc[year == 2020, "split"] = "val"
    return df


def print_summary(df: pd.DataFrame) -> None:
    """Print a human-readable summary of the cleaned dataset."""
    print("\n" + "=" * 60)
    print("CLEANED DATASET SUMMARY")
    print("=" * 60)
    print(f"Total rows      : {len(df):,}")
    print(f"Total columns   : {len(df.columns)}")
    print(f"Columns         : {list(df.columns)}")

    print("\n--- Split counts ---")
    print(df["split"].value_counts().to_string())

    print("\n--- Target balance ---")
    vc = df["player1_wins"].value_counts()
    print(f"  player1_wins=1 : {vc.get(1, 0):,}  ({vc.get(1,0)/len(df)*100:.1f}%)")
    print(f"  player1_wins=0 : {vc.get(0, 0):,}  ({vc.get(0,0)/len(df)*100:.1f}%)")

    print("\n--- Missing values (NaN) after sentinel replacement ---")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("  None")
    else:
        print(missing.to_string())
    print("=" * 60 + "\n")


def main():
    print("Loading raw data...")
    df = load_raw(RAW_CSV)
    print(f"  Loaded {len(df):,} rows x {len(df.columns)} columns")

    print("Building player lookup table...")
    lookup = build_player_lookup(df)
    print(f"  {len(lookup):,} unique players found")

    print("Deriving target variable...")
    df = derive_target(df)

    print("Cleaning features (dropping leakage columns, replacing sentinels)...")
    df = clean_features(df)

    print("Assigning time-based splits...")
    df = assign_splits(df)

    print_summary(df)

    # Save outputs
    OUT_PARQUET.parent.mkdir(exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)
    print(f"Saved cleaned data  -> {OUT_PARQUET}")

    lookup.to_csv(OUT_LOOKUP, index=False)
    print(f"Saved player lookup -> {OUT_LOOKUP}")


if __name__ == "__main__":
    main()
