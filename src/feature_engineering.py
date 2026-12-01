"""
Module 2 — Feature Engineering
================================
Loads data/cleaned.parquet, engineers ranking-based, match-context, AND
player-form features, then saves the numeric feature matrix to
data/features.parquet.

Feature set (no player names):
  Ranking-based  : rank_diff, rank_ratio, log_rank_diff, pts_diff
  Match context  : surface_enc, court_enc, series_enc, round_enc, best_of
  Player form    : p1_form_10, p2_form_10, form_diff
                   (win rate over last 10 matches BEFORE this match date)

LEAKAGE GUARD: form features are computed using ONLY matches that occurred
strictly before each row's Date. No future match data bleeds in.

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

# How many recent matches to use for form calculation
FORM_WINDOW = 10

# Fallback form value when a player has no prior matches in the dataset
FORM_DEFAULT = 0.5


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
    "p1_form_10",
    "p2_form_10",
    "form_diff",
]


# ---------------------------------------------------------------------------
# Form feature computation
# ---------------------------------------------------------------------------

def compute_player_form(df: pd.DataFrame, window: int = FORM_WINDOW) -> pd.DataFrame:
    """
    For every match row, compute each player's win rate over their last
    `window` completed matches BEFORE this match's date.

    Strategy:
      1. Build a flat match-result table: one row per player per match
         (players appear as either P1 or P2 in each original row).
      2. Sort by Date.
      3. For each row in the original df, look up both players' histories
         up to (but NOT including) this match and take the last `window`.

    Returns the original df with two new columns:
        p1_form_10  — Player_1's recent win rate  (0.0–1.0)
        p2_form_10  — Player_2's recent win rate  (0.0–1.0)
    """
    df = df.copy()
    df = df.sort_values("Date").reset_index(drop=True)

    # Build flat history: (date, player, won)
    p1_hist = df[["Date", "Player_1", "player1_wins"]].rename(
        columns={"Player_1": "player", "player1_wins": "won"}
    )
    p2_hist = df[["Date", "Player_2", "player1_wins"]].copy()
    p2_hist["won"] = 1 - p2_hist["player1_wins"]   # P2 wins when player1_wins == 0
    p2_hist = p2_hist[["Date", "Player_2", "won"]].rename(columns={"Player_2": "player"})

    history = pd.concat([p1_hist, p2_hist], ignore_index=True)
    history = history.sort_values("Date").reset_index(drop=True)

    # Vectorised rolling form using groupby + shift to avoid leakage.
    # shift(1) ensures only PAST results are used (current match excluded).
    print(f"  Computing form (window={window}) for {len(df):,} rows...")
    history = history.sort_values(["player", "Date"]).reset_index(drop=True)
    history["form"] = (
        history.groupby("player")["won"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )
    history["form"] = history["form"].fillna(FORM_DEFAULT)

    # Build a lookup: (player, date_index) → form
    # Use the original df row index to map back
    # Merge form into df for P1 and P2 separately
    # We need the form value as of the match date — use last known form before that date.
    # Since history is sorted, we can merge_asof on Date per player.
    form_lookup = history[["player", "Date", "form"]].drop_duplicates(
        subset=["player", "Date"], keep="last"
    )

    p1_df = df[["Date", "Player_1"]].rename(columns={"Player_1": "player"})
    p1_df = pd.merge_asof(
        p1_df.sort_values("Date"),
        form_lookup.sort_values("Date"),
        on="Date", by="player", direction="backward",
    ).rename(columns={"form": "p1_form_10"})
    p1_df["p1_form_10"] = p1_df["p1_form_10"].fillna(FORM_DEFAULT)

    p2_df = df[["Date", "Player_2"]].rename(columns={"Player_2": "player"})
    p2_df = pd.merge_asof(
        p2_df.sort_values("Date"),
        form_lookup.sort_values("Date"),
        on="Date", by="player", direction="backward",
    ).rename(columns={"form": "p2_form_10"})
    p2_df["p2_form_10"] = p2_df["p2_form_10"].fillna(FORM_DEFAULT)

    # Restore original row order and attach to df
    df = df.reset_index(drop=True)
    df["p1_form_10"] = p1_df.sort_index()["p1_form_10"].values
    df["p2_form_10"] = p2_df.sort_index()["p2_form_10"].values
    df["form_diff"]  = df["p1_form_10"] - df["p2_form_10"]

    return df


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

    # ---- Player form features (leakage-safe rolling window) ----
    df = compute_player_form(df, window=FORM_WINDOW)

    # ---- Encode categoricals ----
    df["round_enc"]   = df["Round"].map(ROUND_ORDER)
    df["series_enc"]  = df["Series"].map(SERIES_ORDER)
    df["surface_enc"] = df["Surface"].map(SURFACE_MAP)
    df["court_enc"]   = df["Court"].map(COURT_MAP)

    # ---- Rename Best of for consistency ----
    df = df.rename(columns={"Best of": "best_of"})

    # ---- Select final feature columns (drop raw / name columns) ----
    keep_cols = FEATURE_COLS_EXPECTED + ["player1_wins", "split"]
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
    print("\nForm feature statistics:")
    print(df[["p1_form_10", "p2_form_10", "form_diff"]].describe().round(3).to_string())
    print("=" * 60 + "\n")


def main():
    print("Loading cleaned data...")
    df = pd.read_parquet(IN_PARQUET)
    print(f"  Loaded {len(df):,} rows x {len(df.columns)} columns")

    print("Engineering features (including player form)...")
    features = engineer_features(df)

    print_summary(features)

    OUT_PARQUET.parent.mkdir(exist_ok=True)
    features.to_parquet(OUT_PARQUET, index=False)
    print(f"Saved feature matrix -> {OUT_PARQUET}")
    print(f"Feature columns ({len(FEATURE_COLS_EXPECTED)}): {FEATURE_COLS_EXPECTED}")


if __name__ == "__main__":
    main()
