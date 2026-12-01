"""
Module 5 — Live Prediction Challenge
======================================
Demonstrates the trained model on a real, never-seen match from the hold-out
set.  Prints predicted win probabilities and compares to the actual result.

The "live" match is selected by index from the hold-out set.  MATCH_INDEX can
be changed to any integer 0 .. len(holdout)-1 to try different matches.

Run:
    python src/predict_match.py
"""

import pathlib
import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).parent.parent
MODEL_PATH = ROOT / "models" / "rf_model.pkl"
FEATURES_PATH = ROOT / "data" / "features.parquet"
CLEANED_PATH = ROOT / "data" / "cleaned.parquet"

FEATURE_COLS = [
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

# Index into the hold-out set (0-based).  Change to try different matches.
MATCH_INDEX = 2   # Goffin D. vs Herbert P.H., 2021-01-07


def predict_match(match_index: int = MATCH_INDEX) -> dict:
    """
    Load model, select a hold-out match, predict probabilities, compare to
    actual result. Returns a dict with keys:
        p1_name, p2_name, p1_rank, p2_rank,
        p1_win_prob, p2_win_prob, actual_winner, correct
    """
    pipeline = joblib.load(MODEL_PATH)

    features_df = pd.read_parquet(FEATURES_PATH)
    cleaned_df  = pd.read_parquet(CLEANED_PATH)

    holdout_feat = features_df[features_df["split"] == "holdout"].reset_index(drop=True)
    holdout_meta = cleaned_df[cleaned_df["split"] == "holdout"].reset_index(drop=True)

    if match_index >= len(holdout_feat):
        raise IndexError(
            f"match_index={match_index} out of range (holdout has {len(holdout_feat)} rows)"
        )

    row_feat = holdout_feat.iloc[match_index]
    row_meta = holdout_meta.iloc[match_index]

    # Build feature vector
    X = row_feat[FEATURE_COLS].values.reshape(1, -1)

    # Predict
    proba = pipeline.predict_proba(X)[0]   # [P(p2_wins), P(p1_wins)]
    p1_prob = float(proba[1])
    p2_prob = float(proba[0])

    actual_p1_wins = int(row_feat["player1_wins"])
    predicted_p1_wins = 1 if p1_prob >= 0.5 else 0
    correct = predicted_p1_wins == actual_p1_wins

    return {
        "p1_name": row_meta["Player_1"],
        "p2_name": row_meta["Player_2"],
        "p1_rank": int(row_meta["Rank_1"]) if pd.notna(row_meta["Rank_1"]) else "N/A",
        "p2_rank": int(row_meta["Rank_2"]) if pd.notna(row_meta["Rank_2"]) else "N/A",
        "date": str(row_meta["Date"].date()),
        "surface": row_meta["Surface"],
        "round": row_meta["Round"],
        "p1_win_prob": round(p1_prob, 4),
        "p2_win_prob": round(p2_prob, 4),
        "actual_winner": row_meta["Player_1"] if actual_p1_wins else row_meta["Player_2"],
        "correct": correct,
    }


def print_report(result: dict) -> None:
    sep = "=" * 60
    print(f"\n{sep}")
    print("  LIVE PREDICTION CHALLENGE — HOLD-OUT MATCH REPORT")
    print(sep)
    print(f"  Date    : {result['date']}")
    print(f"  Surface : {result['surface']}    Round: {result['round']}")
    print()
    print(f"  {'Player':<25} {'Rank':>6}   {'Win Probability':>16}")
    print(f"  {'-'*25} {'-'*6}   {'-'*16}")
    p1_bar = "#" * int(result["p1_win_prob"] * 20)
    p2_bar = "#" * int(result["p2_win_prob"] * 20)
    print(f"  {result['p1_name']:<25} {str(result['p1_rank']):>6}   "
          f"{result['p1_win_prob']*100:>6.1f}%  [{p1_bar:<20}]")
    print(f"  {result['p2_name']:<25} {str(result['p2_rank']):>6}   "
          f"{result['p2_win_prob']*100:>6.1f}%  [{p2_bar:<20}]")
    print()
    print(f"  Actual winner : {result['actual_winner']}")
    verdict = "CORRECT ✓" if result["correct"] else "INCORRECT ✗"
    print(f"  Model verdict : {verdict}")
    print(sep + "\n")


def main():
    result = predict_match(MATCH_INDEX)
    print_report(result)
    return result


if __name__ == "__main__":
    main()
