"""
Module 4 — Model Interpretation
=================================
Loads models/rf_model.pkl and data/features.parquet, computes and plots:
  1. Built-in (impurity-based) feature importance
  2. Permutation importance on the validation set

Saves charts to data/ and prints top-5 features from each method.

Run:
    python src/interpret_model.py
"""

import pathlib
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for all environments
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).parent.parent
MODEL_PATH = ROOT / "models" / "rf_model.pkl"
FEATURES_PATH = ROOT / "data" / "features.parquet"
OUT_BUILTIN = ROOT / "data" / "feature_importance_builtin.png"
OUT_PERM = ROOT / "data" / "feature_importance_permutation.png"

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


def plot_importances(importances: np.ndarray, feature_names: list,
                     title: str, out_path: pathlib.Path) -> None:
    """Sort and plot a horizontal bar chart of feature importances."""
    idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        [feature_names[i] for i in idx],
        importances[idx],
        color="steelblue",
        edgecolor="white",
    )
    ax.set_xlabel("Importance")
    ax.set_title(title)
    ax.tick_params(axis="y", labelsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  Saved -> {out_path}")


def main():
    print("Loading model and feature matrix...")
    pipeline = joblib.load(MODEL_PATH)
    df = pd.read_parquet(FEATURES_PATH)

    val = df[df["split"] == "val"]
    X_val = val[FEATURE_COLS].values
    y_val = val["player1_wins"].values
    print(f"  Validation set: {len(X_val):,} rows")

    # ---- Built-in (impurity-based) importance ----
    rf = pipeline.named_steps["clf"]
    builtin_imp = rf.feature_importances_

    print("\n--- Built-in feature importance (top 5) ---")
    builtin_sorted = sorted(
        zip(FEATURE_COLS, builtin_imp), key=lambda x: x[1], reverse=True
    )
    for name, imp in builtin_sorted[:5]:
        print(f"  {name:<20} {imp:.4f}")

    plot_importances(
        builtin_imp, FEATURE_COLS,
        "Built-in Feature Importance (Mean Impurity Decrease)",
        OUT_BUILTIN,
    )

    # ---- Permutation importance ----
    print("\nComputing permutation importance on validation set...")
    perm = permutation_importance(
        pipeline, X_val, y_val,
        n_repeats=10,
        random_state=42,
        scoring="roc_auc",
    )
    perm_imp = perm.importances_mean

    print("--- Permutation importance (top 5) ---")
    perm_sorted = sorted(
        zip(FEATURE_COLS, perm_imp), key=lambda x: x[1], reverse=True
    )
    for name, imp in perm_sorted[:5]:
        print(f"  {name:<20} {imp:.4f}")

    plot_importances(
        perm_imp, FEATURE_COLS,
        "Permutation Feature Importance (Validation Set, ROC-AUC)",
        OUT_PERM,
    )

    print("\nAll importance charts saved to data/")


if __name__ == "__main__":
    main()
