"""
Module 3 — Model Building
==========================
Loads data/features.parquet, trains a Random Forest classifier inside a
scikit-learn Pipeline with time-aware cross-validation, evaluates on the
validation set, and serialises the best pipeline to models/rf_model.pkl.

Run:
    python src/train_model.py
"""

import pathlib
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).parent.parent
IN_PARQUET = ROOT / "data" / "features.parquet"
OUT_MODEL = ROOT / "models" / "rf_model.pkl"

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


def load_splits(path: pathlib.Path):
    """Return X_train, y_train, X_val, y_val, X_hold, y_hold."""
    df = pd.read_parquet(path)

    train = df[df["split"] == "train"]
    val   = df[df["split"] == "val"]
    hold  = df[df["split"] == "holdout"]

    X_train = train[FEATURE_COLS].values
    y_train = train["player1_wins"].values

    X_val = val[FEATURE_COLS].values
    y_val = val["player1_wins"].values

    X_hold = hold[FEATURE_COLS].values
    y_hold = hold["player1_wins"].values

    print(f"  Train   : {len(X_train):,} rows")
    print(f"  Val     : {len(X_val):,} rows")
    print(f"  Holdout : {len(X_hold):,} rows")

    return X_train, y_train, X_val, y_val, X_hold, y_hold


def build_pipeline() -> Pipeline:
    """SimpleImputer (median) + RandomForestClassifier."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(random_state=42, n_jobs=-1)),
    ])


def tune_pipeline(pipeline: Pipeline, X_train, y_train) -> Pipeline:
    """
    Grid search over n_estimators and max_depth using TimeSeriesSplit.
    Kept deliberately small for workshop speed (< 2 min on a laptop).
    """
    param_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [None, 10, 20],
        "clf__min_samples_leaf": [1, 5],
    }
    tscv = TimeSeriesSplit(n_splits=5)
    gs = GridSearchCV(
        pipeline,
        param_grid,
        cv=tscv,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    print("Running GridSearchCV (TimeSeriesSplit, n_splits=5)...")
    gs.fit(X_train, y_train)
    print(f"  Best params : {gs.best_params_}")
    print(f"  Best CV AUC : {gs.best_score_:.4f}")
    return gs.best_estimator_


def evaluate(pipeline: Pipeline, X, y, label: str) -> dict:
    """Return and print accuracy + ROC-AUC for a given split."""
    y_pred = pipeline.predict(X)
    y_prob = pipeline.predict_proba(X)[:, 1]
    acc = accuracy_score(y, y_pred)
    auc = roc_auc_score(y, y_prob)
    cm  = confusion_matrix(y, y_pred)
    print(f"\n--- {label} metrics ---")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(f"  Confusion matrix:\n{cm}")
    return {"accuracy": acc, "roc_auc": auc, "confusion_matrix": cm}


def main():
    print("Loading feature matrix...")
    X_train, y_train, X_val, y_val, X_hold, y_hold = load_splits(IN_PARQUET)

    pipeline = build_pipeline()
    best_pipeline = tune_pipeline(pipeline, X_train, y_train)

    print("\nEvaluating on splits...")
    val_metrics  = evaluate(best_pipeline, X_val,   y_val,   "Validation")
    hold_metrics = evaluate(best_pipeline, X_hold,  y_hold,  "Hold-out")

    OUT_MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(best_pipeline, OUT_MODEL)
    print(f"\nModel saved -> {OUT_MODEL}")
    print(f"\nSUMMARY")
    print(f"  Val  accuracy={val_metrics['accuracy']:.4f}  AUC={val_metrics['roc_auc']:.4f}")
    print(f"  Hold accuracy={hold_metrics['accuracy']:.4f}  AUC={hold_metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
