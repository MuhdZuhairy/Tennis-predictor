"""
tests/test_train_model.py
Tests for Module 3 — Model Building (src/train_model.py)
"""
import pathlib
import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).parent.parent
MODEL_PATH = ROOT / "models" / "rf_model.pkl"
FEATURES_PATH = ROOT / "data" / "features.parquet"

FEATURE_COLS = [
    "rank_diff", "rank_ratio", "log_rank_diff", "pts_diff",
    "round_enc", "series_enc", "surface_enc", "court_enc", "best_of",
    "p1_form_10", "p2_form_10", "form_diff",
]


@pytest.fixture(scope="module")
def pipeline():
    assert MODEL_PATH.exists(), "models/rf_model.pkl not found — run src/train_model.py first"
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def val_data():
    df = pd.read_parquet(FEATURES_PATH)
    val = df[df["split"] == "val"]
    return val[FEATURE_COLS].values, val["player1_wins"].values


def test_model_file_exists():
    assert MODEL_PATH.exists()


def test_pipeline_loads(pipeline):
    assert pipeline is not None


def test_predict_proba_shape(pipeline, val_data):
    X_val, _ = val_data
    proba = pipeline.predict_proba(X_val)
    assert proba.shape == (len(X_val), 2), f"Expected shape ({len(X_val)}, 2), got {proba.shape}"


def test_predict_proba_sums_to_one(pipeline, val_data):
    X_val, _ = val_data
    proba = pipeline.predict_proba(X_val)
    row_sums = proba.sum(axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-6, err_msg="Probabilities do not sum to 1")


def test_predict_proba_in_range(pipeline, val_data):
    X_val, _ = val_data
    proba = pipeline.predict_proba(X_val)
    assert (proba >= 0).all() and (proba <= 1).all(), "Probabilities outside [0, 1]"


def test_pipeline_has_imputer_and_clf(pipeline):
    step_names = [name for name, _ in pipeline.steps]
    assert "imputer" in step_names, "Pipeline missing 'imputer' step"
    assert "clf" in step_names, "Pipeline missing 'clf' step"


def test_validation_accuracy_above_chance(pipeline, val_data):
    X_val, y_val = val_data
    preds = pipeline.predict(X_val)
    accuracy = (preds == y_val).mean()
    assert accuracy > 0.55, f"Validation accuracy {accuracy:.4f} not better than chance (>0.55)"


def test_single_row_prediction(pipeline):
    """Model must handle a single-row input (as used by the Streamlit UI)."""
    # 12 features: 9 original + p1_form_10, p2_form_10, form_diff
    X_single = np.array([[10.0, 1.1, 0.1, 500.0, 1, 4, 3, 1, 3, 0.6, 0.4, 0.2]])
    proba = pipeline.predict_proba(X_single)
    assert proba.shape == (1, 2)
    assert abs(proba[0].sum() - 1.0) < 1e-6
