"""
tests/test_predict_match.py
Tests for Module 5 — Live Prediction Challenge (src/predict_match.py)
"""
import pathlib
import sys
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from src.predict_match import predict_match


def test_predict_match_returns_dict():
    result = predict_match(match_index=2)
    assert isinstance(result, dict)


def test_predict_match_required_keys():
    result = predict_match(match_index=2)
    required = {"p1_name", "p2_name", "p1_rank", "p2_rank",
                 "p1_win_prob", "p2_win_prob", "actual_winner", "correct"}
    for key in required:
        assert key in result, f"Key '{key}' missing from predict_match result"


def test_probabilities_sum_to_one():
    result = predict_match(match_index=2)
    total = result["p1_win_prob"] + result["p2_win_prob"]
    assert abs(total - 1.0) < 1e-4, f"Probabilities sum to {total}, expected ~1.0"


def test_probabilities_in_range():
    result = predict_match(match_index=2)
    assert 0.0 <= result["p1_win_prob"] <= 1.0
    assert 0.0 <= result["p2_win_prob"] <= 1.0


def test_correct_field_is_bool():
    result = predict_match(match_index=2)
    assert isinstance(result["correct"], bool)


def test_actual_winner_is_one_of_the_players():
    result = predict_match(match_index=2)
    assert result["actual_winner"] in {result["p1_name"], result["p2_name"]}


def test_out_of_range_index_raises():
    with pytest.raises(IndexError):
        predict_match(match_index=999999)


def test_known_match_prediction():
    """
    Match index 2 in the hold-out set is Goffin D. (rank 16) vs Herbert P.H. (rank 83).
    Goffin won. We verify the model at minimum returns a result, and that p1_win_prob > 0.5
    (favours the better-ranked player).
    """
    result = predict_match(match_index=2)
    assert result["p1_name"] == "Goffin D."
    assert result["p2_name"] == "Herbert P.H."
    assert result["actual_winner"] == "Goffin D."
    # Rank 16 vs Rank 83 — model should favour P1
    assert result["p1_win_prob"] > 0.5, "Model unexpectedly disfavours rank-16 over rank-83"
