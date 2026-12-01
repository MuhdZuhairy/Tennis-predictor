# Phase 5 Implementation Log — Module 4: Model Interpretation

## Status: COMPLETE

## Objective
Understand which features drive predictions using built-in (impurity-based)
and permutation importance. Save two bar charts to data/.

---

## Built-in Feature Importance (Mean Impurity Decrease)

| Rank | Feature | Importance |
|---|---|---|
| 1 | rank_ratio | 0.3566 |
| 2 | log_rank_diff | 0.3039 |
| 3 | rank_diff | 0.1672 |
| 4 | pts_diff | 0.1166 |
| 5 | series_enc | 0.0193 |
| 6 | round_enc | 0.0152 |
| 7 | surface_enc | 0.0107 |
| 8 | court_enc | 0.0059 |
| 9 | best_of | 0.0046 |

## Permutation Importance (Validation Set, ROC-AUC)

| Rank | Feature | Mean Importance |
|---|---|---|
| 1 | rank_ratio | 0.0335 |
| 2 | log_rank_diff | 0.0185 |
| 3 | rank_diff | 0.0044 |
| 4 | pts_diff | 0.0019 |
| 5 | best_of | 0.0004 |

## Interpretation

Both methods agree on the top features:
1. **rank_ratio** — most important by far; relative ranking is the strongest predictor
2. **log_rank_diff** — log-scale ranking difference captures non-linear effects
3. **rank_diff** — raw ranking difference adds complementary signal
4. **pts_diff** — points gap provides additional granularity

Match-context features (series, round, surface, court, best_of) have minor
but non-zero importance. This makes sense: surface and format affect outcomes
but ranking dominates for pre-match prediction.

---

## Files Created in This Phase

| File | Description |
|---|---|
| `src/interpret_model.py` | Runnable interpretation script |
| `data/feature_importance_builtin.png` | Built-in importance bar chart |
| `data/feature_importance_permutation.png` | Permutation importance bar chart |

---

## Deviations from Plan

None. All plan steps executed as specified.

---

## Phase 5 Checklist

- [x] models/rf_model.pkl loaded
- [x] Built-in feature importance extracted and plotted
- [x] Permutation importance (n_repeats=10) computed on validation set
- [x] Both charts saved to data/
- [x] Top-5 features printed from both methods

---

*Phase 5 complete. Proceeding to Phase 6 — Module 5: Live Prediction Challenge.*
