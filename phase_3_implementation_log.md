# Phase 3 Implementation Log — Module 2: Feature Engineering

## Status: COMPLETE

## Objective
Transform the cleaned dataset into a fully numeric feature matrix ready for
the Random Forest classifier. No player names in the feature set.

---

## Feature Engineering Decisions

### Ranking-based features
| Feature | Formula | Rationale |
|---|---|---|
| `rank_diff` | Rank_1 - Rank_2 | Direct ranking gap; negative = P1 is better ranked |
| `rank_ratio` | Rank_1 / Rank_2 (denominator clipped >= 1) | Relative ranking; more robust to scale than raw diff |
| `log_rank_diff` | log(Rank_1) - log(Rank_2) | Compresses extreme values; top-10 gaps more meaningful |
| `pts_diff` | Pts_1 - Pts_2 (after median imputation) | Points gap adds extra signal beyond rank position |

### Categorical encodings
| Column | Encoding | Values |
|---|---|---|
| `Round` | Ordinal (1–7) | 1st Round=1 ... The Final=7; Round Robin=2 |
| `Series` | Ordinal (1–8) | International=1 ... Grand Slam=8 |
| `Surface` | Label (0–3) | Carpet=0, Clay=1, Grass=2, Hard=3 |
| `Court` | Binary (0/1) | Indoor=0, Outdoor=1 |
| `Best of` | Numeric as-is | 3 or 5 (renamed to `best_of`) |

### Imputation applied before feature computation
- `Pts_1` / `Pts_2` NaN filled with **train-set median** before computing `pts_diff`
- `Rank_1` / `Rank_2` NaN (14 / 12 rows) filled with **train-set median**

Imputation is computed from the training split only to avoid data leakage
from val/holdout statistics.

---

## Output: Feature Matrix

**Shape:** 69,100 rows x 11 columns (9 features + player1_wins + split)

**Feature columns (all numeric, zero NaN):**
- rank_diff (float64)
- rank_ratio (float64)
- log_rank_diff (float64)
- pts_diff (float64)
- round_enc (int64)
- series_enc (int64)
- surface_enc (int64)
- court_enc (int64)
- best_of (int64)

**Key statistics:**
- rank_diff: mean=0.5, std=137.7 (balanced around 0 as expected with 50/50 target)
- rank_ratio: median=1.01 (players often close in rank)
- pts_diff: median=-3 (near-zero, consistent with balance)
- No missing values in feature matrix

---

## Files Created in This Phase

| File | Description |
|---|---|
| `src/feature_engineering.py` | Runnable feature engineering script |
| `data/features.parquet` | Numeric feature matrix (69,100 x 11) |

---

## Deviations from Plan

| # | Plan | Actual | Reason |
|---|---|---|---|
| 1 | Impute NaN in pipeline (Phase 4) | Pre-imputed in feature_engineering.py for pts_diff/rank_diff computation | rank_diff and pts_diff require both columns to be non-null before subtraction; imputation must precede the arithmetic |

Note: The scikit-learn Pipeline in Phase 4 still includes a `SimpleImputer`
as a safety net for any residual NaN that might appear at prediction time
(e.g. from the Streamlit UI for unknown players).

---

## Phase 3 Checklist

- [x] rank_diff, rank_ratio, log_rank_diff, pts_diff computed
- [x] Round ordinal-encoded (1-7)
- [x] Series ordinal-encoded (1-8)
- [x] Surface label-encoded (0-3)
- [x] Court binary-encoded (0/1)
- [x] best_of retained as numeric
- [x] Player name columns excluded from feature set
- [x] Zero missing values in output matrix
- [x] data/features.parquet saved (69,100 x 11)

---

*Phase 3 complete. Proceeding to Phase 4 — Module 3: Model Building.*
