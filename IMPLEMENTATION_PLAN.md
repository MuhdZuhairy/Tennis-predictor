# ATP Tennis Win-Probability Predictor — Implementation Plan

## Overview

Build a machine-learning web application that predicts the win probability of a
match between two ATP players. The application is driven by a Random Forest
classifier trained on historical match data (`atp_tennis.csv`). A Streamlit
dashboard lets users select two players and immediately see win probabilities.

**Key constraints:**
- Betting odds (`Odd_1`, `Odd_2`) are excluded — they constitute market leakage.
- Player names are never model features; only ranking-based and match-context
  features are used.
- Player names appear only in the Streamlit UI dropdowns.
- Train/test splitting is strictly time-based to prevent future-data leakage.

---

## Dataset Summary

| Column | Type | Meaning | Leakage? |
|---|---|---|---|
| `Tournament` | string | Event name (high-cardinality) | No — drop or replace with `Series` |
| `Date` | date | Match date — used for time split | No |
| `Series` | categorical | Tournament tier (Grand Slam, etc.) | No |
| `Court` | categorical | Indoor / Outdoor | No |
| `Surface` | categorical | Hard / Clay / Grass / Carpet | No |
| `Round` | categorical | Match round (1R, QF, SF, F) | No |
| `Best of` | int | 3 or 5 sets | No |
| `Player_1` | string | Name — UI only, never a feature | No |
| `Player_2` | string | Name — UI only, never a feature | No |
| `Winner` | string | Used to derive binary target, then dropped | Post-match |
| `Rank_1` | int | ATP ranking of Player_1 | No |
| `Rank_2` | int | ATP ranking of Player_2 | No |
| `Pts_1` | int | Ranking points of Player_1 (-1 = missing) | No |
| `Pts_2` | int | Ranking points of Player_2 (-1 = missing) | No |
| `Odd_1` | float | Betting odds Player_1 (-1 = missing) | **YES — exclude** |
| `Odd_2` | float | Betting odds Player_2 (-1 = missing) | **YES — exclude** |
| `Score` | string | Final score — fully post-match | **YES — exclude** |

**Target variable:** `player1_wins` (1 if `Winner == Player_1`, else 0).
Derived from `Winner` and `Player_1`; both columns dropped after derivation.

---

## Recommended Tech Stack

| Concern | Choice | Reason |
|---|---|---|
| Language | Python 3.11 | Broad library support, workshop-friendly |
| Data handling | pandas 2.x | Standard; readable API |
| ML | scikit-learn 1.4 | Pipeline + RF + permutation importance built-in |
| Model serialisation | joblib (ships with scikit-learn) | Simple .pkl save/load |
| Web UI | **Streamlit** | Zero front-end code; widgets in pure Python |
| UI alternative considered | Dash | More flexible but requires callback boilerplate |
| Dependency management | `venv` + `requirements.txt` | Beginner-friendly, no extra tooling |
| Testing | pytest | Lightweight; standard |

---

## Project Structure

```
Tennis-predictor/
├── atp_tennis.csv              # Raw source data (read-only)
├── requirements.txt            # Pinned dependencies
├── README.md                   # Setup and run instructions
├── IMPLEMENTATION_PLAN.md      # This document
│
├── data/
│   ├── cleaned.parquet         # Output of Module 1
│   └── features.parquet        # Output of Module 2
│
├── models/
│   └── rf_model.pkl            # Trained Random Forest pipeline
│
├── src/
│   ├── __init__.py
│   ├── clean_data.py           # Module 1 — data preparation
│   ├── feature_engineering.py  # Module 2 — feature creation
│   ├── train_model.py          # Module 3 — model training
│   ├── interpret_model.py      # Module 4 — feature importance
│   └── predict_match.py        # Module 5 — live prediction challenge
│
├── app.py                      # Module 6 — Streamlit dashboard
│
└── tests/
    ├── test_clean_data.py
    ├── test_feature_engineering.py
    ├── test_train_model.py
    └── test_predict_match.py
```

---

## Assumptions and Open Questions

### Assumptions
1. The dataset is historical only (2000–~2022); no live ATP API feed is used.
2. Betting odds are excluded entirely — both from features and from evaluation.
3. Player names are excluded from the model feature set.
4. `-1` sentinel values in `Pts_1` / `Pts_2` are treated as missing and imputed
   with the column median.
5. `Tournament` is dropped; `Series` captures tournament-tier information with
   low cardinality.
6. Time-based split: **train <= 2019 | validation = 2020 | hold-out >= 2021**.
7. The "live prediction challenge" uses a real match from the hold-out set
   (>= 2021) as a stand-in for a "live" match.

### Decisions Made
| Decision | Choice |
|---|---|
| Use betting odds as features? | **No** — leakage / market bias |
| Use player names as features? | **No** — high-cardinality, identity leak |
| Impute `-1` sentinels in Pts columns? | **Yes** — median imputation |
| Drop `Tournament` column? | **Yes** — replace with lower-cardinality `Series` |
| Split strategy | **Time-based** (year boundary) |
| Hold-out year boundary | **>= 2021** |

---

## Risks and Trade-offs

| # | Risk | Impact | Recommended Mitigation |
|---|---|---|---|
| 1 | **Data leakage from odds / score** | Model appears unrealistically accurate | Drop `Odd_1`, `Odd_2`, `Score`, and `Winner` before building the feature matrix |
| 2 | **Random vs. time-based train/test split** | Random split lets future matches train on past outcomes; inflates accuracy | Always split on `Date`; use `Date < 2020` for train, 2020 for val, >= 2021 for hold-out |
| 3 | **High-cardinality player-name encoding** | If names are encoded the model memorises players rather than learning match context | Never encode player names as features; use ranking and match-context columns only |

---

## Phases

---

### Phase 1 — Project Setup

**Intent:** Create the repository skeleton, install dependencies, and confirm
the raw dataset loads correctly. No modelling work yet.

**Expected Outcomes:**
- `requirements.txt` exists and installs cleanly into a fresh virtual environment.
- `README.md` documents how to set up and run the project.
- Folder structure (`data/`, `models/`, `src/`, `tests/`) is created.
- A quick smoke-test script confirms `atp_tennis.csv` loads and prints its shape.

**Todo List:**
1. Create `requirements.txt` with pinned versions for pandas, scikit-learn,
   joblib, streamlit, pytest, and matplotlib.
2. Create the directory structure: `data/`, `models/`, `src/`, `tests/`.
3. Add `__init__.py` files where needed so `src/` is importable.
4. Write `README.md` with setup steps (`python -m venv`, `pip install -r`, `streamlit run app.py`).
5. Verify `atp_tennis.csv` loads with `pd.read_csv` and confirm row/column count.

**Status:** `[x] COMPLETE` — see phase_1_implementation_log.md

**Key findings:**
- Dataset: 69,100 rows x 17 columns, date range 2000-01-03 to 2026-11-01.
- Missing data encoded as -1 / -1.0 sentinels (not NaN) — handled in Phase 2.
- Exact `==` version pins relaxed to `>=` lower bounds to allow pre-built wheels on Windows.

---

### Phase 2 — Module 1: Data Preparation

**Intent:** Clean the raw CSV, derive the target variable, remove all leakage
columns, handle missing-value sentinels, and produce a time-based train /
validation / hold-out split saved to disk.

**Expected Outcomes:**
- `src/clean_data.py` is a runnable script.
- `data/cleaned.parquet` contains the cleaned dataset with the binary target
  `player1_wins`, no odds columns, no score column, no winner column, and
  `-1` sentinels replaced by `NaN`.
- Three index files (or a single parquet with a `split` column) identify
  train / val / hold-out rows.

**Todo List:**
1. Parse `Date` as a datetime column.
2. Derive `player1_wins` = 1 if `Winner == Player_1` else 0.
3. Drop `Winner`, `Score`, `Odd_1`, `Odd_2`, `Tournament` from the feature
   matrix; store `Player_1`, `Player_2`, and `Date` in a separate lookup CSV
   for the UI.
4. Replace `-1` sentinel values in `Pts_1`, `Pts_2` with `NaN`.
5. Add a `split` column: `train` (year <= 2019), `val` (year = 2020),
   `holdout` (year >= 2021).
6. Save the result to `data/cleaned.parquet`.
7. Print a summary: row counts per split, missing-value counts, class balance.

**Status:** `[x] COMPLETE` — see phase_2_implementation_log.md

**Key findings:**
- 69,100 rows x 14 columns; all leakage columns confirmed absent.
- Perfect 50/50 target balance (player1_wins).
- Pts_1/Pts_2 missing for ~22.6% of rows (early-era matches 2000-2004); will be imputed in Phase 4 pipeline.
- 1,822 unique players saved to data/player_lookup.csv for the UI.
- Dataset extends to 2026-11-01; holdout set has 15,092 rows.

---

### Phase 3 — Module 2: Feature Engineering

**Intent:** Transform the cleaned data into a numeric feature matrix ready for
the Random Forest. No player names; only ranking-based and match-context
features.

**Expected Outcomes:**
- `src/feature_engineering.py` is a runnable script.
- `data/features.parquet` contains the final numeric feature matrix plus the
  `player1_wins` target and `split` column.
- Feature list is documented in a printed summary.

**Todo List:**
1. Load `data/cleaned.parquet`.
2. Compute derived ranking features:
   - `rank_diff` = `Rank_1 - Rank_2`
   - `rank_ratio` = `Rank_1 / Rank_2` (clip to avoid division by zero)
   - `log_rank_diff` = `log(Rank_1) - log(Rank_2)`
   - `pts_diff` = `Pts_1 - Pts_2` (after median imputation of `NaN`)
3. Ordinal-encode `Round` (1R < 2R < R32 < R16 < QF < SF < F).
4. One-hot or ordinal encode `Surface`, `Court`, `Series`.
5. Keep `Best of` as a numeric flag (3 or 5).
6. Drop the original raw columns that have been superseded by engineered ones.
7. Save to `data/features.parquet`.
8. Print feature list and dtypes.

**Status:** `[x] COMPLETE` — see phase_3_implementation_log.md

**Key findings:**
- 9 numeric features; zero missing values in output matrix.
- rank_ratio and log_rank_diff are the dominant features (confirmed in Phase 5).
- Imputation done pre-engineering (train-set medians only) to avoid leakage.

---

### Phase 4 — Module 3: Model Building

**Intent:** Train a Random Forest classifier inside a scikit-learn Pipeline,
tune it with time-aware cross-validation, and serialise the model to disk.

**Expected Outcomes:**
- `src/train_model.py` is a runnable script.
- `models/rf_model.pkl` is a trained, serialised Pipeline.
- Validation accuracy, ROC-AUC, and a confusion matrix are printed to console.

**Todo List:**
1. Load `data/features.parquet`; split into train, val, hold-out sets using the
   `split` column.
2. Build a `Pipeline`: `SimpleImputer(median)` -> `RandomForestClassifier`.
3. Run a small `GridSearchCV` over `n_estimators` and `max_depth` using a
   `TimeSeriesSplit` on the training set.
4. Refit the best estimator on the full training set.
5. Evaluate on the validation set: accuracy, ROC-AUC, confusion matrix.
6. Serialise the fitted pipeline to `models/rf_model.pkl` with `joblib.dump`.
7. Print a one-line summary of the best hyperparameters and validation metrics.

**Status:** `[x] COMPLETE` — see phase_4_implementation_log.md

**Key findings:**
- Best params: max_depth=10, min_samples_leaf=5, n_estimators=200.
- Val accuracy=0.6279, AUC=0.6897. Hold-out accuracy=0.6376, AUC=0.6982.
- Realistic performance for ranking-only features; no overfitting.

---

### Phase 5 — Module 4: Model Interpretation

**Intent:** Understand which features drive predictions using both the built-in
Random Forest feature importance and scikit-learn's permutation importance.

**Expected Outcomes:**
- `src/interpret_model.py` is a runnable script.
- A bar chart of built-in (impurity-based) feature importance is saved to
  `data/feature_importance_builtin.png`.
- A bar chart of permutation importance (on the validation set) is saved to
  `data/feature_importance_permutation.png`.
- Both charts are also displayed inline when the script is run.

**Todo List:**
1. Load `models/rf_model.pkl` and `data/features.parquet`.
2. Extract the RF estimator from the pipeline and plot its `feature_importances_`.
3. Run `sklearn.inspection.permutation_importance` on the validation set.
4. Plot and save both charts with `matplotlib`.
5. Print the top-5 features from each method.

**Status:** `[x] COMPLETE` — see phase_5_implementation_log.md

**Key findings:**
- Top features (both methods): rank_ratio, log_rank_diff, rank_diff, pts_diff.
- Match-context features (surface, series, round) have minor but nonzero importance.
- Charts saved: data/feature_importance_builtin.png, data/feature_importance_permutation.png.

---

### Phase 6 — Module 5: Live Prediction Challenge

**Intent:** Demonstrate the model on a real, never-seen match from the hold-out
set, print the predicted win probabilities, and compare to the actual result.

**Expected Outcomes:**
- `src/predict_match.py` is a runnable script.
- Printed report shows: player names, their rankings, predicted win probability
  for each, actual winner, and whether the model was correct.

**Todo List:**
1. Load `models/rf_model.pkl` and `data/features.parquet`.
2. Select one hold-out match (hardcode a specific row index or match identifier).
3. Build the feature vector for that match (same columns as training).
4. Call `pipeline.predict_proba(feature_vector)` to get win probabilities.
5. Print a formatted report: player names (from the original CSV lookup),
   P(Player_1 wins), P(Player_2 wins), actual winner, model correct Y/N.

**Status:** `[x] COMPLETE` — see phase_6_implementation_log.md

**Key findings:**
- Hold-out match: Goffin D. (rank 16) vs Herbert P.H. (rank 83), 2021-01-07.
- Prediction: P(Goffin)=76%, P(Herbert)=24%. Actual winner: Goffin. CORRECT.

---

### Phase 7 — Module 6: Streamlit Web Dashboard

**Intent:** Provide an interactive web UI where users pick two players from a
dropdown, optionally adjust contextual inputs (surface, round, series), and
see win probabilities rendered as a visual bar.

**Expected Outcomes:**
- `app.py` runs with `streamlit run app.py` without errors.
- Two player-name dropdowns populate from the unique player names in the dataset.
- After selection, the app looks up each player's most-recent ranking from the
  cleaned data and constructs a feature vector.
- Win probabilities are displayed as a horizontal progress bar / metric widget.

**Todo List:**
1. Load `models/rf_model.pkl` and build a player -> latest_rank lookup from
   `data/cleaned.parquet` (or the raw CSV).
2. Add a Streamlit title and two `st.selectbox` widgets for Player 1 and Player 2.
3. Add contextual dropdowns: Surface, Court, Series, Round, Best-of.
4. On a "Predict" button click, assemble the feature vector using the same
   engineered features as training (rank_diff, rank_ratio, etc.).
5. Call `pipeline.predict_proba` and display probabilities with `st.metric` and
   `st.progress`.
6. Add a brief "How it works" expander explaining the model constraints
   (no odds, no names as features).

**Status:** `[x] COMPLETE` — see phase_7_implementation_log.md

**Key findings:**
- 1,822 players in dropdowns; latest rank looked up automatically.
- Feature vector built identically to training (same encoding maps).
- Verdict line shows favourite + margin, or "too close to call" if <5% gap.

---

### Phase 8 — Testing

**Intent:** Verify that each module's core logic is correct with lightweight
unit tests; ensure the pipeline and dashboard do not regress.

**Expected Outcomes:**
- All tests pass with `pytest` from the project root.
- Tests cover: target derivation, leakage-column absence, feature shape,
  model serialise/load round-trip, prediction output range (0–1).

**Todo List:**
1. `tests/test_clean_data.py` — test that `player1_wins` is derived correctly,
   odds columns are absent, `-1` sentinels are replaced, and split counts sum
   to total rows.
2. `tests/test_feature_engineering.py` — test that `rank_diff` is computed
   correctly, feature matrix contains no player-name columns, and dtypes are
   all numeric.
3. `tests/test_train_model.py` — test that `models/rf_model.pkl` loads, that
   `predict_proba` returns values in [0, 1], and that output shape is (n, 2).
4. `tests/test_predict_match.py` — test that the hold-out prediction script
   returns a dict with keys `p1_win_prob`, `p2_win_prob`, `correct`, and that
   probabilities sum to approximately 1.0.
5. Run `pytest -v` and confirm all tests pass.

**Status:** `[x] COMPLETE` — see phase_8_implementation_log.md

**Key findings:**
- 33 tests across 4 files; 33 passed, 0 failed, 0 errors.
- Additional edge-case tests added beyond plan minimum (division-by-zero, out-of-range, single-row input).

---

*End of Implementation Plan — All 8 phases complete.*
