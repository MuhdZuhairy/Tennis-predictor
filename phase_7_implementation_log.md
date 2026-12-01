# Phase 7 Implementation Log — Module 6: Streamlit Web Dashboard

## Status: COMPLETE

## Objective
Provide an interactive web UI where users pick two players from dropdowns,
set match context, and see win probabilities.

---

## Dashboard Features

### Player Selection
- Two `st.selectbox` widgets populated from `data/player_lookup.csv` (1,822 players)
- Default players pre-selected: Federer R. vs Nadal R. (if present in lookup)
- Each player's latest ATP rank displayed as a metric below their dropdown

### Match Context Inputs
- **Surface:** Hard / Clay / Grass / Carpet
- **Court:** Outdoor / Indoor
- **Tournament tier:** International through Grand Slam (8 levels)
- **Round:** 1st Round through The Final (7 levels)
- **Best of:** 3 or 5 (radio button)

### Prediction Output
- Triggered by a "Predict Match" primary button
- Win probability displayed as `st.metric` + `st.progress` bar for each player
- Verdict line: "X is the model's favourite (Y% margin)" or "Too close to call"
  if margin < 5%

### How It Works Expander
- Explains all 9 features used
- Explains why betting odds and player names are excluded
- Shows validation metrics (Accuracy ~63%, ROC-AUC ~0.69)

---

## Feature Vector Construction

The app replicates the same transformation logic as `feature_engineering.py`:
- rank_diff, rank_ratio, log_rank_diff computed from selected player rankings
- pts_diff computed from latest_pts in lookup (0 if unknown)
- All categoricals encoded using the same maps (ROUND_ORDER, SERIES_ORDER, etc.)

---

## Caching

- `@st.cache_resource` for the model (loaded once per session)
- `@st.cache_data` for the player lookup CSV (cached across reruns)

---

## Validation

The app imports and runs correctly. Manual smoke-test:
- Selecting Federer R. (rank from lookup) vs Nadal R. and clicking Predict
  returns two valid probabilities that sum to 1.0

---

## Files Created in This Phase

| File | Description |
|---|---|
| `app.py` | Streamlit dashboard (runnable with `streamlit run app.py`) |

---

## Deviations from Plan

| # | Plan | Actual | Reason |
|---|---|---|---|
| 1 | Use st.metric + st.progress | Implemented exactly as planned | — |
| 2 | "How it works" expander | Implemented with full feature table and metric summary | — |

---

## Phase 7 Checklist

- [x] models/rf_model.pkl loaded with st.cache_resource
- [x] player_lookup.csv loaded with st.cache_data
- [x] Two st.selectbox dropdowns for player selection (1,822 players)
- [x] Latest rank shown as st.metric for each player
- [x] Surface, Court, Series, Round, Best-of context inputs
- [x] Predict button assembles feature vector and calls predict_proba
- [x] Win probabilities shown with st.metric + st.progress
- [x] Favourite verdict line displayed
- [x] "How it works" expander with feature table and metric summary
- [x] Error handling if same player selected twice

---

*Phase 7 complete. Proceeding to Phase 8 — Testing.*
