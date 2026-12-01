# Phase 1 Implementation Log — Project Setup

## Status: COMPLETE

## Objective
Create the repository skeleton, install all dependencies, and confirm the raw
dataset loads correctly. No modelling work in this phase.

---

## Steps Executed

### Step 1 — `requirements.txt` created
**File:** `requirements.txt`

Relaxed pinned versions to `>=` lower bounds rather than exact `==` pins after
discovering that `pandas==2.2.2` requires Meson/MSVC build toolchain on Windows.
Using `>=` allows pip to resolve the latest compatible pre-built wheel.

**Deviation from plan:** Switched from exact version pins (`==`) to minimum
version constraints (`>=`) to avoid source-build failures on Windows without
Visual Studio. All chosen library versions meet or exceed the plan's targets.

Final library set:
| Library | Constraint | Purpose |
|---|---|---|
| pandas | >=2.1.0 | Data handling |
| scikit-learn | >=1.4.0 | ML pipeline + Random Forest |
| joblib | >=1.3.0 | Model serialisation |
| streamlit | >=1.35.0 | Web dashboard |
| matplotlib | >=3.8.0 | Importance charts |
| pytest | >=8.0.0 | Testing |
| pyarrow | >=15.0.0 | Parquet file support |

---

### Step 2 — Directory structure created
Directories created with `New-Item -ItemType Directory -Force`:
- `data/`
- `models/`
- `src/`
- `tests/`

---

### Step 3 — `src/__init__.py` added
Marks `src/` as a Python package so modules are importable as `from src.clean_data import ...`.

---

### Step 4 — `README.md` written
Covers:
- Prerequisites (Python 3.11+)
- Virtual environment setup (Windows + macOS/Linux)
- `pip install -r requirements.txt`
- Full pipeline run order (`clean_data` → `feature_engineering` → `train_model` → `interpret_model` → `predict_match`)
- `streamlit run app.py` launch command
- `pytest -v` test command
- Project structure table
- Key design decisions table

---

### Step 5 — Smoke test: `atp_tennis.csv` verified

Command run:
```
python -c "import pandas as pd; df = pd.read_csv('atp_tennis.csv'); ..."
```

**Results:**
| Metric | Value |
|---|---|
| Total rows | 69,100 |
| Total columns | 17 |
| Date range | 2000-01-03 to 2026-11-01 |
| Null values in any column | 0 (all zeros) |

**Note on nulls:** The raw CSV shows zero pandas-null values. Missing data is
encoded as `-1` (integers in `Rank_1`, `Rank_2`, `Pts_1`, `Pts_2`) and `-1.0`
(floats in `Odd_1`, `Odd_2`), not as actual `NaN`. These sentinels will be
converted to `NaN` in Phase 2 (Module 1 — Data Preparation).

**Note on date range:** The dataset extends to 2026-11-01, which is later than
the 2022 estimate in the plan. This is beneficial — it means the hold-out set
(year >= 2021) is well-populated with 5+ years of matches.

---

## Files Created in This Phase

| File | Description |
|---|---|
| `requirements.txt` | Pinned dependency list (>= constraints) |
| `README.md` | Full setup and run instructions |
| `src/__init__.py` | Makes src/ a Python package |
| `data/` | Empty directory for parquet outputs |
| `models/` | Empty directory for model pkl |
| `tests/` | Empty directory for test files |

---

## Deviations from Plan

| # | Plan | Actual | Reason |
|---|---|---|---|
| 1 | Exact `==` version pins | `>=` lower-bound pins | Windows without MSVC cannot build pandas 2.2.2 from source; pre-built wheels resolved cleanly |

---

## Smoke Test Output

```
Rows: 69100
Columns: 17
Names: ['Tournament', 'Date', 'Series', 'Court', 'Surface', 'Round', 'Best of',
        'Player_1', 'Player_2', 'Winner', 'Rank_1', 'Rank_2', 'Pts_1', 'Pts_2',
        'Odd_1', 'Odd_2', 'Score']
Date min: 2000-01-03   Date max: 2026-11-01
Null counts: all 0 (missing data encoded as -1 / -1.0 sentinels)
Smoke test PASSED.
```

---

## Phase 1 Checklist

- [x] `requirements.txt` created with all required libraries
- [x] `data/`, `models/`, `src/`, `tests/` directories created
- [x] `src/__init__.py` added
- [x] `README.md` written with full setup instructions
- [x] `atp_tennis.csv` loads correctly — 69,100 rows × 17 columns confirmed

---

*Phase 1 complete. Ready for Phase 2 — Module 1: Data Preparation.*
