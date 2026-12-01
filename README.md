# ATP Tennis Win-Probability Predictor

A machine-learning web application that predicts the win probability of a match
between any two ATP players, built on a Random Forest classifier trained on
historical match data.

---

## Quick Start

### 1. Prerequisites
- Python 3.11 or later
- `atp_tennis.csv` placed in the project root (already included)

### 2. Create and activate a virtual environment

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the full pipeline (one-time setup)
```bash
python src/clean_data.py
python src/feature_engineering.py
python src/train_model.py
python src/interpret_model.py
python src/predict_match.py
```

### 5. Launch the Streamlit dashboard
```bash
streamlit run app.py
```
Then open http://localhost:8501 in your browser.

### 6. Run tests
```bash
pytest -v
```

---

## Project Structure

```
Tennis-predictor/
├── atp_tennis.csv              # Raw source data (read-only)
├── requirements.txt            # Pinned dependencies
├── README.md                   # This file
├── IMPLEMENTATION_PLAN.md      # Design and architecture decisions
│
├── data/
│   ├── cleaned.parquet         # Output of clean_data.py
│   ├── features.parquet        # Output of feature_engineering.py
│   ├── player_lookup.csv       # Player name → latest rank (for the UI)
│   ├── feature_importance_builtin.png
│   └── feature_importance_permutation.png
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

## Key Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| Betting odds excluded | Yes | Market odds encode the outcome — data leakage |
| Player names as features | No | High-cardinality; model would memorise players |
| Train/test split | Time-based (≤ 2019 / 2020 / ≥ 2021) | Prevents future-data leakage |
| Web framework | Streamlit | Zero front-end code; pure Python |
| ML algorithm | Random Forest | Robust to outliers; built-in feature importance |

---

## Modules

| Module | File | Purpose |
|---|---|---|
| 1 | `src/clean_data.py` | Parse, clean, derive target, split by year |
| 2 | `src/feature_engineering.py` | Rank features, encode categoricals |
| 3 | `src/train_model.py` | Train + tune Random Forest pipeline |
| 4 | `src/interpret_model.py` | Built-in + permutation feature importance |
| 5 | `src/predict_match.py` | Hold-out match prediction vs. actual result |
| 6 | `app.py` | Streamlit interactive dashboard |
