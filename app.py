"""
Module 6 — Streamlit Web Dashboard
=====================================
Interactive web UI for ATP tennis win-probability prediction.

Run:
    streamlit run app.py
"""

import pathlib
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).parent
MODEL_PATH = ROOT / "models" / "rf_model.pkl"
LOOKUP_PATH = ROOT / "data" / "player_lookup.csv"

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

# ---------------------------------------------------------------------------
# Encoding maps (must match feature_engineering.py exactly)
# ---------------------------------------------------------------------------
ROUND_ORDER = {
    "1st Round": 1, "2nd Round": 2, "3rd Round": 3,
    "4th Round": 4, "Round Robin": 2,
    "Quarterfinals": 5, "Semifinals": 6, "The Final": 7,
}
SERIES_ORDER = {
    "International": 1, "International Gold": 2, "ATP250": 3,
    "ATP500": 4, "Masters": 5, "Masters 1000": 6,
    "Masters Cup": 7, "Grand Slam": 8,
}
SURFACE_MAP = {"Carpet": 0, "Clay": 1, "Grass": 2, "Hard": 3}
COURT_MAP = {"Indoor": 0, "Outdoor": 1}


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_lookup():
    df = pd.read_csv(LOOKUP_PATH)
    return df


def build_feature_vector(
    rank1: float, rank2: float, pts1: float, pts2: float,
    round_enc: int, series_enc: int, surface_enc: int,
    court_enc: int, best_of: int,
    p1_form: float = 0.5, p2_form: float = 0.5,
) -> np.ndarray:
    rank_diff      = rank1 - rank2
    rank_ratio     = rank1 / max(rank2, 1)
    log_rank_diff  = np.log(max(rank1, 1)) - np.log(max(rank2, 1))
    pts_diff       = pts1 - pts2
    form_diff      = p1_form - p2_form
    return np.array([[
        rank_diff, rank_ratio, log_rank_diff, pts_diff,
        round_enc, series_enc, surface_enc, court_enc, best_of,
        p1_form, p2_form, form_diff,
    ]])


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ATP Match Predictor",
    page_icon="🎾",
    layout="centered",
)

st.title("🎾 ATP Tennis Match Predictor")
st.caption(
    "Predicts win probabilities using a Random Forest model trained on "
    "historical ATP match data (2000–2026). No betting odds — ranking and "
    "match-context features only."
)

# ---------------------------------------------------------------------------
# Load assets
# ---------------------------------------------------------------------------
pipeline = load_model()
lookup   = load_lookup()

player_names = sorted(lookup["player"].tolist())
rank_map = dict(zip(lookup["player"], lookup["latest_rank"]))
pts_map  = dict(zip(lookup["player"], lookup["latest_pts"].fillna(0)))

# ---------------------------------------------------------------------------
# Player selection
# ---------------------------------------------------------------------------
st.subheader("Select Players")
col1, col2 = st.columns(2)
with col1:
    p1 = st.selectbox("Player 1", player_names, index=player_names.index("Federer R.") if "Federer R." in player_names else 0)
with col2:
    p2 = st.selectbox("Player 2", player_names, index=player_names.index("Nadal R.") if "Nadal R." in player_names else 1)

# Show detected rankings
r1 = rank_map.get(p1, 100)
r2 = rank_map.get(p2, 100)
pts1 = pts_map.get(p1, 0)
pts2 = pts_map.get(p2, 0)

col1.metric("Latest Rank", f"#{int(r1)}")
col2.metric("Latest Rank", f"#{int(r2)}")

st.divider()

# ---------------------------------------------------------------------------
# Match context
# ---------------------------------------------------------------------------
st.subheader("Match Context")

ctx1, ctx2, ctx3 = st.columns(3)
with ctx1:
    surface = st.selectbox("Surface", ["Hard", "Clay", "Grass", "Carpet"])
    court   = st.selectbox("Court", ["Outdoor", "Indoor"])
with ctx2:
    series  = st.selectbox("Tournament tier", list(SERIES_ORDER.keys()), index=5)
    round_  = st.selectbox("Round", list(ROUND_ORDER.keys()))
with ctx3:
    best_of = st.radio("Best of", [3, 5], horizontal=True)
    st.write("")  # spacer

st.subheader("Recent Form (last 10 matches)")
st.caption("Win rate 0.0 = lost all recent matches · 1.0 = won all recent matches · 0.5 = unknown")
form1, form2 = st.columns(2)
with form1:
    p1_form = st.slider(f"{p1} win rate", 0.0, 1.0, 0.5, step=0.05, key="form1")
with form2:
    p2_form = st.slider(f"{p2} win rate", 0.0, 1.0, 0.5, step=0.05, key="form2")

st.divider()

# ---------------------------------------------------------------------------
# Predict button
# ---------------------------------------------------------------------------
if st.button("🎾 Predict Match", type="primary", use_container_width=True):
    if p1 == p2:
        st.error("Please select two different players.")
    else:
        X = build_feature_vector(
            rank1=float(r1), rank2=float(r2),
            pts1=float(pts1), pts2=float(pts2),
            round_enc=ROUND_ORDER[round_],
            series_enc=SERIES_ORDER[series],
            surface_enc=SURFACE_MAP[surface],
            court_enc=COURT_MAP[court],
            best_of=best_of,
            p1_form=p1_form,
            p2_form=p2_form,
        )

        proba = pipeline.predict_proba(X)[0]
        p1_prob = float(proba[1])
        p2_prob = float(proba[0])

        st.subheader("Win Probability")

        res1, res2 = st.columns(2)
        with res1:
            st.metric(label=p1, value=f"{p1_prob*100:.1f}%")
            st.progress(p1_prob)
        with res2:
            st.metric(label=p2, value=f"{p2_prob*100:.1f}%")
            st.progress(p2_prob)

        # Verdict
        favourite = p1 if p1_prob >= p2_prob else p2
        margin = abs(p1_prob - p2_prob) * 100
        if margin < 5:
            st.info(f"**Too close to call** — model rates this a near-50/50 match.")
        else:
            st.success(f"**{favourite}** is the model's favourite ({margin:.1f}% margin).")

# ---------------------------------------------------------------------------
# How it works expander
# ---------------------------------------------------------------------------
with st.expander("ℹ️ How it works"):
    st.markdown("""
**Model:** Random Forest classifier (scikit-learn), trained on 52,777 ATP
matches from 2000–2019. Validated on 2020 data, evaluated on ≥ 2021 data.

**Features used (no player names, no betting odds):**

| Feature | Description |
|---|---|
| `rank_diff` | Rank_1 − Rank_2 |
| `rank_ratio` | Rank_1 / Rank_2 |
| `log_rank_diff` | log(Rank_1) − log(Rank_2) |
| `pts_diff` | Points_1 − Points_2 |
| `round_enc` | Match round (ordinal 1–7) |
| `series_enc` | Tournament tier (ordinal 1–8) |
| `surface_enc` | Surface type (0–3) |
| `court_enc` | Indoor/Outdoor (0/1) |
| `best_of` | 3 or 5 sets |
| `p1_form_10` | Player 1 win rate — last 10 matches |
| `p2_form_10` | Player 2 win rate — last 10 matches |
| `form_diff` | p1_form_10 − p2_form_10 |

**Why no betting odds?** Odds encode post-announcement market information and
cause data leakage, inflating accuracy to unrealistic levels.

**Why no player names?** Encoding names as features causes the model to
memorise historical win rates per player rather than learn match-context
patterns that generalise.

**Validation metrics:** Accuracy ≈ 63%, ROC-AUC ≈ 0.694 (hold-out set).
""")

st.caption("ATP Tennis Match Predictor · Built with Streamlit & scikit-learn")
