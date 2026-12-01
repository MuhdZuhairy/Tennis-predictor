# Phase 2 Implementation Log — Module 1: Data Preparation

## Status: COMPLETE

## Objective
Clean the raw CSV, derive the binary target variable, remove all leakage
columns, handle missing-value sentinels, assign time-based splits, and save
the cleaned dataset to `data/cleaned.parquet`.

---

## Pre-Implementation Data Audit

Before writing the script, the raw data was inspected to understand sentinel
usage and categorical cardinality.

### Sentinel -1 counts (raw CSV)
| Column | Rows with -1 |
|---|---|
| Rank_1 | 14 |
| Rank_2 | 12 |
| Pts_1 | 15,652 |
| Pts_2 | 15,653 |
| Odd_1 | 3,782 (dropped — leakage) |
| Odd_2 | 3,780 (dropped — leakage) |

**Key finding:** `Pts_1` / `Pts_2` are missing for ~22.6% of rows (early-era
matches from 2000–2004 when points data was not recorded). These become NaN
and will be imputed by median in the scikit-learn pipeline (Phase 4).

### Categorical unique values
| Column | Values |
|---|---|
| Series | ATP250, ATP500, Grand Slam, International, International Gold, Masters, Masters 1000, Masters Cup |
| Court | Indoor, Outdoor |
| Surface | Carpet, Clay, Grass, Hard |
| Round | 1st Round, 2nd Round, 3rd Round, 4th Round, Quarterfinals, Round Robin, Semifinals, The Final |
| Best of | 3 (56,030 rows), 5 (13,070 rows) |

### Target derivation check
- `player1_wins = 1` : 34,550 rows (50.0%)
- `player1_wins = 0` : 34,550 rows (50.0%)

**Perfect class balance.** This is because the dataset alternates which player
is listed as Player_1 vs Player_2.

### Time-based split (year-based)
| Split | Year range | Row count |
|---|---|---|
| train | <= 2019 | 52,777 |
| val | 2020 | 1,231 |
| holdout | >= 2021 | 15,092 |

**Note:** The dataset extends to 2026-11-01 (not ~2022 as estimated in the
plan). The hold-out set is well-populated.

---

## Steps Executed

### Step 1 — Parsed `Date` as datetime
Used `parse_dates=["Date"]` in `pd.read_csv`. Confirmed `dtype = datetime64[us]`.

### Step 2 — Derived `player1_wins`
```python
df["player1_wins"] = (df["Winner"] == df["Player_1"]).astype(int)
```
50/50 balance confirmed.

### Step 3 — Built player lookup table
Stacked Player_1 / Player_2 columns, sorted by most-recent Date, and took
each player's most-recent non-null ranking. Saved to `data/player_lookup.csv`.
Result: **1,822 unique players** with their latest ATP rank.

### Step 4 — Dropped leakage and high-cardinality columns
Dropped: `Odd_1`, `Odd_2`, `Score`, `Winner`, `Tournament`
Retained `Player_1` and `Player_2` as reference strings (not features) so the
UI can display them and so the lookup table can be built.

### Step 5 — Replaced -1 sentinels with NaN
Applied to: `Rank_1`, `Rank_2`, `Pts_1`, `Pts_2`

### Step 6 — Assigned split column
- `train`   : year <= 2019
- `val`     : year == 2020
- `holdout` : year >= 2021

### Step 7 — Saved outputs
- `data/cleaned.parquet` — 69,100 rows x 14 columns
- `data/player_lookup.csv` — 1,822 players

---

## Verification Results

**Parquet shape:** 69,100 rows x 14 columns
**Columns present:** Date, Series, Court, Surface, Round, Best of, Player_1,
Player_2, Rank_1, Rank_2, Pts_1, Pts_2, player1_wins, split

**Leakage columns confirmed absent:**
- Odd_1: False
- Odd_2: False
- Score: False
- Winner: False
- Tournament: False

**NaN counts in cleaned parquet:**
- Rank_1: 14
- Rank_2: 12
- Pts_1: 15,652
- Pts_2: 15,653

---

## Files Created in This Phase

| File | Description |
|---|---|
| `src/clean_data.py` | Runnable cleaning script |
| `data/cleaned.parquet` | Cleaned feature matrix + target + split |
| `data/player_lookup.csv` | Player name -> latest ATP rank (1,822 players) |

---

## Deviations from Plan

None. All plan steps were executed as specified.

---

## Phase 2 Checklist

- [x] Date parsed as datetime
- [x] `player1_wins` target derived (50/50 balance)
- [x] Leakage columns dropped (Odd_1, Odd_2, Score, Winner, Tournament)
- [x] -1 sentinels replaced with NaN in Rank and Pts columns
- [x] `split` column added (train/val/holdout by year)
- [x] `data/cleaned.parquet` saved (69,100 x 14)
- [x] `data/player_lookup.csv` saved (1,822 players)

---

*Phase 2 complete. Ready for Phase 3 — Module 2: Feature Engineering.*
