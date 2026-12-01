# Phase 4 Implementation Log — Module 3: Model Building

## Status: COMPLETE

## Objective
Train a Random Forest classifier inside a scikit-learn Pipeline, tune it with
time-aware cross-validation, and serialise the best model to models/rf_model.pkl.

---

## Pipeline Architecture

```
Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("clf",     RandomForestClassifier(random_state=42, n_jobs=-1))
])
```

The imputer acts as a safety net for any NaN values that may appear at
prediction time (e.g. unknown player in Streamlit UI).

---

## Hyperparameter Grid Search

GridSearchCV with TimeSeriesSplit(n_splits=5), scoring=roc_auc.

| Parameter | Values searched |
|---|---|
| clf__n_estimators | 100, 200 |
| clf__max_depth | None, 10, 20 |
| clf__min_samples_leaf | 1, 5 |

Total fits: 5 folds x 12 candidates = 60 fits

**Best parameters found:**
- clf__max_depth: 10
- clf__min_samples_leaf: 5
- clf__n_estimators: 200
- Best CV ROC-AUC: 0.7197

---

## Evaluation Results

| Split | Rows | Accuracy | ROC-AUC |
|---|---|---|---|
| Validation (2020) | 1,231 | 0.6279 | 0.6897 |
| Hold-out (>=2021) | 15,092 | 0.6376 | 0.6982 |

**Confusion matrix (Validation):**
```
[[384 232]
 [226 389]]
```

**Interpretation:** ~63% accuracy and ~0.69 AUC is realistic and expected for
a ranking-only model with no betting odds. Random chance = 50%. The model
generalises well to the hold-out set (AUC slightly higher than validation,
indicating no overfitting).

---

## Warnings Noted

Benign `UserWarning` from scikit-learn 1.4/1.5 about `sklearn.utils.parallel.delayed`
when using `n_jobs=-1`. This is a compatibility warning in the installed
scikit-learn version; it does not affect correctness.

---

## Files Created in This Phase

| File | Description |
|---|---|
| `src/train_model.py` | Runnable model training script |
| `models/rf_model.pkl` | Serialised Pipeline (imputer + RF) |

---

## Deviations from Plan

None. All plan steps executed as specified.

---

## Phase 4 Checklist

- [x] Feature matrix loaded and split by split column
- [x] Pipeline built: SimpleImputer(median) + RandomForestClassifier
- [x] GridSearchCV with TimeSeriesSplit(n_splits=5)
- [x] Best params: max_depth=10, min_samples_leaf=5, n_estimators=200
- [x] Validation accuracy=0.6279, AUC=0.6897
- [x] Hold-out accuracy=0.6376, AUC=0.6982
- [x] models/rf_model.pkl saved

---

*Phase 4 complete. Proceeding to Phase 5 — Module 4: Model Interpretation.*
