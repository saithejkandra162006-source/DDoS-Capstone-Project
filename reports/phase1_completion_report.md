# Phase 1 Completion Report — Code and Metric Bug Fixes

**Date:** 2026-12-30
**Status:** Completed (awaiting approval before Phase 2)
**Original Outputs Preserved:** Yes — copied 29 files (`results/metrics/`, `results/comparisons/`, `results/performance_tables/`) to `results/archive/pre_phase1_20261230/` prior to modifying any result tables.
**Raw Datasets Touched:** None.
**Models Trained:** None.
**Git Commits / Pushes:** None.

---

## Changes Made

| # | Requirement | File(s) Modified | Change Summary |
|---|---|---|---|
| 1 | Fix `macro_f1` and `weighted_f1` in `result_packager.py` | `src/result_packager.py` | Replaced copied binary `f1` assignment (former lines 448–449) with `binary_macro_weighted_f1_from_counts()` and `compute_exact_macro_weighted_f1()`. Added `repair_existing_result_tables()` and regenerated all metrics/performance tables. |
| 2 | Fix missing `model` names in result summaries | `src/result_packager.py` | Added `infer_missing_model_name()` and `normalize_model_names()`. Populated all 18 previously blank/`NaN` CORAL/source-only rows (`Random Forest (Source-only)` / `CORAL Random Forest`). `missing_model_names` is now **0 / 34**. |
| 3 | Spark prediction column compatibility | `src/spark_models.py`, `src/evaluation.py`, `src/result_packager.py` | Added canonical `normalize_prediction_columns()` in `src/evaluation.py` (accepting both `actual`/`predicted`/`probability_attack` and legacy `binary_label`/`prediction`/`probability_attack`). Updated `src/spark_models.py` to output canonical `actual`/`predicted`/`probability_attack` Parquet files and accept either schema in `evaluate_spark_predictions()` (which now also computes `macro_f1` and `weighted_f1`). Reused normalizer in `src/result_packager.py`. |
| 4 | Fix `ensemble_model.py` return type annotation | `src/ensemble_model.py` | Corrected `soft_vote()` return annotation from `-> np.ndarray` to `-> tuple[np.ndarray, np.ndarray]`. Verified `hard_vote`, `weighted_vote`, and `fit_stacking_ensemble` annotations match their runtime return values. |
| 5 | Replace hardcoded zero timings with measured timings | `src/cross_dataset_experiments.py` | Measured actual `time.perf_counter()` durations for source-only prediction, CORAL alignment (`coral_align_seconds` in summary JSON), CORAL training, and CORAL prediction. Historical unrecorded `0.0` values in the 6 pre-existing CICIoT2023/ToN-IoT summary rows were intentionally **not** fabricated and will be populated only when re-run in Phases 2–4. |
| 6 | Update `requirements.txt` with required missing packages | `requirements.txt` | Added `tabulate==0.10.0` (verified installed in `.venv` and required by `DataFrame.to_markdown()` in `src/result_packager.py`). Did **not** add `python-docx` because it is unused anywhere in the codebase. |
| 7 | Add tests for every correction | `tests/test_phase1_fixes.py` | Added 9 regression tests covering macro/weighted F1 math vs. scikit-learn, non-copying behavior, model-name normalization, prediction column normalization, Spark evaluator canonical+legacy support, `soft_vote` type hint, absence of hardcoded `0.0` timings, `requirements.txt`, and direct verification against all 26 saved prediction Parquets. |
| 8 | Verify metrics directly from saved predictions | `results/metrics/*`, `results/performance_tables/*` | Ran `repair_existing_result_tables()` and independently cross-verified all 26 non-Spark rows 1-to-1 against saved prediction Parquets across all 8 metrics (`accuracy`, `precision`, `recall`, `f1`, `macro_f1`, `weighted_f1`, `roc_auc`, `pr_auc`) + `(TN, FP, FN, TP)` — **max abs diff < 1e-9**. |

---

## Notable Finding from Corrected Macro/Weighted F1

Correcting `macro_f1` and `weighted_f1` exposed severe majority-class collapse that binary positive-class `f1` previously obscured:

| Model | Experiment | Binary F1 | True Macro-F1 | True Weighted-F1 |
|---|---|---:|---:|---:|
| CORAL Random Forest | BoT-IoT → CIC-DDoS2019 | 0.0000 | **0.3297** | **0.3242** |
| CORAL Random Forest | CICIoT2023 → CIC-DDoS2019 | 0.6737 | **0.3368** | **0.3424** |
| Random Forest (Source-only) | ToN-IoT → CIC-DDoS2019 | 0.4262 | **0.2815** | **0.2838** |
| Spark Hard-Voting Ensemble | CIC-DDoS2019 Target | 0.3757 | **0.5347** | **0.5330** |
| Spark Random Forest | CIC-DDoS2019 Target | 0.5309 | **0.6082** | **0.6073** |

*(For the 8 Spark rows whose `spark_*.parquet` files are not yet on disk, `macro_f1` and `weighted_f1` were computed using the mathematically exact binary formulas from recorded `(TN, FP, FN, TP)` counts. Direct Parquet verification for Spark will follow in Phase 3.)*

---

## Test Results

Command: `.venv\Scripts\python.exe -m pytest -v`
Result: **27 passed in 18.47s** (18 existing tests + 9 new Phase 1 regression tests, 0 failures).

---

## Remaining Phase 1 Limitations / Carry-Overs

1. **6 historical rows still contain `0.0` timing values** (pre-existing CICIoT2023 and ToN-IoT rows in `FINAL_RESULTS_SUMMARY.csv`). They were left untouched rather than fabricated and will receive true measured timings when re-run after Phase 2 fixes.
2. **8 Spark rows lack `spark_*.parquet` prediction files** on disk (will be generated in Phase 3).
3. **`results/performance_tables/` still retains pre-existing duplicate table shapes** (`dataset_wise_performance.csv` and `cross_dataset_generalisation.csv` currently share the 34-row layout); cleanup can be done alongside Phase 5/6 reporting.
