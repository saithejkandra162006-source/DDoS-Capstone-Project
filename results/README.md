# Results

## Latest verified Phase 3 results

The latest bug-fixed run is `20261230T183500Z`.

- Main experiment: `results/final/main/`
  - `master_comparison.csv`: 20 Spark source-only/CORAL result rows.
  - `metrics/`: preprocessing, CORAL, tuning, split, persistence and prediction-verification records.
  - `predictions/`: 20 saved main-experiment prediction Parquet files.
  - `graphs/`: 60 main-experiment confusion, ROC and precision-recall PNG files.
  - `models/`: empty; native Spark model persistence failed because Windows Hadoop native support is unavailable.
- Pairwise experiment: `results/final/pairs/`
  - `master_comparison_complete.csv`: combined main and successful pairwise comparison.
  - `metrics/`: compatibility, pair results, CORAL/preprocessing parameters and verification.
  - `predictions/`: 112 saved pairwise prediction Parquet files.
  - `models/`: 84 pairwise scikit-learn model and preprocessing joblib files.
  - `graphs/`: 336 pairwise ROC, PR and confusion PNG files.

The pairwise retry completed all 28 supported directed pairs and has no failed
supported pairs. The first pairwise attempt for this run is preserved in
`results/archive/old_runs/phase3/20261230T183500Z/`.

Native Spark pipeline binaries remain missing from `results/final/main/models/`.
This is documented honestly in `metrics/model_persistence.csv`; it is not
masked by the pairwise scikit-learn joblib files.

## Paths retained in place

- `results/metrics/` remains the consolidated legacy metrics location.
- `saved_models/` remains the legacy scikit-learn and preprocessing model location.
- `results/confusion_matrices/` remains for legacy standalone matrices.
- `results/saved_models/` remains empty.
- `models/` remains empty.

## Older runs

Older Phase 3 runs and failed attempts are moved to:

`results/archive/old_runs/phase3/`

Legacy logs are moved to:

`results/archive/old_runs/legacy_results/logs/`

No raw datasets or existing archive backups were moved or modified.

## Undo

`results/organization_move_manifest.csv` records the old and new path for every
individual file moved into the final directories and the old-folder moves.
No file deletions are included. Reverse the listed moves to restore the prior
layout; do not overwrite any file that exists at the same destination.
