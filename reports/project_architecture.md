# Project Architecture

## Data flow

```text
Raw CSV / Parquet datasets
  -> Dataset validation and inventory
  -> Chunked cleaning and label mapping
  -> Leakage-safe train/test split
  -> Common semantic feature mapping
  -> Scikit-learn baselines
  -> PySpark MLlib training
  -> Hard-voting ensemble
  -> CORAL target covariance adaptation
  -> Held-out cross-dataset evaluation
  -> Metrics, predictions, graphs, reports
```

## Core source modules

- `src/config.py`: project paths, seed, sample size, and common features.
- `src/data_validation.py`: CSV/Parquet inventory and duplicate/missing/infinite checks.
- `src/exploratory_analysis.py`: memory-bounded EDA and graph generation.
- `src/feature_engineering.py`: semantic BoT-IoT/CIC-DDoS2019 feature mapping.
- `src/preprocessing.py`: imputation, scaling, train/test split, and processed Parquet outputs.
- `src/baseline_models.py`: scikit-learn baselines and metrics.
- `src/spark_models.py`: Spark MLlib models and hard-voting ensemble.
- `src/domain_adaptation.py`: CORAL implementation and source-only/adapted evaluation.
- `src/cross_dataset.py`: compatibility checks and unresolved experiment recording.
- `src/ensemble_model.py`: hard and soft voting helpers.
- `src/workspace_audit.py`: workspace, image, notebook, source, duplicate, and dataset audit.

## Persistence

- Processed datasets: `datasets/processed/`
- Scikit-learn models: `saved_models/sklearn/`
- Preprocessing pipeline: `saved_models/preprocessing/`
- CORAL model and adapted arrays: `saved_models/adapted/` and `datasets/processed/`
- Metrics: `results/metrics/`
- Predictions: `results/predictions/`
- Graphs and comparisons: `results/figures/` and `results/comparisons/`
