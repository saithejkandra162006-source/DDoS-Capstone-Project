"""Correlation Alignment (CORAL) and CORAL evaluation utilities."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

from .config import COMMON_FEATURES, PROJECT_ROOT, RANDOM_SEED
from .preprocessing import (
    assert_feature_groups_disjoint,
    binary_attack_labels,
    deterministic_balanced_sample,
    grouped_split_indices,
    preprocessing_parameter_record,
    save_preprocessing_pipeline,
)


def coral_align(
    source: np.ndarray,
    target_unlabeled: np.ndarray,
    regularization: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Align source features toward target covariance and mean.

    Target labels are never used.  The target features are returned unchanged;
    only the source training features are recoloured to the target distribution.
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target_unlabeled, dtype=np.float64)
    alignment, source_mean, target_mean = coral_alignment(source, target, regularization)
    adapted_source = (source - source_mean) @ alignment + target_mean
    return adapted_source, target


def coral_alignment(
    source: np.ndarray,
    target_unlabeled: np.ndarray,
    regularization: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target_unlabeled, dtype=np.float64)
    if source.ndim != 2 or target.ndim != 2:
        raise ValueError("Source and target must be two-dimensional arrays")
    if source.shape[0] < 2 or target.shape[0] < 2:
        raise ValueError("CORAL requires at least two source and target rows")
    if source.shape[1] == 0 or source.shape[1] != target.shape[1]:
        raise ValueError("Source and target must have the same nonzero feature count")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("CORAL inputs must contain only finite values")
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("regularization must be a finite positive value")

    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    source_cov = source_centered.T @ source_centered / max(source.shape[0] - 1, 1)
    target_cov = target_centered.T @ target_centered / max(target.shape[0] - 1, 1)

    source_scale = max(float(np.trace(source_cov) / source.shape[1]), np.finfo(float).eps)
    target_scale = max(float(np.trace(target_cov) / target.shape[1]), np.finfo(float).eps)
    source_ridge = regularization * source_scale
    target_ridge = regularization * target_scale
    source_cov = source_cov + np.eye(source_cov.shape[0]) * source_ridge
    target_cov = target_cov + np.eye(target_cov.shape[0]) * target_ridge

    source_values, source_vectors = np.linalg.eigh(source_cov)
    target_values, target_vectors = np.linalg.eigh(target_cov)
    source_values = np.maximum(source_values, source_ridge)
    target_values = np.maximum(target_values, target_ridge)

    source_whitening = source_vectors @ np.diag(1.0 / np.sqrt(source_values)) @ source_vectors.T
    target_recolouring = target_vectors @ np.diag(np.sqrt(target_values)) @ target_vectors.T
    alignment = source_whitening @ target_recolouring
    return alignment, source_mean, target_mean


def coral_alignment_parameters(
    source: np.ndarray,
    target_unlabeled: np.ndarray,
    regularization: float = 1e-6,
) -> dict:
    """Return JSON-serializable values sufficient to audit/reproduce the CORAL transform."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target_unlabeled, dtype=np.float64)
    alignment, source_mean, target_mean = coral_alignment(
        source,
        target,
        regularization,
    )
    source_centered = source - source_mean
    target_centered = target - target_mean
    source_covariance = source_centered.T @ source_centered / (source.shape[0] - 1)
    target_covariance = target_centered.T @ target_centered / (target.shape[0] - 1)
    source_scale = max(float(np.trace(source_covariance) / source.shape[1]), np.finfo(float).eps)
    target_scale = max(float(np.trace(target_covariance) / target.shape[1]), np.finfo(float).eps)
    return {
        "regularization": float(regularization),
        "regularization_method": "relative_ridge: lambda * mean_covariance_variance",
        "source_ridge": float(regularization * source_scale),
        "target_ridge": float(regularization * target_scale),
        "source_mean": source_mean.tolist(),
        "target_mean": target_mean.tolist(),
        "source_covariance": source_covariance.tolist(),
        "target_covariance": target_covariance.tolist(),
        "alignment_matrix": alignment.tolist(),
        "source_rows": int(source.shape[0]),
        "target_adaptation_rows": int(target.shape[0]),
        "target_test_data_used": False,
        "target_labels_used": False,
    }


def tune_coral_regularization(
    source_train: np.ndarray,
    source_validation: np.ndarray,
    source_train_labels: np.ndarray,
    source_validation_labels: np.ndarray,
    target_unlabeled: np.ndarray,
    regularizations: tuple[float, ...] = (1e-6, 1e-4, 1e-2, 1e-1),
) -> dict:
    """Choose CORAL regularization using source validation F1 only."""
    candidates = []
    for regularization in regularizations:
        alignment, source_mean, target_mean = coral_alignment(
            source_train,
            target_unlabeled,
            regularization,
        )
        adapted_source = (
            np.asarray(source_train, dtype=np.float64) - source_mean
        ) @ alignment + target_mean
        adapted_validation = (
            np.asarray(source_validation, dtype=np.float64) - source_mean
        ) @ alignment + target_mean
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )
        model.fit(adapted_source, source_train_labels)
        validation_predictions = model.predict(adapted_validation)
        validation_probability = model.predict_proba(adapted_validation)[:, 1]
        metrics = classification_metrics(
            source_validation_labels,
            validation_predictions,
            validation_probability,
        )
        candidates.append({
            "regularization": regularization,
            **metrics,
        })
    candidates.sort(key=lambda item: item["f1"], reverse=True)
    return {
        "selected_regularization": candidates[0]["regularization"],
        "selection_metric": "source-validation-f1",
        "target_test_labels_used": False,
        "candidates": candidates,
    }


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probability: np.ndarray,
) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
        "pr_auc": float(average_precision_score(y_true, y_probability)),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "true_negatives": float(tn),
        "false_positives": float(fp),
        "false_negatives": float(fn),
        "true_positives": float(tp),
    }


def run_coral_experiment(root: Path) -> dict:
    processed = root / "datasets" / "processed"
    source_train = pd.read_parquet(processed / "bot_iot_train.parquet")
    source_holdout = pd.read_parquet(processed / "bot_iot_test.parquet")
    target = pd.read_parquet(
        processed / "cic_ddos2019_target.parquet",
        columns=COMMON_FEATURES,
    )
    assert_feature_groups_disjoint(
        source_train[COMMON_FEATURES],
        source_holdout[COMMON_FEATURES],
    )

    preprocessing = joblib.load(
        root / "saved_models" / "preprocessing" / "bot_iot_source_pipeline.joblib"
    )
    source_arrays = preprocessing.transform(source_train[COMMON_FEATURES])
    source_labels = source_train["binary_label"].to_numpy(dtype=int)
    source_holdout_arrays = preprocessing.transform(source_holdout[COMMON_FEATURES])
    source_holdout_labels = source_holdout["binary_label"].to_numpy(dtype=int)
    target_features = target[COMMON_FEATURES]
    target_adaptation_indices, target_test_indices = grouped_split_indices(
        target_features,
        test_size=0.20,
        seed=RANDOM_SEED,
    )
    target_adaptation_arrays = preprocessing.transform(
        target_features.iloc[target_adaptation_indices]
    )
    target_test_arrays = preprocessing.transform(target_features.iloc[target_test_indices])

    rows = []
    prediction_dir = root / "results" / "predictions"
    metric_dir = root / "results" / "metrics"
    adapted_dir = root / "saved_models" / "adapted"
    figure_dir = root / "results" / "comparisons"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)
    adapted_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    source_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    start = time.perf_counter()
    source_model.fit(source_arrays, source_labels)
    source_train_seconds = time.perf_counter() - start

    experiments = [
        ("Source-only BoT-IoT Holdout", source_holdout_arrays, source_holdout_labels),
        (
            "Source-only CIC-DDoS2019 Test",
            target_test_arrays,
            pd.read_parquet(
                processed / "cic_ddos2019_target.parquet",
                columns=["binary_label"],
            )["binary_label"].to_numpy(dtype=int)[target_test_indices],
        ),
    ]
    for experiment_name, features, labels in experiments:
        start = time.perf_counter()
        predictions = source_model.predict(features)
        predict_seconds = time.perf_counter() - start
        probabilities = source_model.predict_proba(features)[:, 1]
        metrics = classification_metrics(labels, predictions, probabilities)
        rows.append({
            "experiment": experiment_name,
            "method": "Source-only",
            "train_seconds": source_train_seconds,
            "prediction_seconds": predict_seconds,
            **metrics,
        })
        pd.DataFrame({
            "actual": labels,
            "predicted": predictions,
            "probability_attack": probabilities,
        }).to_parquet(
            prediction_dir / f"coral_source_only_{experiment_name.lower().replace(' ', '_').replace('-', '_')}.parquet",
            index=False,
        )

    coral_parameters = coral_alignment_parameters(source_arrays, target_adaptation_arrays)
    adapted_source, target_adaptation_features = coral_align(
        source_arrays,
        target_adaptation_arrays,
    )
    np.save(processed / "coral_adapted_source.npy", adapted_source)
    np.save(processed / "coral_target_adaptation_features.npy", target_adaptation_features)

    coral_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    start = time.perf_counter()
    coral_model.fit(adapted_source, source_labels)
    adapted_train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    target_test_labels = pd.read_parquet(
        processed / "cic_ddos2019_target.parquet",
        columns=["binary_label"],
    )["binary_label"].to_numpy(dtype=int)[target_test_indices]
    adapted_predictions = coral_model.predict(target_test_arrays)
    adapted_predict_seconds = time.perf_counter() - start
    adapted_probabilities = coral_model.predict_proba(target_test_arrays)[:, 1]
    adapted_metrics = classification_metrics(
        target_test_labels,
        adapted_predictions,
        adapted_probabilities,
    )
    rows.append({
        "experiment": "CORAL CIC-DDoS2019 Test",
        "method": "CORAL + Random Forest",
        "train_seconds": adapted_train_seconds,
        "prediction_seconds": adapted_predict_seconds,
        **adapted_metrics,
    })
    pd.DataFrame({
        "actual": target_test_labels,
        "predicted": adapted_predictions,
        "probability_attack": adapted_probabilities,
    }).to_parquet(
        prediction_dir / "coral_adapted_cic_ddos2019_test.parquet",
        index=False,
    )

    joblib.dump(coral_model, adapted_dir / "coral_random_forest.joblib")
    joblib.dump(source_model, root / "saved_models" / "sklearn" / "coral_source_only_random_forest.joblib")

    comparison = pd.DataFrame(rows)
    comparison.to_csv(metric_dir / "coral_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    plot_rows = comparison[comparison["experiment"].str.contains("CIC-DDoS2019")]
    ax.bar(plot_rows["method"], plot_rows["f1"], color=["#4C78A8", "#F58518"])
    ax.set_title("Source-only versus CORAL on CIC-DDoS2019 Test")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(figure_dir / "coral_cic_ddos2019_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "source": "BoT-IoT",
        "target": "CIC-DDoS2019",
        "adaptation_features": "Unlabeled 80% target feature split",
        "evaluation_features": "Held-out 20% target labeled test split",
        "target_labels_used_for_adaptation": False,
        "target_adaptation_rows": len(target_adaptation_arrays),
        "target_test_rows": len(target_test_arrays),
        "target_split": {
            "method": "feature_grouped_shuffle_split",
            "seed": RANDOM_SEED,
            "test_size": 0.20,
        },
        "preprocessing_artifact": str(
            (root / "saved_models" / "preprocessing" / "bot_iot_source_pipeline.joblib")
            .relative_to(root)
        ),
        "preprocessing": preprocessing_parameter_record(
            preprocessing,
            COMMON_FEATURES,
            len(source_train),
        ),
        "coral_alignment": coral_parameters,
        "features": COMMON_FEATURES,
        "rows": rows,
    }
    (metric_dir / "coral_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def run_reverse_coral_experiment(root: Path) -> dict:
    """Run CIC-DDoS2019 -> BoT-IoT source-only and CORAL experiments."""
    from .feature_engineering import bot_to_common, cic_to_common
    from .preprocessing import cic_chunked_balanced_sample, reservoir_by_binary_label

    per_class = 100_000
    cic_raw = cic_chunked_balanced_sample(
        root / "datasets" / "CIC_DDoS2019" / "cicddos2019_dataset.csv",
        per_class,
        RANDOM_SEED,
    )
    cic_common = cic_to_common(cic_raw)
    cic_common = cic_common.replace([np.inf, -np.inf], np.nan)
    cic_common = cic_common.clip(lower=0)
    cic_common["binary_label"] = binary_attack_labels(
        cic_raw["binary_label"],
        "CIC-DDoS2019",
    )

    bot_raw = reservoir_by_binary_label(
        root / "datasets" / "BoT_IoT" / "balanced_dataset.parquet",
        "attack",
        per_class,
        RANDOM_SEED,
    )
    bot_common = bot_to_common(bot_raw)
    bot_common = bot_common.replace([np.inf, -np.inf], np.nan)
    bot_common = bot_common.clip(lower=0)
    bot_common["binary_label"] = binary_attack_labels(bot_raw["attack"], "BoT-IoT")

    source_train_indices, source_holdout_indices = grouped_split_indices(
        cic_common[COMMON_FEATURES],
        test_size=0.20,
        seed=RANDOM_SEED,
    )
    source_train = cic_common.iloc[source_train_indices]
    source_holdout = cic_common.iloc[source_holdout_indices]
    target_adaptation_indices, target_test_indices = grouped_split_indices(
        bot_common[COMMON_FEATURES],
        test_size=0.20,
        seed=RANDOM_SEED,
    )

    preprocessing = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    source_arrays = preprocessing.fit_transform(source_train[COMMON_FEATURES])
    source_labels = source_train["binary_label"].to_numpy(dtype=int)
    source_holdout_arrays = preprocessing.transform(source_holdout[COMMON_FEATURES])
    source_holdout_labels = source_holdout["binary_label"].to_numpy(dtype=int)
    target_adaptation_arrays = preprocessing.transform(
        bot_common.iloc[target_adaptation_indices][COMMON_FEATURES]
    )
    target_test_arrays = preprocessing.transform(
        bot_common.iloc[target_test_indices][COMMON_FEATURES]
    )

    rows = []
    metric_dir = root / "results" / "metrics"
    prediction_dir = root / "results" / "predictions"
    adapted_dir = root / "saved_models" / "adapted"
    figure_dir = root / "results" / "comparisons"
    for directory in (metric_dir, prediction_dir, adapted_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)

    source_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    start = time.perf_counter()
    source_model.fit(source_arrays, source_labels)
    source_train_seconds = time.perf_counter() - start

    for experiment_name, features, labels in (
        ("Source-only CIC-DDoS2019 Holdout", source_holdout_arrays, source_holdout_labels),
        (
            "Source-only BoT-IoT Test",
            target_test_arrays,
            bot_common["binary_label"].to_numpy(dtype=int)[target_test_indices],
        ),
    ):
        start = time.perf_counter()
        predictions = source_model.predict(features)
        predict_seconds = time.perf_counter() - start
        probabilities = source_model.predict_proba(features)[:, 1]
        metrics = classification_metrics(labels, predictions, probabilities)
        rows.append({
            "experiment": experiment_name,
            "method": "Source-only",
            "train_seconds": source_train_seconds,
            "prediction_seconds": predict_seconds,
            **metrics,
        })
        pd.DataFrame({
            "actual": labels,
            "predicted": predictions,
            "probability_attack": probabilities,
        }).to_parquet(
            prediction_dir / f"reverse_source_only_{experiment_name.lower().replace(' ', '_').replace('-', '_')}.parquet",
            index=False,
        )

    coral_parameters = coral_alignment_parameters(source_arrays, target_adaptation_arrays)
    adapted_source, target_adaptation_features = coral_align(
        source_arrays,
        target_adaptation_arrays,
    )
    np.save(root / "datasets" / "processed" / "coral_reverse_adapted_source.npy", adapted_source)
    np.save(
        root / "datasets" / "processed" / "coral_reverse_target_adaptation_features.npy",
        target_adaptation_features,
    )

    coral_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    start = time.perf_counter()
    coral_model.fit(adapted_source, source_labels)
    adapted_train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    target_test_labels = bot_common["binary_label"].to_numpy(dtype=int)[target_test_indices]
    adapted_predictions = coral_model.predict(target_test_arrays)
    adapted_predict_seconds = time.perf_counter() - start
    adapted_probabilities = coral_model.predict_proba(target_test_arrays)[:, 1]
    adapted_metrics = classification_metrics(
        target_test_labels,
        adapted_predictions,
        adapted_probabilities,
    )
    rows.append({
        "experiment": "CORAL BoT-IoT Test",
        "method": "CORAL + Random Forest",
        "train_seconds": adapted_train_seconds,
        "prediction_seconds": adapted_predict_seconds,
        **adapted_metrics,
    })
    pd.DataFrame({
        "actual": target_test_labels,
        "predicted": adapted_predictions,
        "probability_attack": adapted_probabilities,
    }).to_parquet(
        prediction_dir / "coral_reverse_adapted_bot_iot_test.parquet",
        index=False,
    )
    joblib.dump(coral_model, adapted_dir / "coral_reverse_random_forest.joblib")
    joblib.dump(source_model, root / "saved_models" / "sklearn" / "reverse_source_only_random_forest.joblib")
    preprocessing_artifact = save_preprocessing_pipeline(
        root,
        "reverse_cic_ddos2019_to_bot_iot",
        preprocessing,
    )

    comparison = pd.DataFrame(rows)
    comparison.to_csv(metric_dir / "reverse_coral_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    target_rows = comparison[comparison["experiment"].str.contains("BoT-IoT")]
    ax.bar(target_rows["method"], target_rows["f1"], color=["#4C78A8", "#F58518"])
    ax.set_title("Reverse Source-only versus CORAL on BoT-IoT Test")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(figure_dir / "reverse_coral_bot_iot_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "source": "CIC-DDoS2019",
        "target": "BoT-IoT",
        "source_train_rows": len(source_train),
        "source_holdout_rows": len(source_holdout),
        "target_adaptation_rows": len(target_adaptation_arrays),
        "target_test_rows": len(target_test_arrays),
        "target_labels_used_for_adaptation": False,
        "target_split": {
            "method": "feature_grouped_shuffle_split",
            "seed": RANDOM_SEED,
            "test_size": 0.20,
        },
        "preprocessing_artifact": preprocessing_artifact,
        "preprocessing": preprocessing_parameter_record(
            preprocessing,
            COMMON_FEATURES,
            len(source_train),
        ),
        "coral_alignment": coral_parameters,
        "features": COMMON_FEATURES,
        "rows": rows,
    }
    (metric_dir / "reverse_coral_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def _balanced_csv_source(
    csv_paths: list[Path],
    label_column: str,
    dataset: str,
    per_class: int,
) -> pd.DataFrame:
    def chunks():
        for csv_path in csv_paths:
            for chunk in pd.read_csv(csv_path, chunksize=100_000, low_memory=False):
                chunk.columns = [str(column).strip() for column in chunk.columns]
                if label_column not in chunk.columns:
                    raise ValueError(f"{csv_path} is missing label column {label_column}")
                chunk["binary_label"] = binary_attack_labels(
                    chunk[label_column],
                    dataset,
                    benign_values={"benign"},
                )
                yield chunk

    return deterministic_balanced_sample(
        chunks(),
        "binary_label",
        per_class,
        RANDOM_SEED,
    )


def run_cic_ids2017_experiment(root: Path) -> dict:
    """Run CIC-IDS2017 -> CIC-DDoS2019 with nine verified common CIC features."""
    from .feature_engineering import cic_ids2017_to_common

    feature_columns = [
        "flow_duration",
        "forward_packets",
        "backward_packets",
        "total_packets",
        "forward_bytes",
        "backward_bytes",
        "total_bytes",
        "packet_rate",
        "byte_rate",
    ]
    per_class = 50_000
    source_frame = _balanced_csv_source(
        sorted((root / "datasets" / "CIC_IDS2017").glob("*.csv")),
        "Label",
        "CIC-IDS2017",
        per_class,
    )
    source_common = cic_ids2017_to_common(source_frame)
    source_common = source_common.replace([np.inf, -np.inf], np.nan)
    source_common = source_common.clip(lower=0)
    source_common["binary_label"] = source_frame["binary_label"].astype(int)

    target_path = root / "datasets" / "processed" / "cic_ddos2019_target.parquet"
    target_common = pd.read_parquet(
        target_path,
        columns=feature_columns,
    ).replace([np.inf, -np.inf], np.nan).clip(lower=0)

    source_train_indices, source_holdout_indices = grouped_split_indices(
        source_common[feature_columns],
        test_size=0.20,
        seed=RANDOM_SEED,
    )
    source_train = source_common.iloc[source_train_indices]
    source_holdout = source_common.iloc[source_holdout_indices]
    target_adaptation_indices, target_test_indices = grouped_split_indices(
        target_common,
        test_size=0.20,
        seed=RANDOM_SEED,
    )

    preprocessing = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    source_train_arrays = preprocessing.fit_transform(source_train[feature_columns])
    source_holdout_arrays = preprocessing.transform(source_holdout[feature_columns])
    source_labels = source_train["binary_label"].to_numpy(dtype=int)
    source_holdout_labels = source_holdout["binary_label"].to_numpy(dtype=int)
    target_adaptation_arrays = preprocessing.transform(
        target_common.iloc[target_adaptation_indices]
    )
    target_test_arrays = preprocessing.transform(target_common.iloc[target_test_indices])

    rows = []
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    start = time.perf_counter()
    model.fit(source_train_arrays, source_labels)
    train_seconds = time.perf_counter() - start

    prediction_dir = root / "results" / "predictions"
    metric_dir = root / "results" / "metrics"
    adapted_dir = root / "saved_models" / "adapted"
    figure_dir = root / "results" / "comparisons"
    for directory in (prediction_dir, metric_dir, adapted_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)

    for experiment_name, features, labels in (
        ("Source-only CIC-IDS2017 Holdout", source_holdout_arrays, source_holdout_labels),
        (
            "Source-only CIC-DDoS2019 Test",
            target_test_arrays,
            pd.read_parquet(
                target_path,
                columns=["binary_label"],
            )["binary_label"].to_numpy(dtype=int)[target_test_indices],
        ),
    ):
        start = time.perf_counter()
        predictions = model.predict(features)
        prediction_seconds = time.perf_counter() - start
        probabilities = model.predict_proba(features)[:, 1]
        rows.append({
            "experiment": experiment_name,
            "method": "Source-only",
            "train_seconds": train_seconds,
            "prediction_seconds": prediction_seconds,
            **classification_metrics(labels, predictions, probabilities),
        })
        pd.DataFrame({
            "actual": labels,
            "predicted": predictions,
            "probability_attack": probabilities,
        }).to_parquet(
            prediction_dir / f"cicids2017_source_only_{experiment_name.lower().replace(' ', '_').replace('-', '_')}.parquet",
            index=False,
        )

    coral_parameters = coral_alignment_parameters(
        source_train_arrays,
        target_adaptation_arrays,
    )
    adapted_source, target_adaptation_features = coral_align(
        source_train_arrays,
        target_adaptation_arrays,
    )
    np.save(root / "datasets" / "processed" / "cicids2017_coral_adapted_source.npy", adapted_source)
    np.save(
        root / "datasets" / "processed" / "cicids2017_coral_target_features.npy",
        target_adaptation_features,
    )

    coral_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    start = time.perf_counter()
    coral_model.fit(adapted_source, source_labels)
    adapted_train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    target_test_labels = pd.read_parquet(
        target_path,
        columns=["binary_label"],
    )["binary_label"].to_numpy(dtype=int)[target_test_indices]
    adapted_predictions = coral_model.predict(target_test_arrays)
    adapted_prediction_seconds = time.perf_counter() - start
    adapted_probabilities = coral_model.predict_proba(target_test_arrays)[:, 1]
    rows.append({
        "experiment": "CORAL CIC-DDoS2019 Test",
        "method": "CORAL + Random Forest",
        "train_seconds": adapted_train_seconds,
        "prediction_seconds": adapted_prediction_seconds,
        **classification_metrics(target_test_labels, adapted_predictions, adapted_probabilities),
    })
    pd.DataFrame({
        "actual": target_test_labels,
        "predicted": adapted_predictions,
        "probability_attack": adapted_probabilities,
    }).to_parquet(
        prediction_dir / "cicids2017_coral_cic_ddos2019_test.parquet",
        index=False,
    )
    joblib.dump(coral_model, adapted_dir / "cicids2017_coral_random_forest.joblib")
    joblib.dump(model, root / "saved_models" / "sklearn" / "cicids2017_source_only_random_forest.joblib")
    preprocessing_artifact = save_preprocessing_pipeline(
        root,
        "cicids2017_to_cic_ddos2019",
        preprocessing,
    )

    comparison = pd.DataFrame(rows)
    comparison.to_csv(metric_dir / "cicids2017_coral_comparison.csv", index=False)
    target_rows = comparison[comparison["experiment"].str.contains("CIC-DDoS2019")]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(target_rows["method"], target_rows["f1"], color=["#4C78A8", "#F58518"])
    ax.set_title("CIC-IDS2017 to CIC-DDoS2019: Source-only versus CORAL")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(figure_dir / "cicids2017_coral_cic_ddos2019_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "source": "CIC-IDS2017",
        "target": "CIC-DDoS2019",
        "source_train_rows": len(source_train),
        "source_holdout_rows": len(source_holdout),
        "target_adaptation_rows": len(target_adaptation_arrays),
        "target_test_rows": len(target_test_arrays),
        "target_labels_used_for_adaptation": False,
        "target_split": {
            "method": "feature_grouped_shuffle_split",
            "seed": RANDOM_SEED,
            "test_size": 0.20,
        },
        "preprocessing_artifact": preprocessing_artifact,
        "preprocessing": preprocessing_parameter_record(
            preprocessing,
            feature_columns,
            len(source_train),
        ),
        "coral_alignment": coral_parameters,
        "excluded_feature": "protocol",
        "excluded_feature_reason": "CIC-IDS2017 has no Protocol column",
        "features": feature_columns,
        "rows": rows,
    }
    (metric_dir / "cicids2017_coral_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def run_cse_cic_ids2018_experiment(root: Path) -> dict:
    """Run CSE-CIC-IDS2018 -> CIC-DDoS2019 with a verified CIC schema mapping."""
    from .feature_engineering import cse_cic_ids2018_to_common

    feature_columns = [
        "flow_duration",
        "forward_packets",
        "backward_packets",
        "total_packets",
        "forward_bytes",
        "backward_bytes",
        "total_bytes",
        "packet_rate",
        "byte_rate",
        "protocol",
    ]
    per_class = 50_000

    csv_path = root / "datasets" / "CSE_CIC_IDS2018" / "CSE-CIC-IDS-2018-V2.csv"
    source_frame = _balanced_csv_source(
        [csv_path],
        "label",
        "CSE-CIC-IDS2018",
        per_class,
    )
    source_common = cse_cic_ids2018_to_common(source_frame)
    source_common = source_common.replace([np.inf, -np.inf], np.nan)
    source_common = source_common.clip(lower=0)
    source_common["binary_label"] = source_frame["binary_label"].astype(int)

    target_path = root / "datasets" / "processed" / "cic_ddos2019_target.parquet"
    target_common = pd.read_parquet(
        target_path,
        columns=feature_columns,
    ).replace([np.inf, -np.inf], np.nan).clip(lower=0)

    source_train_indices, source_holdout_indices = grouped_split_indices(
        source_common[feature_columns],
        test_size=0.20,
        seed=RANDOM_SEED,
    )
    source_train = source_common.iloc[source_train_indices]
    source_holdout = source_common.iloc[source_holdout_indices]
    target_adaptation_indices, target_test_indices = grouped_split_indices(
        target_common,
        test_size=0.20,
        seed=RANDOM_SEED,
    )

    preprocessing = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    source_train_arrays = preprocessing.fit_transform(source_train[feature_columns])
    source_holdout_arrays = preprocessing.transform(source_holdout[feature_columns])
    source_labels = source_train["binary_label"].to_numpy(dtype=int)
    source_holdout_labels = source_holdout["binary_label"].to_numpy(dtype=int)
    target_adaptation_arrays = preprocessing.transform(
        target_common.iloc[target_adaptation_indices]
    )
    target_test_arrays = preprocessing.transform(target_common.iloc[target_test_indices])

    rows = []
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    start = time.perf_counter()
    model.fit(source_train_arrays, source_labels)
    train_seconds = time.perf_counter() - start

    prediction_dir = root / "results" / "predictions"
    metric_dir = root / "results" / "metrics"
    adapted_dir = root / "saved_models" / "adapted"
    figure_dir = root / "results" / "comparisons"
    for directory in (prediction_dir, metric_dir, adapted_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)

    for experiment_name, features, labels in (
        ("Source-only CSE-CIC-IDS2018 Holdout", source_holdout_arrays, source_holdout_labels),
        (
            "Source-only CIC-DDoS2019 Test",
            target_test_arrays,
            pd.read_parquet(
                target_path,
                columns=["binary_label"],
            )["binary_label"].to_numpy(dtype=int)[target_test_indices],
        ),
    ):
        start = time.perf_counter()
        predictions = model.predict(features)
        prediction_seconds = time.perf_counter() - start
        probabilities = model.predict_proba(features)[:, 1]
        rows.append({
            "experiment": experiment_name,
            "method": "Source-only",
            "train_seconds": train_seconds,
            "prediction_seconds": prediction_seconds,
            **classification_metrics(labels, predictions, probabilities),
        })
        pd.DataFrame({
            "actual": labels,
            "predicted": predictions,
            "probability_attack": probabilities,
        }).to_parquet(
            prediction_dir / f"cse_cicids2018_source_only_{experiment_name.lower().replace(' ', '_').replace('-', '_')}.parquet",
            index=False,
        )

    coral_parameters = coral_alignment_parameters(
        source_train_arrays,
        target_adaptation_arrays,
    )
    adapted_source, target_adaptation_features = coral_align(
        source_train_arrays,
        target_adaptation_arrays,
    )
    np.save(root / "datasets" / "processed" / "cse_cicids2018_coral_adapted_source.npy", adapted_source)
    np.save(
        root / "datasets" / "processed" / "cse_cicids2018_coral_target_features.npy",
        target_adaptation_features,
    )

    coral_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    start = time.perf_counter()
    coral_model.fit(adapted_source, source_labels)
    adapted_train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    target_test_labels = pd.read_parquet(
        target_path,
        columns=["binary_label"],
    )["binary_label"].to_numpy(dtype=int)[target_test_indices]
    adapted_predictions = coral_model.predict(target_test_arrays)
    adapted_prediction_seconds = time.perf_counter() - start
    adapted_probabilities = coral_model.predict_proba(target_test_arrays)[:, 1]
    rows.append({
        "experiment": "CORAL CIC-DDoS2019 Test",
        "method": "CORAL + Random Forest",
        "train_seconds": adapted_train_seconds,
        "prediction_seconds": adapted_prediction_seconds,
        **classification_metrics(target_test_labels, adapted_predictions, adapted_probabilities),
    })
    pd.DataFrame({
        "actual": target_test_labels,
        "predicted": adapted_predictions,
        "probability_attack": adapted_probabilities,
    }).to_parquet(
        prediction_dir / "cse_cicids2018_coral_cic_ddos2019_test.parquet",
        index=False,
    )
    joblib.dump(coral_model, adapted_dir / "cse_cicids2018_coral_random_forest.joblib")
    joblib.dump(model, root / "saved_models" / "sklearn" / "cse_cicids2018_source_only_random_forest.joblib")
    preprocessing_artifact = save_preprocessing_pipeline(
        root,
        "cse_cicids2018_to_cic_ddos2019",
        preprocessing,
    )

    comparison = pd.DataFrame(rows)
    comparison.to_csv(metric_dir / "cse_cicids2018_coral_comparison.csv", index=False)
    target_rows = comparison[comparison["experiment"].str.contains("CIC-DDoS2019")]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(target_rows["method"], target_rows["f1"], color=["#4C78A8", "#F58518"])
    ax.set_title("CSE-CIC-IDS2018 to CIC-DDoS2019: Source-only versus CORAL")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(figure_dir / "cse_cicids2018_coral_cic_ddos2019_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "source": "CSE-CIC-IDS2018",
        "target": "CIC-DDoS2019",
        "source_train_rows": len(source_train),
        "source_holdout_rows": len(source_holdout),
        "target_adaptation_rows": len(target_adaptation_arrays),
        "target_test_rows": len(target_test_arrays),
        "target_labels_used_for_adaptation": False,
        "target_split": {
            "method": "feature_grouped_shuffle_split",
            "seed": RANDOM_SEED,
            "test_size": 0.20,
        },
        "preprocessing_artifact": preprocessing_artifact,
        "preprocessing": preprocessing_parameter_record(
            preprocessing,
            feature_columns,
            len(source_train),
        ),
        "coral_alignment": coral_parameters,
        "features": feature_columns,
        "rows": rows,
    }
    (metric_dir / "cse_cicids2018_coral_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run CORAL domain adaptation experiment")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--reverse", action="store_true", help="Run CIC-DDoS2019 -> BoT-IoT instead")
    parser.add_argument("--cicids2017", action="store_true", help="Run CIC-IDS2017 -> CIC-DDoS2019")
    parser.add_argument("--cse-cicids2018", action="store_true", help="Run CSE-CIC-IDS2018 -> CIC-DDoS2019")
    args = parser.parse_args()
    if args.cse_cicids2018:
        summary = run_cse_cic_ids2018_experiment(args.root.resolve())
        print(json.dumps(summary, indent=2))
        return 0
    if args.cicids2017:
        summary = run_cic_ids2017_experiment(args.root.resolve())
        print(json.dumps(summary, indent=2))
        return 0
    if args.reverse:
        summary = run_reverse_coral_experiment(args.root.resolve())
        print(json.dumps(summary, indent=2))
        return 0
    summary = run_coral_experiment(args.root.resolve())
    print(json.dumps({
        "source": summary["source"],
        "target": summary["target"],
        "target_labels_used_for_adaptation": summary["target_labels_used_for_adaptation"],
        "target_adaptation_rows": summary["target_adaptation_rows"],
        "target_test_rows": summary["target_test_rows"],
        "rows": summary["rows"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
