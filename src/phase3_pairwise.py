"""Pairwise cross-dataset Random Forest and CORAL experiments."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from .config import COMMON_FEATURES, RANDOM_SEED
from .cross_dataset_experiments import (
    balanced_ciciot_sample,
    balanced_ton_iot_sample,
    ciciot_to_common,
    ton_iot_to_common,
)
from .domain_adaptation import (
    _balanced_csv_source,
    coral_alignment,
    coral_alignment_parameters,
)
from .feature_engineering import (
    bot_to_common,
    cic_ids2017_to_common,
    cic_to_common,
    cse_cic_ids2018_to_common,
)
from .preprocessing import (
    assert_feature_groups_disjoint,
    binary_attack_labels,
    clean_common_features,
    cic_chunked_balanced_sample,
    deterministic_row_sample,
    grouped_split_indices,
    preprocessing_parameter_record,
    reservoir_by_binary_label,
)
from .phase3_experiments import (
    _save_prediction_artifacts,
    _verify_saved_predictions,
)


PAIR_SOURCE_PER_CLASS = 10_000
PAIR_TARGET_SAMPLE_ROWS = 100_000
MIN_PAIR_FEATURES = 2
DATASET_NAMES = (
    "BoT-IoT",
    "CIC-DDoS2019",
    "CIC-IDS2017",
    "CSE-CIC-IDS2018",
    "CICIoT2023",
    "ToN-IoT",
)
FEATURE_SUPPORT = {
    "BoT-IoT": set(COMMON_FEATURES),
    "CIC-DDoS2019": set(COMMON_FEATURES),
    "CIC-IDS2017": set(COMMON_FEATURES) - {"protocol"},
    "CSE-CIC-IDS2018": set(COMMON_FEATURES),
    "CICIoT2023": {"protocol", "packet_rate"},
    "ToN-IoT": set(COMMON_FEATURES),
}


def cross_dataset_compatibility() -> pd.DataFrame:
    rows = []
    for source in DATASET_NAMES:
        for target in DATASET_NAMES:
            if source == target:
                continue
            features = [
                feature for feature in COMMON_FEATURES
                if feature in FEATURE_SUPPORT[source] and feature in FEATURE_SUPPORT[target]
            ]
            compatible = len(features) >= MIN_PAIR_FEATURES
            if not compatible:
                reason = (
                    f"Only {len(features)} verified common feature is available; "
                    f"at least {MIN_PAIR_FEATURES} are required."
                )
            elif len(features) < len(COMMON_FEATURES):
                reason = (
                    f"Partial semantic mapping with {len(features)} features; "
                    "interpret as a limited-feature experiment."
                )
            else:
                reason = "Full documented common-feature mapping is available."
            rows.append({
                "source": source,
                "target": target,
                "compatible": compatible,
                "feature_count": len(features),
                "common_features": "|".join(features),
                "reason": reason,
            })
    return pd.DataFrame(rows)


def _csv_chunks(path: Path, columns: set[str]):
    for chunk in pd.read_csv(
        path,
        chunksize=100_000,
        low_memory=False,
        usecols=lambda column: str(column).strip() in columns,
    ):
        chunk.columns = [str(column).strip() for column in chunk.columns]
        yield chunk


def _raw_target_chunks(root: Path, dataset: str):
    if dataset == "BoT-IoT":
        path = root / "datasets" / "BoT_IoT" / "balanced_dataset.parquet"
        columns = [
            "dur", "spkts", "dpkts", "pkts", "sbytes", "dbytes", "rate",
            "proto_number", "attack",
        ]
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(columns=columns, batch_size=100_000):
            yield batch.to_pandas()
        return
    if dataset == "CIC-DDoS2019":
        path = root / "datasets" / "CIC_DDoS2019" / "cicddos2019_dataset.csv"
        columns = {
            "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
            "Fwd Packets Length Total", "Bwd Packets Length Total",
            "Flow Packets/s", "Flow Bytes/s", "Protocol", "Class",
        }
        yield from _csv_chunks(path, columns)
        return
    if dataset == "CIC-IDS2017":
        paths = sorted((root / "datasets" / "CIC_IDS2017").glob("*.csv"))
        columns = {
            "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
            "Total Length of Fwd Packets", "Total Length of Bwd Packets",
            "Flow Packets/s", "Flow Bytes/s", "Label",
        }
        for path in paths:
            yield from _csv_chunks(path, columns)
        return
    if dataset == "CSE-CIC-IDS2018":
        path = root / "datasets" / "CSE_CIC_IDS2018" / "CSE-CIC-IDS-2018-V2.csv"
        columns = {
            "Flow_Duration", "Tot_Fwd_Pkts", "Tot_Bwd_Pkts",
            "TotLen_Fwd_Pkts", "TotLen_Bwd_Pkts", "Flow_Pkts/s",
            "Flow_Byts/s", "Protocol", "label",
        }
        yield from _csv_chunks(path, columns)
        return
    if dataset == "CICIoT2023":
        path = root / "datasets" / "CICIoT2023" / "train-00000-of-00001.parquet"
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(
            columns=["Protocol Type", "Rate", "label"],
            batch_size=100_000,
        ):
            yield batch.to_pandas()
        return
    if dataset == "ToN-IoT":
        path = root / "datasets" / "ToN_IoT" / "train_test_network.csv"
        columns = {
            "duration", "src_pkts", "dst_pkts", "src_bytes", "dst_bytes",
            "proto", "label",
        }
        yield from _csv_chunks(path, columns)
        return
    raise ValueError(f"Unknown dataset: {dataset}")


def _target_label_series(
    frame: pd.DataFrame | pd.Series,
    dataset: str,
) -> pd.Series:
    label_columns = {
        "BoT-IoT": "attack",
        "CIC-DDoS2019": "Class",
        "CIC-IDS2017": "Label",
        "CSE-CIC-IDS2018": "label",
        "CICIoT2023": "label",
        "ToN-IoT": "label",
    }
    if dataset not in label_columns:
        raise ValueError(f"Unknown dataset: {dataset}")
    labels = frame if isinstance(frame, pd.Series) else frame[label_columns[dataset]]
    if dataset in {"CIC-DDoS2019", "CIC-IDS2017", "CSE-CIC-IDS2018"}:
        return binary_attack_labels(labels, dataset, {"benign"})
    return binary_attack_labels(labels, dataset)


def _to_common(frame: pd.DataFrame, dataset: str) -> pd.DataFrame:
    if dataset == "BoT-IoT":
        mapped = bot_to_common(frame)
    elif dataset == "CIC-DDoS2019":
        mapped = cic_to_common(frame)
    elif dataset == "CIC-IDS2017":
        mapped = cic_ids2017_to_common(frame)
    elif dataset == "CSE-CIC-IDS2018":
        mapped = cse_cic_ids2018_to_common(frame)
    elif dataset == "CICIoT2023":
        mapped = ciciot_to_common(frame)
    elif dataset == "ToN-IoT":
        mapped = ton_iot_to_common(frame)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return clean_common_features(mapped)


def _load_balanced_source(root: Path, dataset: str) -> tuple[pd.DataFrame, np.ndarray]:
    if dataset == "BoT-IoT":
        raw = reservoir_by_binary_label(
            root / "datasets" / "BoT_IoT" / "balanced_dataset.parquet",
            "attack",
            PAIR_SOURCE_PER_CLASS,
            RANDOM_SEED,
        )
        labels = binary_attack_labels(raw["attack"], dataset).to_numpy(dtype=np.int8)
    elif dataset == "CIC-DDoS2019":
        raw = cic_chunked_balanced_sample(
            root / "datasets" / "CIC_DDoS2019" / "cicddos2019_dataset.csv",
            PAIR_SOURCE_PER_CLASS,
            RANDOM_SEED,
        )
        labels = raw["binary_label"].to_numpy(dtype=np.int8)
    elif dataset == "CIC-IDS2017":
        raw = _balanced_csv_source(
            sorted((root / "datasets" / "CIC_IDS2017").glob("*.csv")),
            "Label",
            dataset,
            PAIR_SOURCE_PER_CLASS,
        )
        labels = raw["binary_label"].to_numpy(dtype=np.int8)
    elif dataset == "CSE-CIC-IDS2018":
        raw = _balanced_csv_source(
            [root / "datasets" / "CSE_CIC_IDS2018" / "CSE-CIC-IDS-2018-V2.csv"],
            "label",
            dataset,
            PAIR_SOURCE_PER_CLASS,
        )
        labels = raw["binary_label"].to_numpy(dtype=np.int8)
    elif dataset == "CICIoT2023":
        raw = balanced_ciciot_sample(root, PAIR_SOURCE_PER_CLASS)
        labels = raw["binary_label"].to_numpy(dtype=np.int8)
    elif dataset == "ToN-IoT":
        raw = balanced_ton_iot_sample(root, PAIR_SOURCE_PER_CLASS)
        labels = raw["binary_label"].to_numpy(dtype=np.int8)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return _to_common(raw, dataset), labels


def _load_unstratified_target(root: Path, dataset: str) -> tuple[pd.DataFrame, pd.Series]:
    raw = deterministic_row_sample(
        _raw_target_chunks(root, dataset),
        PAIR_TARGET_SAMPLE_ROWS,
        RANDOM_SEED,
    )
    label_column = {
        "BoT-IoT": "attack",
        "CIC-DDoS2019": "Class",
        "CIC-IDS2017": "Label",
        "CSE-CIC-IDS2018": "label",
        "CICIoT2023": "label",
        "ToN-IoT": "label",
    }[dataset]
    return _to_common(raw, dataset), raw[label_column].copy()


def _save_pair_prediction(
    *,
    features: np.ndarray,
    labels: np.ndarray,
    model: RandomForestClassifier,
    output_dir: Path,
    figure_dir: Path,
    stem: str,
    title: str,
    threshold: float = 0.5,
) -> tuple[dict, dict, float]:
    started = time.perf_counter()
    probability = model.predict_proba(features)[:, 1]
    predicted = (probability >= threshold).astype(np.int8)
    prediction_seconds = time.perf_counter() - started
    pred_frame = pd.DataFrame({
        "predicted": predicted.astype(np.int8),
        "probability_attack": probability.astype(np.float64),
    })
    prediction_path = output_dir / f"{stem}.parquet"
    metrics, diagnostic = _save_prediction_artifacts(
        pred_frame,
        labels,
        prediction_path,
        figure_dir,
        title,
    )
    return metrics, diagnostic, prediction_seconds


def _select_binary_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, float]:
    """Select a fixed probability threshold using validation data only."""
    labels = np.asarray(labels, dtype=np.int8)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or probabilities.ndim != 1 or len(labels) != len(probabilities):
        raise ValueError("Threshold validation labels and probabilities must match")
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.linspace(0.05, 0.95, 19):
        predictions = (probabilities >= threshold).astype(np.int8)
        score = float(f1_score(labels, predictions, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)
    return best_threshold, best_f1


def run_phase3_pairwise_experiments(
    root: Path,
    run_id: str,
    pair_directory_name: str = "pair_matrix",
) -> dict:
    root = root.resolve()
    if not re.fullmatch(r"pair_matrix(?:_[A-Za-z0-9_.-]+)?", pair_directory_name):
        raise ValueError(
            "pair_directory_name must start with 'pair_matrix' and contain only "
            "letters, digits, dot, underscore, or hyphen"
        )
    run_dir = root / "results" / "phase3" / run_id
    if not (run_dir / "master_comparison.csv").is_file():
        raise FileNotFoundError(
            f"Completed main Phase 3 run is required before pairwise experiments: {run_dir}"
        )
    pair_dir = run_dir / pair_directory_name
    complete_name = (
        "master_comparison_complete.csv"
        if pair_directory_name == "pair_matrix"
        else f"master_comparison_{pair_directory_name}_complete.csv"
    )
    complete_path = run_dir / complete_name
    if pair_dir.exists() or complete_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite pairwise outputs: {pair_dir} or {complete_path}"
        )
    prediction_dir = pair_dir / "predictions"
    model_dir = pair_dir / "models"
    figure_dir = pair_dir / "figures"
    metric_dir = pair_dir / "metrics"
    for directory in (prediction_dir, model_dir, figure_dir, metric_dir):
        directory.mkdir(parents=True, exist_ok=False)

    compatibility = cross_dataset_compatibility()
    compatibility.to_csv(metric_dir / "compatibility_matrix.csv", index=False)
    supported = compatibility[compatibility["compatible"]]
    samples: dict[str, dict[str, object]] = {}
    source_samples: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    target_samples: dict[str, tuple[pd.DataFrame, pd.Series]] = {}
    dataset_load_errors: dict[str, list[str]] = {}
    for dataset in DATASET_NAMES:
        print(f"Sampling source records for {dataset}", flush=True)
        try:
            source_samples[dataset] = _load_balanced_source(root, dataset)
        except Exception as error:
            dataset_load_errors.setdefault(dataset, []).append(
                f"source sampling: {type(error).__name__}: {str(error).splitlines()[0]}"
            )
            print(
                f"Source sampling failed for {dataset}: {dataset_load_errors[dataset][-1]}",
                flush=True,
            )
        print(f"Sampling unlabeled target candidate stream for {dataset}", flush=True)
        try:
            target_samples[dataset] = _load_unstratified_target(root, dataset)
        except Exception as error:
            dataset_load_errors.setdefault(dataset, []).append(
                f"target sampling: {type(error).__name__}: {str(error).splitlines()[0]}"
            )
            print(
                f"Target sampling failed for {dataset}: {dataset_load_errors[dataset][-1]}",
                flush=True,
            )

    main_summary = json.loads(
        (run_dir / "metrics" / "run_summary.json").read_text(encoding="utf-8")
    )
    regularization = main_summary.get("selected_coral_regularization")
    if regularization is None:
        raise ValueError("Main Phase 3 run did not record a selected CORAL regularization")

    result_rows: list[dict] = []
    diagnostics: list[dict] = []
    errors: list[dict] = []
    for pair in supported.to_dict(orient="records"):
        source_name = pair["source"]
        target_name = pair["target"]
        feature_columns = pair["common_features"].split("|")
        pair_slug = f"{source_name}_{target_name}".lower().replace("-", "_").replace(" ", "_")
        print(
            f"Running {source_name} -> {target_name} using {len(feature_columns)} features",
            flush=True,
        )
        try:
            missing_samples = [
                dataset
                for dataset, samples_for_dataset in (
                    (source_name, source_samples),
                    (target_name, target_samples),
                )
                if dataset not in samples_for_dataset
            ]
            if missing_samples:
                details = "; ".join(
                    f"{dataset}: {'; '.join(dataset_load_errors.get(dataset, [])) or 'sampling unavailable'}"
                    for dataset in missing_samples
                )
                raise RuntimeError(f"Dataset sample unavailable: {details}")
            source_common, source_labels = source_samples[source_name]
            target_common, target_raw_labels = target_samples[target_name]
            source_features = source_common[feature_columns]
            target_features = target_common[feature_columns]
            source_train_indices, source_holdout_indices = grouped_split_indices(
                source_features,
                test_size=0.20,
                seed=RANDOM_SEED,
            )
            target_adaptation_indices, target_test_indices = grouped_split_indices(
                target_features,
                test_size=0.20,
                seed=RANDOM_SEED,
            )
            assert_feature_groups_disjoint(
                source_features.iloc[source_train_indices],
                source_features.iloc[source_holdout_indices],
            )
            assert_feature_groups_disjoint(
                target_features.iloc[target_adaptation_indices],
                target_features.iloc[target_test_indices],
            )

            pair_inner_indices, pair_validation_indices = grouped_split_indices(
                source_features.iloc[source_train_indices],
                test_size=0.20,
                seed=RANDOM_SEED,
            )
            pair_inner_labels = source_labels[source_train_indices][pair_inner_indices]
            pair_validation_labels = source_labels[source_train_indices][pair_validation_indices]
            pair_inner_source = source_features.iloc[source_train_indices].iloc[pair_inner_indices]
            pair_validation_source = source_features.iloc[source_train_indices].iloc[pair_validation_indices]

            model_params = {
                "n_estimators": 50,
                "max_depth": 12,
                "min_samples_leaf": 2,
                "class_weight": "balanced_subsample",
                "n_jobs": 1,
                "random_state": RANDOM_SEED,
            }
            best_preprocessing_score = -1.0
            preprocessing: Pipeline | None = None
            preprocessing_name = ""
            for candidate_name, scaler in (
                ("standard", StandardScaler()),
                ("robust", RobustScaler()),
            ):
                candidate = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", scaler),
                ])
                candidate_inner = candidate.fit_transform(pair_inner_source)
                candidate_validation = candidate.transform(pair_validation_source)
                candidate_model = RandomForestClassifier(**model_params)
                candidate_model.fit(candidate_inner, pair_inner_labels)
                candidate_validation_probability = candidate_model.predict_proba(
                    candidate_validation
                )[:, 1]
                _, candidate_validation_f1 = _select_binary_threshold(
                    pair_validation_labels,
                    candidate_validation_probability,
                )
                if candidate_validation_f1 > best_preprocessing_score:
                    best_preprocessing_score = candidate_validation_f1
                    preprocessing_name = candidate_name
                    preprocessing = Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", type(scaler)()),
                    ])
                    preprocessing.fit(source_features.iloc[source_train_indices])

            if preprocessing is None:
                raise RuntimeError("No pairwise preprocessing candidate completed")
            preprocessing_path = model_dir / f"preprocessing_{pair_slug}.joblib"
            joblib.dump(preprocessing, preprocessing_path)
            preprocessing_record = preprocessing_parameter_record(
                preprocessing,
                feature_columns,
                len(source_train_indices),
            )
            (metric_dir / f"{pair_slug}_preprocessing_parameters.json").write_text(
                json.dumps({
                    **preprocessing_record,
                    "pipeline_path": str(preprocessing_path.relative_to(run_dir)),
                    "selected_source_validation_preprocessing": preprocessing_name,
                    "source_validation_f1": best_preprocessing_score,
                }, indent=2),
                encoding="utf-8",
            )
            source_train = preprocessing.transform(
                source_features.iloc[source_train_indices]
            )
            source_holdout = preprocessing.transform(
                source_features.iloc[source_holdout_indices]
            )
            target_adaptation = preprocessing.transform(
                target_features.iloc[target_adaptation_indices]
            )
            target_test = preprocessing.transform(target_features.iloc[target_test_indices])
            source_train_labels = source_labels[source_train_indices]
            source_holdout_labels = source_labels[source_holdout_indices]

            source_inner_full = preprocessing.transform(pair_inner_source)
            source_validation_full = preprocessing.transform(pair_validation_source)
            pair_validation_full = source_validation_full
            best_coral_score = -1.0
            selected_coral_regularization = float(regularization)
            for coral_candidate in (1e-6, 1e-4, 1e-2, 1e-1):
                alignment_candidate, inner_mean, adaptation_mean = coral_alignment(
                    source_inner_full,
                    target_adaptation,
                    coral_candidate,
                )
                aligned_inner = (
                    source_inner_full - inner_mean
                ) @ alignment_candidate + adaptation_mean
                aligned_validation = (
                    source_validation_full - inner_mean
                ) @ alignment_candidate + adaptation_mean
                candidate_model = RandomForestClassifier(**model_params)
                candidate_model.fit(aligned_inner, pair_inner_labels)
                candidate_probability = candidate_model.predict_proba(
                    aligned_validation
                )[:, 1]
                _, candidate_f1 = _select_binary_threshold(
                    pair_validation_labels,
                    candidate_probability,
                )
                if candidate_f1 > best_coral_score:
                    best_coral_score = candidate_f1
                    selected_coral_regularization = coral_candidate

            coral_started = time.perf_counter()
            alignment, source_mean, target_mean = coral_alignment(
                source_train,
                target_adaptation,
                selected_coral_regularization,
            )
            coral_alignment_seconds = time.perf_counter() - coral_started
            aligned_source_train = (
                source_train - source_mean
            ) @ alignment + target_mean
            model_results = {}
            for method, train_features in (
                ("source_only", source_train),
                ("coral", aligned_source_train),
            ):
                model = RandomForestClassifier(**model_params)
                started = time.perf_counter()
                model.fit(train_features, source_train_labels)
                train_seconds = time.perf_counter() - started
                model_path = model_dir / f"{method}_{pair_slug}.joblib"
                joblib.dump(model, model_path)
                if method == "coral":
                    alignment_params = coral_alignment_parameters(
                        source_train,
                        target_adaptation,
                        selected_coral_regularization,
                    )
                    (metric_dir / f"{pair_slug}_coral_parameters.json").write_text(
                        json.dumps(alignment_params, indent=2),
                        encoding="utf-8",
                    )
                    validation_for_threshold = (
                        pair_validation_full - source_mean
                    ) @ alignment + target_mean
                else:
                    validation_for_threshold = pair_validation_full
                validation_probability = model.predict_proba(
                    validation_for_threshold
                )[:, 1]
                selected_threshold, threshold_validation_f1 = _select_binary_threshold(
                    pair_validation_labels,
                    validation_probability,
                )
                model_results[method] = {
                    "model": model,
                    "train_seconds": train_seconds,
                    "coral_alignment_seconds": (
                        coral_alignment_seconds if method == "coral" else 0.0
                    ),
                    "model_path": str(model_path.relative_to(run_dir)),
                    "selected_threshold": selected_threshold,
                    "threshold_validation_f1": threshold_validation_f1,
                }

            # Target test labels are accessed only after both source/CORAL fits.
            target_test_labels = _target_label_series(
                target_raw_labels.iloc[target_test_indices],
                target_name,
            ).to_numpy(dtype=np.int8)
            for method, model_record in model_results.items():
                model = model_record["model"]
                if method == "coral":
                    source_holdout_eval = (
                        source_holdout - source_mean
                    ) @ alignment + target_mean
                else:
                    source_holdout_eval = source_holdout
                for split_name, features, labels in (
                    ("source_holdout", source_holdout_eval, source_holdout_labels),
                    ("target_test", target_test, target_test_labels),
                ):
                    stem = f"{method}_{pair_slug}_{split_name}"
                    metrics, diagnostic, predict_seconds = _save_pair_prediction(
                        features=features,
                        labels=labels,
                        model=model,
                        output_dir=prediction_dir,
                        figure_dir=figure_dir,
                        stem=stem,
                        title=f"{method}: {source_name} -> {target_name}: {split_name}",
                        threshold=model_record["selected_threshold"],
                    )
                    result_rows.append({
                        "source": source_name,
                        "target": target_name,
                        "method": method,
                        "model": "Sklearn Random Forest",
                        "evaluation_split": split_name,
                        "feature_count": len(feature_columns),
                        "common_features": "|".join(feature_columns),
                        "train_seconds": model_record["train_seconds"],
                        "coral_alignment_seconds": model_record[
                            "coral_alignment_seconds"
                        ],
                        "prediction_seconds": predict_seconds,
                        "prediction_file": (
                            f"{pair_directory_name}/predictions/{stem}.parquet"
                        ),
                        "selected_parameters": json.dumps({
                            **model_params,
                            "coral_regularization":
                                selected_coral_regularization
                                if method == "coral"
                                else None,
                            "preprocessing": preprocessing_name,
                            "threshold": model_record["selected_threshold"],
                            "threshold_validation_f1":
                                model_record["threshold_validation_f1"],
                        }, sort_keys=True),
                        **metrics,
                    })
                    diagnostics.append({
                        "source": source_name,
                        "target": target_name,
                        "method": method,
                        "evaluation_split": split_name,
                        **diagnostic,
                    })
            samples[f"{source_name}->{target_name}"] = {
                "source_rows": len(source_common),
                "target_rows": len(target_common),
                "source_train_rows": len(source_train_indices),
                "source_holdout_rows": len(source_holdout_indices),
                "target_adaptation_rows": len(target_adaptation_indices),
                "target_test_rows": len(target_test_indices),
                "features": feature_columns,
            }
        except Exception as error:
            errors.append({
                "source": source_name,
                "target": target_name,
                "error": f"{type(error).__name__}: {str(error).splitlines()[0]}",
            })
            print(
                f"Pair failed; continuing: {source_name} -> {target_name}: "
                f"{errors[-1]['error']}",
                flush=True,
            )

    main_comparison = pd.read_csv(run_dir / "master_comparison.csv")
    pair_comparison = pd.DataFrame(result_rows)
    if pair_comparison.empty:
        pair_comparison = pd.DataFrame(columns=main_comparison.columns)
    if not pair_comparison.empty:
        verification = _verify_saved_predictions(pair_comparison, run_dir)
        verification.to_csv(metric_dir / "prediction_metric_recalculation.csv", index=False)
    else:
        verification = pd.DataFrame(columns=["verified", "prediction_file"])

    pair_comparison.to_csv(metric_dir / "pairwise_comparison.csv", index=False)
    diagnostic_columns = [
        "source",
        "target",
        "method",
        "model",
        "evaluation_split",
        "prediction_file",
        "rows",
        "actual_class_count",
        "predicted_class_count",
        "all_one_class_prediction",
        "zero_f1",
        "near_perfect_f1",
        "roc_auc",
        "f1",
    ]
    pd.DataFrame(diagnostics, columns=diagnostic_columns).to_csv(
        metric_dir / "prediction_diagnostics.csv",
        index=False,
    )
    if errors:
        (metric_dir / "pair_errors.json").write_text(
            json.dumps(errors, indent=2),
            encoding="utf-8",
        )
    completed_compatibility = compatibility.copy()
    completed_compatibility["execution_status"] = completed_compatibility.apply(
        lambda row: (
            "unsupported"
            if not row["compatible"]
            else "failed"
            if any(
                error["source"] == row["source"] and error["target"] == row["target"]
                for error in errors
            )
            else "completed"
            if any(
                item["source"] == row["source"] and item["target"] == row["target"]
                for item in result_rows
            )
            else "not_run"
        ),
        axis=1,
    )
    completed_compatibility.to_csv(
        metric_dir / "compatibility_matrix.csv",
        index=False,
    )
    complete_comparison = pd.concat(
        [main_comparison, pair_comparison],
        ignore_index=True,
        sort=False,
    )
    complete_comparison.to_csv(complete_path, index=False)
    summary = {
        "run_id": run_id,
        "output_directory": pair_directory_name,
        "supported_directed_pairs": len(supported),
        "unsupported_directed_pairs": len(compatibility) - len(supported),
        "completed_directed_pairs": int(
            (completed_compatibility["execution_status"] == "completed").sum()
        ),
        "failed_pairs": errors,
        "dataset_load_errors": dataset_load_errors,
        "pair_prediction_rows": len(pair_comparison),
        "prediction_metric_recalculation_passed": bool(
            verification.empty or verification["verified"].all()
        ),
        "sampling": {
            "source_per_class_cap": PAIR_SOURCE_PER_CLASS,
            "target_unstratified_row_cap": PAIR_TARGET_SAMPLE_ROWS,
            "seed": RANDOM_SEED,
        },
        "model": (
            "RandomForestClassifier with balanced subsampling, source-validation "
            "preprocessing/CORAL/threshold tuning; no target-label tuning"
        ),
        "fallback_coral_regularization_from_main_run": float(regularization),
        "pair_splits": samples,
        "compatibility": completed_compatibility.to_dict(orient="records"),
    }
    (metric_dir / "pairwise_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 supported directed cross-dataset pairs"
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--pair-directory-name", default="pair_matrix")
    args = parser.parse_args()
    summary = run_phase3_pairwise_experiments(
        args.root,
        args.run_id,
        args.pair_directory_name,
    )
    print(json.dumps({
        "run_id": summary["run_id"],
        "supported_directed_pairs": summary["supported_directed_pairs"],
        "unsupported_directed_pairs": summary["unsupported_directed_pairs"],
        "completed_directed_pairs": summary["completed_directed_pairs"],
        "pair_prediction_rows": summary["pair_prediction_rows"],
        "prediction_metric_recalculation_passed": summary[
            "prediction_metric_recalculation_passed"
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
