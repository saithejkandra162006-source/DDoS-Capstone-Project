"""Reusable preprocessing and memory-bounded dataset sampling."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import COMMON_FEATURES, PROJECT_ROOT, RANDOM_SEED, SAMPLE_PER_CLASS
from .feature_engineering import bot_to_common, cic_to_common


def binary_attack_labels(
    labels: pd.Series,
    dataset: str,
    benign_values: set[str] | None = None,
) -> pd.Series:
    if labels.isna().any():
        raise ValueError(f"{dataset} contains missing labels")

    normalized = labels.astype(str).str.strip().str.casefold()
    if benign_values is not None:
        benign = {value.strip().casefold() for value in benign_values}
        return pd.Series(
            (~normalized.isin(benign)).astype(np.int8),
            index=labels.index,
            name="binary_label",
        )

    numeric = pd.to_numeric(labels, errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"{dataset} labels must contain only binary 0/1 values")
    if not numeric.isin([0, 1]).all():
        invalid = sorted(numeric.loc[~numeric.isin([0, 1])].astype(str).unique())
        raise ValueError(f"{dataset} has non-binary labels: {invalid}")
    return pd.Series(
        numeric.astype(np.int8),
        index=labels.index,
        name="binary_label",
    )


def _update_reservoir(
    reservoir: pd.DataFrame,
    seen: int,
    rows: pd.DataFrame,
    size: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, int]:
    fill_count = min(size - len(reservoir), len(rows))
    if fill_count:
        reservoir = pd.concat(
            [reservoir, rows.iloc[:fill_count]],
            ignore_index=True,
        )
        seen += fill_count
    remaining = rows.iloc[fill_count:]
    if remaining.empty:
        return reservoir, seen

    population_sizes = seen + np.arange(1, len(remaining) + 1, dtype=np.int64)
    selected_slots = rng.integers(0, population_sizes)
    replacement_rows = np.flatnonzero(selected_slots < size)
    if replacement_rows.size:
        last_row_for_slot = np.full(size, -1, dtype=np.int64)
        np.maximum.at(
            last_row_for_slot,
            selected_slots[replacement_rows],
            replacement_rows,
        )
        replacement_slots = np.flatnonzero(last_row_for_slot >= 0)
        replacements = remaining.iloc[
            last_row_for_slot[replacement_slots]
        ].reset_index(drop=True)
        for column_index, column in enumerate(reservoir.columns):
            replacement_values = replacements[column].astype(
                reservoir[column].dtype,
            ).to_numpy()
            reservoir.iloc[replacement_slots, column_index] = replacement_values
    seen += len(remaining)
    return reservoir, seen


def deterministic_row_sample(
    frames: Iterable[pd.DataFrame],
    size: int,
    seed: int,
) -> pd.DataFrame:
    if size < 1:
        raise ValueError("size must be at least one")
    sample = pd.DataFrame()
    seen = 0
    rng = np.random.default_rng(seed)
    for frame in frames:
        if frame.empty:
            continue
        sample, seen = _update_reservoir(
            sample,
            seen,
            frame.reset_index(drop=True),
            size,
            rng,
        )
    return sample


def deterministic_balanced_sample(
    frames: Iterable[pd.DataFrame],
    label_column: str,
    per_class: int,
    seed: int,
) -> pd.DataFrame:
    """Take a seeded per-class Algorithm R reservoir over the complete row stream."""
    if per_class < 1:
        raise ValueError("per_class must be at least one")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    samples = {0: pd.DataFrame(), 1: pd.DataFrame()}
    seen = {0: 0, 1: 0}
    rngs = {
        label: np.random.default_rng(np.random.SeedSequence([seed, label]))
        for label in (0, 1)
    }
    for frame in frames:
        if label_column not in frame.columns:
            raise ValueError(f"Missing sampling label column: {label_column}")
        labels = binary_attack_labels(frame[label_column], "sampling input")
        for label in (0, 1):
            subset = frame.loc[labels == label]
            if subset.empty:
                continue
            samples[label], seen[label] = _update_reservoir(
                samples[label],
                seen[label],
                subset.reset_index(drop=True),
                per_class,
                rngs[label],
            )

    sample_size = min(per_class, seen[0], seen[1])
    if sample_size == 0:
        raise ValueError("A balanced sample requires at least one row from each class")
    for label in (0, 1):
        if len(samples[label]) > sample_size:
            selected = rngs[label].choice(len(samples[label]), sample_size, replace=False)
            samples[label] = samples[label].iloc[selected].reset_index(drop=True)
    return pd.concat([samples[0], samples[1]], ignore_index=True)


def grouped_split_indices(
    features: pd.DataFrame | np.ndarray,
    test_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split by identical feature rows so duplicates cannot cross a data boundary."""
    frame = features if isinstance(features, pd.DataFrame) else pd.DataFrame(features)
    if frame.ndim != 2 or len(frame) < 2:
        raise ValueError("At least two feature rows are required for a grouped split")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between zero and one")
    groups = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype=np.uint64)
    if np.unique(groups).size < 2:
        raise ValueError("At least two unique feature rows are required for a grouped split")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_indices, test_indices = next(splitter.split(frame, groups=groups))
    assert_feature_groups_disjoint(
        frame.iloc[train_indices],
        frame.iloc[test_indices],
    )
    return train_indices, test_indices


def assert_feature_groups_disjoint(
    left: pd.DataFrame | np.ndarray,
    right: pd.DataFrame | np.ndarray,
) -> None:
    left_frame = left if isinstance(left, pd.DataFrame) else pd.DataFrame(left)
    right_frame = right if isinstance(right, pd.DataFrame) else pd.DataFrame(right)
    left_hashes = pd.util.hash_pandas_object(left_frame, index=False).to_numpy(dtype=np.uint64)
    right_hashes = pd.util.hash_pandas_object(right_frame, index=False).to_numpy(dtype=np.uint64)
    overlap = np.intersect1d(left_hashes, right_hashes)
    if overlap.size:
        raise ValueError(
            f"{overlap.size} duplicate feature groups occur in both data partitions"
        )


def reservoir_by_binary_label(
    parquet_path: Path,
    label_column: str,
    per_class: int,
    seed: int,
) -> pd.DataFrame:
    parquet = pq.ParquetFile(parquet_path)
    return deterministic_balanced_sample(
        (
            parquet.read_row_group(row_group).to_pandas()
            for row_group in range(parquet.metadata.num_row_groups)
        ),
        label_column,
        per_class,
        seed,
    )


def cic_chunked_balanced_sample(
    csv_path: Path,
    per_class: int,
    seed: int,
) -> pd.DataFrame:
    def chunks():
        for chunk in pd.read_csv(csv_path, chunksize=100_000, low_memory=False):
            chunk.columns = [str(column).strip() for column in chunk.columns]
            if "Class" not in chunk.columns or "Label" not in chunk.columns:
                raise ValueError(f"{csv_path} must contain Class and Label columns")
            chunk["binary_label"] = binary_attack_labels(
                chunk["Class"],
                "CIC-DDoS2019",
                benign_values={"benign"},
            )
            chunk["original_label"] = chunk["Label"].astype(str)
            yield chunk

    return deterministic_balanced_sample(chunks(), "binary_label", per_class, seed)


def clean_common_features(frame: pd.DataFrame) -> pd.DataFrame:
    duplicate_columns = frame.columns[frame.columns.duplicated()].unique().tolist()
    if duplicate_columns:
        raise ValueError(f"Duplicate feature columns: {duplicate_columns}")
    missing = set(COMMON_FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing common features: {sorted(missing)}")
    if len(COMMON_FEATURES) != len(set(COMMON_FEATURES)):
        raise ValueError("COMMON_FEATURES contains duplicate feature names")
    frame = frame.loc[:, COMMON_FEATURES].copy()
    frame = frame.replace([np.inf, -np.inf], np.nan)
    for column in COMMON_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame[COMMON_FEATURES] = frame[COMMON_FEATURES].clip(lower=0)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def preprocessing_parameter_record(
    pipeline: Pipeline,
    feature_columns: list[str],
    fit_rows: int,
) -> dict:
    imputer = pipeline.named_steps["imputer"]
    scaler = pipeline.named_steps["scaler"]
    if hasattr(scaler, "mean_"):
        scaler_center = scaler.mean_.tolist()
        scaler_scale = scaler.scale_.tolist()
        scaler_variance = scaler.var_.tolist()
    elif hasattr(scaler, "center_"):
        scaler_center = np.asarray(scaler.center_, dtype=np.float64).tolist()
        scaler_scale = np.asarray(scaler.scale_, dtype=np.float64).tolist()
        scaler_variance = (
            np.square(np.asarray(scaler.scale_, dtype=np.float64)).tolist()
        )
    else:
        raise ValueError("Unsupported fitted scaler: missing center statistics")
    return {
        "feature_order": list(feature_columns),
        "fit_scope": "source training partition only",
        "source_training_rows": int(fit_rows),
        "imputer_strategy": imputer.strategy,
        "imputer_statistics": imputer.statistics_.tolist(),
        "scaler_type": type(scaler).__name__,
        "scaler_mean": scaler_center,
        "scaler_scale": scaler_scale,
        "scaler_variance": scaler_variance,
    }


def save_preprocessing_pipeline(
    root: Path,
    name: str,
    pipeline: Pipeline,
) -> str:
    path = root / "saved_models" / "preprocessing" / f"{name}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return str(path.relative_to(root))


def fit_source_and_transform(
    source_train: pd.DataFrame,
    target_frame: pd.DataFrame,
) -> tuple[Pipeline, np.ndarray, np.ndarray]:
    features = source_train[COMMON_FEATURES].copy()
    pipeline = build_pipeline()
    transformed_source = pipeline.fit_transform(features)
    transformed_target = pipeline.transform(target_frame[COMMON_FEATURES])
    return pipeline, transformed_source, transformed_target


def save_processed_outputs(root: Path) -> dict:
    processed = root / "datasets" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    saved_preprocessing = root / "saved_models" / "preprocessing"
    saved_preprocessing.mkdir(parents=True, exist_ok=True)

    bot_raw = reservoir_by_binary_label(
        root / "datasets" / "BoT_IoT" / "balanced_dataset.parquet",
        "attack",
        SAMPLE_PER_CLASS,
        RANDOM_SEED,
    )
    bot_original_label = bot_raw["category"].astype(str)
    bot_common = bot_to_common(bot_raw)
    bot_common = clean_common_features(bot_common)
    bot_common["binary_label"] = binary_attack_labels(
        bot_raw["attack"],
        "BoT-IoT",
    )
    bot_common["original_label"] = bot_original_label

    cic_raw = cic_chunked_balanced_sample(
        root / "datasets" / "CIC_DDoS2019" / "cicddos2019_dataset.csv",
        SAMPLE_PER_CLASS,
        RANDOM_SEED,
    )
    cic_common = cic_to_common(cic_raw)
    cic_common = clean_common_features(cic_common)
    cic_common["binary_label"] = cic_raw["binary_label"].astype(int)
    cic_common["original_label"] = cic_raw["original_label"].astype(str)

    bot_train_indices, bot_test_indices = grouped_split_indices(
        bot_common[COMMON_FEATURES],
        test_size=0.2,
        seed=RANDOM_SEED,
    )
    bot_train = bot_common.iloc[bot_train_indices].copy()
    bot_test = bot_common.iloc[bot_test_indices].copy()

    pipeline, bot_train_scaled, cic_target_scaled = fit_source_and_transform(bot_train, cic_common)
    bot_train_features = pipeline.named_steps["imputer"].transform(bot_train[COMMON_FEATURES])
    bot_test_features = pipeline.named_steps["imputer"].transform(bot_test[COMMON_FEATURES])
    cic_target_features = pipeline.named_steps["imputer"].transform(cic_common[COMMON_FEATURES])
    assert_feature_groups_disjoint(bot_train_features, bot_test_features)

    bot_train = bot_train.copy()
    bot_test = bot_test.copy()
    cic_common = cic_common.copy()
    bot_train.loc[:, COMMON_FEATURES] = bot_train_features
    bot_test.loc[:, COMMON_FEATURES] = bot_test_features
    cic_common.loc[:, COMMON_FEATURES] = cic_target_features

    bot_train.to_parquet(processed / "bot_iot_train.parquet", index=False)
    bot_test.to_parquet(processed / "bot_iot_test.parquet", index=False)
    cic_common.to_parquet(processed / "cic_ddos2019_target.parquet", index=False)

    joblib.dump(pipeline, root / "saved_models" / "preprocessing" / "bot_iot_source_pipeline.joblib")

    np.save(processed / "bot_iot_train_scaled.npy", bot_train_scaled)
    np.save(processed / "cic_ddos2019_target_scaled.npy", cic_target_scaled)

    metrics = root / "results" / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": "BoT-IoT",
        "target": "CIC-DDoS2019",
        "random_seed": RANDOM_SEED,
        "per_class_sample_target": SAMPLE_PER_CLASS,
        "sampling_method": "seeded per-class Algorithm R reservoir",
        "bot_iot_sample_rows": len(bot_raw),
        "bot_iot_sample_per_class": bot_raw["attack"].value_counts().sort_index().to_dict(),
        "cic_ddos2019_sample_rows": len(cic_raw),
        "cic_ddos2019_sample_per_class": cic_raw["binary_label"].value_counts().sort_index().to_dict(),
        "source_split_method": "feature-grouped shuffle split",
        "bot_iot_train_rows": len(bot_train),
        "bot_iot_test_rows": len(bot_test),
        "cic_ddos2019_target_rows": len(cic_common),
        "common_features": COMMON_FEATURES,
        "preprocessing": preprocessing_parameter_record(
            pipeline,
            COMMON_FEATURES,
            len(bot_train),
        ),
        "bot_iot_train_binary_distribution": bot_train["binary_label"].value_counts().sort_index().to_dict(),
        "bot_iot_test_binary_distribution": bot_test["binary_label"].value_counts().sort_index().to_dict(),
        "cic_ddos2019_target_binary_distribution": cic_common["binary_label"].value_counts().sort_index().to_dict(),
    }
    (metrics / "stage4_preprocessing_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run Stage 4 preprocessing")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--run-stage4", action="store_true")
    args = parser.parse_args()
    if not args.run_stage4:
        parser.print_help()
        return 0
    summary = save_processed_outputs(args.root.resolve())
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
