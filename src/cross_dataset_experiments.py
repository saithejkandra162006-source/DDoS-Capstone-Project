"""Cross-dataset experiments for CICIOT2023 and ToN-IoT."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import COMMON_FEATURES, PROJECT_ROOT, RANDOM_SEED
from .domain_adaptation import (
    classification_metrics,
    coral_align,
    coral_alignment_parameters,
)
from .preprocessing import (
    binary_attack_labels,
    deterministic_balanced_sample,
    grouped_split_indices,
    preprocessing_parameter_record,
    save_preprocessing_pipeline,
)
import joblib


def ciciot_to_common(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(np.nan, index=frame.index, columns=COMMON_FEATURES)
    result["protocol"] = pd.to_numeric(frame["Protocol Type"], errors="coerce")
    result["packet_rate"] = pd.to_numeric(frame["Rate"], errors="coerce")
    return result.replace([np.inf, -np.inf], np.nan).clip(lower=0).loc[:, COMMON_FEATURES]


def ton_iot_to_common(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(index=frame.index)
    duration = pd.to_numeric(frame["duration"], errors="coerce").replace(0, np.nan)
    forward_packets = pd.to_numeric(frame["src_pkts"], errors="coerce")
    backward_packets = pd.to_numeric(frame["dst_pkts"], errors="coerce")
    forward_bytes = pd.to_numeric(frame["src_bytes"], errors="coerce")
    backward_bytes = pd.to_numeric(frame["dst_bytes"], errors="coerce")
    total_bytes = forward_bytes.fillna(0) + backward_bytes.fillna(0)

    protocol_text = frame["proto"].fillna("").astype(str).str.lower()
    protocol = protocol_text.map({"tcp": 6, "udp": 17, "icmp": 1})

    result["flow_duration"] = duration
    result["forward_packets"] = forward_packets
    result["backward_packets"] = backward_packets
    result["total_packets"] = forward_packets.fillna(0) + backward_packets.fillna(0)
    result["forward_bytes"] = forward_bytes
    result["backward_bytes"] = backward_bytes
    result["total_bytes"] = total_bytes
    result["packet_rate"] = (
        result["total_packets"].astype(float) / duration
    ).replace([np.inf, -np.inf], np.nan)
    result["byte_rate"] = (
        total_bytes.astype(float) / duration
    ).replace([np.inf, -np.inf], np.nan)
    result["protocol"] = protocol
    return result.replace([np.inf, -np.inf], np.nan).clip(lower=0).loc[:, COMMON_FEATURES]


def balanced_ciciot_sample(root: Path, per_class: int = 50_000) -> pd.DataFrame:
    train_path = root / "datasets" / "CICIoT2023" / "train-00000-of-00001.parquet"
    parquet = pq.ParquetFile(train_path)

    def row_groups():
        for row_group in range(parquet.metadata.num_row_groups):
            frame = parquet.read_row_group(row_group).to_pandas()
            frame["binary_label"] = binary_attack_labels(
                frame["label"],
                "CICIoT2023",
            )
            yield frame

    return deterministic_balanced_sample(
        row_groups(),
        "binary_label",
        per_class,
        RANDOM_SEED,
    )


def balanced_ton_iot_sample(root: Path, per_class: int = 50_000) -> pd.DataFrame:
    path = root / "datasets" / "ToN_IoT" / "train_test_network.csv"

    def chunks():
        for chunk in pd.read_csv(path, chunksize=100_000, low_memory=False):
            chunk["binary_label"] = binary_attack_labels(chunk["label"], "ToN-IoT")
            yield chunk

    return deterministic_balanced_sample(
        chunks(),
        "binary_label",
        per_class,
        RANDOM_SEED,
    )


def run_partial_cross_dataset(root: Path, source_name: str) -> dict:
    target_path = root / "datasets" / "processed" / "cic_ddos2019_target.parquet"
    if source_name == "CICIOT2023":
        source = balanced_ciciot_sample(root)
        source_common = ciciot_to_common(source)
        feature_columns = ["protocol", "packet_rate"]
        source_labels = source["binary_label"].to_numpy(dtype=int)
    elif source_name == "ToN-IoT":
        source = balanced_ton_iot_sample(root)
        source_common = ton_iot_to_common(source)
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
        source_labels = source["binary_label"].to_numpy(dtype=int)
    else:
        raise ValueError(f"Unknown source: {source_name}")

    source_common = source_common.replace([np.inf, -np.inf], np.nan)
    source_common["binary_label"] = source_labels
    source_train_indices, source_holdout_indices = grouped_split_indices(
        source_common[feature_columns],
        test_size=0.20,
        seed=RANDOM_SEED,
    )
    source_train = source_common.iloc[source_train_indices]
    source_holdout = source_common.iloc[source_holdout_indices]

    target_common = pd.read_parquet(
        target_path,
        columns=feature_columns,
    ).replace([np.inf, -np.inf], np.nan).clip(lower=0)
    adaptation_indices, test_indices = grouped_split_indices(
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
    target_adaptation_arrays = preprocessing.transform(
        target_common.iloc[adaptation_indices]
    )
    target_test_arrays = preprocessing.transform(target_common.iloc[test_indices])

    slug = source_name.lower().replace("-", "_")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    train_start = time.perf_counter()
    model.fit(
        source_train_arrays,
        source_train["binary_label"].to_numpy(dtype=int),
    )
    train_seconds = time.perf_counter() - train_start
    source_holdout_labels = source_holdout["binary_label"].to_numpy(dtype=int)

    rows = []
    for experiment_name, features, labels in (
        (f"Source-only {source_name} Holdout", source_holdout_arrays, source_holdout_labels),
        (
            "Source-only CIC-DDoS2019 Test",
            target_test_arrays,
            pd.read_parquet(
                target_path,
                columns=["binary_label"],
            )["binary_label"].to_numpy(dtype=int)[test_indices],
        ),
    ):
        predict_start = time.perf_counter()
        predictions = model.predict(features)
        probabilities = model.predict_proba(features)[:, 1]
        predict_seconds = time.perf_counter() - predict_start
        pd.DataFrame({
            "actual": labels,
            "predicted": predictions,
            "probability_attack": probabilities,
        }).to_parquet(
            root / "results" / "predictions" / f"{slug}_source_only_{experiment_name.lower().replace(' ', '_').replace('-', '_')}.parquet",
            index=False,
        )
        rows.append({
            "experiment": experiment_name,
            "method": "Source-only",
            "train_seconds": train_seconds,
            "prediction_seconds": predict_seconds,
            **classification_metrics(labels, predictions, probabilities),
        })

    align_start = time.perf_counter()
    coral_parameters = coral_alignment_parameters(
        source_train_arrays,
        target_adaptation_arrays,
    )
    adapted_source, _ = coral_align(
        source_train_arrays,
        target_adaptation_arrays,
    )
    coral_align_seconds = time.perf_counter() - align_start
    coral_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    coral_train_start = time.perf_counter()
    coral_model.fit(adapted_source, source_train["binary_label"].to_numpy(dtype=int))
    coral_train_seconds = time.perf_counter() - coral_train_start
    coral_predict_start = time.perf_counter()
    target_test_labels = pd.read_parquet(
        target_path,
        columns=["binary_label"],
    )["binary_label"].to_numpy(dtype=int)[test_indices]
    adapted_predictions = coral_model.predict(target_test_arrays)
    adapted_probabilities = coral_model.predict_proba(target_test_arrays)[:, 1]
    coral_predict_seconds = time.perf_counter() - coral_predict_start
    pd.DataFrame({
        "actual": target_test_labels,
        "predicted": adapted_predictions,
        "probability_attack": adapted_probabilities,
    }).to_parquet(
        root / "results" / "predictions" / f"{slug}_coral_cic_ddos2019_test.parquet",
        index=False,
    )
    rows.append({
        "experiment": "CORAL CIC-DDoS2019 Test",
        "method": "CORAL + Random Forest",
        "train_seconds": coral_train_seconds,
        "prediction_seconds": coral_predict_seconds,
        **classification_metrics(
            target_test_labels,
            adapted_predictions,
            adapted_probabilities,
        ),
    })

    metric_dir = root / "results" / "metrics"
    comparison_dir = root / "results" / "comparisons"
    prediction_dir = root / "results" / "predictions"
    adapted_dir = root / "saved_models" / "adapted"
    for directory in (metric_dir, comparison_dir, prediction_dir, adapted_dir):
        directory.mkdir(parents=True, exist_ok=True)

    comparison = pd.DataFrame(rows)
    comparison.to_csv(metric_dir / f"{slug}_coral_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    target_rows = comparison[comparison["experiment"].str.contains("CIC-DDoS2019")]
    ax.bar(target_rows["method"], target_rows["f1"], color=["#4C78A8", "#F58518"])
    ax.set_title(f"{source_name} to CIC-DDoS2019: Source-only versus CORAL")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(comparison_dir / f"{slug}_coral_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    joblib.dump(model, root / "saved_models" / "sklearn" / f"{slug}_source_only_random_forest.joblib")
    joblib.dump(coral_model, adapted_dir / f"{slug}_coral_random_forest.joblib")
    preprocessing_artifact = save_preprocessing_pipeline(
        root,
        f"{slug}_to_cic_ddos2019",
        preprocessing,
    )

    summary = {
        "source": source_name,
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
        "coral_align_seconds": coral_align_seconds,
        "coral_alignment": coral_parameters,
        "features": feature_columns,
        "rows": rows,
    }
    (metric_dir / f"{slug}_coral_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--source", nargs="+", choices=["CICIOT2023", "ToN-IoT"], required=True)
    args = parser.parse_args()
    summaries = [run_partial_cross_dataset(args.root.resolve(), source) for source in args.source]
    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
