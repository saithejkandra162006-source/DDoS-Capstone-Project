from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import COMMON_FEATURES
from src.cross_dataset_experiments import ciciot_to_common, ton_iot_to_common
from src.domain_adaptation import (
    coral_align,
    coral_alignment_parameters,
)
from src.preprocessing import (
    binary_attack_labels,
    build_pipeline,
    clean_common_features,
    deterministic_balanced_sample,
    deterministic_row_sample,
    grouped_split_indices,
    preprocessing_parameter_record,
    save_preprocessing_pipeline,
)


def test_balanced_sampler_is_seeded_and_independent_of_row_and_chunk_order():
    frame = pd.DataFrame({
        "row_id": np.arange(400),
        "feature": np.arange(400, dtype=float) / 7,
        "binary_label": np.repeat([0, 1], 200).astype(np.int8),
        "half": np.tile(np.repeat([0, 1], 100), 2),
    })
    forward_chunks = [frame.iloc[:120], frame.iloc[120:275], frame.iloc[275:]]
    reverse = frame.sample(frac=1, random_state=91).reset_index(drop=True)
    reordered_chunks = [reverse.iloc[:73], reverse.iloc[73:240], reverse.iloc[240:]]

    forward = deterministic_balanced_sample(
        forward_chunks,
        "binary_label",
        per_class=40,
        seed=17,
    )
    reordered = deterministic_balanced_sample(
        reordered_chunks,
        "binary_label",
        per_class=40,
        seed=17,
    )
    other_seed = deterministic_balanced_sample(
        forward_chunks,
        "binary_label",
        per_class=40,
        seed=18,
    )
    repeat = deterministic_balanced_sample(
        forward_chunks,
        "binary_label",
        per_class=40,
        seed=17,
    )

    assert forward["binary_label"].value_counts().to_dict() == {0: 40, 1: 40}
    for sample in (forward, reordered):
        for label in (0, 1):
            counts = sample.loc[sample["binary_label"] == label, "half"].value_counts()
            assert 10 <= counts.get(0, 0) <= 30
            assert 10 <= counts.get(1, 0) <= 30
    assert set(forward["row_id"]) == set(repeat["row_id"])
    assert set(forward["row_id"]) != set(other_seed["row_id"])


def test_unstratified_eda_sample_is_order_independent():
    frame = pd.DataFrame({"row_id": np.arange(1000), "value": np.arange(1000) * 2})
    sample_a = deterministic_row_sample([frame.iloc[:300], frame.iloc[300:]], 75, 4)
    shuffled = frame.sample(frac=1, random_state=3).reset_index(drop=True)
    sample_b = deterministic_row_sample([shuffled.iloc[:500], shuffled.iloc[500:]], 75, 4)
    sample_repeat = deterministic_row_sample([frame.iloc[:300], frame.iloc[300:]], 75, 4)

    assert 25 <= (sample_a["row_id"] < 500).sum() <= 50
    assert 25 <= (sample_b["row_id"] < 500).sum() <= 50
    assert set(sample_a["row_id"]) == set(sample_repeat["row_id"])


def test_balanced_sampler_caps_to_smallest_class_without_replacement():
    frame = pd.DataFrame({
        "row_id": np.arange(27),
        "binary_label": [0] * 7 + [1] * 20,
    })
    sample = deterministic_balanced_sample([frame], "binary_label", 10, 5)

    assert sample["binary_label"].value_counts().to_dict() == {0: 7, 1: 7}
    assert sample["row_id"].is_unique


@pytest.mark.parametrize(
    ("dataset", "values", "benign_values", "expected"),
    [
        ("BoT-IoT", [0, 1], None, [0, 1]),
        ("CIC-DDoS2019", [" Benign ", "Attack"], {"benign"}, [0, 1]),
        ("CIC-IDS2017", ["BENIGN", "Bot", "DDoS"], {"benign"}, [0, 1, 1]),
        ("CICIoT2023", ["0", "1"], None, [0, 1]),
        ("CSE-CIC-IDS2018", ["Benign", "Infilteration"], {"benign"}, [0, 1]),
        ("ToN-IoT", [0, 1], None, [0, 1]),
    ],
)
def test_six_dataset_binary_label_mappings(dataset, values, benign_values, expected):
    mapped = binary_attack_labels(
        pd.Series(values),
        dataset,
        benign_values=benign_values,
    )
    assert mapped.tolist() == expected


@pytest.mark.parametrize(
    "values,benign_values",
    [
        ([0, 2], None),
        ([0, None], None),
        (["Benign", None], {"benign"}),
    ],
)
def test_invalid_or_missing_labels_are_rejected(values, benign_values):
    with pytest.raises(ValueError):
        binary_attack_labels(pd.Series(values), "test dataset", benign_values)


def test_grouped_split_keeps_duplicate_feature_rows_in_one_partition():
    features = pd.DataFrame({
        "x": [1.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "y": [10.0, 10.0, 20.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })
    train_indices, test_indices = grouped_split_indices(features, 0.25, 42)
    train_hashes = set(pd.util.hash_pandas_object(features.iloc[train_indices], index=False))
    test_hashes = set(pd.util.hash_pandas_object(features.iloc[test_indices], index=False))
    repeat_train, repeat_test = grouped_split_indices(features, 0.25, 42)

    assert train_hashes.isdisjoint(test_hashes)
    assert train_indices.tolist() == repeat_train.tolist()
    assert test_indices.tolist() == repeat_test.tolist()


def test_cross_dataset_feature_mappings_have_stable_canonical_order():
    ciciot = ciciot_to_common(pd.DataFrame({
        "Protocol Type": [6],
        "Rate": [5.0],
    }))
    ton = ton_iot_to_common(pd.DataFrame({
        "duration": [2.0],
        "src_pkts": [4],
        "dst_pkts": [3],
        "src_bytes": [100],
        "dst_bytes": [50],
        "proto": ["tcp"],
    }))

    assert ciciot.columns.tolist() == COMMON_FEATURES
    assert ciciot[["protocol", "packet_rate"]].iloc[0].tolist() == [6.0, 5.0]
    assert ciciot.drop(columns=["protocol", "packet_rate"]).isna().all().all()
    assert ton.columns.tolist() == COMMON_FEATURES
    assert not ton.columns.duplicated().any()


def test_common_feature_cleaning_rejects_duplicate_headers_and_normalizes_infinities():
    frame = pd.DataFrame({
        column: [np.inf if index == 0 else float(index)]
        for index, column in enumerate(COMMON_FEATURES)
    })
    cleaned = clean_common_features(frame)
    duplicate = pd.concat([frame, frame[["flow_duration"]]], axis=1)

    assert cleaned.columns.tolist() == COMMON_FEATURES
    assert np.isnan(cleaned["flow_duration"].iloc[0])
    with pytest.raises(ValueError, match="Duplicate feature columns"):
        clean_common_features(duplicate)


def test_coral_uses_relative_regularization_and_exports_reproducible_parameters():
    source = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 3.0], [3.0, 2.0]])
    target = np.array([[10.0, 2.0], [12.0, 4.0], [14.0, 3.0]])
    parameters = coral_alignment_parameters(source, target, regularization=1e-4)
    adapted, returned_target = coral_align(source, target, regularization=1e-4)
    alignment = np.asarray(parameters["alignment_matrix"])
    expected = (
        source - np.asarray(parameters["source_mean"])
    ) @ alignment + np.asarray(parameters["target_mean"])

    assert np.allclose(adapted, expected)
    assert np.array_equal(returned_target, target)
    assert parameters["source_ridge"] > 0
    assert parameters["target_ridge"] > 0
    assert parameters["target_labels_used"] is False
    assert parameters["target_test_data_used"] is False
    json.dumps(parameters)


def test_preprocessing_artifacts_support_robust_scaler():
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    source = pd.DataFrame({
        "feature_a": [1.0, 2.0, 100.0],
        "feature_b": [10.0, 11.0, 12.0],
    })
    pipeline.fit(source)

    metadata = preprocessing_parameter_record(
        pipeline,
        ["feature_a", "feature_b"],
        len(source),
    )

    assert metadata["scaler_type"] == "RobustScaler"
    assert len(metadata["scaler_mean"]) == 2
    assert len(metadata["scaler_scale"]) == 2
    assert len(metadata["scaler_variance"]) == 2


def test_preprocessing_artifacts_save_fitted_statistics(tmp_path):
    pipeline = build_pipeline()
    source = pd.DataFrame({
        column: [float(index), float(index + 2), np.nan]
        for index, column in enumerate(COMMON_FEATURES)
    })
    pipeline.fit(source)
    metadata = preprocessing_parameter_record(pipeline, COMMON_FEATURES, len(source))
    artifact = save_preprocessing_pipeline(tmp_path, "phase2-test", pipeline)

    assert metadata["feature_order"] == COMMON_FEATURES
    assert metadata["source_training_rows"] == 3
    assert len(metadata["imputer_statistics"]) == len(COMMON_FEATURES)
    assert (tmp_path / artifact).is_file()
    json.dumps(metadata)


@pytest.mark.parametrize(
    "source,target,regularization",
    [
        (np.ones((2, 1)), np.ones((1, 1)), 1e-6),
        (np.array([[0.0], [np.inf]]), np.ones((2, 1)), 1e-6),
        (np.ones((2, 1)), np.ones((2, 1)), 0.0),
    ],
)
def test_coral_rejects_invalid_inputs(source, target, regularization):
    with pytest.raises(ValueError):
        coral_align(source, target, regularization=regularization)
