import numpy as np
import pandas as pd
import pytest

from src.phase3_experiments import run_phase3_main_experiment
from src.phase3_pairwise import (
    DATASET_NAMES,
    _target_label_series,
    _to_common,
    cross_dataset_compatibility,
    run_phase3_pairwise_experiments,
    _select_binary_threshold,
)


def test_pairwise_compatibility_audits_every_ordered_dataset_pair():
    compatibility = cross_dataset_compatibility()

    assert len(compatibility) == len(DATASET_NAMES) * (len(DATASET_NAMES) - 1)
    assert compatibility[["source", "target"]].drop_duplicates().shape[0] == len(compatibility)
    unsupported = compatibility.loc[~compatibility["compatible"]]
    assert set(zip(unsupported["source"], unsupported["target"])) == {
        ("CICIoT2023", "CIC-IDS2017"),
        ("CIC-IDS2017", "CICIoT2023"),
    }
    assert unsupported["reason"].str.contains("at least 2").all()


def test_pairwise_compatibility_marks_partial_feature_pairs_explicitly():
    compatibility = cross_dataset_compatibility()
    bot_to_ciciot = compatibility.loc[
        (compatibility["source"] == "BoT-IoT")
        & (compatibility["target"] == "CICIoT2023")
    ].iloc[0]

    assert bot_to_ciciot["compatible"]
    assert bot_to_ciciot["feature_count"] == 2
    assert "limited-feature" in bot_to_ciciot["reason"]


def test_pairwise_common_mapping_cleans_infinities_and_negative_features():
    raw = pd.DataFrame({
        "Flow Duration": [-1.0],
        "Total Fwd Packets": [-2.0],
        "Total Backward Packets": [1.0],
        "Fwd Packets Length Total": [10.0],
        "Bwd Packets Length Total": [5.0],
        "Flow Packets/s": [float("inf")],
        "Flow Bytes/s": [100.0],
        "Protocol": [6],
    })

    mapped = _to_common(raw, "CIC-DDoS2019")

    assert not np.isinf(mapped.to_numpy(dtype=float)).any()
    assert (mapped[["flow_duration", "forward_packets"]] == 0).all().all()
    assert pd.isna(mapped.loc[0, "packet_rate"])


@pytest.mark.parametrize(
    ("dataset", "column", "labels"),
    [
        ("BoT-IoT", "attack", [0, 1]),
        ("CIC-DDoS2019", "Class", ["BENIGN", "DrDoS"]),
        ("CIC-IDS2017", "Label", ["BENIGN", "DDoS"]),
        ("CSE-CIC-IDS2018", "label", ["Benign", "Attack"]),
        ("CICIoT2023", "label", [0, 1]),
        ("ToN-IoT", "label", [0, 1]),
    ],
)
def test_pairwise_binary_label_mapping_for_each_dataset(dataset, column, labels):
    mapped = _target_label_series(pd.DataFrame({column: labels}), dataset)
    mapped_series = _target_label_series(pd.Series(labels, name=column), dataset)

    assert mapped.tolist() == [0, 1]
    assert mapped_series.tolist() == [0, 1]


def test_pairwise_rejects_unsafe_pair_directory_names(tmp_path):
    with pytest.raises(ValueError, match="pair_directory_name"):
        run_phase3_pairwise_experiments(
            tmp_path,
            "unused-run",
            "../outside",
        )
    assert not (tmp_path / "results").exists()


def test_pairwise_accepts_distinct_safe_retry_directory_name(tmp_path):
    with pytest.raises(FileNotFoundError, match="Completed main Phase 3 run"):
        run_phase3_pairwise_experiments(
            tmp_path,
            "unused-run",
            "pair_matrix_retry_20261230",
        )
    assert not (tmp_path / "results").exists()


def test_pairwise_source_validation_threshold_is_binary_and_valid():
    labels = np.array([0, 0, 1, 1], dtype=np.int8)
    probabilities = np.array([0.10, 0.20, 0.80, 0.90], dtype=np.float64)

    threshold, validation_f1 = _select_binary_threshold(labels, probabilities)

    assert 0.05 <= threshold <= 0.95
    assert 0.0 <= validation_f1 <= 1.0


def test_phase3_rejects_path_unsafe_run_ids_before_creating_outputs(tmp_path):
    with pytest.raises(ValueError, match="run_id"):
        run_phase3_main_experiment(tmp_path, "../unsafe")
    assert not (tmp_path / "results").exists()


def test_organized_final_phase3_artifacts_exist():
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    final_main = project_root / "results" / "final" / "main"
    final_pairs = project_root / "results" / "final" / "pairs"
    final_metrics = project_root / "results" / "final" / "metrics"
    final_graphs = project_root / "results" / "final" / "graphs"

    assert (final_main / "master_comparison.csv").is_file()
    assert len(list((final_main / "predictions").glob("*.parquet"))) == 20
    assert (final_main / "metrics" / "run_summary.json").is_file()
    assert (final_pairs / "master_comparison_complete.csv").is_file()
    assert len(list((final_pairs / "predictions").glob("*.parquet"))) == 112
    assert len(list((final_pairs / "models").glob("*.joblib"))) == 84
    assert (final_metrics / "master_comparison.csv").is_file()
    assert (final_metrics / "pairwise_comparison.csv").is_file()
    assert (final_metrics / "compatibility_matrix.csv").is_file()
    assert 6 <= len(list(final_graphs.glob("*.png"))) <= 8
    assert (project_root / "results" / "metrics").is_dir()
    assert (project_root / "saved_models").is_dir()
    assert (project_root / "results" / "organization_move_manifest.csv").is_file()
