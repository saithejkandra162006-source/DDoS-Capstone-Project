"""Regression tests for Phase 1 code and metric bug fixes."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import get_type_hints

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix, f1_score

from src.ensemble_model import soft_vote
from src.evaluation import CANONICAL_PREDICTION_COLUMNS, normalize_prediction_columns
from src.result_packager import (
    binary_macro_weighted_f1_from_counts,
    compute_exact_macro_weighted_f1,
    normalize_model_names,
)
from src.spark_models import evaluate_spark_predictions


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_binary_macro_weighted_f1_matches_sklearn():
    cases = [
        (np.array([0, 0, 1, 1]), np.array([0, 0, 0, 0])),  # all-benign collapse
        (np.array([0, 0, 0, 1]), np.array([0, 1, 0, 1])),  # imbalanced
        (np.array([0, 0, 1, 1, 1]), np.array([0, 1, 1, 0, 1])),
        (np.array([0, 0, 1, 1]), np.array([1, 1, 1, 1])),  # all-attack collapse
    ]
    for y_true, y_pred in cases:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        macro_val, weighted_val = binary_macro_weighted_f1_from_counts(tn, fp, fn, tp)
        expected_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
        expected_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        assert macro_val == pytest.approx(expected_macro, abs=1e-12)
        assert weighted_val == pytest.approx(expected_weighted, abs=1e-12)


def test_compute_exact_macro_weighted_f1_does_not_copy_binary_f1():
    frame = pd.DataFrame([
        {
            "f1": 0.0,
            "true_negatives": 100.0,
            "false_positives": 0.0,
            "false_negatives": 100.0,
            "true_positives": 0.0,
        }
    ])
    fixed = compute_exact_macro_weighted_f1(frame)
    assert fixed["macro_f1"].iloc[0] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert fixed["weighted_f1"].iloc[0] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert fixed["macro_f1"].iloc[0] != fixed["f1"].iloc[0]


def test_normalize_model_names_populates_missing_coral_and_source_only():
    frame = pd.DataFrame([
        {"model": "Random Forest", "experiment": "BoT-IoT Holdout", "method": "Scikit-learn source-only"},
        {"model": np.nan, "experiment": "BoT-IoT->CIC-DDoS2019:Source-only BoT-IoT Holdout", "method": "CORAL/source-only"},
        {"model": np.nan, "experiment": "BoT-IoT->CIC-DDoS2019:CORAL CIC-DDoS2019 Test", "method": "CORAL/source-only"},
        {"model": "  ", "experiment": "ToN-IoT->CIC-DDoS2019:CORAL CIC-DDoS2019 Test", "method": "CORAL + Random Forest"},
    ])
    result = normalize_model_names(frame)
    assert result["model"].tolist() == [
        "Random Forest",
        "Random Forest (Source-only)",
        "CORAL Random Forest",
        "CORAL Random Forest",
    ]


def test_normalize_prediction_columns_handles_canonical_and_legacy_spark():
    canonical = pd.DataFrame({
        "actual": [0, 1],
        "predicted": [0, 1],
        "probability_attack": [0.1, 0.9],
    })
    legacy = pd.DataFrame({
        "binary_label": [0, 1],
        "prediction": [0.0, 1.0],
        "probability_attack": [0.1, 0.9],
    })
    invalid = pd.DataFrame({"foo": [1, 2]})

    norm_canonical = normalize_prediction_columns(canonical)
    norm_legacy = normalize_prediction_columns(legacy)
    assert norm_canonical is not None
    assert norm_legacy is not None
    assert set(CANONICAL_PREDICTION_COLUMNS).issubset(norm_canonical.columns)
    assert set(CANONICAL_PREDICTION_COLUMNS).issubset(norm_legacy.columns)
    assert norm_legacy["actual"].tolist() == [0, 1]
    assert norm_legacy["predicted"].tolist() == [0, 1]
    assert normalize_prediction_columns(invalid) is None


def test_evaluate_spark_predictions_canonical_and_legacy():
    canonical = pd.DataFrame({
        "actual": [0, 0, 1, 1],
        "predicted": [0, 0, 0, 0],
        "probability_attack": [0.1, 0.2, 0.3, 0.4],
    })
    legacy = canonical.rename(columns={"actual": "binary_label", "predicted": "prediction"})

    m1 = evaluate_spark_predictions(canonical)
    m2 = evaluate_spark_predictions(legacy)
    assert m1 == m2
    assert m1["f1"] == 0.0
    assert m1["macro_f1"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert m1["weighted_f1"] == pytest.approx(1.0 / 3.0, abs=1e-12)

    with pytest.raises(ValueError):
        evaluate_spark_predictions(pd.DataFrame({"x": [1, 2]}))


def test_soft_vote_return_type_annotation():
    hints = get_type_hints(soft_vote)
    assert hints["return"] == tuple[np.ndarray, np.ndarray]
    result = soft_vote([np.array([0.2, 0.8]), np.array([0.4, 0.9])])
    assert isinstance(result, tuple) and len(result) == 2
    assert isinstance(result[0], np.ndarray)
    assert isinstance(result[1], np.ndarray)


def test_cross_dataset_experiments_has_no_hardcoded_zero_timings():
    src_path = PROJECT_ROOT / "src" / "cross_dataset_experiments.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value in {"train_seconds", "prediction_seconds"}:
                    assert not (isinstance(value, ast.Constant) and value.value == 0.0), (
                        f"Found hardcoded 0.0 timing for {key.value} at line {value.lineno}"
                    )


def test_requirements_includes_tabulate():
    req_text = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "tabulate" in req_text


def test_repaired_result_tables_match_saved_predictions():
    overall = pd.read_csv(PROJECT_ROOT / "results" / "metrics" / "FINAL_RESULTS_SUMMARY.csv")
    derived = pd.read_csv(PROJECT_ROOT / "results" / "metrics" / "prediction_derived_metrics.csv")
    f1_table = pd.read_csv(PROJECT_ROOT / "results" / "performance_tables" / "macro_weighted_f1_comparison.csv")

    assert len(overall) == 34
    assert overall["model"].notna().all()
    assert not (overall["model"].astype(str).str.strip().str.lower() == "nan").any()
    assert len(f1_table) == 34

    # Every row in overall must match exact binary macro/weighted F1 from its TN/FP/FN/TP counts.
    for _, row in overall.iterrows():
        macro_exp, weighted_exp = binary_macro_weighted_f1_from_counts(
            row["true_negatives"],
            row["false_positives"],
            row["false_negatives"],
            row["true_positives"],
        )
        assert row["macro_f1"] == pytest.approx(macro_exp, abs=1e-10)
        assert row["weighted_f1"] == pytest.approx(weighted_exp, abs=1e-10)

    # Verify all 26 saved prediction Parquets match prediction_derived_metrics.csv directly.
    pred_files = sorted((PROJECT_ROOT / "results" / "predictions").glob("*.parquet"))
    assert len(pred_files) == len(derived)
    for path in pred_files:
        frame = normalize_prediction_columns(pd.read_parquet(path))
        assert frame is not None
        y_true = frame["actual"].to_numpy(dtype=int)
        y_pred = frame["predicted"].to_numpy(dtype=int)
        match = derived.loc[derived["prediction_file"] == path.name]
        assert len(match) == 1
        rec = match.iloc[0]
        assert rec["f1"] == pytest.approx(f1_score(y_true, y_pred, zero_division=0), abs=1e-10)
        assert rec["macro_f1"] == pytest.approx(f1_score(y_true, y_pred, average="macro", zero_division=0), abs=1e-10)
        assert rec["weighted_f1"] == pytest.approx(f1_score(y_true, y_pred, average="weighted", zero_division=0), abs=1e-10)
