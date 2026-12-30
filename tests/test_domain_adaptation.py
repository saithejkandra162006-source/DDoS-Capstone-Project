"""Tests for CORAL and ensemble helpers."""

import numpy as np
import pandas as pd

from src.domain_adaptation import coral_align, tune_coral_regularization
from src.ensemble_model import hard_vote, soft_vote, weighted_vote, fit_stacking_ensemble
from src.feature_engineering import cic_ids2017_to_common
from src.feature_engineering import cse_cic_ids2018_to_common


def test_coral_align_matches_target_feature_count_and_finite_values():
    rng = np.random.default_rng(42)
    source = rng.normal(0.0, 1.0, size=(500, 4))
    target = rng.normal(2.0, 0.5, size=(300, 4))
    adapted_source, returned_target = coral_align(source, target)
    assert adapted_source.shape == source.shape
    assert returned_target.shape == target.shape
    assert np.isfinite(adapted_source).all()
    assert np.allclose(returned_target.mean(axis=0), target.mean(axis=0))


def test_hard_and_soft_vote():
    hard = hard_vote([
        np.array([0, 1, 1]),
        np.array([1, 1, 0]),
        np.array([0, 1, 1]),
    ])
    assert hard.tolist() == [0, 1, 1]

    soft, probability = soft_vote([
        np.array([0.2, 0.8, 0.7]),
        np.array([0.4, 0.6, 0.2]),
    ])
    assert soft.tolist() == [0, 1, 0]
    assert np.allclose(probability, [0.3, 0.7, 0.45])


def test_cic_ids2017_feature_mapping():
    frame = __import__("pandas").DataFrame({
        "Flow Duration": [2_000_000],
        "Total Fwd Packets": [4],
        "Total Backward Packets": [3],
        "Total Length of Fwd Packets": [100],
        "Total Length of Bwd Packets": [50],
        "Flow Packets/s": [3.5],
        "Flow Bytes/s": [75.0],
    })
    common = cic_ids2017_to_common(frame)
    assert common["flow_duration"].iloc[0] == 2.0
    assert common["total_packets"].iloc[0] == 7
    assert common["total_bytes"].iloc[0] == 150
    assert np.isnan(common["protocol"].iloc[0])


def test_cse_cic_ids2018_feature_mapping():
    frame = pd.DataFrame({
        "Flow_Duration": [2_000_000],
        "Tot_Fwd_Pkts": [4],
        "Tot_Bwd_Pkts": [3],
        "TotLen_Fwd_Pkts": [100],
        "TotLen_Bwd_Pkts": [50],
        "Flow_Pkts/s": [3.5],
        "Flow_Byts/s": [75.0],
        "Protocol": [6],
    })
    common = cse_cic_ids2018_to_common(frame)
    assert common["flow_duration"].iloc[0] == 2.0
    assert common["total_packets"].iloc[0] == 7
    assert common["total_bytes"].iloc[0] == 150
    assert common["protocol"].iloc[0] == 6


def test_weighted_and_stacking_ensemble():
    probabilities = [
        np.array([0.2, 0.8, 0.7]),
        np.array([0.4, 0.6, 0.2]),
    ]
    weighted_predictions, weighted_probability = weighted_vote(
        probabilities,
        [0.25, 0.75],
    )
    assert weighted_predictions.shape == (3,)
    assert np.isfinite(weighted_probability).all()

    base_probability_matrix = np.column_stack([
        np.array([0.2, 0.8, 0.7, 0.1]),
        np.array([0.4, 0.6, 0.2, 0.9]),
    ])
    labels = np.array([0, 1, 1, 0])
    meta_model, stack_output = fit_stacking_ensemble(
        base_probability_matrix,
        labels,
    )
    assert stack_output.shape == (4, 2)
    assert meta_model.classes_.tolist() == [0, 1]


def test_coral_regularization_tuning_uses_source_validation_only():
    rng = np.random.default_rng(42)
    source_train = rng.normal(0.0, 1.0, size=(300, 4))
    source_validation = rng.normal(0.0, 1.0, size=(100, 4))
    target = rng.normal(0.5, 1.2, size=(200, 4))
    train_labels = np.array([0, 1] * 150)
    validation_labels = np.array([0, 1] * 50)
    result = tune_coral_regularization(
        source_train,
        source_validation,
        train_labels,
        validation_labels,
        target,
        regularizations=(1e-6, 1e-2),
    )
    assert result["target_test_labels_used"] is False
    assert result["selected_regularization"] in (1e-6, 1e-2)
    assert len(result["candidates"]) == 2
