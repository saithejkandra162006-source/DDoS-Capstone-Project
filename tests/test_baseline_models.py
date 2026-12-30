"""Tests for baseline model evaluation helpers."""

import numpy as np

from src.baseline_models import evaluate_predictions, model_definitions


def test_metric_calculation():
    actual = np.array([0, 0, 1, 1])
    predicted = np.array([0, 1, 0, 1])
    probabilities = np.array([0.1, 0.8, 0.2, 0.9])
    metrics = evaluate_predictions(actual, predicted, probabilities)
    assert metrics["accuracy"] == 0.5
    assert metrics["true_negatives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["true_positives"] == 1


def test_baseline_model_registry():
    models = model_definitions()
    assert set(models) == {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
    }
