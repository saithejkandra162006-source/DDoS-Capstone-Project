"""Small ensemble helpers for predictions and probability aggregation."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def hard_vote(predictions: list[np.ndarray]) -> np.ndarray:
    if not predictions:
        raise ValueError("At least one prediction array is required")
    matrix = np.vstack([np.asarray(values, dtype=int) for values in predictions])
    return (matrix.sum(axis=0) >= (matrix.shape[0] / 2.0)).astype(int)


def soft_vote(probabilities: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    if not probabilities:
        raise ValueError("At least one probability array is required")
    matrix = np.vstack([np.asarray(values, dtype=float) for values in probabilities])
    mean_probability = matrix.mean(axis=0)
    return (mean_probability >= 0.5).astype(int), mean_probability


def weighted_vote(probabilities: list[np.ndarray], weights: list[float]) -> tuple[np.ndarray, np.ndarray]:
    if not probabilities:
        raise ValueError("At least one probability array is required")
    if len(probabilities) != len(weights):
        raise ValueError("Each probability array requires a weight")
    weight_array = np.asarray(weights, dtype=float)
    if weight_array.sum() <= 0:
        raise ValueError("Weights must have a positive sum")
    weight_array = weight_array / weight_array.sum()
    matrix = np.vstack([np.asarray(values, dtype=float) for values in probabilities])
    mean_probability = weight_array @ matrix
    predictions = (mean_probability >= 0.5).astype(int)
    return predictions, mean_probability


def fit_stacking_ensemble(
    probability_predictions: np.ndarray,
    labels: np.ndarray,
) -> tuple[LogisticRegression, np.ndarray]:
    if probability_predictions.ndim != 2:
        raise ValueError("Stacking probabilities must be a two-dimensional matrix")
    meta_model = LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)
    meta_model.fit(probability_predictions, labels)
    probability = meta_model.predict_proba(probability_predictions)[:, 1]
    predictions = meta_model.predict(probability_predictions)
    return meta_model, np.column_stack([predictions, probability])
