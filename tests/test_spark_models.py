"""Tests for Spark Stage 6 helper functions."""

import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pyspark.ml.linalg import Vectors

from src.phase3_experiments import (
    _predict,
    _verify_saved_predictions,
    _estimator,
    hard_vote_ensemble,
)
from src.spark_models import (
    create_spark_session,
    evaluate_spark_predictions,
    spark_model_definitions,
)


def test_spark_evaluation_helper():
    pdf = pd.DataFrame({
        "binary_label": [0, 0, 1, 1],
        "prediction": [0, 1, 0, 1],
        "probability_attack": [0.1, 0.8, 0.2, 0.9],
    })
    metrics = evaluate_spark_predictions(pdf)
    assert metrics["accuracy"] == 0.5
    assert metrics["true_positives"] == 1


def test_spark_model_registry():
    spark = create_spark_session()
    try:
        models = spark_model_definitions()
        assert set(models) == {
            "Spark Logistic Regression",
            "Spark Decision Tree",
            "Spark Random Forest",
            "Spark Gradient Boosted Tree",
        }
        assert _estimator("Spark Gradient Boosted Tree").getProbabilityCol() == "probability"
        assert Path(os.environ["PYSPARK_PYTHON"]).resolve() == Path(sys.executable).resolve()
        rows = spark.createDataFrame([(0, 0.25), (1, 0.75)], ["label", "score"]).collect()
        assert [row["label"] for row in rows] == [0, 1]
    finally:
        spark.stop()


def test_spark_predictions_are_reordered_to_match_input_labels():
    spark = create_spark_session()

    class ReverseRows:
        def transform(self, frame):
            row_ids = [
                row["row_id"]
                for row in frame.select("row_id").orderBy("row_id", ascending=False).collect()
            ]
            return spark.createDataFrame(
                [
                    (row_id, float(row_id), Vectors.dense(1.0 - row_id, row_id))
                    for row_id in row_ids
                ],
                ["row_id", "prediction", "probability"],
            )

    try:
        predictions = _predict(
            spark,
            ReverseRows(),
            np.asarray([[0.0], [1.0]]),
            ["feature_0"],
        )

        assert predictions["predicted"].tolist() == [0, 1]
        assert predictions["probability_attack"].tolist() == [0.0, 1.0]
    finally:
        spark.stop()


def test_hard_vote_ensemble_uses_attack_on_ties_and_mean_probability():
    predictions = [
        pd.DataFrame({"predicted": [1, 1], "probability_attack": [0.9, 0.8]}),
        pd.DataFrame({"predicted": [1, 0], "probability_attack": [0.8, 0.4]}),
        pd.DataFrame({"predicted": [0, 0], "probability_attack": [0.2, 0.3]}),
        pd.DataFrame({"predicted": [0, 0], "probability_attack": [0.1, 0.1]}),
    ]

    ensemble = hard_vote_ensemble(predictions)

    assert ensemble["predicted"].tolist() == [1, 0]
    assert np.allclose(ensemble["probability_attack"], [0.5, 0.4])


def test_saved_phase3_predictions_reproduce_recorded_metrics(tmp_path):
    prediction = pd.DataFrame({
        "actual": [0, 0, 1, 1],
        "predicted": [0, 1, 0, 1],
        "probability_attack": [0.1, 0.8, 0.2, 0.9],
    })
    prediction.to_parquet(tmp_path / "predictions.parquet", index=False)
    metrics = evaluate_spark_predictions(prediction)
    comparison = pd.DataFrame([{
        "prediction_file": "predictions.parquet",
        **metrics,
    }])

    verified = _verify_saved_predictions(comparison, tmp_path)

    assert verified["verified"].tolist() == [True]
    assert verified["max_absolute_metric_difference"].max() == 0.0
