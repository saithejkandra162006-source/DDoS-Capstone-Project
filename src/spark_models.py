"""PySpark MLlib training, prediction, persistence, and evaluation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import pandas as pd
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import PROJECT_ROOT, RANDOM_SEED


def create_spark_session() -> SparkSession:
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    return (
        SparkSession.builder
        .master("local[2]")
        .appName("Cross-Dataset-DDoS-Phase3")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.driver.memory", "1g")
        .config("spark.sql.parquet.enableVectorizedReader", "true")
        .getOrCreate()
    )


def spark_model_definitions() -> dict[str, object]:
    return {
        "Spark Logistic Regression": LogisticRegression(
            featuresCol="scaled_features",
            labelCol="binary_label",
            predictionCol="prediction",
            probabilityCol="probability",
            maxIter=40,
            regParam=0.0,
            elasticNetParam=0.0,
        ),
        "Spark Decision Tree": DecisionTreeClassifier(
            featuresCol="scaled_features",
            labelCol="binary_label",
            predictionCol="prediction",
            probabilityCol="probability",
            maxDepth=8,
            minInstancesPerNode=2,
            seed=RANDOM_SEED,
        ),
        "Spark Random Forest": RandomForestClassifier(
            featuresCol="scaled_features",
            labelCol="binary_label",
            predictionCol="prediction",
            probabilityCol="probability",
            numTrees=80,
            maxDepth=12,
            maxBins=32,
            seed=RANDOM_SEED,
        ),
        "Spark Gradient Boosted Tree": GBTClassifier(
            featuresCol="scaled_features",
            labelCol="binary_label",
            predictionCol="prediction",
            maxIter=40,
            maxDepth=5,
            stepSize=0.1,
            seed=RANDOM_SEED,
        ),
    }


def probability_as_column(predictions):
    if "probability" not in predictions.columns:
        return predictions.withColumn(
            "probability_attack",
            F.col("prediction").cast("double"),
        )
    return predictions.withColumn(
        "probability_attack",
        vector_to_array(F.col("probability"))[1].cast("double"),
    )


from .evaluation import normalize_prediction_columns


def evaluate_spark_predictions(pdf: pd.DataFrame) -> dict:
    normalized = normalize_prediction_columns(pdf)
    if normalized is None:
        raise ValueError(
            "Spark predictions must include ('actual', 'predicted', 'probability_attack') "
            "or legacy ('binary_label', 'prediction', 'probability_attack') columns"
        )
    y_true = normalized["actual"].to_numpy(dtype=int)
    y_pred = normalized["predicted"].to_numpy(dtype=int)
    y_probability = normalized["probability_attack"].to_numpy(dtype=float)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
        "pr_auc": float(average_precision_score(y_true, y_probability)),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "true_negatives": float(tn),
        "false_positives": float(fp),
        "false_negatives": float(fn),
        "true_positives": float(tp),
    }


def run_stage6(root: Path) -> dict:
    """Run the leakage-safe Phase 3 Spark and CORAL experiment."""
    from .phase3_experiments import run_phase3_main_experiment

    return run_phase3_main_experiment(root)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 6 Spark MLlib models")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    summary = run_stage6(args.root.resolve())
    print(json.dumps({
        "run_id": summary["run_id"],
        "spark_version": summary["spark_version"],
        "spark_master": summary["spark_master"],
        "source_training_rows": summary["source_training_rows"],
        "source_holdout_rows": summary["source_holdout_rows"],
        "target_adaptation_rows": summary["target_adaptation_rows"],
        "target_test_rows": summary["target_test_rows"],
        "models": summary["models"],
        "prediction_metric_recalculation_passed": summary[
            "prediction_metric_recalculation_passed"
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
