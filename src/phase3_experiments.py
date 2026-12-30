"""Phase 3 Spark experiments using the Phase 2 leakage-safe partitions."""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_curve,
)

from .config import COMMON_FEATURES, RANDOM_SEED
from .domain_adaptation import coral_alignment, coral_alignment_parameters
from .preprocessing import (
    assert_feature_groups_disjoint,
    grouped_split_indices,
    preprocessing_parameter_record,
)
from .spark_models import create_spark_session, evaluate_spark_predictions


MODEL_NAMES = (
    "Spark Logistic Regression",
    "Spark Decision Tree",
    "Spark Random Forest",
    "Spark Gradient Boosted Tree",
)
METRIC_NAMES = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "macro_f1",
    "weighted_f1",
    "roc_auc",
    "pr_auc",
    "false_positive_rate",
    "false_negative_rate",
)


def _safe_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def _estimator(name: str, params: dict | None = None):
    options = dict(params or {})
    common = {
        "featuresCol": "scaled_features",
        "labelCol": "binary_label",
        "predictionCol": "prediction",
        "probabilityCol": "probability",
    }
    if name == "Spark Logistic Regression":
        return LogisticRegression(
            **common,
            maxIter=30,
            regParam=options.get("regParam", 0.0),
            elasticNetParam=0.0,
            weightCol="class_weight",
        )
    if name == "Spark Decision Tree":
        return DecisionTreeClassifier(
            **common,
            maxDepth=options.get("maxDepth", 8),
            minInstancesPerNode=2,
            seed=RANDOM_SEED,
            weightCol="class_weight",
        )
    if name == "Spark Random Forest":
        return RandomForestClassifier(
            **common,
            numTrees=options.get("numTrees", 40),
            maxDepth=options.get("maxDepth", 8),
            maxBins=32,
            seed=RANDOM_SEED,
            weightCol="class_weight",
        )
    if name == "Spark Gradient Boosted Tree":
        return GBTClassifier(
            featuresCol=common["featuresCol"],
            labelCol=common["labelCol"],
            predictionCol=common["predictionCol"],
            maxIter=options.get("maxIter", 15),
            maxDepth=options.get("maxDepth", 3),
            stepSize=0.1,
            seed=RANDOM_SEED,
        ).setProbabilityCol(common["probabilityCol"])
    raise ValueError(f"Unknown Spark model: {name}")


def tuning_candidates() -> dict[str, list[dict]]:
    return {
        "Spark Logistic Regression": [
            {"regParam": 0.0},
            {"regParam": 0.01},
        ],
        "Spark Decision Tree": [
            {"maxDepth": 5},
            {"maxDepth": 10},
        ],
        "Spark Random Forest": [
            {"numTrees": 30, "maxDepth": 8},
            {"numTrees": 60, "maxDepth": 12},
        ],
        "Spark Gradient Boosted Tree": [
            {"maxIter": 15, "maxDepth": 3},
            {"maxIter": 30, "maxDepth": 5},
        ],
    }


def hard_vote_ensemble(predictions: list[pd.DataFrame]) -> pd.DataFrame:
    if not predictions:
        raise ValueError("At least one model prediction frame is required")
    lengths = {len(frame) for frame in predictions}
    if len(lengths) != 1:
        raise ValueError("Model prediction frames must have matching row counts")
    predicted = np.vstack([
        frame["predicted"].to_numpy(dtype=np.int8)
        for frame in predictions
    ])
    probabilities = np.vstack([
        frame["probability_attack"].to_numpy(dtype=np.float64)
        for frame in predictions
    ])
    if not np.isin(predicted, [0, 1]).all():
        raise ValueError("Hard-vote inputs must contain binary predictions")
    if not np.isfinite(probabilities).all():
        raise ValueError("Hard-vote probabilities must be finite")
    return pd.DataFrame({
        "predicted": (predicted.sum(axis=0) >= len(predictions) / 2).astype(np.int8),
        "probability_attack": probabilities.mean(axis=0),
    })


def _feature_frame(
    spark: SparkSession,
    features: np.ndarray,
    columns: list[str],
    labels: np.ndarray | None = None,
):
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(columns):
        raise ValueError("Feature matrix does not match the declared feature columns")
    if not np.isfinite(matrix).all():
        raise ValueError("Spark model features must be finite")
    frame = pd.DataFrame(matrix, columns=columns)
    frame["row_id"] = np.arange(len(frame), dtype=np.int64)
    if labels is not None:
        labels = np.asarray(labels, dtype=np.int8)
        if labels.ndim != 1 or len(labels) != len(frame) or not np.isin(labels, [0, 1]).all():
            raise ValueError("Training labels must be a matching one-dimensional binary array")
        frame["binary_label"] = labels.astype(np.float64)
        class_counts = np.bincount(labels, minlength=2).astype(np.float64)
        if np.any(class_counts == 0):
            raise ValueError("Training data must contain both binary classes")
        frame["class_weight"] = np.where(
            labels == 0,
            len(labels) / (2.0 * class_counts[0]),
            len(labels) / (2.0 * class_counts[1]),
        ).astype(np.float64)
    return spark.createDataFrame(frame)


def _pipeline_model(estimator, feature_columns: list[str], training_frame):
    assembler = VectorAssembler(
        inputCols=feature_columns,
        outputCol="scaled_features",
        handleInvalid="error",
    )
    return Pipeline(stages=[assembler, estimator]).fit(training_frame)


def _predict(
    spark: SparkSession,
    fitted,
    features: np.ndarray,
    feature_columns: list[str],
    threshold: float = 0.5,
) -> pd.DataFrame:
    feature_frame = _feature_frame(spark, features, feature_columns)
    transformed = fitted.transform(feature_frame)
    with_probability = transformed.withColumn(
        "probability_attack",
        vector_to_array(F.col("probability"))[1].cast("double"),
    )
    predictions = with_probability.select(
        F.col("row_id"),
        F.col("prediction").cast("int").alias("predicted"),
        F.col("probability_attack"),
    ).orderBy("row_id").drop("row_id").toPandas()
    predictions["predicted"] = (
        predictions["probability_attack"].to_numpy(dtype=np.float64) >= threshold
    ).astype(np.int8)
    return predictions


def _validation_f1(
    spark: SparkSession,
    fitted,
    features: np.ndarray,
    labels: np.ndarray,
    feature_columns: list[str],
) -> float:
    predictions = _predict(spark, fitted, features, feature_columns)
    return float(f1_score(labels, predictions["predicted"], zero_division=0))


def _select_source_threshold(
    spark: SparkSession,
    fitted,
    features: np.ndarray,
    labels: np.ndarray,
    feature_columns: list[str],
) -> tuple[float, float]:
    probabilities = _predict(
        spark,
        fitted,
        features,
        feature_columns,
    )["probability_attack"].to_numpy(dtype=np.float64)
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.linspace(0.05, 0.95, 19):
        predictions = (probabilities >= threshold).astype(np.int8)
        score = float(f1_score(labels, predictions, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)
    return best_threshold, best_f1


def _fit_tuned_models(
    spark: SparkSession,
    training_features: np.ndarray,
    training_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    feature_columns: list[str],
) -> tuple[dict[str, dict], list[dict]]:
    training_frame = _feature_frame(
        spark,
        training_features,
        feature_columns,
        training_labels,
    )
    selected: dict[str, dict] = {}
    tuning_rows: list[dict] = []
    for model_name, candidates in tuning_candidates().items():
        best_score = -1.0
        best_params: dict | None = None
        for candidate_index, params in enumerate(candidates, start=1):
            started = time.perf_counter()
            fitted = _pipeline_model(
                _estimator(model_name, params),
                feature_columns,
                training_frame,
            )
            score = _validation_f1(
                spark,
                fitted,
                validation_features,
                validation_labels,
                feature_columns,
            )
            tuning_rows.append({
                "method": "source_only",
                "model": model_name,
                "candidate_index": candidate_index,
                "parameters": json.dumps(params, sort_keys=True),
                "validation_f1": score,
                "elapsed_seconds": time.perf_counter() - started,
                "selection_data": "source training inner validation only",
            })
            if score > best_score:
                best_score = score
                best_params = params
            print(
                f"Tuned {model_name}: candidate {candidate_index}/{len(candidates)}, "
                f"source-validation F1={score:.6f}",
                flush=True,
            )
        if best_params is None:
            raise RuntimeError(f"No tuning candidate completed for {model_name}")
        best_fitted = _pipeline_model(
            _estimator(model_name, best_params),
            feature_columns,
            training_frame,
        )
        selected_threshold, threshold_validation_f1 = _select_source_threshold(
            spark,
            best_fitted,
            validation_features,
            validation_labels,
            feature_columns,
        )
        selected[model_name] = {
            **best_params,
            "threshold": selected_threshold,
            "threshold_validation_f1": threshold_validation_f1,
        }
    return selected, tuning_rows


def _select_coral_regularization(
    spark: SparkSession,
    training_features: np.ndarray,
    training_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    target_adaptation_features: np.ndarray,
    feature_columns: list[str],
    random_forest_params: dict,
) -> tuple[float, list[dict]]:
    candidates = (1e-6, 1e-4, 1e-2)
    rows = []
    best_score = -1.0
    best_regularization = candidates[0]
    for candidate_index, regularization in enumerate(candidates, start=1):
        started = time.perf_counter()
        alignment, source_mean, target_mean = coral_alignment(
            training_features,
            target_adaptation_features,
            regularization,
        )
        aligned_training = (training_features - source_mean) @ alignment + target_mean
        aligned_validation = (validation_features - source_mean) @ alignment + target_mean
        training_frame = _feature_frame(
            spark,
            aligned_training,
            feature_columns,
            training_labels,
        )
        fitted = _pipeline_model(
            _estimator("Spark Random Forest", random_forest_params),
            feature_columns,
            training_frame,
        )
        threshold, threshold_validation_f1 = _select_source_threshold(
            spark,
            fitted,
            aligned_validation,
            validation_labels,
            feature_columns,
        )
        score = threshold_validation_f1
        rows.append({
            "method": "coral_regularization",
            "model": "Spark Random Forest",
            "candidate_index": candidate_index,
            "parameters": json.dumps({"regularization": regularization}, sort_keys=True),
            "validation_f1": score,
            "selected_threshold": threshold,
            "elapsed_seconds": time.perf_counter() - started,
            "selection_data": (
                "source training inner validation labels and unlabeled target "
                "adaptation features only"
            ),
        })
        if score > best_score:
            best_score = score
            best_regularization = regularization
        print(
            f"Tuned CORAL regularization: candidate {candidate_index}/{len(candidates)}, "
            f"lambda={regularization:g}, source-validation F1={score:.6f}",
            flush=True,
        )
    return best_regularization, rows


def _save_prediction_artifacts(
    prediction: pd.DataFrame,
    actual: np.ndarray,
    prediction_path: Path,
    figure_dir: Path,
    title: str,
) -> tuple[dict, dict]:
    frame = pd.DataFrame({
        "actual": np.asarray(actual, dtype=np.int8),
        "predicted": prediction["predicted"].to_numpy(dtype=np.int8),
        "probability_attack": prediction["probability_attack"].to_numpy(dtype=np.float64),
    })
    if frame.empty or not np.isfinite(frame["probability_attack"]).all():
        raise ValueError(f"{title} predictions are empty or contain non-finite probabilities")
    frame.to_parquet(prediction_path, index=False)
    metrics = evaluate_spark_predictions(frame)
    tn, fp, fn, tp = confusion_matrix(
        frame["actual"],
        frame["predicted"],
        labels=[0, 1],
    ).ravel()

    fig, axis = plt.subplots(figsize=(5, 4))
    axis.imshow([[tn, fp], [fn, tp]], cmap="Blues")
    for row_index, values in enumerate(([tn, fp], [fn, tp])):
        for column_index, value in enumerate(values):
            axis.text(column_index, row_index, str(value), ha="center", va="center")
    axis.set_xticks([0, 1], ["Benign", "Attack"])
    axis.set_yticks([0, 1], ["Benign", "Attack"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(title)
    fig.tight_layout()
    fig.savefig(figure_dir / f"{prediction_path.stem}_confusion.png", dpi=180)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(frame["actual"], frame["probability_attack"])
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot(fpr, tpr, label=f"AUC={metrics['roc_auc']:.4f}")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title(f"{title}: ROC")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / f"{prediction_path.stem}_roc.png", dpi=180)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(
        frame["actual"],
        frame["probability_attack"],
    )
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot(recall, precision, label=f"PR-AUC={metrics['pr_auc']:.4f}")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title(f"{title}: precision-recall")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / f"{prediction_path.stem}_pr.png", dpi=180)
    plt.close(fig)

    diagnostic = {
        "prediction_file": prediction_path.name,
        "rows": len(frame),
        "actual_class_count": int(frame["actual"].nunique()),
        "predicted_class_count": int(frame["predicted"].nunique()),
        "all_one_class_prediction": bool(frame["predicted"].nunique() == 1),
        "zero_f1": bool(metrics["f1"] == 0.0),
        "near_perfect_f1": bool(metrics["f1"] >= 0.999),
        "roc_auc": metrics["roc_auc"],
        "f1": metrics["f1"],
    }
    return metrics, diagnostic


def _verify_saved_predictions(
    comparison: pd.DataFrame,
    prediction_dir: Path,
) -> pd.DataFrame:
    verification_rows = []
    for row in comparison.to_dict(orient="records"):
        prediction_path = prediction_dir / row["prediction_file"]
        saved = pd.read_parquet(prediction_path)
        recalculated = evaluate_spark_predictions(saved)
        differences = {
            metric: abs(float(row[metric]) - float(recalculated[metric]))
            for metric in METRIC_NAMES
        }
        max_difference = max(differences.values(), default=0.0)
        verified = max_difference <= 1e-12
        verification_rows.append({
            "prediction_file": row["prediction_file"],
            "verified": verified,
            "max_absolute_metric_difference": max_difference,
            **{f"diff_{key}": value for key, value in differences.items()},
        })
        if not verified:
            raise AssertionError(
                f"Saved prediction metrics do not reproduce for {prediction_path.name}"
            )
    return pd.DataFrame(verification_rows)


def run_phase3_main_experiment(
    root: Path,
    run_id: str | None = None,
) -> dict:
    """Train tuned Spark source-only and CORAL models on Phase 2 partitions."""
    root = root.resolve()
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
        raise ValueError("run_id may contain only letters, digits, dot, underscore, and hyphen")
    run_dir = root / "results" / "phase3" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing Phase 3 run: {run_dir}")
    prediction_dir = run_dir / "predictions"
    model_dir = run_dir / "models"
    figure_dir = run_dir / "figures"
    metric_dir = run_dir / "metrics"
    for directory in (prediction_dir, model_dir, figure_dir, metric_dir):
        directory.mkdir(parents=True, exist_ok=False)

    processed = root / "datasets" / "processed"
    source_train_frame = pd.read_parquet(
        processed / "bot_iot_train.parquet",
        columns=[*COMMON_FEATURES, "binary_label"],
    )
    source_holdout_frame = pd.read_parquet(
        processed / "bot_iot_test.parquet",
        columns=[*COMMON_FEATURES, "binary_label"],
    )
    target_features_frame = pd.read_parquet(
        processed / "cic_ddos2019_target.parquet",
        columns=COMMON_FEATURES,
    )
    assert_feature_groups_disjoint(
        source_train_frame[COMMON_FEATURES],
        source_holdout_frame[COMMON_FEATURES],
    )
    target_adaptation_indices, target_test_indices = grouped_split_indices(
        target_features_frame,
        test_size=0.20,
        seed=RANDOM_SEED,
    )
    target_adaptation_frame = target_features_frame.iloc[target_adaptation_indices]
    target_test_frame = target_features_frame.iloc[target_test_indices]
    assert_feature_groups_disjoint(target_adaptation_frame, target_test_frame)

    preprocessing_path = (
        root / "saved_models" / "preprocessing" / "bot_iot_source_pipeline.joblib"
    )
    if not preprocessing_path.is_file():
        raise FileNotFoundError(f"Phase 2 preprocessing pipeline is missing: {preprocessing_path}")
    import joblib

    preprocessing = joblib.load(preprocessing_path)
    preprocessing_parameters = preprocessing_parameter_record(
        preprocessing,
        COMMON_FEATURES,
        len(source_train_frame),
    )
    (metric_dir / "preprocessing_parameters.json").write_text(
        json.dumps({
            **preprocessing_parameters,
            "pipeline_path": str(preprocessing_path.relative_to(root)),
        }, indent=2),
        encoding="utf-8",
    )
    source_features = preprocessing.transform(source_train_frame[COMMON_FEATURES])
    source_labels = source_train_frame["binary_label"].to_numpy(dtype=np.int8)
    source_holdout_features = preprocessing.transform(
        source_holdout_frame[COMMON_FEATURES]
    )
    source_holdout_labels = source_holdout_frame["binary_label"].to_numpy(dtype=np.int8)
    target_adaptation_features = preprocessing.transform(target_adaptation_frame)
    target_test_features = preprocessing.transform(target_test_frame)
    feature_columns = [f"feature_{index}" for index in range(source_features.shape[1])]

    inner_train_indices, validation_indices = grouped_split_indices(
        source_train_frame[COMMON_FEATURES],
        test_size=0.20,
        seed=RANDOM_SEED,
    )
    assert_feature_groups_disjoint(
        source_train_frame.iloc[inner_train_indices][COMMON_FEATURES],
        source_train_frame.iloc[validation_indices][COMMON_FEATURES],
    )
    inner_train_features = source_features[inner_train_indices]
    inner_train_labels = source_labels[inner_train_indices]
    validation_features = source_features[validation_indices]
    validation_labels = source_labels[validation_indices]

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("ERROR")
    fitted_models: dict[tuple[str, str], object] = {}
    fit_seconds: dict[tuple[str, str], float] = {}
    persistence_status: list[dict] = []
    errors: list[dict] = []
    tuning_rows: list[dict] = []
    selected_params: dict[str, dict] = {}
    coral_params: dict = {}
    coral_regularization: float | None = None
    coral_seconds = 0.0
    coral_tuning_seconds = 0.0
    selected_thresholds: dict[tuple[str, str], float] = {}

    try:
        selected_params, tuning_rows = _fit_tuned_models(
            spark,
            inner_train_features,
            inner_train_labels,
            validation_features,
            validation_labels,
            feature_columns,
        )
        coral_tuning_start = time.perf_counter()
        coral_regularization, coral_tuning_rows = _select_coral_regularization(
            spark,
            inner_train_features,
            inner_train_labels,
            validation_features,
            validation_labels,
            target_adaptation_features,
            feature_columns,
            selected_params["Spark Random Forest"],
        )
        coral_tuning_seconds = time.perf_counter() - coral_tuning_start
        tuning_rows.extend(coral_tuning_rows)
        coral_start = time.perf_counter()
        coral_alignment_parameters_record = coral_alignment_parameters(
            source_features,
            target_adaptation_features,
            coral_regularization,
        )
        alignment, source_mean, target_mean = coral_alignment(
            source_features,
            target_adaptation_features,
            coral_regularization,
        )
        aligned_source_features = (source_features - source_mean) @ alignment + target_mean
        coral_seconds = time.perf_counter() - coral_start
        coral_params = coral_alignment_parameters_record
        (metric_dir / "coral_alignment_parameters.json").write_text(
            json.dumps(coral_params, indent=2),
            encoding="utf-8",
        )
        pd.DataFrame(tuning_rows).to_csv(metric_dir / "tuning_results.csv", index=False)

        for method, fit_features in (
            ("source_only", source_features),
            ("coral", aligned_source_features),
        ):
            training_frame = _feature_frame(
                spark,
                fit_features,
                feature_columns,
                source_labels,
            )
            for model_name in MODEL_NAMES:
                fit_start = time.perf_counter()
                fitted = _pipeline_model(
                    _estimator(model_name, selected_params[model_name]),
                    feature_columns,
                    training_frame,
                )
                fit_seconds[(method, model_name)] = time.perf_counter() - fit_start
                fitted_models[(method, model_name)] = fitted
                if method == "source_only":
                    selected_thresholds[(method, model_name)] = float(
                        selected_params[model_name]["threshold"]
                    )
                else:
                    aligned_validation_features = (
                        validation_features - source_mean
                    ) @ alignment + target_mean
                    threshold, threshold_f1 = _select_source_threshold(
                        spark,
                        fitted,
                        aligned_validation_features,
                        validation_labels,
                        feature_columns,
                    )
                    selected_thresholds[(method, model_name)] = threshold
                    tuning_rows.append({
                        "method": "coral",
                        "model": model_name,
                        "candidate_index": 1,
                        "parameters": json.dumps({
                            "threshold": threshold,
                            "coral_regularization": coral_regularization,
                        }, sort_keys=True),
                        "validation_f1": threshold_f1,
                        "elapsed_seconds": 0.0,
                        "selection_data": (
                            "aligned source training inner validation only"
                        ),
                    })
                save_path = model_dir / f"{method}_{_safe_slug(model_name)}"
                try:
                    fitted.write().save(str(save_path))
                    persistence_status.append({
                        "method": method,
                        "model": model_name,
                        "status": "saved",
                        "path": str(save_path.relative_to(run_dir)),
                    })
                except Exception as error:
                    failure = {
                        "method": method,
                        "model": model_name,
                        "status": "failed",
                        "path": str(save_path.relative_to(run_dir)),
                        "error": f"{type(error).__name__}: {str(error).splitlines()[0]}",
                    }
                    persistence_status.append(failure)
                    errors.append({"stage": "model_persistence", **failure})

        pd.DataFrame(tuning_rows).to_csv(metric_dir / "tuning_results.csv", index=False)
        prediction_cache: dict[tuple[str, str, str], pd.DataFrame] = {}
        prediction_seconds: dict[tuple[str, str, str], float] = {}
        evaluation_features = {
            "source_holdout": source_holdout_features,
            "target_test": target_test_features,
        }
        for (method, model_name), fitted in fitted_models.items():
            for split_name, features in evaluation_features.items():
                started = time.perf_counter()
                predicted = _predict(
                    spark,
                    fitted,
                    features,
                    feature_columns,
                    threshold=selected_thresholds[(method, model_name)],
                )
                prediction_seconds[(method, model_name, split_name)] = (
                    time.perf_counter() - started
                )
                prediction_cache[(method, model_name, split_name)] = predicted

        # Target labels are deliberately loaded only after tuning and every final fit.
        target_label_series = pd.read_parquet(
            processed / "cic_ddos2019_target.parquet",
            columns=["binary_label"],
        )["binary_label"]
        target_test_labels = target_label_series.iloc[target_test_indices].to_numpy(dtype=np.int8)
        actual_by_split = {
            "source_holdout": source_holdout_labels,
            "target_test": target_test_labels,
        }

        comparison_rows: list[dict] = []
        diagnostics: list[dict] = []
        for method in ("source_only", "coral"):
            for split_name in ("source_holdout", "target_test"):
                model_predictions = [
                    prediction_cache[(method, model_name, split_name)]
                    for model_name in MODEL_NAMES
                ]
                ensemble_prediction = hard_vote_ensemble(model_predictions)
                per_model_predictions = {
                    model_name: prediction_cache[(method, model_name, split_name)]
                    for model_name in MODEL_NAMES
                }
                per_model_predictions["Spark Hard-Voting Ensemble"] = ensemble_prediction

                for model_name, predicted in per_model_predictions.items():
                    if model_name == "Spark Hard-Voting Ensemble":
                        train_seconds = sum(
                            fit_seconds[(method, member_name)]
                            for member_name in MODEL_NAMES
                        )
                        predict_seconds = sum(
                            prediction_seconds[(method, name, split_name)]
                            for name in MODEL_NAMES
                        )
                    else:
                        train_seconds = fit_seconds[(method, model_name)]
                        predict_seconds = prediction_seconds[(method, model_name, split_name)]

                    selected_parameters = (
                        dict(selected_params.get(model_name, {}))
                        if model_name != "Spark Hard-Voting Ensemble"
                        else {
                            member_name: selected_params[member_name]
                            for member_name in MODEL_NAMES
                        }
                    )
                    if method == "coral":
                        selected_parameters["coral_regularization"] = coral_regularization
                    if model_name != "Spark Hard-Voting Ensemble":
                        selected_parameters["threshold"] = selected_thresholds[
                            (method, model_name)
                        ]
                    prediction_name = (
                        f"{method}_{_safe_slug(model_name)}_{split_name}.parquet"
                    )
                    prediction_path = prediction_dir / prediction_name
                    metrics, diagnostic = _save_prediction_artifacts(
                        predicted,
                        actual_by_split[split_name],
                        prediction_path,
                        figure_dir,
                        f"{method}: {model_name}: {split_name}",
                    )
                    diagnostics.append({
                        "method": method,
                        "model": model_name,
                        "evaluation_split": split_name,
                        **diagnostic,
                    })
                    comparison_rows.append({
                        "source": "BoT-IoT",
                        "target": "CIC-DDoS2019",
                        "method": method,
                        "model": model_name,
                        "evaluation_split": split_name,
                        "feature_count": len(COMMON_FEATURES),
                        "train_seconds": train_seconds,
                        "prediction_seconds": predict_seconds,
                        "prediction_file": prediction_name,
                        "selected_parameters": json.dumps(selected_parameters, sort_keys=True),
                        **metrics,
                    })
        comparison = pd.DataFrame(comparison_rows)
        verification = _verify_saved_predictions(comparison, prediction_dir)
        verification.to_csv(metric_dir / "prediction_metric_recalculation.csv", index=False)
        if not verification["verified"].all():
            raise AssertionError("At least one saved prediction metric failed recalculation")
        comparison.to_csv(run_dir / "master_comparison.csv", index=False)
        pd.DataFrame(diagnostics).to_csv(metric_dir / "prediction_diagnostics.csv", index=False)
        pd.DataFrame(persistence_status).to_csv(metric_dir / "model_persistence.csv", index=False)

        split_manifest = {
            "seed": RANDOM_SEED,
            "source": "BoT-IoT",
            "target": "CIC-DDoS2019",
            "source_phase2_train_rows": len(source_train_frame),
            "source_phase2_holdout_rows": len(source_holdout_frame),
            "source_inner_train_rows": len(inner_train_indices),
            "source_inner_validation_rows": len(validation_indices),
            "target_adaptation_rows": len(target_adaptation_indices),
            "target_test_rows": len(target_test_indices),
            "source_train_holdout_overlap_groups": 0,
            "source_inner_train_validation_overlap_groups": 0,
            "target_adaptation_test_overlap_groups": 0,
            "features": COMMON_FEATURES,
            "target_labels_loaded_after_final_training": True,
            "coral_target_test_features_used": False,
            "coral_target_labels_used": False,
        }
        (metric_dir / "split_manifest.json").write_text(
            json.dumps(split_manifest, indent=2),
            encoding="utf-8",
        )
        summary = {
            "run_id": run_id,
            "run_directory": str(run_dir.relative_to(root)),
            "spark_version": spark.version,
            "spark_master": spark.sparkContext.master,
            "source_training_rows": len(source_train_frame),
            "source_holdout_rows": len(source_holdout_frame),
            "target_adaptation_rows": len(target_adaptation_indices),
            "target_test_rows": len(target_test_indices),
            "feature_order": COMMON_FEATURES,
            "preprocessing_parameters": preprocessing_parameters,
            "selected_model_parameters": selected_params,
            "selected_coral_regularization": coral_regularization,
            "coral_alignment_seconds": coral_seconds,
            "coral_tuning_seconds": coral_tuning_seconds,
            "coral_alignment": coral_params,
            "models": list(MODEL_NAMES),
            "ensemble": (
                "Four-model majority vote; ties predict attack; "
                "attack probability is the mean member probability"
            ),
            "persistence_status": persistence_status,
            "errors": errors,
            "anomaly_review_rows": [
                row for row in diagnostics
                if row["all_one_class_prediction"] or row["zero_f1"] or row["near_perfect_f1"]
            ],
            "prediction_metric_recalculation_passed": bool(verification["verified"].all()),
            "split_manifest": split_manifest,
        }
        (metric_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
        print(json.dumps({
            "run_id": run_id,
            "master_comparison": str(run_dir / "master_comparison.csv"),
            "models_fit": len(fitted_models),
            "prediction_rows": len(comparison),
            "persistence_failures": sum(
                item["status"] != "saved" for item in persistence_status
            ),
        }, indent=2), flush=True)
        return summary
    except Exception as error:
        failure = {
            "run_id": run_id,
            "run_directory": str(run_dir),
            "error": f"{type(error).__name__}: {str(error)}",
            "errors_recorded_so_far": errors,
        }
        (metric_dir / "run_failure.json").write_text(
            json.dumps(failure, indent=2),
            encoding="utf-8",
        )
        raise
    finally:
        spark.stop()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 Spark source-only and CORAL experiments"
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    run_phase3_main_experiment(args.root, args.run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
