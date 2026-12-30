"""Reproducible scikit-learn baseline models and evaluation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import COMMON_FEATURES, PROJECT_ROOT, RANDOM_SEED


def model_definitions() -> dict[str, object]:
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=500,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                solver="lbfgs",
            )),
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.08,
            max_depth=3,
            random_state=RANDOM_SEED,
        ),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probability: np.ndarray,
) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
        "pr_auc": float(average_precision_score(y_true, y_probability)),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "true_negatives": float(tn),
        "false_positives": float(fp),
        "false_negatives": float(fn),
        "true_positives": float(tp),
    }


def run_stage5(root: Path) -> dict:
    processed = root / "datasets" / "processed"
    train = pd.read_parquet(processed / "bot_iot_train.parquet")
    holdout = pd.read_parquet(processed / "bot_iot_test.parquet")
    target = pd.read_parquet(processed / "cic_ddos2019_target.parquet")

    x_train = train[COMMON_FEATURES]
    y_train = train["binary_label"].to_numpy(dtype=int)
    x_holdout = holdout[COMMON_FEATURES]
    y_holdout = holdout["binary_label"].to_numpy(dtype=int)
    x_target = target[COMMON_FEATURES]
    y_target = target["binary_label"].to_numpy(dtype=int)

    model_dir = root / "saved_models" / "sklearn"
    model_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = root / "results" / "predictions"
    comparison_dir = root / "results" / "comparisons"
    metric_dir = root / "results" / "metrics"
    for directory in (prediction_dir, comparison_dir, metric_dir):
        directory.mkdir(parents=True, exist_ok=True)

    cross_validation = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    metric_rows = []

    for name, model in model_definitions().items():
        cv_start = time.perf_counter()
        cv_scores = cross_val_score(
            model,
            x_train,
            y_train,
            cv=cross_validation,
            scoring="f1",
            n_jobs=-1,
        )
        cv_seconds = time.perf_counter() - cv_start

        train_start = time.perf_counter()
        model.fit(x_train, y_train)
        train_seconds = time.perf_counter() - train_start
        joblib.dump(model, model_dir / f"{name.lower().replace(' ', '_')}.joblib")

        for experiment, x_eval, y_eval in (
            ("BoT-IoT Holdout", x_holdout, y_holdout),
            ("CIC-DDoS2019 Target", x_target, y_target),
        ):
            predict_start = time.perf_counter()
            y_pred = model.predict(x_eval)
            predict_seconds = time.perf_counter() - predict_start
            if hasattr(model, "predict_proba"):
                y_probability = model.predict_proba(x_eval)[:, 1]
            else:
                y_probability = y_pred.astype(float)
            metrics = evaluate_predictions(y_eval, y_pred, y_probability)

            prediction_frame = pd.DataFrame({
                "actual": y_eval,
                "predicted": y_pred,
                "probability_attack": y_probability,
            })
            prediction_frame.to_parquet(
                prediction_dir / f"{name.lower().replace(' ', '_')}_{experiment.lower().replace('-', '_').replace(' ', '_')}.parquet",
                index=False,
            )

            metric_rows.append({
                "model": name,
                "experiment": experiment,
                "cv_f1_mean": float(cv_scores.mean()),
                "cv_f1_std": float(cv_scores.std()),
                "cv_seconds": cv_seconds,
                "train_seconds": train_seconds,
                "prediction_seconds": predict_seconds,
                **metrics,
            })

    comparison = pd.DataFrame(metric_rows)
    comparison.to_csv(comparison_dir / "baseline_model_comparison.csv", index=False)

    summary = {
        "stage": 5,
        "random_seed": RANDOM_SEED,
        "cross_validation": "3-fold stratified",
        "source_training_rows": len(train),
        "source_holdout_rows": len(holdout),
        "cross_dataset_target_rows": len(target),
        "svm": "Not executed in this stage due to CPU cost at the initial 108k-row source scale.",
        "models": comparison.to_dict(orient="records"),
    }
    (metric_dir / "baseline_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 5 baseline models")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    summary = run_stage5(args.root.resolve())
    print(json.dumps({
        "stage": summary["stage"],
        "source_training_rows": summary["source_training_rows"],
        "source_holdout_rows": summary["source_holdout_rows"],
        "cross_dataset_target_rows": summary["cross_dataset_target_rows"],
        "svm": summary["svm"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
