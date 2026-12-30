"""Generate actual confusion matrices and ROC/PR curves from saved predictions."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve


PROJECT_ROOT = Path(__file__).resolve().parent.parent


CANONICAL_PREDICTION_COLUMNS = ("actual", "predicted", "probability_attack")
LEGACY_SPARK_COLUMN_MAP = {
    "binary_label": "actual",
    "prediction": "predicted",
}


def normalize_prediction_columns(frame: pd.DataFrame) -> pd.DataFrame | None:
    """Return a copy with canonical (actual, predicted, probability_attack) columns.

    Accepts either the canonical schema or legacy Spark (binary_label, prediction)
    column names. Returns None if required columns are missing.
    """
    renamed = frame.copy()
    if not {"actual", "predicted"}.issubset(renamed.columns):
        rename_map = {
            legacy: canonical
            for legacy, canonical in LEGACY_SPARK_COLUMN_MAP.items()
            if legacy in renamed.columns and canonical not in renamed.columns
        }
        if rename_map:
            renamed = renamed.rename(columns=rename_map)
    if not set(CANONICAL_PREDICTION_COLUMNS).issubset(renamed.columns):
        return None
    renamed["actual"] = renamed["actual"].astype(int)
    renamed["predicted"] = renamed["predicted"].astype(int)
    renamed["probability_attack"] = renamed["probability_attack"].astype(float)
    return renamed


def generate_evaluation_artifacts(root: Path) -> dict:
    prediction_dir = root / "results" / "predictions"
    confusion_dir = root / "results" / "confusion_matrices"
    figure_dir = root / "results" / "figures"
    confusion_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    prediction_files = sorted(prediction_dir.glob("*.parquet"))
    confusion_rows = []
    for path in prediction_files:
        frame = normalize_prediction_columns(pd.read_parquet(path))
        if frame is None:
            continue
        tn, fp, fn, tp = confusion_matrix(
            frame["actual"],
            frame["predicted"],
            labels=[0, 1],
        ).ravel()
        experiment = path.stem
        confusion_rows.append({
            "experiment": experiment,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
        })

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow([[tn, fp], [fn, tp]], cmap="Blues")
        for row_index, row_value in enumerate([[tn, fp], [fn, tp]]):
            for column_index, value in enumerate(row_value):
                ax.text(column_index, row_index, str(value), ha="center", va="center", fontsize=12)
        ax.set_xticks([0, 1], ["Benign", "Attack"])
        ax.set_yticks([0, 1], ["Benign", "Attack"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(experiment)
        fig.tight_layout()
        fig.savefig(confusion_dir / f"{experiment}_confusion_matrix.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        fpr, tpr, _ = roc_curve(frame["actual"], frame["probability_attack"])
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr)
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_title(f"{experiment}: ROC Curve")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        fig.tight_layout()
        fig.savefig(figure_dir / f"{experiment}_roc.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        precision, recall, _ = precision_recall_curve(
            frame["actual"],
            frame["probability_attack"],
        )
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(recall, precision)
        ax.set_title(f"{experiment}: Precision-Recall Curve")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        fig.tight_layout()
        fig.savefig(figure_dir / f"{experiment}_pr.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    metrics_path = root / "results" / "metrics" / "confusion_matrices.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(confusion_rows).to_csv(metrics_path, index=False)
    return {
        "prediction_files": len(prediction_files),
        "confusion_matrices": len(confusion_rows),
        "roc_curves": len(confusion_rows),
        "pr_curves": len(confusion_rows),
    }


def main() -> int:
    summary = generate_evaluation_artifacts(PROJECT_ROOT)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
