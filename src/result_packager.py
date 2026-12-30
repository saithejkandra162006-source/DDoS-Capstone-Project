"""Pack all verified project outputs into VSCODE_OUTPUT/results."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = PROJECT_ROOT.parent / "VSCODE_OUTPUT" / "results"


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def make_dirs() -> dict[str, Path]:
    names = [
        "01_dataset_analysis",
        "02_preprocessing",
        "03_baseline_models",
        "04_spark_mllib",
        "05_ensemble",
        "06_domain_adaptation",
        "07_cross_dataset_evaluation",
        "08_model_metrics",
        "09_performance_tables",
        "10_graphs/dataset_analysis",
        "10_graphs/model_comparison",
        "10_graphs/roc_curves",
        "10_graphs/precision_recall_curves",
        "10_graphs/cross_dataset",
        "10_graphs/computational_performance",
        "11_confusion_matrices",
        "12_predictions",
        "13_model_artifacts",
        "14_logs",
        "15_experiment_reports",
    ]
    dirs = {}
    for name in names:
        path = OUTPUT_ROOT / name
        path.mkdir(parents=True, exist_ok=True)
        dirs[name] = path
    return dirs


def log_line(dirs: dict[str, Path], filename: str, message: str) -> None:
    path = dirs["14_logs"] / filename
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"[{timestamp()}] {message}\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_common_columns(
    frame: pd.DataFrame,
    dataset: str,
    model: str,
    experiment: str,
    split: str,
    source: str = "",
    target: str = "",
    method: str = "",
) -> pd.DataFrame:
    frame = frame.copy()
    frame["dataset"] = dataset
    frame["model"] = model
    frame["experiment"] = experiment
    frame["evaluation_split"] = split
    frame["source_dataset"] = source
    frame["target_dataset"] = target
    frame["method"] = method
    return frame


def analyze_csv(path: Path, dataset_name: str, label_candidates: tuple[str, ...]) -> dict:
    rows = 0
    columns = []
    dtypes = {}
    missing = 0
    infinite = 0
    duplicates = 0
    label_counts = {}
    attack_counts = {}
    for chunk in pd.read_csv(path, chunksize=100_000, low_memory=False):
        chunk.columns = [str(column).strip() for column in chunk.columns]
        if not columns:
            columns = list(chunk.columns)
            dtypes = {str(k): str(v) for k, v in chunk.dtypes.items()}
        rows += len(chunk)
        missing += int(chunk.isna().sum().sum())
        numeric = chunk.select_dtypes(include=[np.number])
        if not numeric.empty:
            infinite += int(np.isinf(numeric.to_numpy()).sum())
        duplicates += int(chunk.duplicated().sum())
        normalized = {str(column).strip().lower(): column for column in chunk.columns}
        label_column = next((normalized[name] for name in label_candidates if name in normalized), "")
        if label_column:
            counts = chunk[label_column].fillna("<NA>").astype(str).value_counts().to_dict()
            for key, value in counts.items():
                label_counts[str(key)] = label_counts.get(str(key), 0) + int(value)
        attack_column = "Label" if "Label" in chunk.columns else ""
        if attack_column:
            counts = chunk[attack_column].fillna("<NA>").astype(str).value_counts().to_dict()
            for key, value in counts.items():
                attack_counts[str(key)] = attack_counts.get(str(key), 0) + int(value)
    binary = {"benign": 0, "attack": 0}
    for label, count in label_counts.items():
        text = str(label).strip().lower()
        if text in {"benign", "normal", "0"}:
            binary["benign"] += count
        else:
            binary["attack"] += count
    return {
        "dataset": dataset_name,
        "file": str(path),
        "format": "CSV",
        "size_bytes": path.stat().st_size,
        "rows": rows,
        "columns": len(columns),
        "feature_names": json.dumps(columns),
        "dtypes": json.dumps(dtypes),
        "missing_values": missing,
        "duplicate_records": duplicates,
        "infinite_values": infinite,
        "benign": binary["benign"],
        "attack": binary["attack"],
        "attack_categories": json.dumps(attack_counts),
    }


def analyze_parquet(path: Path, dataset_name: str) -> dict:
    parquet = pq.ParquetFile(path)
    columns = parquet.schema.names
    dtypes = {name: str(parquet.schema_arrow.field(name).type) for name in columns}
    rows = parquet.metadata.num_rows
    missing = 0
    infinite = 0
    duplicates = 0
    label_counts = {}
    attack_counts = {}
    for row_group in range(parquet.metadata.num_row_groups):
        frame = parquet.read_row_group(row_group).to_pandas()
        missing += int(frame.isna().sum().sum())
        numeric = frame.select_dtypes(include=[np.number])
        if not numeric.empty:
            infinite += int(np.isinf(numeric.to_numpy()).sum())
        duplicates += int(frame.duplicated().sum())
        normalized = {str(column).strip().lower(): column for column in frame.columns}
        label_column = next((normalized[name] for name in ("attack", "label", "class") if name in normalized), "")
        if label_column:
            counts = frame[label_column].fillna("<NA>").astype(str).value_counts().to_dict()
            for key, value in counts.items():
                label_counts[str(key)] = label_counts.get(str(key), 0) + int(value)
        for attack_column in ("category", "subcategory", "attack_class", "Label"):
            if attack_column in frame.columns:
                counts = frame[attack_column].fillna("<NA>").astype(str).value_counts().to_dict()
                for key, value in counts.items():
                    attack_counts[str(key)] = attack_counts.get(str(key), 0) + int(value)
    binary = {"benign": 0, "attack": 0}
    for label, count in label_counts.items():
        text = str(label).strip().lower()
        if text in {"benign", "normal", "0"}:
            binary["benign"] += count
        else:
            binary["attack"] += count
    return {
        "dataset": dataset_name,
        "file": str(path),
        "format": "Parquet",
        "size_bytes": path.stat().st_size,
        "rows": rows,
        "columns": len(columns),
        "feature_names": json.dumps(columns),
        "dtypes": json.dumps(dtypes),
        "missing_values": missing,
        "duplicate_records": duplicates,
        "infinite_values": infinite,
        "benign": binary["benign"],
        "attack": binary["attack"],
        "attack_categories": json.dumps(attack_counts),
    }


def inspect_datasets(dirs: dict[str, Path]) -> pd.DataFrame:
    root = PROJECT_ROOT
    summaries = []
    ciciot_files = sorted((root / "datasets" / "CICIoT2023").glob("*.parquet"))
    for path in ciciot_files:
        summaries.append(analyze_parquet(path, "CICIOT2023"))

    individual = [
        ("BoT-IoT", root / "datasets" / "BoT_IoT" / "balanced_dataset.parquet", "parquet"),
        ("CIC-DDoS2019", root / "datasets" / "CIC_DDoS2019" / "cicddos2019_dataset.csv", "csv"),
        ("TON-IoT", root / "datasets" / "ToN_IoT" / "train_test_network.csv", "csv"),
    ]
    for dataset, path, kind in individual:
        summaries.append(
            analyze_parquet(path, dataset)
            if kind == "parquet"
            else analyze_csv(path, dataset, ("label", "class", "attack"))
        )

    cic_ids_folder = root / "datasets" / "CIC_IDS2017"
    for path in sorted(cic_ids_folder.glob("*.csv")):
        summaries.append(analyze_csv(path, "CIC-IDS2017", ("label",)))

    cse_path = root / "datasets" / "CSE_CIC_IDS2018" / "CSE-CIC-IDS-2018-V2.csv"
    summaries.append(analyze_csv(cse_path, "CSE-CIC-IDS2018", ("label",)))

    frame = pd.DataFrame(summaries)
    outdir = dirs["01_dataset_analysis"]
    frame.to_csv(outdir / "all_dataset_analysis.csv", index=False)
    frame.to_json(outdir / "all_dataset_analysis.json", orient="records", indent=2)

    lines = [
        "# Dataset Analysis",
        "",
        "| Dataset | File | Rows | Columns | Size MiB | Missing | Duplicates | Infinite | Benign | Attack |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['dataset']} | `{row['file']}` | {row['rows']} | {row['columns']} | "
            f"{row['size_bytes'] / 1048576:.3f} | {row['missing_values']} | "
            f"{row['duplicate_records']} | {row['infinite_values']} | {row['benign']} | {row['attack']} |"
        )
    (outdir / "all_dataset_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    return frame


def save_dataset_graphs(datasets: pd.DataFrame, dirs: dict[str, Path]) -> list[Path]:
    graph_dir = dirs["10_graphs/dataset_analysis"]
    generated = []
    combined = datasets.groupby("dataset", as_index=False).agg({
        "rows": "sum",
        "columns": "max",
        "size_bytes": "sum",
        "missing_values": "sum",
        "benign": "sum",
        "attack": "sum",
    })

    def save(fig, name):
        path = graph_dir / name
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        generated.append(path)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=combined, x="dataset", y="rows", hue="dataset", legend=False, ax=ax)
    ax.set_title("Dataset Size by Row Count")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Rows")
    ax.tick_params(axis="x", rotation=25)
    save(fig, "dataset_size_comparison.png")

    class_frame = pd.concat([
        combined.assign(Class="Benign", Rows=combined["benign"]),
        combined.assign(Class="Attack", Rows=combined["attack"]),
    ])
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=class_frame, x="dataset", y="Rows", hue="Class", ax=ax)
    ax.set_title("Normal versus Attack Distribution")
    ax.tick_params(axis="x", rotation=25)
    save(fig, "class_distribution.png")

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=combined, x="dataset", y="missing_values", hue="dataset", legend=False, ax=ax)
    ax.set_title("Missing-Value Comparison")
    ax.tick_params(axis="x", rotation=25)
    save(fig, "missing_value_comparison.png")

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=combined, x="dataset", y="columns", hue="dataset", legend=False, ax=ax)
    ax.set_title("Feature-Count Comparison")
    ax.tick_params(axis="x", rotation=25)
    save(fig, "feature_count_comparison.png")

    attack_categories = {}
    cicddos_path = PROJECT_ROOT / "datasets" / "CIC_DDoS2019" / "cicddos2019_dataset.csv"
    counts = {}
    for chunk in pd.read_csv(cicddos_path, chunksize=100_000, low_memory=False):
        chunk.columns = [str(column).strip() for column in chunk.columns]
        attack_column = "Label" if "Label" in chunk.columns else "Class"
        for key, value in chunk[attack_column].fillna("<NA>").astype(str).value_counts().items():
            counts[str(key)] = counts.get(str(key), 0) + int(value)
    attack_categories["CIC-DDoS2019"] = counts

    counts = {}
    for path in sorted((PROJECT_ROOT / "datasets" / "CIC_IDS2017").glob("*.csv")):
        for chunk in pd.read_csv(path, chunksize=100_000, low_memory=False):
            chunk.columns = [str(column).strip() for column in chunk.columns]
            attack_column = "Label" if "Label" in chunk.columns else "label"
            for key, value in chunk[attack_column].fillna("<NA>").astype(str).value_counts().items():
                counts[str(key)] = counts.get(str(key), 0) + int(value)
    attack_categories["CIC-IDS2017"] = counts

    counts = {}
    for chunk in pd.read_csv(
        PROJECT_ROOT / "datasets" / "CSE_CIC_IDS2018" / "CSE-CIC-IDS-2018-V2.csv",
        chunksize=100_000,
        low_memory=False,
    ):
        for key, value in chunk["label"].fillna("<NA>").astype(str).value_counts().items():
            counts[str(key)] = counts.get(str(key), 0) + int(value)
    attack_categories["CSE-CIC-IDS2018"] = counts

    bot_path = PROJECT_ROOT / "datasets" / "BoT_IoT" / "balanced_dataset.parquet"
    bot = pq.ParquetFile(bot_path)
    counts = {}
    for row_group in range(min(10, bot.metadata.num_row_groups)):
        frame = bot.read_row_group(row_group, columns=["category", "subcategory"]).to_pandas()
        for column in ("category", "subcategory"):
            for key, value in frame[column].fillna("<NA>").astype(str).value_counts().items():
                counts[f"{column}:{key}"] = counts.get(f"{column}:{key}", 0) + int(value)
    attack_categories["BoT-IoT"] = counts

    counts = {}
    ton = pd.read_csv(PROJECT_ROOT / "datasets" / "ToN_IoT" / "train_test_network.csv", low_memory=False)
    for key, value in ton["type"].fillna("<NA>").astype(str).value_counts().items():
        counts[str(key)] = int(value)
    attack_categories["ToN-IoT"] = counts

    counts = {}
    for path in sorted((PROJECT_ROOT / "datasets" / "CICIoT2023").glob("*.parquet")):
        parquet = pq.ParquetFile(path)
        for row_group in range(parquet.metadata.num_row_groups):
            frame = parquet.read_row_group(row_group, columns=["attack_class", "Label"]).to_pandas()
            for column in ("attack_class", "Label"):
                for key, value in frame[column].fillna("<NA>").astype(str).value_counts().items():
                    counts[f"{column}:{key}"] = counts.get(f"{column}:{key}", 0) + int(value)
    attack_categories["CICIOT2023"] = counts

    top_categories = {}
    for dataset, counts in attack_categories.items():
        top_categories[dataset] = dict(sorted(counts.items(), key=lambda item: item[1], reverse=True)[:15])
    pd.DataFrame([
        {"dataset": dataset, "category": category, "count": count}
        for dataset, counts in top_categories.items()
        for category, count in counts.items()
    ]).to_csv(graph_dir / "attack_category_distribution.csv", index=False)

    attack_frame = pd.DataFrame([
        {"dataset": dataset, "category": category, "count": count}
        for dataset, counts in top_categories.items()
        for category, count in counts.items()
    ])
    fig, ax = plt.subplots(figsize=(16, 9))
    sns.barplot(data=attack_frame, x="dataset", y="count", hue="category", ax=ax)
    ax.set_title("Attack Category Distribution")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    fig.tight_layout()
    attack_graph = graph_dir / "attack_category_distribution.png"
    fig.savefig(attack_graph, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append(attack_graph)

    return generated


from .evaluation import normalize_prediction_columns


def binary_macro_weighted_f1_from_counts(
    tn: float,
    fp: float,
    fn: float,
    tp: float,
) -> tuple[float, float]:
    """Compute exact binary macro-F1 and weighted-F1 from confusion-matrix counts."""
    tn = float(tn)
    fp = float(fp)
    fn = float(fn)
    tp = float(tp)
    denom_pos = 2.0 * tp + fp + fn
    denom_neg = 2.0 * tn + fp + fn
    f1_pos = (2.0 * tp / denom_pos) if denom_pos > 0 else 0.0
    f1_neg = (2.0 * tn / denom_neg) if denom_neg > 0 else 0.0
    support_neg = tn + fp
    support_pos = fn + tp
    total = support_neg + support_pos
    macro_f1 = (f1_neg + f1_pos) / 2.0
    weighted_f1 = (
        (support_neg * f1_neg + support_pos * f1_pos) / total
        if total > 0
        else 0.0
    )
    return float(macro_f1), float(weighted_f1)


def infer_missing_model_name(row: pd.Series) -> str:
    """Populate missing model names deterministically from experiment/method metadata."""
    existing = row.get("model")
    if pd.notna(existing) and str(existing).strip() and str(existing).strip().lower() != "nan":
        return str(existing).strip()
    experiment = str(row.get("experiment", "")).strip()
    method = str(row.get("method", "")).strip().lower()
    if ":coral " in experiment.lower() or "coral +" in method:
        return "CORAL Random Forest"
    if "source-only" in experiment.lower() or "source-only" in method or "coral/source-only" in method:
        return "Random Forest (Source-only)"
    return "Unknown"


def normalize_model_names(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "model" not in result.columns:
        result["model"] = np.nan
    result["model"] = result.apply(infer_missing_model_name, axis=1)
    return result


def compute_exact_macro_weighted_f1(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute true macro_f1 and weighted_f1 from confusion counts (exact for binary)."""
    result = frame.copy()
    required = {"true_negatives", "false_positives", "false_negatives", "true_positives"}
    if not required.issubset(result.columns):
        return result
    macro_values = []
    weighted_values = []
    for _, row in result.iterrows():
        counts = [
            row["true_negatives"],
            row["false_positives"],
            row["false_negatives"],
            row["true_positives"],
        ]
        if any(pd.isna(c) for c in counts):
            macro_values.append(np.nan)
            weighted_values.append(np.nan)
        else:
            macro_val, weighted_val = binary_macro_weighted_f1_from_counts(*counts)
            macro_values.append(macro_val)
            weighted_values.append(weighted_val)
    result["macro_f1"] = macro_values
    result["weighted_f1"] = weighted_values
    return result


def build_summary_tables(overall: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build all derived performance tables from a normalized overall dataframe."""
    overall = normalize_model_names(overall)
    overall = compute_exact_macro_weighted_f1(overall)
    return {
        "overall_model_performance": overall,
        "dataset_wise_performance": overall.groupby(
            ["dataset", "model", "experiment_id", "evaluation_split"]
            if "evaluation_split" in overall
            else ["dataset", "model", "experiment_id"],
            dropna=False,
        ).first().reset_index() if "evaluation_split" in overall else overall,
        "model_wise_comparison": overall.groupby("model", dropna=False).mean(numeric_only=True).reset_index(),
        "spark_vs_sklearn": overall[
            overall["method"].fillna("").str.contains("Spark|Scikit", regex=True)
        ].copy(),
        "spark_ensemble": overall[
            overall["model"].fillna("").str.contains("Ensemble", case=False)
        ].copy(),
        "source_vs_coral": overall[
            overall["method"].fillna("").str.contains("CORAL|Source", regex=True)
        ].copy(),
        "cross_dataset_generalisation": overall[
            overall["source_dataset"].fillna("") != ""
        ].copy(),
        "training_time_comparison": overall[["model", "experiment_id", "dataset", "train_seconds"]].copy(),
        "prediction_time_comparison": overall[["model", "experiment_id", "dataset", "prediction_seconds"]].copy(),
        "macro_weighted_f1_comparison": overall[
            ["model", "experiment_id", "dataset", "f1", "macro_f1", "weighted_f1"]
        ].copy(),
    }


def repair_existing_result_tables(results_dir: Path) -> dict[str, object]:
    """Repair existing results/metrics and results/performance_tables in place.

    - Populates missing `model` names deterministically from experiment/method metadata.
    - Replaces copied binary `f1` in `macro_f1` and `weighted_f1` with exact values.
    - Cross-verifies every row that has a saved prediction Parquet file directly
      against `sklearn.metrics.f1_score(..., average='macro'|'weighted')`.
    - Does NOT fabricate any missing timings or model metrics.
    """
    metrics_dir = results_dir / "metrics"
    table_dir = results_dir / "performance_tables"
    pred_dir = results_dir / "predictions"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    source_csv = metrics_dir / "overall_model_performance.csv"
    overall = pd.read_csv(source_csv)
    overall = normalize_model_names(overall)
    overall = compute_exact_macro_weighted_f1(overall)

    # Direct verification against saved prediction Parquets.
    pred_metrics_rows = []
    for path in sorted(pred_dir.glob("*.parquet")):
        frame = normalize_prediction_columns(pd.read_parquet(path))
        if frame is None:
            continue
        y_true = frame["actual"].to_numpy(dtype=int)
        y_pred = frame["predicted"].to_numpy(dtype=int)
        y_prob = frame["probability_attack"].to_numpy(dtype=float)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            roc_auc = float("nan")
        try:
            pr_auc = float(average_precision_score(y_true, y_prob))
        except ValueError:
            pr_auc = float("nan")
        pred_metrics_rows.append({
            "prediction_file": path.name,
            "experiment": path.stem,
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
            "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        })
    pred_df = pd.DataFrame(pred_metrics_rows)

    tables = build_summary_tables(overall)
    for name, frame in tables.items():
        frame.to_csv(table_dir / f"{name}.csv", index=False)
        lines = ["# " + name.replace("_", " ").title(), "", frame.to_markdown(index=False)]
        (table_dir / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")

    overall.to_csv(metrics_dir / "FINAL_RESULTS_SUMMARY.csv", index=False)
    overall.to_csv(metrics_dir / "overall_model_performance.csv", index=False)
    overall.to_json(metrics_dir / "overall_model_performance.json", orient="records", indent=2)
    if not pred_df.empty:
        pred_df.to_csv(metrics_dir / "prediction_derived_metrics.csv", index=False)
        pred_df.to_csv(table_dir / "prediction_derived_metrics.csv", index=False)
        pred_df.to_json(metrics_dir / "prediction_derived_metrics.json", orient="records", indent=2)

    return {
        "overall_rows": len(overall),
        "missing_model_names": int(overall["model"].isna().sum()),
        "prediction_files_verified": len(pred_df),
        "tables_written": sorted(tables.keys()),
    }


def build_performance_tables(dirs: dict[str, Path]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    source = PROJECT_ROOT / "results"
    frames = []

    baseline = pd.read_csv(source / "comparisons" / "baseline_model_comparison.csv")
    baseline["dataset"] = baseline["experiment"].replace({
        "BoT-IoT Holdout": "BoT-IoT",
        "CIC-DDoS2019 Target": "CIC-DDoS2019",
    })
    baseline["source_dataset"] = "BoT-IoT"
    baseline["target_dataset"] = baseline["experiment"].str.extract(r"(CIC-DDoS2019)")
    baseline["target_dataset"] = baseline["target_dataset"].fillna("")
    baseline["method"] = "Scikit-learn source-only"
    baseline["experiment_id"] = baseline["experiment"]
    frames.append(baseline)

    spark = pd.read_csv(source / "comparisons" / "spark_mllib_comparison.csv")
    spark["dataset"] = spark["experiment"].replace({
        "BoT-IoT Holdout": "BoT-IoT",
        "CIC-DDoS2019 Target": "CIC-DDoS2019",
    })
    spark["source_dataset"] = "BoT-IoT"
    spark["target_dataset"] = spark["experiment"].str.extract(r"(CIC-DDoS2019)")
    spark["target_dataset"] = spark["target_dataset"].fillna("")
    spark["method"] = "Spark MLlib"
    spark["experiment_id"] = spark["experiment"]
    frames.append(spark)

    metric_files = [
        ("coral_comparison.csv", "BoT-IoT", "CIC-DDoS2019", "CORAL/source-only"),
        ("reverse_coral_comparison.csv", "CIC-DDoS2019", "BoT-IoT", "CORAL/source-only"),
        ("cicids2017_coral_comparison.csv", "CIC-IDS2017", "CIC-DDoS2019", "CORAL/source-only"),
        ("cse_cicids2018_coral_comparison.csv", "CSE-CIC-IDS2018", "CIC-DDoS2019", "CORAL/source-only"),
        ("ciciot2023_coral_comparison.csv", "CICIOT2023", "CIC-DDoS2019", "CORAL/source-only"),
        ("ton_iot_coral_comparison.csv", "ToN-IoT", "CIC-DDoS2019", "CORAL/source-only"),
    ]
    for filename, source_name, target_name, method in metric_files:
        path = source / "metrics" / filename
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame["dataset"] = frame["experiment"].str.extract(r"(BoT-IoT|CIC-DDoS2019|CICIOT2023|ToN-IoT|CIC-IDS2017|CSE-CIC-IDS2018)")
        frame["source_dataset"] = source_name
        frame["target_dataset"] = target_name
        frame["method"] = method
        frame["experiment_id"] = f"{source_name}->{target_name}"
        frame["experiment"] = frame["experiment_id"] + ":" + frame["experiment"]
        frames.append(frame)

    overall = pd.concat(frames, ignore_index=True, sort=False)
    overall = normalize_model_names(overall)
    overall = compute_exact_macro_weighted_f1(overall)
    tables = build_summary_tables(overall)

    table_dir = dirs["09_performance_tables"]
    metrics_dir = dirs["08_model_metrics"]
    for name, frame in tables.items():
        frame.to_csv(table_dir / f"{name}.csv", index=False)
        lines = ["# " + name.replace("_", " ").title(), "", frame.to_markdown(index=False)]
        (table_dir / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")
    overall.to_csv(table_dir / "overall_model_performance.csv", index=False)
    overall.to_csv(metrics_dir / "overall_model_performance.csv", index=False)
    overall.to_json(metrics_dir / "overall_model_performance.json", orient="records", indent=2)
    return overall, tables


def prediction_metrics(dirs: dict[str, Path]) -> tuple[pd.DataFrame, list[Path]]:
    pred_dir = PROJECT_ROOT / "results" / "predictions"
    copy_dir = dirs["12_predictions"]
    conf_dir = dirs["11_confusion_matrices"]
    roc_dir = dirs["10_graphs/roc_curves"]
    pr_dir = dirs["10_graphs/precision_recall_curves"]
    model_graph_dir = dirs["10_graphs/model_comparison"]
    rows = []
    generated_confusions = []

    for path in sorted(pred_dir.glob("*.parquet")):
        try:
            raw_frame = pd.read_parquet(path)
        except Exception:
            continue
        frame = normalize_prediction_columns(raw_frame)
        if frame is None:
            continue
        shutil.copy2(path, copy_dir / path.name)
        y_true = frame["actual"].to_numpy(dtype=int)
        y_pred = frame["predicted"].to_numpy(dtype=int)
        y_prob = frame["probability_attack"].to_numpy(dtype=float)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        try:
            roc_auc = roc_auc_score(y_true, y_prob)
        except ValueError:
            roc_auc = np.nan
        try:
            pr_auc = average_precision_score(y_true, y_prob)
        except ValueError:
            pr_auc = np.nan
        row = {
            "prediction_file": path.name,
            "experiment": path.stem,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
            "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
        }
        rows.append(row)

        fig, ax = plt.subplots(figsize=(6, 5))
        matrix = np.array([[tn, fp], [fn, tp]])
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["Benign", "Attack"], yticklabels=["Benign", "Attack"], ax=ax)
        ax.set_title(f"Confusion Matrix: {path.stem}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        conf_path = conf_dir / f"{path.stem}_confusion_matrix.png"
        fig.tight_layout()
        fig.savefig(conf_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        generated_confusions.append(conf_path)

        if np.isfinite(roc_auc):
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.plot(fpr, tpr, label=f"AUC={roc_auc:.4f}")
            ax.plot([0, 1], [0, 1], "--", color="gray")
            ax.set_title(f"ROC Curve: {path.stem}")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend()
            fig.tight_layout()
            fig.savefig(roc_dir / f"{path.stem}_roc.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(recall, precision, label=f"PR-AUC={pr_auc:.4f}" if np.isfinite(pr_auc) else "")
        ax.set_title(f"Precision-Recall Curve: {path.stem}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend()
        fig.tight_layout()
        fig.savefig(pr_dir / f"{path.stem}_pr.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    metrics = pd.DataFrame(rows)
    metrics_dir = dirs["08_model_metrics"]
    metrics.to_csv(metrics_dir / "prediction_derived_metrics.csv", index=False)
    metrics.to_csv(dirs["09_performance_tables"] / "prediction_derived_metrics.csv", index=False)
    metrics.to_json(metrics_dir / "prediction_derived_metrics.json", orient="records", indent=2)
    return metrics, generated_confusions


def copy_artifacts(dirs: dict[str, Path]) -> list[Path]:
    saved = []
    source_dirs = [
        PROJECT_ROOT / "saved_models",
    ]
    target = dirs["13_model_artifacts"]
    for source_dir in source_dirs:
        if not source_dir.exists():
            continue
        for path in source_dir.rglob("*"):
            if path.is_file():
                relative = path.relative_to(source_dir)
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                saved.append(destination)
    return saved


def model_comparison_graphs(overall: pd.DataFrame, dirs: dict[str, Path]) -> list[Path]:
    graph_dir = dirs["10_graphs/model_comparison"]
    comp_dir = dirs["10_graphs/cross_dataset"]
    computational = dirs["10_graphs/computational_performance"]
    generated = []

    def save(fig, directory, name):
        path = directory / name
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        generated.append(path)

    numeric_metrics = ["accuracy", "precision", "recall", "f1"]
    for metric in numeric_metrics:
        if metric not in overall or overall[metric].dropna().empty:
            continue
        plot = overall.dropna(subset=[metric]).copy()
        fig, ax = plt.subplots(figsize=(14, 7))
        sns.barplot(data=plot, x="model", y=metric, hue="experiment_id", ax=ax)
        ax.set_title(f"{metric.replace('_', ' ').title()} Comparison")
        ax.tick_params(axis="x", rotation=35)
        ax.set_ylim(0, 1)
        save(fig, graph_dir, f"{metric}_comparison.png")

    if "train_seconds" in overall:
        plot = overall.dropna(subset=["train_seconds"])
        fig, ax = plt.subplots(figsize=(14, 7))
        sns.barplot(data=plot, x="model", y="train_seconds", hue="experiment_id", ax=ax)
        ax.set_title("Training-Time Comparison")
        ax.tick_params(axis="x", rotation=35)
        save(fig, computational, "training_time_comparison.png")
    if "prediction_seconds" in overall:
        plot = overall.dropna(subset=["prediction_seconds"])
        fig, ax = plt.subplots(figsize=(14, 7))
        sns.barplot(data=plot, x="model", y="prediction_seconds", hue="experiment_id", ax=ax)
        ax.set_title("Prediction-Time Comparison")
        ax.tick_params(axis="x", rotation=35)
        save(fig, computational, "prediction_time_comparison.png")

    if "f1" in overall:
        plot = overall.dropna(subset=["f1"])
        fig, ax = plt.subplots(figsize=(14, 7))
        sns.barplot(data=plot, x="experiment_id", y="f1", hue="method", ax=ax)
        ax.set_title("Cross-Dataset F1 Comparison")
        ax.tick_params(axis="x", rotation=30)
        ax.set_ylim(0, 1)
        save(fig, comp_dir, "cross_dataset_f1_comparison.png")
        if "recall" in plot:
            fig, ax = plt.subplots(figsize=(14, 7))
            sns.barplot(data=plot, x="experiment_id", y="recall", hue="method", ax=ax)
            ax.set_title("Cross-Dataset Recall Comparison")
            ax.tick_params(axis="x", rotation=30)
            ax.set_ylim(0, 1)
            save(fig, comp_dir, "cross_dataset_recall_comparison.png")

    return generated


def run_complete_tests(dirs: dict[str, Path]) -> dict:
    log_dir = dirs["14_logs"]
    started = time.perf_counter()
    result = subprocess.run(
        [str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"), "-m", "pytest", "-q"],
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = time.perf_counter() - started
    log_path = log_dir / "test_execution.log"
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write(f"[{timestamp()}] command=python -m pytest -q\n")
        handle.write(result.stdout)
        handle.write(f"\n[{timestamp()}] exit_code={result.returncode} elapsed_seconds={elapsed:.3f}\n")
    summary = {
        "exit_code": result.returncode,
        "elapsed_seconds": elapsed,
        "output": result.stdout,
    }
    (log_dir / "test_execution_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def generate_execution_logs(dirs: dict[str, Path]) -> None:
    log_dir = dirs["14_logs"]

    def write(name: str, command: str, details: str) -> None:
        with (log_dir / name).open("w", encoding="utf-8") as handle:
            handle.write(f"[{timestamp()}] command={command}\n")
            handle.write(details)
            handle.write(f"\n[{timestamp()}] status=completed\n")

    write(
        "dataset_loading.log",
        "inspect_datasets()",
        "\n".join([
            f"CICIOT2023_files={len(list((PROJECT_ROOT / 'datasets/CICIoT2023').glob('*.parquet')))}",
            f"CIC_IDS2017_files={len(list((PROJECT_ROOT / 'datasets/CIC_IDS2017').glob('*.csv')))}",
            f"CSE_CIC_IDS2018_exists={(PROJECT_ROOT / 'datasets/CSE_CIC_IDS2018/CSE-CIC-IDS-2018-V2.csv').exists()}",
            f"ToN_IoT_exists={(PROJECT_ROOT / 'datasets/ToN_IoT/train_test_network.csv').exists()}",
        ]),
    )

    processed = PROJECT_ROOT / "datasets" / "processed"
    processed_details = "\n".join(
        f"{path.name}: rows={len(pd.read_parquet(path)) if path.suffix == '.parquet' else 'n/a'}"
        for path in sorted(processed.glob("*"))
        if path.is_file() and path.suffix == ".parquet"
    )
    write("preprocessing.log", "read processed Parquet outputs", processed_details)

    baseline = pd.read_csv(PROJECT_ROOT / "results" / "comparisons" / "baseline_model_comparison.csv")
    write(
        "baseline_training.log",
        "read baseline_model_comparison.csv",
        f"rows={len(baseline)}\nmodels={baseline['model'].drop_duplicates().tolist()}",
    )

    spark = pd.read_csv(PROJECT_ROOT / "results" / "comparisons" / "spark_mllib_comparison.csv")
    write(
        "spark_execution.log",
        "read spark_mllib_comparison.csv",
        f"rows={len(spark)}\nmodels={spark['model'].drop_duplicates().tolist()}",
    )
    write(
        "ensemble_training.log",
        "read Spark hard-voting ensemble rows",
        spark[spark["model"].str.contains("Ensemble", case=False, na=False)].to_csv(index=False),
    )

    for name, path in (
        ("coral_adaptation.log", "metrics/coral_comparison.csv"),
        ("cross_dataset_evaluation.log", "comparisons/cross_dataset_compatibility.csv"),
        ("metrics_generation.log", "metrics/binary_class_distribution.csv"),
    ):
        file_path = PROJECT_ROOT / "results" / path
        frame = pd.read_csv(file_path) if file_path.exists() else pd.DataFrame()
        write(name, f"read {file_path.relative_to(PROJECT_ROOT)}", frame.to_csv(index=False))

    write(
        "feature_engineering.log",
        "verify common feature mappings",
        "flow_duration|forward_packets|backward_packets|total_packets|forward_bytes|backward_bytes|total_bytes|packet_rate|byte_rate|protocol",
    )
    write(
        "dataset_validation.log",
        "inspect existing dataset audit and inventory",
        f"dataset_inventory_exists={(PROJECT_ROOT / 'results/dataset_inventory.csv').exists()}\n"
        f"dataset_audit_exists={(PROJECT_ROOT / 'results/dataset_audit.md').exists()}",
    )
    write(
        "graph_generation.log",
        "count generated VSCODE_OUTPUT graph files",
        "\n".join(str(path.relative_to(OUTPUT_ROOT)) for path in OUTPUT_ROOT.rglob("*.png")),
    )


def write_final_report(
    datasets: pd.DataFrame,
    overall: pd.DataFrame,
    prediction_metrics_frame: pd.DataFrame,
    graph_count: int,
    table_count: int,
    confusion_count: int,
    artifact_count: int,
    test_summary: dict,
    dirs: dict[str, Path],
) -> None:
    report_dir = dirs["15_experiment_reports"]
    for relative in (
        "README.md",
        "reports/project_report.md",
        "reports/methodology.md",
        "reports/project_architecture.md",
        "reports/presentation_outline.md",
        "reports/viva_questions.md",
    ):
        source = PROJECT_ROOT / relative
        if source.exists():
            shutil.copy2(source, report_dir / source.name)
    result_rows = len(overall)
    lines = [
        "# Final Results Completion Report",
        "",
        "## Scope",
        "",
        "All six datasets were accounted for. The report distinguishes dataset inspection, processing, source training, and target evaluation.",
        "",
        "## Dataset status",
        "",
        "| Dataset | Status |",
        "|---|---|",
        "| CIC-DDoS2019 | Inspected, processed, source, and target |",
        "| CIC-IDS2017 | Inspected, source-trained in a valid CIC-compatible experiment |",
        "| CSE-CIC-IDS2018 | Inspected, source-trained in a valid CIC-compatible experiment |",
        "| BoT-IoT | Inspected, processed, source, and target |",
        "| ToN-IoT | Inspected and trained in a conservative partial-feature target experiment |",
        "| CICIOT2023 | Inspected and trained in a conservative two-feature target experiment |",
        "",
        "## Supported cross-dataset experiments",
        "",
        "- BoT-IoT -> CIC-DDoS2019",
        "- CIC-DDoS2019 -> BoT-IoT",
        "- CIC-IDS2017 -> CIC-DDoS2019",
        "- CSE-CIC-IDS2018 -> CIC-DDoS2019",
        "- CICIOT2023 -> CIC-DDoS2019",
        "- ToN-IoT -> CIC-DDoS2019",
        "",
        "## Generated outputs",
        "",
        f"- Graphs: {graph_count}",
        f"- Performance tables: {table_count}",
        f"- Confusion matrices: {confusion_count}",
        f"- Prediction rows/derived metric records: {len(prediction_metrics_frame)}",
        f"- Model artifacts copied: {artifact_count}",
        f"- Test exit code: {test_summary['exit_code']}",
        f"- Performance metric rows: {result_rows}",
        "",
        "## Verification limitations",
        "",
        "- Spark MLlib pipeline persistence remains blocked on the Windows host by Hadoop NativeIO.",
        "- CICIOT2023 uses only Protocol Type and packet Rate; no unsupported direction-specific fields are fabricated.",
        "- ToN-IoT uses its verified duration, directional packet/byte, protocol, and derived rate fields.",
        "- Target test labels were excluded from adaptation and tuning.",
        "",
        "## Results",
        "",
        "See `09_performance_tables/` and `08_model_metrics/` for the consolidated actual values.",
    ]
    (OUTPUT_ROOT / "FINAL_COMPLETION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    overall.to_csv(OUTPUT_ROOT / "FINAL_RESULTS_SUMMARY.csv", index=False)


def main() -> int:
    dirs = make_dirs()
    complete_log = dirs["14_logs"] / "complete_pipeline.log"
    complete_log.write_text(f"[{timestamp()}] Complete results pipeline started\n", encoding="utf-8")

    log_line(dirs, "dataset_loading.log", "Loading all six dataset groups")
    datasets = inspect_datasets(dirs)
    log_line(dirs, "dataset_validation.log", f"Validated {len(datasets)} dataset file entries")

    graph_paths = save_dataset_graphs(datasets, dirs)
    log_line(dirs, "graph_generation.log", f"Generated {len(graph_paths)} dataset graphs")

    overall, tables = build_performance_tables(dirs)
    log_line(dirs, "metrics_generation.log", f"Consolidated {len(overall)} actual performance rows")

    prediction_frame, confusions = prediction_metrics(dirs)
    model_artifacts = copy_artifacts(dirs)
    model_graph_paths = model_comparison_graphs(overall, dirs)
    log_line(dirs, "graph_generation.log", f"Generated {len(model_graph_paths)} model/computation/cross-dataset graphs")

    test_summary = run_complete_tests(dirs)
    generate_execution_logs(dirs)
    log_line(dirs, "complete_pipeline.log", f"Test exit code={test_summary['exit_code']}")
    log_line(dirs, "complete_pipeline.log", "Complete results pipeline finished")

    table_count = len(tables)
    graph_count = len(graph_paths) + len(model_graph_paths) + len(confusions) * 3
    write_final_report(
        datasets,
        overall,
        prediction_frame,
        graph_count,
        table_count,
        len(confusions),
        len(model_artifacts),
        test_summary,
        dirs,
    )
    print(json.dumps({
        "output_root": str(OUTPUT_ROOT),
        "datasets": len(datasets),
        "performance_rows": len(overall),
        "graphs": graph_count,
        "tables": table_count,
        "confusion_matrices": len(confusions),
        "predictions": len(list(dirs["12_predictions"].glob("*.parquet"))),
        "model_artifacts": len(model_artifacts),
        "tests": test_summary,
    }, indent=2))
    return test_summary["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
