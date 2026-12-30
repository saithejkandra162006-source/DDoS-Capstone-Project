"""Memory-bounded exploratory analysis for the raw datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns

from .preprocessing import deterministic_row_sample


RANDOM_SEED = 42
SAMPLE_SIZE = 100_000


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def csv_chunks(path: Path, chunk_size: int = 100_000) -> Iterator[pd.DataFrame]:
    yield from pd.read_csv(
        path,
        chunksize=chunk_size,
        low_memory=False,
        encoding="utf-8",
        encoding_errors="replace",
    )


def read_parquet_sample(path: Path, size: int = SAMPLE_SIZE) -> pd.DataFrame:
    parquet = pq.ParquetFile(path)
    return deterministic_row_sample(
        (batch.to_pandas() for batch in parquet.iter_batches(batch_size=100_000)),
        size,
        RANDOM_SEED,
    )


def csv_label_and_counts(path: Path) -> tuple[str, dict[str, int]]:
    label_column = ""
    counts: dict[str, int] = {}
    for chunk in csv_chunks(path):
        chunk.columns = [str(column).strip() for column in chunk.columns]
        if not label_column:
            normalized = {str(column).strip().lower(): str(column) for column in chunk.columns}
            for name in ("attack", "class", "label"):
                if name in normalized:
                    label_column = normalized[name]
                    break
        if label_column:
            values = chunk[label_column].fillna("<NA>").astype(str).value_counts().to_dict()
            for key, value in values.items():
                counts[str(key)] = counts.get(str(key), 0) + int(value)
    return label_column, counts


def parquet_label_and_counts(path: Path) -> tuple[str, dict[str, int]]:
    parquet = pq.ParquetFile(path)
    normalized = {str(column).strip().lower(): str(column) for column in parquet.schema.names}
    label_column = ""
    for name in ("attack", "class", "label"):
        if name in normalized:
            label_column = normalized[name]
            break

    counts: dict[str, int] = {}
    if not label_column:
        return label_column, counts
    for row_group in range(parquet.metadata.num_row_groups):
        frame = parquet.read_row_group(row_group, columns=[label_column]).to_pandas()
        values = frame[label_column].fillna("<NA>").astype(str).value_counts().to_dict()
        for key, value in values.items():
            counts[str(key)] = counts.get(str(key), 0) + int(value)
    return label_column, counts


def normalize_binary_counts(counts: dict[str, int], label_column: str) -> dict[str, int]:
    result = {"Benign": 0, "Attack": 0}
    for label, count in counts.items():
        lowered = str(label).strip().lower()
        if lowered in {"benign", "normal", "0"}:
            result["Benign"] += count
        else:
            result["Attack"] += count
    return result


def inspect_source(root: Path) -> tuple[list[dict], dict[str, tuple[pd.DataFrame, str]], dict[str, dict]]:
    dimensions = []
    samples: dict[str, tuple[pd.DataFrame, str]] = {}
    distributions: dict[str, dict] = {}

    configs = {
        "BoT-IoT": root / "datasets" / "BoT_IoT" / "balanced_dataset.parquet",
        "CIC-DDoS2019": root / "datasets" / "CIC_DDoS2019" / "cicddos2019_dataset.csv",
        "CIC-IDS2017": root / "datasets" / "CIC_IDS2017",
        "CICIoT2023": root / "datasets" / "CICIoT2023",
        "CSE-CIC-IDS2018": root / "datasets" / "CSE_CIC_IDS2018" / "CSE-CIC-IDS-2018-V2.csv",
        "ToN-IoT": root / "datasets" / "ToN_IoT" / "train_test_network.csv",
    }

    for dataset, config in configs.items():
        if dataset in {"CIC-IDS2017", "CICIoT2023"}:
            paths = sorted(config.glob("*"))
        else:
            paths = [config] if config.exists() else []

        combined_label_counts: dict[str, int] = {}
        combined_rows = 0
        combined_columns: set[str] = set()

        for path in paths:
            if not path.is_file() or path.suffix.lower() not in {".csv", ".parquet"}:
                continue
            if path.suffix.lower() == ".csv":
                label, counts = csv_label_and_counts(path)
                row_count = sum(counts.values())
                dimensions.append({
                    "dataset": dataset,
                    "file": path.name,
                    "rows": row_count,
                    "columns": len(pd.read_csv(path, nrows=1, low_memory=False).columns),
                })
                first_chunk = next(csv_chunks(path, 50_000), pd.DataFrame())
                first_chunk.columns = [str(column).strip() for column in first_chunk.columns]
                combined_columns.update(first_chunk.columns)
            else:
                label, counts = parquet_label_and_counts(path)
                parquet = pq.ParquetFile(path)
                row_count = parquet.metadata.num_rows
                dimensions.append({
                    "dataset": dataset,
                    "file": path.name,
                    "rows": row_count,
                    "columns": len(parquet.schema.names),
                })
                combined_columns.update(parquet.schema.names)

            for key, value in counts.items():
                combined_label_counts[key] = combined_label_counts.get(key, 0) + int(value)
            combined_rows += row_count

        binary = normalize_binary_counts(combined_label_counts, label)
        distributions[dataset] = {
            "label_column": label,
            "raw_label_counts": combined_label_counts,
            "binary_counts": binary,
            "rows": combined_rows,
            "columns": len(combined_columns),
        }
        if paths:
            def sample_frames():
                for path in paths:
                    if path.suffix.lower() == ".csv":
                        for chunk in csv_chunks(path):
                            chunk.columns = [str(column).strip() for column in chunk.columns]
                            yield chunk
                    elif path.suffix.lower() == ".parquet":
                        parquet = pq.ParquetFile(path)
                        for batch in parquet.iter_batches(batch_size=100_000):
                            yield batch.to_pandas()

            sample = deterministic_row_sample(sample_frames(), SAMPLE_SIZE, RANDOM_SEED)
            if not sample.empty:
                samples[dataset] = (sample, label)

    return dimensions, samples, distributions


def save_dataset_comparison(root: Path, dimensions: list[dict], distributions: dict[str, dict]) -> None:
    figures = root / "results" / "figures"
    metrics = root / "results" / "metrics"
    figures.mkdir(parents=True, exist_ok=True)
    metrics.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(dimensions).to_csv(metrics / "dataset_dimensions.csv", index=False)
    pd.DataFrame([
        {
            "dataset": dataset,
            "label_column": values["label_column"],
            "benign": values["binary_counts"]["Benign"],
            "attack": values["binary_counts"]["Attack"],
            "rows": values["rows"],
            "columns": values["columns"],
        }
        for dataset, values in distributions.items()
    ]).to_csv(metrics / "binary_class_distribution.csv", index=False)

    sns.set_theme(style="whitegrid")

    dimension_frame = pd.DataFrame(dimensions)
    grouped = dimension_frame.groupby("dataset", as_index=False)["rows"].sum()
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=grouped, x="dataset", y="rows", ax=ax, hue="dataset", legend=False)
    ax.set_title("Dataset Dimensions Comparison")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Number of Rows")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(figures / "dataset_dimensions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    class_frame = pd.DataFrame([
        {"dataset": dataset, "Class": "Benign", "Rows": values["binary_counts"]["Benign"]}
        for dataset, values in distributions.items()
    ] + [
        {"dataset": dataset, "Class": "Attack", "Rows": values["binary_counts"]["Attack"]}
        for dataset, values in distributions.items()
    ])
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(data=class_frame, x="dataset", y="Rows", hue="Class", ax=ax)
    ax.set_title("Benign versus Attack Distribution")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Number of Records")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(figures / "binary_class_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return


def save_feature_eda(root: Path, samples: dict[str, tuple[pd.DataFrame, str]]) -> None:
    figures = root / "results" / "figures"
    metrics = root / "results" / "metrics"

    rows = []
    for dataset, (frame, label_column) in samples.items():
        numeric = frame.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
        numeric = numeric.drop(columns=[column for column in numeric.columns if "unnamed" in column.lower()], errors="ignore")
        missing = frame.isna().sum()
        if missing.sum() > 0:
            rows.extend(
                {"dataset": dataset, "feature": str(column), "missing_values": int(value)}
                for column, value in missing.items()
                if value > 0
            )

        if numeric.shape[1] == 0:
            continue
        numeric_for_corr = numeric.iloc[:, :15].copy()
        corr = numeric_for_corr.corr()
        fig, ax = plt.subplots(figsize=(12, 9))
        sns.heatmap(corr, cmap="RdBu_r", center=0, annot=False, ax=ax)
        ax.set_title(f"{dataset}: Numerical Feature Correlation")
        fig.tight_layout()
        fig.savefig(figures / f"{dataset.lower().replace('-', '_').replace(' ', '_')}_correlation.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        candidates = numeric.iloc[:, :6].columns
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), squeeze=False)
        for axis, column in zip(axes.ravel(), candidates):
            values = numeric[column].dropna()
            if values.empty:
                axis.set_visible(False)
                continue
            axis.hist(values.clip(lower=values.quantile(0.01), upper=values.quantile(0.99)), bins=50, color="#4C78A8")
            axis.set_title(str(column))
            axis.set_xlabel("Feature value")
            axis.set_ylabel("Count")
        fig.suptitle(f"{dataset}: Numerical Feature Distribution (1st-99th Percentile)")
        fig.tight_layout()
        fig.savefig(figures / f"{dataset.lower().replace('-', '_').replace(' ', '_')}_distributions.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        outlier_rows = []
        for column in numeric.columns[:30]:
            values = numeric[column].dropna()
            if values.empty:
                continue
            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            count = int(((values < lower) | (values > upper)).sum())
            outlier_rows.append({
                "dataset": dataset,
                "feature": str(column),
                "outlier_count": count,
                "outlier_percent": round(count / max(len(values), 1) * 100, 4),
            })
        if outlier_rows:
            pd.DataFrame(outlier_rows).to_csv(
                metrics / f"{dataset.lower().replace('-', '_').replace(' ', '_')}_outliers.csv",
                index=False,
            )

    pd.DataFrame(rows, columns=["dataset", "feature", "missing_values"]).to_csv(
        metrics / "eda_missing_values_sample.csv",
        index=False,
    )


def write_report(root: Path, dimensions: list[dict], distributions: dict[str, dict]) -> None:
    report = root / "reports" / "eda_stage3.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Stage 3 - Exploratory Data Analysis",
        "",
        "## Scope",
        "",
        "EDA was performed with a 100,000-record sample per dataset for distributions and correlations.",
        "Class counts were calculated from complete file scans where practical.  All figures were exported at 300 DPI.",
        "",
        "## Dataset Dimensions and Binary Class Distribution",
        "",
        "| Dataset | Rows | Columns | Benign | Attack |",
        "|---|---:|---:|---:|---:|",
    ]
    for dataset, values in distributions.items():
        lines.append(
            f"| {dataset} | {values['rows']} | {values['columns']} | "
            f"{values['binary_counts']['Benign']} | {values['binary_counts']['Attack']} |"
        )
    lines.extend([
        "",
        "## Generated Figures",
        "",
        "- `dataset_dimensions.png`: dataset row-count comparison.",
        "- `binary_class_distribution.png`: benign versus attack record counts.",
        "- Dataset-specific `_correlation.png`: numerical correlation matrices.",
        "- Dataset-specific `_distributions.png`: numerical feature distributions.",
        "",
        "## Interpretation and Limitations",
        "",
        "- Raw Benign/Normal/0 labels were grouped as benign; all other labels were grouped as attacks.",
        "- DDoS and non-DDoS attack categories remain available in raw label counts for multiclass analysis.",
        "- Correlation matrices use at most the first 15 numerical fields in each sample.",
        "- Feature distributions use the 1st-99th percentile range to improve readability.",
        "- The correlation and distribution views are descriptive, not proof of predictive causation.",
        "- CICIoT2023 split overlap must be removed or managed before future in-dataset model validation.",
    ])
    report.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 3 exploratory analysis")
    parser.add_argument("--root", type=Path, default=project_root())
    args = parser.parse_args()
    root = args.root.resolve()

    dimensions, samples, distributions = inspect_source(root)
    save_dataset_comparison(root, dimensions, distributions)
    save_feature_eda(root, samples)
    write_report(root, dimensions, distributions)

    print(f"Generated EDA for {len(samples)} dataset groups.")
    print(f"Figures: {root / 'results' / 'figures'}")
    print(f"Metrics: {root / 'results' / 'metrics'}")
    print(f"Report: {root / 'reports' / 'eda_stage3.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
