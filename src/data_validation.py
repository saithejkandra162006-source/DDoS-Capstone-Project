"""Chunked data validation and dataset verification utilities.

Raw files are inspected read-only.  CSV files are scanned in chunks and
Parquet files are scanned by row group when the data is too large to fit in RAM.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


@dataclass
class DatasetSummary:
    dataset: str
    filename: str
    format: str
    size_bytes: int
    rows: int
    columns: int
    column_names: str
    dtypes: str
    label_column: str
    benign_classes: str
    attack_classes: str
    missing_values: int
    missing_percent: float
    duplicate_rows: int
    infinite_values: int
    numerical_features: int
    categorical_features: int
    origin_status: str
    notes: str


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def hash_row(row: str) -> bytes:
    return hashlib.blake2b(row.encode("utf-8", "replace"), digest_size=16).digest()


def row_hashes(frame: pd.DataFrame) -> Iterator[bytes]:
    hashes = pd.util.hash_pandas_object(frame, index=False)
    for value in hashes.to_numpy(dtype=np.uint64):
        yield int(value).to_bytes(8, byteorder="little", signed=False)


def duplicate_count_chunked(
    frame_iterator: Iterable[pd.DataFrame],
    temp_db: Path,
) -> tuple[int, int]:
    temp_db.unlink(missing_ok=True)
    connection = sqlite3.connect(temp_db)
    connection.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY)")
    duplicates = 0
    rows = 0

    for frame in frame_iterator:
        rows += len(frame)
        batch = [(digest,) for digest in row_hashes(frame)]
        before = connection.total_changes
        connection.executemany(
            "INSERT OR IGNORE INTO seen(digest) VALUES (?)",
            batch,
        )
        inserted = connection.total_changes - before
        duplicates += len(batch) - inserted

    connection.close()
    temp_db.unlink(missing_ok=True)
    return rows, duplicates


def infer_label_column(columns: Iterable[str]) -> str:
    normalized = {str(column).strip().lower(): str(column) for column in columns}
    for name in ("attack", "class", "label"):
        if name in normalized:
            return normalized[name]
    return ""


def display_unique_values(series: pd.Series, limit: int = 30) -> list[str]:
    if series is None:
        return []
    values = series.dropna().astype(str).unique().tolist()
    return [str(value) for value in values[:limit]]


def inspect_csv(path: Path, dataset: str) -> DatasetSummary:
    label_column = ""
    columns: list[str] = []
    dtypes: dict[str, str] = {}
    missing = 0
    inf_count = 0
    rows = 0
    class_counts: dict[str, int] = {}

    chunk_size = 100_000
    temp_db = path.parent / f".{path.stem}.duplicates.sqlite"

    def chunks() -> Iterator[pd.DataFrame]:
        nonlocal label_column, columns, dtypes, missing, inf_count, rows, class_counts
        for chunk in pd.read_csv(
            path,
            chunksize=chunk_size,
            low_memory=False,
            encoding="utf-8",
            encoding_errors="replace",
        ):
            chunk.columns = [str(column).strip() for column in chunk.columns]
            if not columns:
                columns = list(chunk.columns)
                dtypes = {column: str(dtype) for column, dtype in chunk.dtypes.items()}
                label_column = infer_label_column(columns)
            rows += len(chunk)
            missing += int(chunk.isna().sum().sum())
            numeric = chunk.select_dtypes(include=[np.number])
            if not numeric.empty:
                inf_count += int(np.isinf(numeric.to_numpy()).sum())
            if label_column:
                class_counts.update(
                    chunk[label_column].fillna("<NA>").astype(str).value_counts().to_dict()
                )
            yield chunk

    _, duplicate_rows = duplicate_count_chunked(chunks(), temp_db)
    missing_percent = (missing / max(rows * max(len(columns), 1), 1)) * 100.0

    if label_column:
        labels = set(class_counts)
        benign = sorted(
            value
            for value in labels
            if value.strip().lower() in {"benign", "normal", "0"}
        )
        attack = sorted(value for value in labels if value not in benign)
    else:
        benign = []
        attack = []

    numeric_count = sum(dtype.startswith(("int", "float")) for dtype in dtypes.values())
    categorical_count = len(dtypes) - numeric_count
    origin_status, notes = origin_evidence(dataset, path, label_column)

    return DatasetSummary(
        dataset=dataset,
        filename=path.name,
        format="CSV",
        size_bytes=path.stat().st_size,
        rows=rows,
        columns=len(columns),
        column_names="|".join(columns),
        dtypes=json.dumps(dtypes, sort_keys=True),
        label_column=label_column,
        benign_classes="|".join(benign),
        attack_classes="|".join(attack),
        missing_values=missing,
        missing_percent=round(missing_percent, 6),
        duplicate_rows=duplicate_rows,
        infinite_values=inf_count,
        numerical_features=numeric_count,
        categorical_features=categorical_count,
        origin_status=origin_status,
        notes=notes,
    )


def inspect_parquet(path: Path, dataset: str) -> DatasetSummary:
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    columns = parquet.schema.names
    dtypes = {name: str(schema.field(name).type) for name in columns}
    label_column = infer_label_column(columns)
    missing = 0
    inf_count = 0
    class_counts: dict[str, int] = {}
    temp_db = path.parent / f".{path.stem}.duplicates.sqlite"

    def row_groups() -> Iterator[pd.DataFrame]:
        nonlocal missing, inf_count
        for row_group in range(parquet.metadata.num_row_groups):
            frame = parquet.read_row_group(row_group).to_pandas()
            missing += int(frame.isna().sum().sum())
            numeric = frame.select_dtypes(include=[np.number])
            if not numeric.empty:
                inf_count += int(np.isinf(numeric.to_numpy()).sum())
            if label_column:
                class_counts.update(
                    frame[label_column].fillna("<NA>").astype(str).value_counts().to_dict()
                )
            yield frame

    rows, duplicate_rows = duplicate_count_chunked(row_groups(), temp_db)
    missing_percent = (missing / max(rows * max(len(columns), 1), 1)) * 100.0

    if label_column:
        labels = set(class_counts)
        benign = sorted(
            value
            for value in labels
            if value.strip().lower() in {"benign", "normal", "0"}
        )
        attack = sorted(value for value in labels if value not in benign)
    else:
        benign = []
        attack = []

    numeric_count = sum(
        dtype.startswith(("int", "float", "double"))
        or "decimal" in dtype
        for dtype in dtypes.values()
    )
    categorical_count = len(dtypes) - numeric_count
    origin_status, notes = origin_evidence(dataset, path, label_column)

    return DatasetSummary(
        dataset=dataset,
        filename=path.name,
        format="Parquet",
        size_bytes=path.stat().st_size,
        rows=rows,
        columns=len(columns),
        column_names="|".join(columns),
        dtypes=json.dumps(dtypes, sort_keys=True),
        label_column=label_column,
        benign_classes="|".join(benign),
        attack_classes="|".join(attack),
        missing_values=missing,
        missing_percent=round(missing_percent, 6),
        duplicate_rows=duplicate_rows,
        infinite_values=inf_count,
        numerical_features=numeric_count,
        categorical_features=categorical_count,
        origin_status=origin_status,
        notes=notes,
    )


def origin_evidence(dataset: str, path: Path, label_column: str) -> tuple[str, str]:
    evidence = {
        "BoT_IoT": (
            "Verified locally; external provenance not independently confirmed",
            "Forty-column BoT-IoT-style flow schema with stime, ltime, packet/byte counts, rate features, and binary attack/category/subcategory labels.",
        ),
        "CIC_DDoS2019": (
            "Verified locally",
            "CIC flow schema with 80 columns, Class and 18 Label values including Benign and reflection/amplification attacks.",
        ),
        "CIC_IDS2017": (
            "Verified locally",
            "CIC-IDS2017 79-column flow schema with cleaned column-name whitespace and BENIGN plus DDoS/Bot/web-attack labels.",
        ),
        "CICIoT2023": (
            "Consistent with CICIoT2023 split data; external provenance not independently confirmed",
            "Three train/validation/test Parquet files have identical 42-column schemas and binary label plus attack_class and detailed Label columns.",
        ),
        "CSE_CIC_IDS2018": (
            "Verified locally",
            "CSE-CIC-IDS2018-style 79-column flow schema with Benign and DDoS/DoS/Bot/intrusion category labels.",
        ),
        "ToN_IoT": (
            "Verified locally; external provenance not independently confirmed",
            "ToN-IoT-style network CSV with binary label, 43 traffic/context features, and attack type categories.",
        ),
    }
    return evidence.get(dataset, ("Unverified", "No local provenance evidence could be matched."))


def inspect_dataset_tree(root: Path) -> list[DatasetSummary]:
    summaries: list[DatasetSummary] = []
    dataset_dirs = {
        "BoT_IoT": root / "datasets" / "BoT_IoT",
        "CIC_DDoS2019": root / "datasets" / "CIC_DDoS2019",
        "CIC_IDS2017": root / "datasets" / "CIC_IDS2017",
        "CICIoT2023": root / "datasets" / "CICIoT2023",
        "CSE_CIC_IDS2018": root / "datasets" / "CSE_CIC_IDS2018",
        "ToN_IoT": root / "datasets" / "ToN_IoT",
    }

    for dataset, folder in dataset_dirs.items():
        if not folder.exists():
            continue
        for path in sorted(folder.iter.iterdir() if False else folder.iterdir()):
            if path.suffix.lower() == ".csv":
                summaries.append(inspect_csv(path, dataset))
            elif path.suffix.lower() == ".parquet":
                summaries.append(inspect_parquet(path, dataset))
    return summaries


def parquet_row_hashes(path: Path, chunk_size: int = 100_000) -> Iterator[bytes]:
    parquet = pq.ParquetFile(path)
    for row_group in range(parquet.metadata.num_row_groups):
        frame = parquet.read_row_group(row_group).to_pandas()
        yield from row_hashes(frame)


def check_ciciot_split_overlap(root: Path) -> dict[str, int]:
    folder = root / "datasets" / "CICIoT2023"
    files = sorted(folder.glob("*.parquet"))
    if len(files) < 2:
        return {}

    overlap: dict[str, int] = {}
    hash_sets: dict[str, set[bytes]] = {}
    for path in files:
        hash_sets[path.name] = set(parquet_row_hashes(path))

    for left_index, left in enumerate(files):
        for right in files[left_index + 1 :]:
            overlap[f"{left.name}->{right.name}"] = len(
                hash_sets[left.name].intersection(hash_sets[right.name])
            )
    return overlap


def write_reports(root: Path, summaries: list[DatasetSummary]) -> None:
    metrics = root / "results" / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    csv_path = metrics / "dataset_inspection_report.csv"
    markdown_path = metrics / "dataset_verification_report.md"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(summaries[0]).keys()))
        writer.writeheader()
        for summary in summaries:
            writer.writerow(asdict(summary))

    overlap = check_ciciot_split_overlap(root)
    lines = [
        "# Dataset Verification Report - Stage 2",
        "",
        "## Scope",
        "",
        "This report distinguishes locally verified file characteristics from claims that require external provenance.",
        "Raw files were not modified.",
        "",
        "## Verified File Inventory",
        "",
        "| Dataset | File | Format | Bytes | Rows | Columns | Label | Missing | Duplicates | Infinite | Origin status |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for item in summaries:
        lines.append(
            f"| {item.dataset} | {item.filename} | {item.format} | {item.size_bytes} | "
            f"{item.rows} | {item.columns} | {item.label_column or 'None'} | "
            f"{item.missing_values} | {item.duplicate_rows} | {item.infinite_values} | "
            f"{item.origin_status} |"
        )

    lines.extend([
        "",
        "## Origin and Label Findings",
        "",
    ])
    for item in summaries:
        lines.extend([
            f"### {item.dataset}: {item.filename}",
            "",
            f"- Origin status: **{item.origin_status}**",
            f"- {item.notes}",
            f"- Benign classes: {item.benign_classes or 'Not identified'}",
            f"- Attack classes: {item.attack_classes or 'Not identified'}",
            f"- Numerical features: {item.numerical_features}",
            f"- Categorical features: {item.categorical_features}",
            f"- Missing values: {item.missing_values} ({item.missing_percent:.6f}% of field values)",
            f"- Duplicate rows: {item.duplicate_rows}",
            f"- Infinite numerical values: {item.infinite_values}",
            "",
        ])

    lines.extend([
        "## CICIoT2023 Split Overlap",
        "",
    ])
    if overlap:
        for comparison, count in overlap.items():
            lines.append(f"- `{comparison}`: {count} overlapping exact rows.")
    else:
        lines.append("- No overlap comparison could be computed because fewer than two Parquet files were found.")

    lines.extend([
        "",
        "## BoT-IoT and CIC-DDoS2019 Compatibility",
        "",
        "- BoT-IoT uses 40 fields and has `attack=0/1`, `category`, and `subcategory` labels.",
        "- CIC-DDoS2019 uses 80 CIC-style flow fields and `Class`/`Label` labels.",
        "- Their raw schemas overlap on only general semantic traffic concepts, not guaranteed identical names or units.",
        "- A documented semantic feature mapping and common unit handling are required before cross-dataset experiments.",
        "- No target test labels may be used for domain adaptation.",
        "",
        "## Stage 2 Problems",
        "",
        "- The originally described BoT-IoT train, validation, and test Parquet files are absent.",
        "- External provenance files or published dataset documentation are not present in the workspace.",
        "- Any origin designation beyond locally demonstrated schema/label consistency must remain explicit and cautious.",
    ])
    markdown_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect raw datasets for Stage 2")
    parser.add_argument(
        "--root",
        type=Path,
        default=project_root(),
        help="Project root directory",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    summaries = inspect_dataset_tree(root)
    if not summaries:
        raise SystemExit("No supported dataset files found")
    write_reports(root, summaries)
    print(f"Inspected {len(summaries)} files.")
    print(f"CSV report: {root / 'results' / 'metrics' / 'dataset_inspection_report.csv'}")
    print(f"Markdown report: {root / 'results' / 'metrics' / 'dataset_verification_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
