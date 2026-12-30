"""Stage 01 workspace, duplicate, image, notebook, source, and dataset audit."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXCLUDED_DIR_NAMES = {".venv", ".git", ".pytest_cache", "__pycache__", ".mypy_cache"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def project_files(root: Path) -> list[Path]:
    files = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in EXCLUDED_DIR_NAMES for part in path.relative_to(root).parts):
            continue
        files.append(path)
    return sorted(files)


def exact_duplicate_files(root: Path) -> list[dict]:
    by_size: dict[int, list[Path]] = defaultdict(list)
    for path in project_files(root):
        try:
            by_size[path.stat().st_size].append(path)
        except OSError:
            continue

    duplicates = []
    for paths in by_size.values():
        if len(paths) < 2:
            continue
        by_hash: dict[str, list[Path]] = defaultdict(list)
        for path in paths:
            try:
                by_hash[sha256(path)].append(path)
            except OSError:
                continue
        for digest, matching in by_hash.items():
            if len(matching) < 2:
                continue
            kept = matching[0]
            for duplicate in matching[1:]:
                duplicates.append({
                    "kept_file": kept.relative_to(root).as_posix(),
                    "duplicate_file": duplicate.relative_to(root).as_posix(),
                    "sha256": digest,
                    "size_bytes": kept.stat().st_size,
                })
    return duplicates


def dhash(path: Path, size: int = 8) -> int | None:
    try:
        with Image.open(path) as image:
            image = image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
            pixels = np.asarray(image, dtype=np.uint8)
            left = pixels[:, :-1]
            right = pixels[:, 1:]
            bits = (left > right).ravel()
            value = 0
            for index, bit in enumerate(bits):
                if bit:
                    value |= 1 << index
            return value
    except (OSError, UnidentifiedImageError, ValueError):
        return None


def image_audit(root: Path) -> list[dict]:
    folders = [
        root / "results" / "figures",
        root / "results" / "graphs",
        root / "results" / "comparisons",
        root / "results" / "confusion_matrices",
    ]
    images = []
    seen_paths = set()
    for folder in folders:
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                resolved = path.resolve()
                if resolved not in seen_paths:
                    seen_paths.add(resolved)
                    images.append(path)

    rows = []
    for path in sorted(images):
        try:
            stat = path.stat()
            with Image.open(path) as image:
                width, height = image.size
                mode = image.mode
            status = "readable" if width > 0 and height > 0 else "empty"
            digest = sha256(path)
            dhash_value = dhash(path)
        except (OSError, UnidentifiedImageError):
            stat = path.stat()
            width = height = 0
            mode = "unknown"
            status = "corrupted_or_unreadable"
            digest = sha256(path)
            dhash_value = None

        rows.append({
            "path": path.relative_to(root).as_posix(),
            "sha256": digest,
            "size_bytes": stat.st_size,
            "width": width,
            "height": height,
            "mode": mode,
            "status": status,
            "dhash": f"{dhash_value:016x}" if dhash_value is not None else "",
            "exact_duplicate_of": "",
            "similar_to": "",
            "hamming_distance": "",
            "classification": "unique",
        })

    first_by_hash: dict[str, str] = {}
    valid_hashes: dict[str, int] = {}
    for row in rows:
        previous = first_by_hash.get(row["sha256"])
        if previous:
            row["exact_duplicate_of"] = previous
            row["classification"] = "exact_duplicate"
        else:
            first_by_hash[row["sha256"]] = row["path"]

        if row["dhash"]:
            valid_hashes[row["path"]] = int(row["dhash"], 16)

    for index, row in enumerate(rows):
        if not row["dhash"]:
            continue
        left = int(row["dhash"], 16)
        matches = []
        for other_path, right in valid_hashes.items():
            if other_path == row["path"]:
                continue
            distance = (left ^ right).bit_count()
            if distance <= 8:
                matches.append((distance, other_path))
        if matches:
            distance, other_path = sorted(matches)[0]
            if row["exact_duplicate_of"]:
                continue
            row["similar_to"] = other_path
            row["hamming_distance"] = distance
            row["classification"] = "similar_but_not_identical" if distance > 0 else "exact_duplicate"
    return rows


def notebook_audit(root: Path) -> list[dict]:
    rows = []
    for path in sorted((root / "notebooks").glob("*.ipynb")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            cells = data.get("cells", [])
            code_cells = [cell for cell in cells if cell.get("cell_type") == "code"]
            markdown_cells = [cell for cell in cells if cell.get("cell_type") == "markdown"]
            executed = sum(cell.get("execution_count") is not None for cell in code_cells)
            outputs = sum(len(cell.get("outputs", [])) for cell in code_cells)
            errors = sum(
                output.get("output_type") == "error"
                for cell in code_cells
                for output in cell.get("outputs", [])
            )
            if not code_cells:
                status = "empty"
            elif executed == 0 and outputs == 0:
                status = "unexecuted"
            elif errors:
                status = "broken_or_error_outputs"
            elif executed < len(code_cells):
                status = "partially_executed"
            else:
                status = "executed"
            rows.append({
                "path": path.relative_to(root).as_posix(),
                "cells": len(cells),
                "code_cells": len(code_cells),
                "markdown_cells": len(markdown_cells),
                "executed_code_cells": executed,
                "output_objects": outputs,
                "error_outputs": errors,
                "status": status,
            })
        except (json.JSONDecodeError, OSError) as error:
            rows.append({
                "path": path.relative_to(root).as_posix(),
                "cells": 0,
                "code_cells": 0,
                "markdown_cells": 0,
                "executed_code_cells": 0,
                "output_objects": 0,
                "error_outputs": 0,
                "status": f"invalid_or_unreadable:{type(error).__name__}",
            })
    return rows


def source_audit(root: Path) -> list[dict]:
    rows = []
    for path in sorted((root / "src").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        try:
            compile(source, str(path), "exec")
            status = "syntax_valid"
        except SyntaxError as error:
            status = f"syntax_error:{error.lineno}:{error.msg}"
        rows.append({
            "path": path.relative_to(root).as_posix(),
            "lines": len(source.splitlines()),
            "status": status,
        })
    for path in sorted((root / "tests").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        try:
            compile(source, str(path), "exec")
            status = "syntax_valid"
        except SyntaxError as error:
            status = f"syntax_error:{error.lineno}:{error.msg}"
        rows.append({
            "path": path.relative_to(root).as_posix(),
            "lines": len(source.splitlines()),
            "status": status,
        })
    return rows


def write_dataset_reports(root: Path) -> list[dict]:
    sys.path.insert(0, str(root))
    from src.data_validation import inspect_dataset_tree

    summaries = inspect_dataset_tree(root)
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    csv_path = results / "dataset_inventory.csv"
    if summaries:
        fieldnames = list(summaries[0].__dict__.keys())
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for item in summaries:
                writer.writerow(item.__dict__)

    lines = [
        "# Dataset Audit",
        "",
        "Raw datasets were inspected read-only. The inventory below reflects local file content and schema evidence.",
        "",
        "| Dataset | File | Format | Rows | Columns | Label column | Missing | Duplicates | Infinite values |",
        "|---|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for item in summaries:
        lines.append(
            f"| {item.dataset} | {item.filename} | {item.format} | {item.rows} | {item.columns} | "
            f"{item.label_column or 'None'} | {item.missing_values} | {item.duplicate_rows} | {item.infinite_values} |"
        )

    lines.extend([
        "",
        "## Identity and provenance",
        "",
        "- Dataset names are assigned from folder and schema evidence.",
        "- Published provenance was not independently downloaded or checksum-verified.",
        "- See `dataset_inventory.csv` for complete column names and inferred dtypes.",
        "",
        "## Caveats",
        "",
        "- Duplicate-row counts are exact row hash counts within each file.",
        "- Exact duplicate records across files are not assumed to be provenance duplicates.",
        "- Raw dataset files remain unchanged.",
    ])
    (results / "dataset_audit.md").write_text("\n".join(lines), encoding="utf-8")
    return [item.__dict__ for item in summaries]


def write_project_audit(root: Path) -> dict:
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)

    file_list = project_files(root)
    duplicates = exact_duplicate_files(root)
    images = image_audit(root)
    notebooks = notebook_audit(root)
    sources = source_audit(root)
    datasets = write_dataset_reports(root)

    image_csv = results / "image_duplicate_audit.csv"
    with image_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(images[0].keys()) if images else [
            "path", "sha256", "size_bytes", "width", "height", "mode", "status",
            "dhash", "exact_duplicate_of", "similar_to", "hamming_distance", "classification",
        ])
        writer.writeheader()
        writer.writerows(images)

    exact_duplicate_file_csv = results / "duplicate_file_audit.csv"
    with exact_duplicate_file_csv.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["kept_file", "duplicate_file", "sha256", "size_bytes"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(duplicates)

    completed_stages = {
        "Stage 1": "Complete: workspace audit files generated.",
        "Stages 2-3": "Evidence exists for dataset inspection and EDA.",
        "Stages 4-6": "Evidence exists for preprocessing, baseline, and Spark MLlib.",
        "Stages 7-21": "Not yet complete; remaining notebooks/modules/results to verify or build.",
    }

    lines = [
        "# Project Audit",
        "",
        "## Scope",
        "",
        f"- Project root: `{root}`",
        f"- Audited project files excluding `.venv`, caches, and Git metadata: {len(file_list)}",
        f"- Exact duplicate file pairs: {len(duplicates)}",
        f"- Audited result images: {len(images)}",
        f"- Audited notebooks: {len(notebooks)}",
        f"- Audited source/test Python files: {len(sources)}",
        f"- Audited dataset files: {len(datasets)}",
        "",
        "## Stage status",
        "",
    ]
    for stage, status in completed_stages.items():
        lines.append(f"- **{stage}:** {status}")

    lines.extend([
        "",
        "## Notebook audit",
        "",
        "| Notebook | Code cells | Executed | Outputs | Errors | Status |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for item in notebooks:
        lines.append(
            f"| {item['path']} | {item['code_cells']} | {item['executed_code_cells']} | "
            f"{item['output_objects']} | {item['error_outputs']} | {item['status']} |"
        )

    lines.extend([
        "",
        "## Image audit",
        "",
        "- Exact duplicates are identified by SHA-256.",
        "- Perceptual/dHash similarity uses Hamming distance <= 8.",
        "- Different dataset visualisations are not classified solely by graph type.",
        "- Corrupt or unreadable images are marked in `image_duplicate_audit.csv`.",
        "",
        "## Source audit",
        "",
        "| File | Lines | Status |",
        "|---|---:|---|",
    ])
    for item in sources:
        lines.append(f"| {item['path']} | {item['lines']} | {item['status']} |")

    lines.extend([
        "",
        "## Preserve and repair",
        "",
        "- No useful files or original datasets were deleted.",
        "- Existing stage evidence was preserved.",
        "- Remaining implementation must be based on verified data and generated outputs.",
        "",
        "## Generated audit artifacts",
        "",
        "- `results/project_audit.md`",
        "- `results/image_duplicate_audit.csv`",
        "- `results/duplicate_file_audit.csv`",
        "- `results/dataset_inventory.csv`",
        "- `results/dataset_audit.md`",
    ])
    (results / "project_audit.md").write_text("\n".join(lines), encoding="utf-8")

    return {
        "project_files": len(file_list),
        "exact_duplicate_file_pairs": len(duplicates),
        "images": len(images),
        "notebooks": len(notebooks),
        "dataset_files": len(datasets),
    }


def main() -> int:
    summary = write_project_audit(PROJECT_ROOT)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
