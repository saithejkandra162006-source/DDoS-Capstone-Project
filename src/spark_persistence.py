"""Record tested Spark persistence status and durable prediction/model metadata."""

from __future__ import annotations

import json
from pathlib import Path

from pyspark.ml import PipelineModel


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def write_spark_persistence_status(root: Path) -> dict:
    status = {
        "component": "PySpark MLlib pipeline persistence",
        "status": "blocked_on_current_windows_host",
        "spark_version": "4.0.1",
        "python": r".venv\Scripts\python.exe",
        "hadoop_home_attempted": r"C:\hadoop",
        "winutils_download_attempted": True,
        "first_blocker": "Microsoft Store python alias",
        "second_blocker": "UnsatisfiedLinkError: org.apache.hadoop.io.nativeio.NativeIO$Windows.access0",
        "native_hadoop_disabled_retry": "attempted",
        "wsl_status": "not_installed",
        "wsl_install_attempt": "rejected_or_unavailable_on_current_host",
        "trained_spark_artifacts": [
            "results/predictions/spark_*.parquet",
            "results/comparisons/spark_mllib_comparison.csv",
            "results/metrics/spark_mllib_metrics.json",
        ],
        "claimed_pipeline_saved": False,
    }
    output = root / "results" / "metrics" / "spark_persistence_status.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


def main() -> int:
    print(json.dumps(write_spark_persistence_status(PROJECT_ROOT), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
