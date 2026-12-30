"""Repeatable end-to-end project pipeline entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .cross_dataset import write_cross_dataset_report
from .domain_adaptation import (
    run_cic_ids2017_experiment,
    run_coral_experiment,
    run_cse_cic_ids2018_experiment,
    run_reverse_coral_experiment,
)
from .evaluation import generate_evaluation_artifacts
from .cross_dataset_experiments import run_partial_cross_dataset
from .spark_persistence import write_spark_persistence_status
from .preprocessing import save_processed_outputs
from .workspace_audit import write_project_audit


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_pipeline(root: Path, experiments: list[str]) -> dict:
    summary = {
        "root": str(root),
        "experiments": {},
        "audit": write_project_audit(root),
    }
    summary["preprocessing"] = save_processed_outputs(root)
    summary["compatibility"] = write_cross_dataset_report(root).to_dict(orient="records")
    summary["spark_persistence"] = write_spark_persistence_status(root)

    for experiment in experiments:
        if experiment == "boT-cic":
            summary["experiments"]["boT-cic"] = run_coral_experiment(root)
        elif experiment == "cic-bot":
            summary["experiments"]["cic-bot"] = run_reverse_coral_experiment(root)
        elif experiment == "cicids2017-cicddos":
            summary["experiments"]["cicids2017-cicddos"] = run_cic_ids2017_experiment(root)
        elif experiment == "cse-cicids2018-cicddos":
            summary["experiments"]["cse-cicids2018-cicddos"] = run_cse_cic_ids2018_experiment(root)
        elif experiment == "ciciot2023-cicddos":
            summary["experiments"]["ciciot2023-cicddos"] = run_partial_cross_dataset(root, "CICIOT2023")
        elif experiment == "ton-iot-cicddos":
            summary["experiments"]["ton-iot-cicddos"] = run_partial_cross_dataset(root, "ToN-IoT")
        else:
            raise ValueError(f"Unknown experiment: {experiment}")

    summary["evaluation_artifacts"] = generate_evaluation_artifacts(root)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the DDoS cross-dataset project pipeline")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=[
            "boT-cic",
            "cic-bot",
            "cicids2017-cicddos",
            "cse-cicids2018-cicddos",
            "ciciot2023-cicddos",
            "ton-iot-cicddos",
        ],
        help="Cross-dataset experiment identifiers",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    summary = run_pipeline(root, args.experiments)
    output = root / "results" / "metrics" / "end_to_end_pipeline_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "root": summary["root"],
        "experiments": list(summary["experiments"]),
        "evaluation_artifacts": summary["evaluation_artifacts"],
        "summary": str(output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
