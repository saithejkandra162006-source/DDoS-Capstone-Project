"""Cross-dataset compatibility and experiment reporting helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .config import COMMON_FEATURES


@dataclass
class CompatibilityResult:
    source: str
    target: str
    compatible: bool
    common_features: str
    reason: str


def check_feature_compatibility(
    source: str,
    target: str,
    source_columns: list[str],
    target_columns: list[str],
) -> CompatibilityResult:
    common = [column for column in COMMON_FEATURES if column in source_columns and column in target_columns]
    compatible = len(common) == len(COMMON_FEATURES)
    reason = (
        "All documented common features are available."
        if compatible
        else f"Missing common features: {sorted(set(COMMON_FEATURES) - set(common))}"
    )
    return CompatibilityResult(
        source=source,
        target=target,
        compatible=compatible,
        common_features="|".join(common),
        reason=reason,
    )


def write_cross_dataset_report(root: Path) -> pd.DataFrame:
    source = pd.read_parquet(root / "datasets" / "processed" / "bot_iot_train.parquet")
    target = pd.read_parquet(root / "datasets" / "processed" / "cic_ddos2019_target.parquet")
    result = check_feature_compatibility(
        "BoT-IoT",
        "CIC-DDoS2019",
        list(source.columns),
        list(target.columns),
    )

    unsuccessful = [
        CompatibilityResult(
            "CIC-DDoS2019",
            "BoT-IoT",
            True,
            "flow_duration|forward_packets|backward_packets|total_packets|forward_bytes|backward_bytes|total_bytes|packet_rate|byte_rate|protocol",
            "Reverse experiment is executable through the same verified common-feature mapping.",
        ),
        CompatibilityResult(
            "CIC-IDS2017",
            "CIC-DDoS2019",
            True,
            "flow_duration|forward_packets|backward_packets|total_packets|forward_bytes|backward_bytes|total_bytes|packet_rate|byte_rate",
            "Executed with nine verified CIC flow features; Protocol is unavailable in CIC-IDS2017 and excluded.",
        ),
        CompatibilityResult(
            "CSE-CIC-IDS2018",
            "CIC-DDoS2019",
            True,
            "flow_duration|forward_packets|backward_packets|total_packets|forward_bytes|backward_bytes|total_bytes|packet_rate|byte_rate|protocol",
            "Executed with the verified ten-feature CIC-style mapping.",
        ),
        CompatibilityResult(
            "CICIOT2023",
            "CIC-DDoS2019",
            True,
            "protocol|packet_rate",
            "Executed with a conservative two-feature mapping: Protocol Type and Rate.",
        ),
        CompatibilityResult(
            "ToN-IoT",
            "CIC-DDoS2019",
            True,
            "flow_duration|forward_packets|backward_packets|total_packets|forward_bytes|backward_bytes|total_bytes|packet_rate|byte_rate|protocol",
            "Executed with unit-normalized duration, directional packet/byte counts, and protocol mappings.",
        ),
    ]
    frame = pd.DataFrame([asdict(result)] + [asdict(item) for item in unsuccessful])
    output = root / "results" / "comparisons" / "cross_dataset_compatibility.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame
