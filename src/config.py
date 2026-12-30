"""Central project configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RANDOM_SEED = 42
SAMPLE_PER_CLASS = 100_000
COMMON_FEATURES = [
    "flow_duration",
    "forward_packets",
    "backward_packets",
    "total_packets",
    "forward_bytes",
    "backward_bytes",
    "total_bytes",
    "packet_rate",
    "byte_rate",
    "protocol",
]
