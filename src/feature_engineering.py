"""Semantic feature mapping for the BoT-IoT and CIC-DDoS2019 datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COMMON_FEATURES


BOT_FEATURE_MAP = {
    "flow_duration": "dur",
    "forward_packets": "spkts",
    "backward_packets": "dpkts",
    "total_packets": "pkts",
    "forward_bytes": "sbytes",
    "backward_bytes": "dbytes",
    "packet_rate": "rate",
    "byte_rate": "bytes",
    "protocol": "proto_number",
}

BOT_EXACT_FEATURE_MAP = [
    ("flow_duration", "dur", "seconds"),
    ("forward_packets", "spkts", "packet count"),
    ("backward_packets", "dpkts", "packet count"),
    ("total_packets", "pkts", "packet count"),
    ("forward_bytes", "sbytes", "bytes"),
    ("backward_bytes", "dbytes", "bytes"),
    ("packet_rate", "rate", "packets/second"),
    ("byte_rate", "bytes", "bytes/flow duration", "derived by bytes/dur"),
]

CIC_FEATURE_MAP = {
    "flow_duration": "Flow Duration",
    "forward_packets": "Total Fwd Packets",
    "backward_packets": "Total Backward Packets",
    "forward_bytes": "Fwd Packets Length Total",
    "backward_bytes": "Bwd Packets Length Total",
    "packet_rate": "Flow Packets/s",
    "byte_rate": "Flow Bytes/s",
    "protocol": "Protocol",
}


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator.astype(float).div(denominator.astype(float).replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def bot_to_common(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(index=frame.index)
    result["flow_duration"] = pd.to_numeric(frame["dur"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    result["forward_packets"] = pd.to_numeric(frame["spkts"], errors="coerce")
    result["backward_packets"] = pd.to_numeric(frame["dpkts"], errors="coerce")
    result["total_packets"] = pd.to_numeric(frame["pkts"], errors="coerce")
    result["forward_bytes"] = pd.to_numeric(frame["sbytes"], errors="coerce")
    result["backward_bytes"] = pd.to_numeric(frame["dbytes"], errors="coerce")
    result["total_bytes"] = result["forward_bytes"].fillna(0) + result["backward_bytes"].fillna(0)
    result["packet_rate"] = pd.to_numeric(frame["rate"], errors="coerce")
    result["byte_rate"] = safe_divide(
        result["total_bytes"],
        result["flow_duration"],
    )
    result["protocol"] = pd.to_numeric(frame["proto_number"], errors="coerce")
    return result[COMMON_FEATURES]

def cic_to_common(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(index=frame.index)
    result["flow_duration"] = pd.to_numeric(frame["Flow Duration"], errors="coerce") / 1_000_000.0
    result["forward_packets"] = pd.to_numeric(frame["Total Fwd Packets"], errors="coerce")
    result["backward_packets"] = pd.to_numeric(frame["Total Backward Packets"], errors="coerce")
    result["total_packets"] = result["forward_packets"].fillna(0) + result["backward_packets"].fillna(0)
    result["forward_bytes"] = pd.to_numeric(frame["Fwd Packets Length Total"], errors="coerce")
    result["backward_bytes"] = pd.to_numeric(frame["Bwd Packets Length Total"], errors="coerce")
    result["total_bytes"] = result["forward_bytes"].fillna(0) + result["backward_bytes"].fillna(0)
    result["packet_rate"] = pd.to_numeric(frame["Flow Packets/s"], errors="coerce")
    result["byte_rate"] = pd.to_numeric(frame["Flow Bytes/s"], errors="coerce")
    result["protocol"] = pd.to_numeric(frame["Protocol"], errors="coerce")
    return result[COMMON_FEATURES]


def cic_ids2017_to_common(frame: pd.DataFrame) -> pd.DataFrame:
    """Map CIC-IDS2017 flow fields to the common CIC-compatible feature subset."""
    result = pd.DataFrame(index=frame.index)
    result["flow_duration"] = pd.to_numeric(frame["Flow Duration"], errors="coerce") / 1_000_000.0
    result["forward_packets"] = pd.to_numeric(frame["Total Fwd Packets"], errors="coerce")
    result["backward_packets"] = pd.to_numeric(frame["Total Backward Packets"], errors="coerce")
    result["total_packets"] = result["forward_packets"].fillna(0) + result["backward_packets"].fillna(0)
    result["forward_bytes"] = pd.to_numeric(frame["Total Length of Fwd Packets"], errors="coerce")
    result["backward_bytes"] = pd.to_numeric(frame["Total Length of Bwd Packets"], errors="coerce")
    result["total_bytes"] = result["forward_bytes"].fillna(0) + result["backward_bytes"].fillna(0)
    result["packet_rate"] = pd.to_numeric(frame["Flow Packets/s"], errors="coerce")
    result["byte_rate"] = pd.to_numeric(frame["Flow Bytes/s"], errors="coerce")
    result["protocol"] = np.nan
    return result[COMMON_FEATURES]


def cse_cic_ids2018_to_common(frame: pd.DataFrame) -> pd.DataFrame:
    """Map CSE-CIC-IDS2018 fields to the same common CIC feature subset."""
    result = pd.DataFrame(index=frame.index)
    result["flow_duration"] = pd.to_numeric(frame["Flow_Duration"], errors="coerce") / 1_000_000.0
    result["forward_packets"] = pd.to_numeric(frame["Tot_Fwd_Pkts"], errors="coerce")
    result["backward_packets"] = pd.to_numeric(frame["Tot_Bwd_Pkts"], errors="coerce")
    result["total_packets"] = result["forward_packets"].fillna(0) + result["backward_packets"].fillna(0)
    result["forward_bytes"] = pd.to_numeric(frame["TotLen_Fwd_Pkts"], errors="coerce")
    result["backward_bytes"] = pd.to_numeric(frame["TotLen_Bwd_Pkts"], errors="coerce")
    result["total_bytes"] = result["forward_bytes"].fillna(0) + result["backward_bytes"].fillna(0)
    result["packet_rate"] = pd.to_numeric(frame["Flow_Pkts/s"], errors="coerce")
    result["byte_rate"] = pd.to_numeric(frame["Flow_Byts/s"], errors="coerce")
    result["protocol"] = pd.to_numeric(frame["Protocol"], errors="coerce")
    return result[COMMON_FEATURES]

