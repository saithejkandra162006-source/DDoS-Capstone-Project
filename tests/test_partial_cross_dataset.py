"""Tests for conservative CICIOT2023 and ToN-IoT mappings."""

import pandas as pd

from src.cross_dataset_experiments import ciciot_to_common, ton_iot_to_common


def test_ciciot_partial_mapping():
    frame = pd.DataFrame({
        "Protocol Type": [6, 17],
        "Rate": [100.0, 200.0],
    })
    common = ciciot_to_common(frame)
    assert common["protocol"].tolist() == [6, 17]
    assert common["packet_rate"].tolist() == [100.0, 200.0]


def test_ton_iot_partial_mapping():
    frame = pd.DataFrame({
        "duration": [2.0],
        "src_pkts": [4],
        "dst_pkts": [3],
        "src_bytes": [100],
        "dst_bytes": [50],
        "proto": ["tcp"],
    })
    common = ton_iot_to_common(frame)
    assert common["flow_duration"].iloc[0] == 2.0
    assert common["total_packets"].iloc[0] == 7
    assert common["total_bytes"].iloc[0] == 150
    assert common["protocol"].iloc[0] == 6
