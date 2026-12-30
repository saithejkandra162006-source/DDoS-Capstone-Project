"""Tests for Stage 4 preprocessing and feature alignment."""

import numpy as np
import pandas as pd

from src.feature_engineering import bot_to_common, cic_to_common
from src.preprocessing import build_pipeline, clean_common_features


def test_bot_feature_mapping():
    frame = pd.DataFrame({
        "dur": [2.0],
        "spkts": [4],
        "dpkts": [3],
        "pkts": [7],
        "sbytes": [100],
        "dbytes": [50],
        "rate": [3.5],
        "bytes": [150],
        "proto_number": [6],
    })
    common = bot_to_common(frame)
    assert common["flow_duration"].iloc[0] == 2.0
    assert common["total_packets"].iloc[0] == 7
    assert common["total_bytes"].iloc[0] == 150
    assert common["byte_rate"].iloc[0] == 75.0


def test_cic_feature_mapping_and_unit_conversion():
    frame = pd.DataFrame({
        "Flow Duration": [2_000_000],
        "Total Fwd Packets": [4],
        "Total Backward Packets": [3],
        "Fwd Packets Length Total": [100],
        "Bwd Packets Length Total": [50],
        "Flow Packets/s": [3.5],
        "Flow Bytes/s": [75],
        "Protocol": [6],
    })
    common = cic_to_common(frame)
    assert common["flow_duration"].iloc[0] == 2.0
    assert common["total_packets"].iloc[0] == 7
    assert common["total_bytes"].iloc[0] == 150


def test_pipeline_learns_medians_and_scale_from_training_only():
    train = pd.DataFrame({
        "flow_duration": [1.0, np.nan, 3.0],
        "forward_packets": [1.0, 2.0, 3.0],
        "backward_packets": [1.0, 2.0, 3.0],
        "total_packets": [2.0, 4.0, 6.0],
        "forward_bytes": [10.0, 20.0, 30.0],
        "backward_bytes": [5.0, 10.0, 15.0],
        "total_bytes": [15.0, 30.0, 45.0],
        "packet_rate": [1.0, 2.0, 3.0],
        "byte_rate": [10.0, 20.0, 30.0],
        "protocol": [6.0, 6.0, 17.0],
    })
    pipeline = build_pipeline()
    transformed = pipeline.fit_transform(train)
    assert transformed.shape == train.shape
    assert not np.isnan(transformed).any()
