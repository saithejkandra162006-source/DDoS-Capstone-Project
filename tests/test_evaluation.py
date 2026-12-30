"""Tests for evaluation artifact helpers by using an actual project prediction file."""

from pathlib import Path

import pandas as pd


def test_saved_prediction_files_are_readable():
    root = Path(__file__).resolve().parent.parent
    files = sorted((root / "results" / "predictions").glob("*.parquet"))
    assert files
    frame = pd.read_parquet(files[0])
    assert {"actual", "predicted", "probability_attack"}.issubset(frame.columns)
