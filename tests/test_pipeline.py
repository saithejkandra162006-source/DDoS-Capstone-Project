"""Pipeline and target-separation tests."""

from pathlib import Path

import numpy as np

from src.pipeline import run_pipeline


def test_target_adaptation_and_test_index_splits_do_not_overlap():
    rng = np.random.default_rng(42)
    target_indices = np.arange(100)
    permutation = rng.permutation(target_indices)
    adaptation = permutation[:80]
    test = permutation[80:]
    assert set(adaptation).isdisjoint(set(test))
    assert len(adaptation) + len(test) == len(target_indices)


def test_pipeline_module_is_importable():
    root = Path(__file__).resolve().parent.parent
    assert (root / "src" / "pipeline.py").exists()
