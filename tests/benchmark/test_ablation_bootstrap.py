"""ablation_bootstrap.py: the pair-matrix AUROC equals scikit-learn's, on the original photos and on a resample."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ablation_bootstrap", ROOT / "benchmark/ablation_bootstrap.py")
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)


def test_auroc_of_a_resample_with_ties():
    rng = np.random.default_rng(1)
    y = np.arange(30) % 3 == 0
    y = y.astype(np.uint8)
    x = rng.integers(0, 6, size=30) + 2.0 * y  # many ties
    pos, neg = ab.draw_counts(y, rng, 5)
    got = ab.resampled(ab.pair_matrix(x, y), pos, neg)
    assert got[0] == pytest.approx(100 * roc_auc_score(y, x), abs=1e-10)
    for b in range(1, 6):
        idx = np.concatenate([np.repeat(np.flatnonzero(y == 1), pos[b].astype(int)),
                              np.repeat(np.flatnonzero(y == 0), neg[b].astype(int))])
        assert len(idx) == len(y)
        assert got[b] == pytest.approx(100 * roc_auc_score(y[idx], x[idx]), abs=1e-10)


def test_draws_keep_the_class_counts():
    pos, neg = ab.draw_counts(np.array([1, 0, 0, 1, 0]), np.random.default_rng(0), 50)
    assert (pos.sum(1) == 2).all() and (neg.sum(1) == 3).all() and pos.shape == (51, 2)
