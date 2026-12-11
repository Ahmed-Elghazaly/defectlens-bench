"""Tests of experiments/enhance/v1_goodphoto/w1/extra_scores.py (EXP-V1h-extra-scores, TASK-67).

What is checked: with b = 0 the fusion is exactly the baseline; on a toy where the second score separates the photos
and V1 and the first score do not, the joint choice gives it weight and the rule promotes it; a score that adds only
noise is not promoted; #1's loader matches r_pca to W1b's photos by id and draw and stops when one is missing.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("v1h_extra", ROOT / "experiments/enhance/v1_goodphoto/w1/extra_scores.py")
ex = importlib.util.module_from_spec(_spec)
sys.modules["v1h_extra"] = ex
_spec.loader.exec_module(ex)


def toy(informative: bool, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    labels = np.array([0] * 20 + [1] * 20)
    data = {}
    for ds in ex.DATASETS:
        for cls in ("a", "b", "c"):
            keys = [(1, "42"), (1, "43")]
            n, s = len(labels), len(keys)
            v1 = rng.normal(0, 1, (n, s)) + 0.3 * labels[:, None]
            s1 = rng.normal(0, 1, (n, s))
            s2 = (2.0 * labels[:, None] if informative else 0.0) + rng.normal(0, 0.3, (n, s))
            data[(ds, cls)] = {"labels": labels, "keys": keys, "v1": v1, "s1": s1, "s2": s2}
    return data


def test_zero_weight_is_the_baseline():
    d = toy(True)
    assert ex.table(d, 0.5, 0.0) == ex.table({k: {**e, "s2": e["s2"] * 0} for k, e in d.items()}, 0.5, 3.0)


def test_an_informative_second_score_is_promoted():
    out = ex.evaluate(toy(True), (1,), ex.GRID_KNN, ex.GRID_PCA)
    assert out["candidate"]["b"] > 0 and out["rule"]["promoted"] is True
    assert out["candidate"]["four"] > out["baseline"]["four"] + 10


def test_a_noise_score_is_not_promoted():
    out = ex.evaluate(toy(False, seed=3), (1,), ex.GRID_KNN, ex.GRID_PCA)
    assert out["rule"]["promoted"] is False


def test_pca_loader_matches_by_id_and_draw(tmp_path):
    names = ex.sa.an.feature_names("rawhead")
    ids = np.array(["/a/test/good/0.png", "/a/test/bad/1.png"])
    settings = np.array(["0|", "1|42", "2|42", "1|43"])
    parts = np.zeros((2, 4, 3), dtype=np.float32)
    parts[:, :, 0] = [[0, 1, 2, 3], [4, 5, 6, 7]]
    feats = np.zeros((2, 4, len(names)), dtype=np.float32)
    feats[:, :, names.index("block12_top1")] = [[0, 10, 20, 30], [40, 50, 60, 70]]
    (tmp_path / "w0" / "scores").mkdir(parents=True)
    np.savez(tmp_path / "w0" / "scores" / "mpdd__a.npz", ids=ids, labels=np.array([0, 1], dtype=np.uint8),
             settings=settings, prob=np.zeros((2, 4), dtype=np.float32), parts=parts, feats=feats)
    rows = [{"dataset": "mpdd", "class": "a", "seed": s, "id": i, "r_pca": v}
            for (i, s, v) in [(ids[0], 42, 1.5), (ids[1], 42, 2.5), (ids[0], 43, 3.5), (ids[1], 43, 4.5)]]
    f = tmp_path / "scores.csv"
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    d = ex.data_pca(tmp_path, [f])[("mpdd", "a")]
    assert d["keys"] == [(1, "42"), (1, "43")]
    assert np.allclose(d["v1"], [[1, 3], [5, 7]]) and np.allclose(d["s1"], [[10, 30], [50, 70]])
    assert np.allclose(d["s2"], [[1.5, 3.5], [2.5, 4.5]])
    with open(f, "w", newline="") as fh:  # one photo's score missing: the registry stop rule
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows[:3])
    with pytest.raises(KeyError, match="no r_pca"):
        ex.data_pca(tmp_path, [f])
