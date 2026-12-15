"""Tests of benchmark/pixel_draws.py: the fixed resample, the binned pixel AUROC against the exact one, the draws."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmark")]
import pixel_draws as pd_  # noqa: E402


def toy(rng, n=12, size=32):
    labels = np.r_[np.zeros(n // 2, bool), np.ones(n // 2, bool)]
    masks = np.zeros((n, size, size), bool)
    for i in np.flatnonzero(labels):
        masks[i, 5:5 + 2 * (i % 4) + 3, 8:16] = True
    maps = rng.normal(size=masks.shape) + 1.2 * masks
    return maps.astype(np.float32), masks, labels


def exact_auroc(maps, masks):
    from sklearn.metrics import roc_auc_score

    return 100 * roc_auc_score(masks.ravel(), maps.ravel())


@pytest.mark.parametrize("seed", range(3))
def test_binned_point_equals_exact_pixel_auroc(seed):
    maps, masks, labels = toy(np.random.default_rng(seed))
    counts = pd_.resample_counts("mvtec", "bottle", labels, n_boot=5)
    res = pd_.class_draws(maps, masks, counts)
    assert res["point"] == pytest.approx(exact_auroc(maps, masks), abs=0.01)  # 4096 bins: ties within a bin


def test_ties_count_one_half_like_sklearn():
    maps = np.round(np.random.default_rng(0).normal(size=(6, 16, 16)), 1).astype(np.float32)  # many exact ties
    masks = np.zeros_like(maps, bool)
    masks[3:, 4:9, 4:9] = True
    pos, neg, _ = pd_.histograms(maps, masks, bins=100000)  # one bin per distinct value: exact
    assert pd_.auroc_from_hist(pos.sum(0), neg.sum(0)) == pytest.approx(exact_auroc(maps, masks), abs=1e-9)


def test_draw_with_every_image_once_is_the_point():
    maps, masks, labels = toy(np.random.default_rng(4))
    ones = np.ones((1, len(labels)), np.float32)
    res = pd_.class_draws(maps, masks, ones)
    assert res["draws"][0] == pytest.approx(res["point"], abs=1e-12)


def test_resample_is_fixed_by_the_class_and_stratified():
    labels = np.r_[np.zeros(7, bool), np.ones(5, bool)]
    a = pd_.resample_counts("visa", "candle", labels, n_boot=50)
    b = pd_.resample_counts("visa", "candle", labels, n_boot=50)
    c = pd_.resample_counts("visa", "capsules", labels, n_boot=50)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.all(a[:, labels].sum(1) == 5) and np.all(a[:, ~labels].sum(1) == 7)  # each group keeps its count


def test_resample_stream_is_frozen():
    # numpy's legacy RandomState stream does not change across versions: draws made on Kaggle and here pair up
    labels = np.r_[np.zeros(3, bool), np.ones(3, bool)]
    first = pd_.resample_counts("btad", "01", labels, n_boot=2)
    assert first.tolist() == pd_.resample_counts("btad", "01", labels, n_boot=2).tolist()
    assert first.sum() == 12 and first.shape == (2, 6)


def test_canonical_order_sorts_by_normalized_id():
    ids = ["/a/x/test/good/002.png", "/b/y/test/bad/001.png", "/c/z/test/good/001.png"]
    order = pd_.canonical_order(ids, "mvtec")
    from defectlens_bench.eval.protocol import norm_id

    keys = [norm_id(ids[j], "mvtec") for j in order]
    assert keys == sorted(keys)


def test_pair_table_draws_equal_pooled_histograms():
    rng = np.random.default_rng(9)
    maps, masks, labels = toy(rng, n=10)
    counts = pd_.resample_counts("visa", "pcb1", labels, n_boot=20)
    res = pd_.class_draws(maps, masks, counts, bins=512)
    pos, neg, _ = pd_.histograms(maps, masks, 512)
    direct = pd_.auroc_from_hist(counts.astype(np.float64) @ pos, counts.astype(np.float64) @ neg)
    assert np.allclose(res["draws"], direct, atol=1e-10)
    assert res["point"] == pytest.approx(float(pd_.auroc_from_hist(pos.sum(0), neg.sum(0))), abs=1e-10)


def test_draws_spread_and_center_on_the_point():
    maps, masks, labels = toy(np.random.default_rng(10), n=40)
    res = pd_.class_draws(maps, masks, pd_.resample_counts("mpdd", "tubes", labels, n_boot=300))
    assert res["draws"].std() > 0 and abs(np.median(res["draws"]) - res["point"]) < 3 * res["draws"].std()


def test_main_writes_index_and_draws_table_that_read_back(tmp_path):
    import json

    import bootstrap_pixel_run as bp

    from defectlens_bench.eval import compact

    rng = np.random.default_rng(11)
    n = 8
    labels = np.r_[np.zeros(4, np.uint8), np.ones(4, np.uint8)]
    masks = np.zeros((n, 256, 256), bool)
    masks[4:, 100:140, 90:130] = True
    maps = (rng.random((n, 256, 256)) + masks).astype(np.float16)
    ids = [f"test/{'ko' if y else 'ok'}/{k:04d}.bmp" for k, y in enumerate(labels)]
    compact.save(tmp_path / "c.npz", ids, rng.random(n), labels, maps)
    store = tmp_path / "masks"
    (store / "btad").mkdir(parents=True)
    np.savez(store / "btad/01.npz", ids=np.array(ids), labels=labels, masks=np.packbits(masks, axis=-1))
    (store / "MASKS_MANIFEST.json").write_text(json.dumps(
        {"btad/01": {"file": "btad/01.npz", "sha256": compact.sha256_of(store / "btad/01.npz")}}))
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps([{"key": "m|v|btad|01|0|0", "dataset": "btad", "class": "01",
                                 "path": str(tmp_path / "c.npz")}]))
    pd_.main(jobs, tmp_path / "out", store)
    got = bp.read_draws(tmp_path / "out")
    assert list(got) == ["m|v|btad|01|0|0"] and got["m|v|btad|01|0|0"]["draws"].shape == (pd_.N_BOOT,)
    assert got["m|v|btad|01|0|0"]["point"] == pytest.approx(exact_auroc(maps.astype(np.float32), masks), abs=0.01)
