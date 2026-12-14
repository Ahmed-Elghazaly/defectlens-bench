"""Tests of src/defectlens_bench/eval/metrics.py: every metric against its reference implementation, exact toy cases,
true invariants and edge cases.

References: scikit-learn (AUROC, AP, AUPR, F1max, TPR at FPR), the adeval package 1.1.0 (pixel PR area), MRAD's own
evaluator methods/mrad/src_v2/unified_metrics.py (continuous AUPRO, the official 200-grid PRO port), an independent
brute-force AUPRO written here, and SubspaceAD's notebook functions (extracted from the notebook source).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from defectlens_bench.eval import metrics as M

ROOT = Path(__file__).resolve().parents[2]
TOL = 1e-9  # percent scale


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mrad():
    return _module("mrad_unified_metrics", ROOT / "methods/mrad/src_v2/unified_metrics.py")


@pytest.fixture(scope="module")
def subspacead():
    """SubspaceAD's metric functions, taken from the executed notebook's code cells (no notebook run)."""
    nb = json.loads((ROOT / "methods/subspacead/notebooks/industrial_6datasets.stripped.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    wanted = {"rank_metrics", "aupr_trapezoid", "adeval_pr_area", "mrad_pro"}
    tree = ast.parse(src)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    ns = {"np": np, "NAN": float("nan"), "sk_auc": auc, "Tuple": tuple, "List": list, "Optional": object,
          "Dict": dict, "Any": object, "_trapz": np.trapezoid}  # the notebook's alias
    exec(compile(ast.Module(body=funcs, type_ignores=[]), "subspacead_nb", "exec"), ns)
    missing = wanted - set(ns)
    assert not missing, f"not found in the notebook: {missing}"
    return ns


def tied_scores(rng, n=600, rate=0.3):
    y = rng.random(n) < rate
    s = np.round(rng.normal(size=n) + 1.2 * y, 1)  # rounding makes many ties
    return s, y


def random_class(rng, n=6, size=24, dtype=np.float32):
    """Maps with blob-shaped defects on some images; float16 or float32 values with ties."""
    masks = np.zeros((n, size, size), dtype=bool)
    for k in range(1, n):
        for _ in range(rng.integers(1, 3)):
            y0, x0 = rng.integers(0, size - 5, 2)
            masks[k, y0:y0 + rng.integers(2, 6), x0:x0 + rng.integers(2, 6)] = True
    maps = rng.random((n, size, size)) + 0.8 * masks + 0.3 * ndi_blur(masks)
    return np.round(maps, 2).astype(dtype), masks


def ndi_blur(masks):
    from scipy import ndimage

    return np.stack([ndimage.uniform_filter(m.astype(float), 3) for m in masks])


# ---------------------------------------------------------------- image metrics vs scikit-learn
@pytest.mark.parametrize("seed", range(12))
def test_image_metrics_equal_sklearn(seed):
    s, y = tied_scores(np.random.default_rng(seed))
    got = M.image_metrics(s, y)
    p, r, _ = precision_recall_curve(y, s)
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    f1 = np.where(p + r > 0, 2 * p * r / np.where(p + r > 0, p + r, 1), 0)
    assert got["I-AUROC"] == pytest.approx(100 * roc_auc_score(y, s), abs=TOL)
    assert got["I-AP"] == pytest.approx(100 * average_precision_score(y, s), abs=TOL)
    assert got["I-AUPR"] == pytest.approx(100 * auc(r[::-1], p[::-1]), abs=TOL)
    assert got["I-F1max"] == pytest.approx(100 * f1.max(), abs=TOL)
    assert got["I-TPR@1%FPR"] == pytest.approx(100 * tpr[fpr <= 0.01].max(), abs=TOL)
    assert got["I-TPR@5%FPR"] == pytest.approx(100 * tpr[fpr <= 0.05].max(), abs=TOL)


def test_image_metrics_equal_mrad_unified_metrics(mrad):
    s, y = tied_scores(np.random.default_rng(3))
    got = M.image_metrics(s, y)
    ref = mrad.compute_image_metrics_dict(y.astype(int), s)
    for ours, theirs in (("I-AUROC", "Image AUROC"), ("I-AP", "Image AP"), ("I-AUPR", "Image AUPR"),
                         ("I-F1max", "Image F1-max"), ("I-TPR@1%FPR", "Image TPR @1% FPR"),
                         ("I-TPR@5%FPR", "Image TPR @5% FPR")):
        assert got[ours] == pytest.approx(float(ref[theirs]), abs=1e-7), ours


def test_image_toy_values_by_hand():
    # scores 0.9(+), 0.8(-), 0.7(+), 0.1(-): ROC pairs ranked correctly 3 of 4 -> AUROC 0.75
    got = M.image_metrics([0.9, 0.8, 0.7, 0.1], [1, 0, 1, 0])
    assert got["I-AUROC"] == pytest.approx(75.0)
    assert got["I-AP"] == pytest.approx(100 * (0.5 * 1 + 0.5 * 2 / 3))  # recall steps at precision 1 and 2/3
    assert got["I-TPR@1%FPR"] == pytest.approx(50.0)  # at FPR 0 only the top image is caught


def test_image_metrics_undefined_with_one_class():
    got = M.image_metrics([0.1, 0.2, 0.3], [1, 1, 1])
    assert all(math.isnan(v) for v in got.values())


def test_nan_scores_are_refused():
    with pytest.raises(ValueError, match="NaN"):
        M.image_metrics([0.1, float("nan")], [0, 1])


# ---------------------------------------------------------------- pixel metrics vs scikit-learn and adeval
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("seed", range(4))
def test_pixel_rank_metrics_equal_sklearn(seed, dtype):
    maps, masks = random_class(np.random.default_rng(seed), dtype=dtype)
    got = M.pixel_metrics(maps, masks)
    y, s = masks.ravel(), maps.ravel().astype(np.float64)
    p, r, _ = precision_recall_curve(y, s)
    f1 = np.where(p + r > 0, 2 * p * r / np.where(p + r > 0, p + r, 1), 0)
    assert got["P-AUROC"] == pytest.approx(100 * roc_auc_score(y, s), abs=TOL)
    assert got["P-AP"] == pytest.approx(100 * average_precision_score(y, s), abs=TOL)
    assert got["P-AUPR"] == pytest.approx(100 * auc(r[::-1], p[::-1]), abs=TOL)
    assert got["P-F1max"] == pytest.approx(100 * f1.max(), abs=TOL)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("seed", range(4))
def test_pixel_pr_area_equals_the_adeval_package(seed, dtype, monkeypatch):
    adeval = pytest.importorskip("adeval")
    if not hasattr(np, "trapz"):  # adeval 1.1.0 calls np.trapz, an alias of np.trapezoid removed in NumPy 2.4
        monkeypatch.setattr(np, "trapz", np.trapezoid, raising=False)
    maps, masks = random_class(np.random.default_rng(seed), dtype=dtype)
    _, aupr = adeval.auroc_and_aupr(maps, masks.astype(np.uint8))
    assert M.pixel_metrics(maps, masks)["P-PRarea-adeval"] == pytest.approx(100 * aupr, abs=1e-9)


def test_pixel_pr_area_equals_subspacead_port(subspacead):
    maps, masks = random_class(np.random.default_rng(11), dtype=np.float16)
    pos, neg = np.sort(maps[masks].astype(np.float32)), np.sort(maps[~masks].astype(np.float32))
    theirs = subspacead["adeval_pr_area"](pos, neg, float(maps.min()), float(maps.max()))
    assert M.pixel_metrics(maps, masks)["P-PRarea-adeval"] == pytest.approx(100 * theirs, abs=1e-9)


# ---------------------------------------------------------------- AUPRO
def brute_force_aupro(maps, masks, limit):
    """Independent AUPRO: for every distinct value t (highest first), FPR(t) and PRO(t) by direct counting."""
    from scipy import ndimage

    regions = []
    for k in range(len(masks)):
        lab, n = ndimage.label(masks[k], structure=np.ones((3, 3)))
        regions += [maps[k][lab == r] for r in range(1, n + 1)]
    neg = maps[~masks]
    xs, ys = [0.0], [0.0]
    for t in np.unique(maps)[::-1]:
        xs.append(float((neg >= t).mean()))
        ys.append(float(np.mean([(reg >= t).mean() for reg in regions])))
    xs, ys = np.array(xs), np.array(ys)
    i = int(np.searchsorted(xs, limit, side="right"))
    area = np.trapezoid(ys[:i], xs[:i])
    if xs[i - 1] < limit:
        y_at = ys[i - 1] + (ys[i] - ys[i - 1]) * (limit - xs[i - 1]) / (xs[i] - xs[i - 1])
        area += 0.5 * (y_at + ys[i - 1]) * (limit - xs[i - 1])
    return 100 * area / limit


@pytest.mark.parametrize("seed", range(5))
def test_aupro_equals_brute_force_and_mrad_continuous(seed, mrad):
    maps, masks = random_class(np.random.default_rng(seed), dtype=np.float32)
    got = M.pixel_metrics(maps, masks)
    ref = mrad.compute_continuous_aupro(masks.astype(np.uint8), maps.astype(np.float64), alphas=(0.30, 0.05))
    for name, limit in (("AUPRO@30", 0.3), ("AUPRO@5", 0.05)):
        assert got[name] == pytest.approx(brute_force_aupro(maps, masks, limit), abs=1e-9), name
        assert got[name] == pytest.approx(float(ref[limit]), abs=1e-9), name


def test_aupro_analytic_fixture_from_mrad():
    """MRAD's closed-form 10 x 10 case (tests_v2): AUPRO@30 = 0.235625 / 0.3, AUPRO@5 = 0.75; constant map 15 / 2.5."""
    mask = np.zeros((1, 10, 10), dtype=bool)
    amap = np.zeros((1, 10, 10))
    mask[0, 0:2, 0:5] = True
    mask[0, 8:10, 5:10] = True
    amap[~mask] = np.arange(1, 81)
    amap[0, 0:2, 0:5] = np.arange(101, 111).reshape(2, 5)
    amap[0, 8:10, 5:10] = np.array([101, 102, 103, 104, 105, 65, 65, 50, 50, 50]).reshape(2, 5)
    got = M.pixel_metrics(amap, mask)
    assert got["AUPRO@30"] == pytest.approx(0.235625 / 0.30 * 100, abs=1e-9)
    assert got["AUPRO@5"] == pytest.approx(75.0, abs=1e-9)
    const = M.pixel_metrics(np.full((1, 10, 10), 0.5), mask)
    assert const["AUPRO@30"] == pytest.approx(15.0) and const["AUPRO@5"] == pytest.approx(2.5)


# ---------------------------------------------------------------- MRAD's 200-step PRO grid
@pytest.mark.parametrize("seed", range(5))
def test_mrad_grid_pro_equals_mrad_official_reference(seed, mrad):
    maps, masks = random_class(np.random.default_rng(seed), dtype=np.float64)
    ref = mrad.cal_pro_official_reference(masks.astype(np.uint8), maps)
    assert M.pixel_metrics(maps, masks)["PRO@30-MRADgrid"] == pytest.approx(float(ref), abs=1e-7)


def test_mrad_grid_pro_equals_subspacead_port(subspacead):
    maps, masks = random_class(np.random.default_rng(2), dtype=np.float64)
    from scipy import ndimage

    regions = []
    for k in range(len(masks)):
        lab, n = ndimage.label(masks[k], structure=np.ones((3, 3)))
        regions += [np.sort(maps[k][lab == r]) for r in range(1, n + 1)]
    theirs = subspacead["mrad_pro"](np.sort(maps[~masks]), regions, maps.min(), maps.max())
    assert M.pixel_metrics(maps, masks)["PRO@30-MRADgrid"] == pytest.approx(100 * theirs, abs=1e-7)


def test_subspacead_rank_metrics_agree(subspacead):
    maps, masks = random_class(np.random.default_rng(5), dtype=np.float16)
    pos, neg = np.sort(maps[masks].astype(np.float32)), np.sort(maps[~masks].astype(np.float32))
    auroc, ap, f1 = subspacead["rank_metrics"](pos, neg)
    got = M.pixel_metrics(maps, masks)
    assert got["P-AUROC"] == pytest.approx(100 * auroc, abs=1e-7)
    assert got["P-AP"] == pytest.approx(100 * ap, abs=1e-7)
    assert got["P-F1max"] == pytest.approx(100 * f1, abs=1e-7)
    assert got["P-AUPR"] == pytest.approx(100 * subspacead["aupr_trapezoid"](pos, neg), abs=1e-7)


# ---------------------------------------------------------------- invariants and edge cases
def test_rank_metrics_are_invariant_under_increasing_transforms_but_grid_metrics_are_not():
    maps, masks = random_class(np.random.default_rng(8), dtype=np.float64)
    a, b = M.pixel_metrics(maps, masks), M.pixel_metrics(np.exp(3 * maps), masks)
    for k in ("P-AUROC", "P-AP", "P-AUPR", "P-F1max", "AUPRO@30", "AUPRO@5"):
        assert a[k] == pytest.approx(b[k], abs=1e-9), k
    assert a["P-PRarea-adeval"] != pytest.approx(b["P-PRarea-adeval"], abs=1e-6)  # depends on value spacing


def test_float16_path_equals_float64_path_on_the_same_values():
    maps, masks = random_class(np.random.default_rng(4), dtype=np.float16)
    a, b = M.pixel_metrics(maps, masks), M.pixel_metrics(maps.astype(np.float64), masks)
    for k in M.PIXEL_METRICS:
        assert a[k] == pytest.approx(b[k], abs=1e-9), k


def test_negative_zero_and_negative_values_in_float16():
    maps = np.array([[[-0.0, 0.0], [-1.5, 2.0]]], dtype=np.float16)
    masks = np.array([[[False, True], [False, True]]])
    a, b = M.pixel_metrics(maps, masks), M.pixel_metrics(maps.astype(np.float64), masks)
    for k in M.PIXEL_METRICS:
        assert (math.isnan(a[k]) and math.isnan(b[k])) or a[k] == pytest.approx(b[k], abs=1e-9), k


def test_region_weights_sum_to_one_and_use_8_connectivity():
    masks = np.zeros((1, 5, 5), dtype=bool)
    masks[0, 0, 0] = masks[0, 1, 1] = True  # diagonal neighbours: one region under 8-connectivity
    masks[0, 4, 4] = True
    w, n = M.region_weights(masks)
    assert n == 2
    assert w.sum() == pytest.approx(1.0)
    assert sorted(w.tolist()) == pytest.approx([0.25, 0.25, 0.5])


def test_pixel_metrics_undefined_without_defects_or_with_a_constant_map():
    maps = np.random.default_rng(0).random((2, 8, 8))
    assert all(math.isnan(v) for v in M.pixel_metrics(maps, np.zeros((2, 8, 8), bool)).values())
    masks = np.zeros((2, 8, 8), bool)
    masks[1, 2:4, 2:4] = True
    const = M.pixel_metrics(np.ones((2, 8, 8)), masks)
    assert math.isnan(const["P-PRarea-adeval"]) and math.isnan(const["PRO@30-MRADgrid"])
    assert const["P-AUROC"] == pytest.approx(50.0)


def test_shape_mismatch_is_refused():
    with pytest.raises(ValueError, match="must both be"):
        M.pixel_metrics(np.zeros((2, 4, 4)), np.zeros((2, 4, 5), bool))


def test_evaluate_class_returns_all_14_in_order():
    maps, masks = random_class(np.random.default_rng(1))
    labels = masks.reshape(len(masks), -1).any(1)
    out = M.evaluate_class(maps.reshape(len(maps), -1).max(1), labels, maps, masks)
    assert tuple(out) == M.METRICS and len(out) == 14
    assert not any(math.isnan(v) for v in out.values())


def test_reason_wording():
    assert "no normal" in M.reason({}, True, 0, 5)
    assert "no pixel masks" in M.reason({}, False, 5, 5, has_masks=False)
    assert M.reason({}, False, 5, 5) == ""  # a mask dataset without maps: not mask-less (score_file says why)
    assert M.reason(dict.fromkeys(M.PIXEL_METRICS, 1.0), True, 5, 5) == ""
    assert M.reason({}, True, 0, 5).count("n/a: ") == 1 and "P-AUROC" in M.reason({}, True, 0, 5)


# ---------------------------------------------------------------- parity with fullmetrics (AnomalyVFM / AdaptCLIP)
@pytest.mark.parametrize("seed", range(3))
def test_shared_metrics_equal_fullmetrics(seed):
    """The 10 metrics fullmetrics.py recorded for AnomalyVFM and AdaptCLIP come out the same here (its F1 adds
    1e-10 to the denominator; its AUPRO samples thresholds, exact while a class has < 4000 distinct values)."""
    torch = pytest.importorskip("torch")
    fm = _module("fullmetrics_avfm", ROOT / "methods/anomalyvfm/src/anomalyvfm_repro/fullmetrics.py")
    rng = np.random.default_rng(seed)
    maps, masks = random_class(rng, dtype=np.float16)
    scores = maps.reshape(len(maps), -1).max(1).astype(np.float32) + rng.normal(0, 0.05, len(maps)).astype(np.float32)
    labels = masks.reshape(len(masks), -1).any(1)
    ref = fm.evaluate_class(scores=torch.tensor(scores), labels=torch.tensor(labels),
                            pairs=[(torch.tensor(maps.astype(np.float32)), torch.tensor(masks))])
    got = M.evaluate_class(scores, labels, maps, masks)
    shared = ("I-AUROC", "I-AP", "I-F1max", "I-TPR@1%FPR", "I-TPR@5%FPR", "P-AUROC", "P-AP", "P-F1max", "AUPRO@30",
              "AUPRO@5")  # same names in both
    for name in shared:
        assert got[name] == pytest.approx(100 * ref[name], abs=1e-6), name  # fullmetrics returns fractions
