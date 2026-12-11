"""Metric equivalence, analytical continuous AUPRO@30/@5, PR naming consistency, and edge-case tests."""

from __future__ import annotations

import json
import math
import os
import sys
import types

import numpy as np
import pytest
from scipy import ndimage

from src_v2.unified_metrics import (
    ALL_14_METRICS,
    NA_IMAGE_ONLY,
    NA_PIXEL_ONLY,
    aggregate_macro_metrics,
    cal_pro_official_prelabeled_exact,
    cal_pro_official_reference,
    compute_aupr_trapezoidal,
    compute_continuous_aupro,
    compute_diagnostic_logit_pro,
    compute_f1_max_oracle,
    compute_pixel_pr_area_adeval,
    compute_tpr_at_fpr,
    evaluate_category_full,
)


def _import_upstream_cal_pro_with_shim(patched_repo_dir: str):
    """Import ref_repo's exact cal_pro_score (using identical 8-conn skimage.measure.label shim if absent locally)."""
    restore_skimage = "skimage" not in sys.modules
    if restore_skimage:
        sk = types.ModuleType("skimage")
        sk_m = types.ModuleType("skimage.measure")

        def _label(arr):
            labeled, _ = ndimage.label(np.asarray(arr) > 0, structure=np.ones((3, 3), dtype=int))
            return labeled

        class _Region:
            def __init__(self, coords):
                self.coords = coords
                self.area = len(coords)

        def _regionprops(labeled):
            regs = []
            for r in range(1, int(labeled.max()) + 1):
                coords = np.argwhere(labeled == r)
                regs.append(_Region(coords))
            return regs

        sk_m.label = _label
        sk_m.regionprops = _regionprops
        sk.measure = sk_m
        sys.modules["skimage"] = sk
        sys.modules["skimage.measure"] = sk_m

    try:
        if patched_repo_dir not in sys.path:
            sys.path.insert(0, patched_repo_dir)
        from utils.metrics import cal_pro_score  # type: ignore

        return cal_pro_score
    finally:
        if restore_skimage:
            sys.modules.pop("utils.metrics", None)
            sys.modules.pop("skimage.measure", None)
            sys.modules.pop("skimage", None)


def test_official_pro_200grid_equivalence_with_ref_repo(patched_repo_dir):
    cal_pro_upstream = _import_upstream_cal_pro_with_shim(patched_repo_dir)

    rng = np.random.default_rng(111)
    masks = np.zeros((8, 64, 64), dtype=np.uint8)
    for i in range(4, 8):
        masks[i, 12:28, 12:28] = 1
        masks[i, 40:50, 35:45] = 1

    # Smooth maps AND sharp maps
    for mode in ("smooth", "sharp"):
        amaps = rng.uniform(0.05, 0.35, size=(8, 64, 64)).astype(np.float32)
        if mode == "sharp":
            amaps = (amaps ** 4).astype(np.float32)
        amaps[masks == 1] = rng.uniform(0.45, 0.99, size=int((masks == 1).sum())).astype(np.float32)

        v_up = float(cal_pro_upstream(masks, amaps, max_step=200, expect_fpr=0.3)) * 100.0
        v_ref = cal_pro_official_reference(masks, amaps, max_step=200, expect_fpr=0.3)
        v_fast = cal_pro_official_prelabeled_exact(masks, amaps, max_step=200, expect_fpr=0.3)
        assert isinstance(v_ref, float) and isinstance(v_fast, float)
        assert abs(v_up - v_ref) < 1e-12, f"{mode}: upstream={v_up} vs ref={v_ref}"
        assert abs(v_ref - v_fast) < 1e-12, f"{mode}: ref={v_ref} vs fast={v_fast}"


def test_continuous_aupro_analytical_reference_fixture():
    """Closed-form analytical 10x10 reference test verifying exact continuous AUPRO@30 and AUPRO@5.

    Layout (100 pixels):
      - 80 negative pixels with distinct scores 1, 2, ..., 80
      - 2 positive regions of 10 pixels each:
        * Region 1: scores [101..110] -> always detected (PRO_1 = 1.0 for t < 101)
        * Region 2: scores [91..100] -> always detected (PRO_2 = 1.0 for t < 91) except wait:
          Let's place Region 2 at [65, 65, 65, 65, 65, 101, 102, 103, 104, 105] and Region 1 at [101..110]:
            - For all negative thresholds t in [65, 80] (FPR in [0, 16/80 = 0.20]): PRO = (1.0 + 0.5)/2 = 0.75 constantly!
              Specifically at alpha = 0.05 (FPR <= 0.05): PRO(f) = 0.75 identically -> AUPRO@5% = 75.0%!
            - At t = 64.5 (FPR moves from 15/80=0.1875 across neg=65 -> 16/80=0.20? Wait: t=65 has neg>65 = 80-65 = 15 -> FPR=15/80=0.1875; t=64 has neg>64 = 16 -> FPR=16/80=0.20):
              Since Region 2 ties with negative pixel 65 at score 65:
              At t >= 65: (FPR = 15/80 = 0.1875, PRO = 0.75).
              At t < 65 (neg 65 + 5 Region-2 pixels of score 65 jump together!): (FPR = 16/80 = 0.20, PRO = 1.0).
              Wait: for clean segment boundary interpolation at FPR = 0.30 (24/80 -> neg=57..80):
              Let Region 1 = [101..110] (PRO_1 = 1.0), Region 2 = [101..105, 65, 65, 50, 50, 50]:
              - FPR in [0, 0.1875]: PRO = (1.0 + 0.5)/2 = 0.75
              - Segment [0.1875, 0.20]: linear from (0.1875, 0.75) to (0.20, 0.85) -> avg = 0.80, width = 0.0125 -> area = 0.01
              - FPR in [0.20, 0.30]: neg scores 64..57 > 50, so PRO stays constant at 0.85! Width = 0.10 -> area = 0.085
              Total integral on [0, 0.30] = 0.1875*0.75 + 0.0125*0.80 + 0.10*0.85
                = 0.140625 + 0.010000 + 0.085000 = 0.235625
              Exact AUPRO@30% = (0.235625 / 0.30) * 100 = 78.54166666666667%!
              Exact AUPRO@5%  = 75.0%!
    """
    mask = np.zeros((1, 10, 10), dtype=np.uint8)
    amap = np.zeros((1, 10, 10), dtype=np.float64)
    # 8-connected separation: row 0-1 col 0-4 is Region 1 (10 px), row 8-9 col 5-9 is Region 2 (10 px)
    mask[0, 0:2, 0:5] = 1
    mask[0, 8:10, 5:10] = 1

    neg_vals = np.arange(1, 81, dtype=np.float64)
    amap[mask == 0] = neg_vals
    amap[0, 0:2, 0:5] = np.arange(101, 111, dtype=np.float64).reshape(2, 5)
    amap[0, 8:10, 5:10] = np.array([101, 102, 103, 104, 105, 65, 65, 50, 50, 50], dtype=np.float64).reshape(2, 5)

    res = compute_continuous_aupro(mask, amap, alphas=(0.30, 0.05))
    expected_30 = (0.235625 / 0.30) * 100.0
    expected_5 = 75.0
    assert abs(float(res[0.30]) - expected_30) < 1e-9, f"got {res[0.30]} vs {expected_30}"
    assert abs(float(res[0.05]) - expected_5) < 1e-9, f"got {res[0.05]} vs {expected_5}"

    # Verify constant map yields exact tie diagonal: alpha/2 * 100
    const_map = np.full((1, 10, 10), 0.5, dtype=np.float32)
    res_c = compute_continuous_aupro(mask, const_map, alphas=(0.30, 0.05))
    assert abs(float(res_c[0.30]) - 15.0) < 1e-9
    assert abs(float(res_c[0.05]) - 2.5) < 1e-9


def test_pr_metrics_distinctness_tpr_and_edge_cases():
    # Achievable TPR at FPR <= 0.01 check (matches SubspaceAD convention: 100 negatives, 63 positives)
    y = np.array([0] * 100 + [1] * 63, dtype=np.int64)
    s = np.concatenate([np.linspace(0.0, 0.5, 100), np.linspace(0.51, 1.0, 58), np.linspace(0.1, 0.4, 5)])
    assert abs(compute_tpr_at_fpr(y, s, 0.01) - (58.0 / 63.0 * 100.0)) < 1e-9
    assert compute_f1_max_oracle(y, s) > 90.0

    # Pixel PR metrics: AP vs AUPR vs adeval fallback explicitly distinguished
    rng = np.random.default_rng(7)
    gt_px = rng.integers(0, 2, size=5000, dtype=np.uint8)
    s_px = rng.uniform(0.0, 1.0, size=5000).astype(np.float32)
    s_px[gt_px == 1] += 0.3
    aupr_trap = compute_aupr_trapezoidal(gt_px, s_px)
    pr_adeval, backend = compute_pixel_pr_area_adeval(gt_px, s_px, strict_native_only=False)
    assert isinstance(pr_adeval, float) and backend in (
        "adeval_native",
        "binned_1024_fallback_unverified_vs_adeval_pkg",
    )
    assert math.isfinite(aupr_trap)

    na_val, na_bk = compute_pixel_pr_area_adeval(gt_px, s_px, strict_native_only=True)
    if backend != "adeval_native":
        assert str(na_val).startswith("n/a") and na_bk == "adeval_missing_strict_na"

    # Diagnostic logit-calibrated PRO + rank-metric invariance check
    masks = np.zeros((4, 32, 32), dtype=np.uint8)
    masks[2:, 10:20, 10:20] = 1
    amaps = rng.uniform(0.0, 0.0005, size=(4, 32, 32)).astype(np.float32)
    amaps[masks == 1] = rng.uniform(0.01, 0.4, size=int((masks == 1).sum())).astype(np.float32)
    amaps[2, 12:14, 12:14] = 0.9999
    diag = compute_diagnostic_logit_pro(masks, amaps)
    assert diag["classification"] == "DIAGNOSTIC ONLY"
    assert diag["rank_invariance_deltas"]["P-AUROC_abs_diff"] < 1e-6
    assert diag["rank_invariance_deltas"]["AUPRO@30_abs_diff"] < 1e-5

    # Image-only & Pixel-only NA_REASON handling + NaN/Inf rejection
    im_only = evaluate_category_full(
        category="brain",
        gt_labels=[0, 0, 1, 1],
        pred_scores=[0.1, 0.2, 0.8, 0.9],
        has_pixel_masks=False,
    )
    assert im_only["metrics"]["Pixel AUROC"] == NA_IMAGE_ONLY
    mean_im, _ = aggregate_macro_metrics({"brain": im_only}, has_image_labels=True, has_pixel_masks=False)
    assert mean_im["Pixel AUROC"] == NA_IMAGE_ONLY

    px_only = evaluate_category_full(
        category="skin",
        gt_labels=[1, 1, 1, 1],
        pred_scores=[0.7, 0.8, 0.6, 0.9],
        gt_masks=masks,
        anomaly_maps=amaps,
        has_pixel_masks=True,
    )
    assert px_only["metrics"]["Image AUROC"] == NA_PIXEL_ONLY
    mean_px, _ = aggregate_macro_metrics({"skin": px_only}, has_image_labels=False, has_pixel_masks=True)
    assert mean_px["Image AUROC"] == NA_PIXEL_ONLY
    assert len(mean_px) == len(ALL_14_METRICS) == 14

    bad_amaps = amaps.copy()
    bad_amaps[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        evaluate_category_full(
            category="bad", gt_labels=[0, 0, 1, 1], pred_scores=[0.1, 0.2, 0.8, 0.9],
            gt_masks=masks, anomaly_maps=bad_amaps, has_pixel_masks=True,
        )


def test_paper_reference_json_copied_valid():
    p = os.path.join(os.path.dirname(__file__), "paper_reference.json")
    assert os.path.isfile(p)
    data = json.load(open(p, "r", encoding="utf-8"))
    assert abs(data["table_1"]["pixel_level"]["MVTec-AD"]["methods"]["MRAD-TF"]["P-AUROC"] - 86.7) < 1e-6
    assert abs(data["table_1"]["image_level"]["VisA"]["methods"]["MRAD-CLIP"]["I-AUROC"] - 85.7) < 1e-6
