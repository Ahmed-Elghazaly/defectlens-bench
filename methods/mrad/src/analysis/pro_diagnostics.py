"""CPU post-hoc PRO threshold/quantile diagnostics (Part VII §19B).

Preserves the pinned repo's official 200-step linear PRO formula as primary reference while
providing separate diagnostic variants (1000-step linear, all-pixel quantiles, normal-pixel
quantiles, true [0, 0.3] area normalization) to expose threshold-discretization cliffs.
"""

from __future__ import annotations

import glob
import os
from typing import Any, Dict, List, Optional

import numpy as np
from scipy import ndimage
from sklearn.metrics import auc, roc_auc_score


def _extract_region_sorted_values(masks: np.ndarray, amaps: np.ndarray) -> List[np.ndarray]:
    """Extract sorted anomaly scores inside each 8-connected GT region (matches skimage.measure.label default)."""
    struct = np.ones((3, 3), dtype=int)
    region_vals: List[np.ndarray] = []
    for mask, amap in zip(masks, amaps):
        labeled, num = ndimage.label(mask > 0, structure=struct)
        for r in range(1, num + 1):
            region_vals.append(np.sort(amap[labeled == r]))
    return region_vals


def _eval_thresholds(
    ths: np.ndarray,
    neg_sorted: np.ndarray,
    region_sorted_vals: List[np.ndarray],
    expect_fpr: float = 0.3,
) -> Dict[str, Any]:
    inv_sum = neg_sorted.size
    if inv_sum == 0 or len(ths) == 0:
        return {"pro_official_norm": None, "pro_true_div_expect_fpr": None, "n_valid_pts": 0, "fpr_min": None, "fpr_max": None}

    # Count of pixels strictly > th via searchsorted(side='right') — exact match to amaps > th
    fprs = (inv_sum - np.searchsorted(neg_sorted, ths, side="right")) / inv_sum
    if region_sorted_vals:
        pro_sum = np.zeros(len(ths), dtype=np.float64)
        for vals in region_sorted_vals:
            tp = vals.size - np.searchsorted(vals, ths, side="right")
            pro_sum += tp / vals.size
        pros = pro_sum / len(region_sorted_vals)
    else:
        pros = np.zeros(len(ths), dtype=np.float64)

    idx = fprs < expect_fpr
    n_valid = int(idx.sum())
    if n_valid < 2:
        return {
            "pro_official_norm": None,
            "pro_true_div_expect_fpr": None,
            "n_valid_pts": n_valid,
            "fpr_min": float(fprs[idx].min()) if n_valid else None,
            "fpr_max": float(fprs[idx].max()) if n_valid else None,
        }

    f_sub = fprs[idx]
    p_sub = pros[idx]
    f_min, f_max = float(f_sub.min()), float(f_sub.max())
    if f_max - f_min <= 1e-12:
        return {
            "pro_official_norm": None,
            "pro_true_div_expect_fpr": None,
            "n_valid_pts": n_valid,
            "fpr_min": round(f_min, 6),
            "fpr_max": round(f_max, 6),
        }

    # Official utils/metrics.py normalization: (fprs - fprs.min()) / (fprs.max() - fprs.min())
    f_norm = (f_sub - f_min) / (f_max - f_min)
    ord_n = np.argsort(f_norm)
    pro_official = float(auc(f_norm[ord_n], p_sub[ord_n]))

    # True integral over [0, expect_fpr] divided by expect_fpr (with left endpoint at 0 and right clip at expect_fpr)
    ord_r = np.argsort(f_sub)
    f_sorted, p_sorted = f_sub[ord_r], p_sub[ord_r]
    # Add exact boundary interpolation at fpr=expect_fpr if points exist on both sides
    all_ord = np.argsort(fprs)
    f_all, p_all = fprs[all_ord], pros[all_ord]
    f_curve = [0.0] + f_sorted.tolist()
    p_curve = [float(p_sorted[0])] + p_sorted.tolist()
    if f_all[-1] >= expect_fpr:
        p_at_cut = float(np.interp(expect_fpr, f_all, p_all))
        f_curve.append(expect_fpr)
        p_curve.append(p_at_cut)
    pro_true = float(auc(np.array(f_curve), np.array(p_curve)) / expect_fpr)

    return {
        "pro_official_norm": round(pro_official * 100.0, 3),
        "pro_true_div_expect_fpr": round(pro_true * 100.0, 3),
        "n_valid_pts": n_valid,
        "fpr_min": round(f_min, 6),
        "fpr_max": round(f_max, 6),
        "fpr_coverage_ratio_of_0p3": round(f_max / expect_fpr, 4),
    }


def compute_pro_variants(
    masks: np.ndarray,
    amaps: np.ndarray,
    *,
    expect_fpr: float = 0.3,
) -> Dict[str, Any]:
    """Compare official 200-step linear PRO against 1000-step linear and quantile diagnostics."""
    masks_bin = (np.asarray(masks) > 0).astype(np.uint8)
    amaps_f = np.asarray(amaps, dtype=np.float32)
    if masks_bin.ndim == 4 and masks_bin.shape[1] == 1:
        masks_bin = masks_bin.squeeze(1)
    if amaps_f.ndim == 4 and amaps_f.shape[1] == 1:
        amaps_f = amaps_f.squeeze(1)

    region_vals = _extract_region_sorted_values(masks_bin, amaps_f)
    neg_sorted = np.sort(amaps_f[masks_bin == 0])
    min_th, max_th = float(amaps_f.min()), float(amaps_f.max())

    # 1. Official 200 linearly spaced thresholds (matches utils/metrics.py verbatim)
    ths_lin_200 = np.arange(min_th, max_th, (max_th - min_th) / 200.0) if max_th > min_th else np.array([min_th])
    # 2. High-density 1000 linearly spaced thresholds
    ths_lin_1000 = np.arange(min_th, max_th, (max_th - min_th) / 1000.0) if max_th > min_th else np.array([min_th])
    # 3. 200 all-pixel quantile thresholds
    ths_all_q200 = np.unique(np.quantile(amaps_f, np.linspace(0.0, 1.0, 201)[:-1]))
    # 4. 200 normal-pixel quantile thresholds focused across FPR in [0, 0.35]
    ths_neg_q200 = np.unique(np.quantile(neg_sorted, np.linspace(0.65, 0.9999, 200))) if neg_sorted.size else np.array([min_th])

    qs = np.quantile(amaps_f, [0.0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999, 1.0])
    q_names = ["min", "p01", "p05", "p25", "p50", "p75", "p90", "p95", "p99", "p999", "max"]

    has_both = (masks_bin.sum() > 0) and ((masks_bin == 0).sum() > 0)
    p_auroc = round(float(roc_auc_score(masks_bin.ravel(), amaps_f.ravel())) * 100.0, 3) if has_both else None

    res_lin200 = _eval_thresholds(ths_lin_200, neg_sorted, region_vals, expect_fpr)
    res_lin1000 = _eval_thresholds(ths_lin_1000, neg_sorted, region_vals, expect_fpr)
    res_allq200 = _eval_thresholds(ths_all_q200, neg_sorted, region_vals, expect_fpr)
    res_negq200 = _eval_thresholds(ths_neg_q200, neg_sorted, region_vals, expect_fpr)

    discretization_cliff_detected = bool(
        res_lin200["fpr_max"] is not None
        and res_lin200["fpr_max"] < 0.15
        and res_negq200["pro_official_norm"] is not None
        and res_lin200["pro_official_norm"] is not None
        and (res_negq200["pro_official_norm"] - res_lin200["pro_official_norm"]) >= 5.0
    )

    return {
        "n_images": int(amaps_f.shape[0]),
        "n_regions": len(region_vals),
        "p_auroc": p_auroc,
        "distribution": {
            **{k: round(float(v), 6) for k, v in zip(q_names, qs)},
            "frac_lt_0.005": round(float((amaps_f < 0.005).mean()), 5),
            "frac_lt_0.01": round(float((amaps_f < 0.01).mean()), 5),
            "frac_0.05_to_0.95": round(float(((amaps_f >= 0.05) & (amaps_f <= 0.95)).mean()), 5),
            "frac_gt_0.99": round(float((amaps_f > 0.99).mean()), 5),
        },
        "official_linear_200": res_lin200,
        "diagnostic_linear_1000": res_lin1000,
        "diagnostic_all_quantile_200": res_allq200,
        "diagnostic_neg_quantile_200": res_negq200,
        "discretization_cliff_detected": discretization_cliff_detected,
    }


def analyze_npz_directory_pro(
    maps_dir: str,
    *,
    categories: Optional[List[str]] = None,
    expect_fpr: float = 0.3,
) -> Dict[str, Any]:
    """Run PRO threshold diagnostics across all .npz anomaly maps saved in a results/*/maps folder."""
    files = sorted(glob.glob(os.path.join(maps_dir, "*.npz")))
    if not files:
        return {"maps_dir": maps_dir, "error": "No .npz files found", "per_category": {}}

    grouped: Dict[str, Dict[str, Any]] = {}
    dtypes_seen = set()
    for f in files:
        with np.load(f) as z:
            cls = str(z["cls"])
            if categories and cls not in categories:
                continue
            dtypes_seen.add(str(z["amap"].dtype))
            rec = grouped.setdefault(cls, {"amaps": [], "gts": []})
            rec["amaps"].append(z["amap"].astype(np.float32))
            rec["gts"].append(z["gt"].astype(np.uint8))

    per_cat: Dict[str, Any] = {}
    for cls, rec in sorted(grouped.items()):
        amaps = np.stack(rec["amaps"], axis=0)
        gts = np.stack(rec["gts"], axis=0)
        per_cat[cls] = compute_pro_variants(gts, amaps, expect_fpr=expect_fpr)

    return {
        "maps_dir": maps_dir,
        "source_dtypes": sorted(dtypes_seen),
        "float16_precision_warning": "float16" in dtypes_seen,
        "categories_analyzed": sorted(per_cat.keys()),
        "per_category": per_cat,
    }
