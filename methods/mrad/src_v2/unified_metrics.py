"""Complete 14-metric + Class 3 diagnostic evaluation engine for MRAD v2.

Implements the exact definitions documented in METRICS.md (Spec Sec. 4.2 & F2):
  - Class 1: Official paper-compatible 200-grid PRO (`PRO @30% (MRAD grid)`)
  - Class 2: Mathematically defined exact-domain continuous `AUPRO @30%` and `AUPRO @5%`
  - Class 3: DIAGNOSTIC ONLY (`PRO @30% (MRAD 200-grid, logit-calibrated)` + distribution stats)
  - Separate `AP` vs trapezoidal `AUPR` vs `Pixel PR area (adeval)` implementations
  - Descriptive-only `F1-max (Oracle F1 — descriptive)` and achievable `Image TPR @1% / @5% FPR`

Python 3.11-3.13 compatible syntax only.
"""

from __future__ import annotations

import importlib.util
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage
from scipy.special import logit as _scipy_logit
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

_HAS_SKIMAGE = importlib.util.find_spec("skimage") is not None
_HAS_ADEVAL = importlib.util.find_spec("adeval") is not None

ALL_14_METRICS: Tuple[str, ...] = (
    "Image AUROC",
    "Image F1-max",
    "Image AP",
    "Image AUPR",
    "Pixel AUROC",
    "Pixel F1-max",
    "Pixel AP",
    "Pixel PR area (adeval)",
    "Pixel AUPR",
    "AUPRO @30%",
    "PRO @30% (MRAD grid)",
    "AUPRO @5%",
    "Image TPR @1% FPR",
    "Image TPR @5% FPR",
)

IMAGE_METRICS: Tuple[str, ...] = (
    "Image AUROC",
    "Image F1-max",
    "Image AP",
    "Image AUPR",
    "Image TPR @1% FPR",
    "Image TPR @5% FPR",
)

PIXEL_METRICS: Tuple[str, ...] = (
    "Pixel AUROC",
    "Pixel F1-max",
    "Pixel AP",
    "Pixel PR area (adeval)",
    "Pixel AUPR",
    "AUPRO @30%",
    "PRO @30% (MRAD grid)",
    "AUPRO @5%",
)

NA_IMAGE_ONLY = "n/a (image-only dataset: no pixel GT masks)"
NA_PIXEL_ONLY = "n/a (pixel-only dataset: 0 normal test images, single image class)"

_STRUCT_8CONN = np.ones((3, 3), dtype=int)


def _label_regions(mask_2d: np.ndarray) -> np.ndarray:
    """Label 2D 8-connected components identically to skimage.measure.label(mask)."""
    mask_bin = np.asarray(mask_2d) > 0
    if _HAS_SKIMAGE:
        from skimage import measure  # type: ignore

        return measure.label(mask_bin)
    labeled, _ = ndimage.label(mask_bin, structure=_STRUCT_8CONN)
    return labeled


def _normalize_masks_and_amaps(
    masks: np.ndarray,
    amaps: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    m = np.asarray(masks)
    a = np.asarray(amaps)
    if m.ndim == 4 and m.shape[1] == 1:
        m = m.squeeze(1)
    if a.ndim == 4 and a.shape[1] == 1:
        a = a.squeeze(1)
    if m.ndim != 3 or a.ndim != 3:
        raise ValueError(f"Expected 3D (N, H, W) arrays, got masks={m.shape}, amaps={a.shape}")
    if m.shape != a.shape:
        raise ValueError(f"Shape mismatch: masks={m.shape} vs amaps={a.shape}")
    if m.shape[0] == 0:
        raise ValueError("Empty category: 0 images")
    if not np.all(np.isfinite(a)):
        raise ValueError("Non-finite (NaN or Inf) values detected in anomaly maps")
    m_bin = (m > 0.5).astype(np.uint8)
    return m_bin, a


def cal_pro_official_reference(
    masks: np.ndarray,
    amaps: np.ndarray,
    max_step: int = 200,
    expect_fpr: float = 0.3,
) -> Union[float, str]:
    """Reference implementation matching ref_repo_1fedf0e/utils/metrics.py:5-29 cal_pro_score.

    Returns percentage in [0, 100], or 'n/a (...)' if masks/FPR points are degenerate.
    """
    masks_bin, amaps_arr = _normalize_masks_and_amaps(masks, amaps)
    if int((masks_bin > 0).sum()) == 0 or int((masks_bin == 0).sum()) == 0:
        return "n/a (degenerate masks: 0 positive pixels or 0 negative pixels)"

    binary_amaps = np.zeros_like(amaps_arr, dtype=bool)
    min_th = amaps_arr.min()
    max_th = amaps_arr.max()
    if max_th <= min_th:
        return "n/a (degenerate official PRO: constant anomaly map with 0 FPR points < 0.3)"
    delta = (max_th - min_th) / max_step

    inverse_masks = 1 - masks_bin
    inv_sum = inverse_masks.sum()
    pros: List[float] = []
    fprs: List[float] = []

    for th in np.arange(min_th, max_th, delta):
        binary_amaps[amaps_arr <= th] = 0
        binary_amaps[amaps_arr > th] = 1
        pro: List[float] = []
        for binary_amap, mask in zip(binary_amaps, masks_bin):
            labeled = _label_regions(mask)
            max_id = int(labeled.max())
            for r in range(1, max_id + 1):
                reg_mask = labeled == r
                tp_pixels = binary_amap[reg_mask].sum()
                area = reg_mask.sum()
                pro.append(float(tp_pixels) / float(area))
        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        fpr = float(fp_pixels) / float(inv_sum)
        pros.append(float(np.array(pro).mean()))
        fprs.append(fpr)

    pros_arr = np.array(pros)
    fprs_arr = np.array(fprs)
    idxes = fprs_arr < expect_fpr
    if int(idxes.sum()) < 2:
        return "n/a (degenerate official PRO: fewer than 2 grid points below FPR=0.3)"
    fprs_sub = fprs_arr[idxes]
    denom = float(fprs_sub.max() - fprs_sub.min())
    if denom <= 1e-15:
        return "n/a (degenerate official PRO: zero FPR span below 0.3)"
    fprs_norm = (fprs_sub - fprs_sub.min()) / denom
    pro_auc = float(auc(fprs_norm, pros_arr[idxes]))
    return pro_auc * 100.0


def cal_pro_official_prelabeled_exact(
    masks: np.ndarray,
    amaps: np.ndarray,
    max_step: int = 200,
    expect_fpr: float = 0.3,
    *,
    return_diagnostics: bool = False,
) -> Union[float, str, Tuple[Union[float, str], Dict[str, Any]]]:
    """Pre-labeled exact accelerator for official MRAD 200-grid PRO.

    Labels 8-connected components ONCE per mask instead of 200x per category and counts
    exact `score > th` elements via np.searchsorted(sorted_vals, th, side='right').
    Mathematically identical (< 1e-12 delta) to ref_repo_1fedf0e/utils/metrics.py:cal_pro_score.
    """
    masks_bin, amaps_arr = _normalize_masks_and_amaps(masks, amaps)
    n_pos_px = int((masks_bin > 0).sum())
    n_neg_px = int((masks_bin == 0).sum())
    if n_pos_px == 0 or n_neg_px == 0:
        msg = "n/a (degenerate masks: 0 positive pixels or 0 negative pixels)"
        diag = {"n_valid_pts": 0, "fpr_min": None, "fpr_max": None, "fpr_coverage_ratio": 0.0, "n_regions": 0}
        return (msg, diag) if return_diagnostics else msg

    region_sorted_vals: List[np.ndarray] = []
    for mask, amap in zip(masks_bin, amaps_arr):
        labeled = _label_regions(mask)
        max_id = int(labeled.max())
        for r in range(1, max_id + 1):
            region_sorted_vals.append(np.sort(amap[labeled == r]))

    n_regions = len(region_sorted_vals)
    if n_regions == 0:
        msg = "n/a (degenerate masks: 0 positive connected components)"
        diag = {"n_valid_pts": 0, "fpr_min": None, "fpr_max": None, "fpr_coverage_ratio": 0.0, "n_regions": 0}
        return (msg, diag) if return_diagnostics else msg

    min_th = amaps_arr.min()
    max_th = amaps_arr.max()
    if max_th <= min_th:
        msg = "n/a (degenerate official PRO: constant anomaly map with 0 FPR points < 0.3)"
        diag = {"n_valid_pts": 0, "fpr_min": None, "fpr_max": None, "fpr_coverage_ratio": 0.0, "n_regions": n_regions}
        return (msg, diag) if return_diagnostics else msg

    delta = (max_th - min_th) / max_step
    ths = np.arange(min_th, max_th, delta)
    if len(ths) == 0:
        msg = "n/a (degenerate official PRO: empty threshold grid)"
        diag = {"n_valid_pts": 0, "fpr_min": None, "fpr_max": None, "fpr_coverage_ratio": 0.0, "n_regions": n_regions}
        return (msg, diag) if return_diagnostics else msg

    # Evaluate negative FPR and region TPR in identical per-threshold order
    neg_sorted = np.sort(amaps_arr[masks_bin == 0])
    inv_sum = float(neg_sorted.size)
    fprs_arr = (neg_sorted.size - np.searchsorted(neg_sorted, ths, side="right")).astype(np.float64) / inv_sum

    pro_matrix = np.empty((n_regions, len(ths)), dtype=np.float64)
    for ri, reg_vals in enumerate(region_sorted_vals):
        tp = reg_vals.size - np.searchsorted(reg_vals, ths, side="right")
        pro_matrix[ri] = tp.astype(np.float64) / float(reg_vals.size)
    pros_arr = pro_matrix.mean(axis=0)

    idxes = fprs_arr < expect_fpr
    n_valid = int(idxes.sum())
    if n_valid < 2:
        msg = "n/a (degenerate official PRO: fewer than 2 grid points below FPR=0.3)"
        diag = {
            "n_valid_pts": n_valid,
            "fpr_min": float(fprs_arr[idxes].min()) if n_valid else None,
            "fpr_max": float(fprs_arr[idxes].max()) if n_valid else None,
            "fpr_coverage_ratio": float(fprs_arr[idxes].max() / expect_fpr) if n_valid else 0.0,
            "n_regions": n_regions,
        }
        return (msg, diag) if return_diagnostics else msg

    fprs_sub = fprs_arr[idxes]
    f_min = float(fprs_sub.min())
    f_max = float(fprs_sub.max())
    denom = f_max - f_min
    if denom <= 1e-15:
        msg = "n/a (degenerate official PRO: zero FPR span below 0.3)"
        diag = {
            "n_valid_pts": n_valid,
            "fpr_min": f_min,
            "fpr_max": f_max,
            "fpr_coverage_ratio": f_max / expect_fpr,
            "n_regions": n_regions,
        }
        return (msg, diag) if return_diagnostics else msg

    fprs_norm = (fprs_sub - f_min) / denom
    pro_auc = float(auc(fprs_norm, pros_arr[idxes])) * 100.0
    diag = {
        "n_valid_pts": n_valid,
        "fpr_min": f_min,
        "fpr_max": f_max,
        "fpr_coverage_ratio": f_max / expect_fpr,
        "n_regions": n_regions,
    }
    return (pro_auc, diag) if return_diagnostics else pro_auc


def compute_continuous_aupro(
    masks: np.ndarray,
    amaps: np.ndarray,
    alphas: Sequence[float] = (0.30, 0.05),
) -> Dict[float, Union[float, str]]:
    """Mathematically defined continuous AUPRO@alpha over exact unique finite thresholds.

    See METRICS.md Sec. 2 (Class 2) for full mathematical derivation:
      - 2D 8-connected components, unweighted mean across all R regions
      - Exact unique finite score steps `amap > t`, ties grouped per unique score
      - Piecewise-linear interpolation at exact FPR = alpha
      - Trapezoidal AUC normalized by exact alpha: (1/alpha) * int_0^alpha PRO(f) df * 100
    """
    masks_bin, amaps_arr = _normalize_masks_and_amaps(masks, amaps)
    neg_scores = amaps_arr[masks_bin == 0].ravel()
    n_neg = int(neg_scores.size)
    if n_neg == 0 or int((masks_bin > 0).sum()) == 0:
        return {float(a): "n/a (degenerate masks: 0 positive pixels or 0 negative pixels)" for a in alphas}

    region_scores: List[np.ndarray] = []
    for mask, amap in zip(masks_bin, amaps_arr):
        labeled = _label_regions(mask)
        max_id = int(labeled.max())
        for r in range(1, max_id + 1):
            region_scores.append(amap[labeled == r].ravel())

    n_regions = len(region_scores)
    if n_regions == 0:
        return {float(a): "n/a (degenerate masks: 0 positive regions)" for a in alphas}

    if float(amaps_arr.max()) == float(amaps_arr.min()):
        # Constant anomaly map: PRO(f) = f on [0, 1], so (1/alpha) * int_0^alpha f df = alpha / 2
        return {float(a): (0.5 * float(a) * 100.0) for a in alphas}

    alpha_max = max(float(a) for a in alphas)
    if alpha_max <= 0.0 or alpha_max > 1.0:
        raise ValueError(f"Invalid alpha_max={alpha_max}; expected in (0, 1]")

    # Domain reduction only when negative pixel count is very large (> 2M), preserving exact straddling vertex > alpha_max
    s_cut: Optional[float] = None
    if n_neg > 2_000_000 and alpha_max < 1.0:
        need_neg = min(n_neg, int(math.floor(alpha_max * n_neg)) + 2)
        kth = max(0, n_neg - need_neg)
        s_cut_val = float(np.partition(neg_scores, kth)[kth])
        keep_neg_mask = neg_scores >= s_cut_val
        # Verify strictly exceeding alpha_max after including ties; if edge rounding, keep all
        if float(keep_neg_mask.sum()) / float(n_neg) > alpha_max:
            s_cut = s_cut_val
            neg_kept = neg_scores[keep_neg_mask]
        else:
            neg_kept = neg_scores
    else:
        neg_kept = neg_scores

    neg_delta = 1.0 / float(n_neg)
    event_scores_parts: List[np.ndarray] = [neg_kept.astype(np.float64, copy=False)]
    event_dfpr_parts: List[np.ndarray] = [np.full(neg_kept.size, neg_delta, dtype=np.float64)]
    event_dpro_parts: List[np.ndarray] = [np.zeros(neg_kept.size, dtype=np.float64)]

    for reg_arr in region_scores:
        if s_cut is not None:
            reg_kept = reg_arr[reg_arr >= s_cut]
        else:
            reg_kept = reg_arr
        if reg_kept.size == 0:
            continue
        reg_delta = 1.0 / (float(n_regions) * float(reg_arr.size))
        event_scores_parts.append(reg_kept.astype(np.float64, copy=False))
        event_dfpr_parts.append(np.zeros(reg_kept.size, dtype=np.float64))
        event_dpro_parts.append(np.full(reg_kept.size, reg_delta, dtype=np.float64))

    all_scores = np.concatenate(event_scores_parts)
    all_dfpr = np.concatenate(event_dfpr_parts)
    all_dpro = np.concatenate(event_dpro_parts)

    # Sort descending by score so thresholds sweep from +inf down to -inf
    order = np.argsort(-all_scores, kind="mergesort")
    s_sorted = all_scores[order]
    dfpr_sorted = all_dfpr[order]
    dpro_sorted = all_dpro[order]

    # Collapse exact score ties
    is_new_group = np.empty(s_sorted.size, dtype=bool)
    is_new_group[0] = True
    is_new_group[1:] = s_sorted[1:] != s_sorted[:-1]
    group_starts = np.flatnonzero(is_new_group)

    dfpr_grouped = np.add.reduceat(dfpr_sorted, group_starts)
    dpro_grouped = np.add.reduceat(dpro_sorted, group_starts)

    fpr_curve = np.empty(dfpr_grouped.size + 1, dtype=np.float64)
    pro_curve = np.empty(dpro_grouped.size + 1, dtype=np.float64)
    fpr_curve[0] = 0.0
    pro_curve[0] = 0.0
    np.cumsum(dfpr_grouped, out=fpr_curve[1:])
    np.cumsum(dpro_grouped, out=pro_curve[1:])

    # Ensure exact right endpoint if full domain kept and tiny float drift occurred
    if s_cut is None:
        fpr_curve[-1] = min(1.0, max(fpr_curve[-1], 1.0 - 1e-12))
        pro_curve[-1] = min(1.0, max(pro_curve[-1], 1.0 - 1e-12))

    out: Dict[float, Union[float, str]] = {}
    for alpha in alphas:
        a = float(alpha)
        # Find vertices with fpr <= a
        idx_le = np.flatnonzero(fpr_curve <= a)
        last_le = int(idx_le[-1])
        f_pts = fpr_curve[: last_le + 1].tolist()
        p_pts = pro_curve[: last_le + 1].tolist()
        if fpr_curve[last_le] < a:
            # First vertex strictly > a
            nxt = last_le + 1
            if nxt >= len(fpr_curve):
                # Only possible if a == 1.0 with slight underflow
                f_pts.append(a)
                p_pts.append(p_pts[-1])
            else:
                f0, p0 = float(fpr_curve[last_le]), float(pro_curve[last_le])
                f1, p1 = float(fpr_curve[nxt]), float(pro_curve[nxt])
                slope = (p1 - p0) / (f1 - f0) if f1 > f0 else 0.0
                p_at_a = p0 + (a - f0) * slope
                f_pts.append(a)
                p_pts.append(p_at_a)
        area = float(auc(np.asarray(f_pts, dtype=np.float64), np.asarray(p_pts, dtype=np.float64)))
        out[a] = (area / a) * 100.0
    return out


def compute_f1_max_oracle(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """F1-max (Oracle F1 — descriptive only; never returns or exports a deployable threshold)."""
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    denom = precision + recall
    f1 = np.zeros_like(denom, dtype=np.float64)
    valid = denom > 0.0
    f1[valid] = (2.0 * precision[valid] * recall[valid]) / denom[valid]
    return float(np.max(f1)) * 100.0


def compute_aupr_trapezoidal(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Trapezoidal PR-AUC (AUPR) over precision_recall_curve recall axis [0, 1]."""
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    return float(auc(recall[::-1], precision[::-1])) * 100.0


def compute_adeval_style_binned_pr_area(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_bins: int = 1024,
) -> float:
    """Dedicated 1,024-bin histogram trapezoidal PR area (distinct from AP and AUPR).

    Used ONLY when the native `adeval` package is unavailable, and explicitly tagged
    `adeval_backend = 'binned_1024_fallback_unverified_vs_adeval_pkg'` in metadata.
    """
    y = np.asarray(y_true, dtype=np.uint8).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    total_pos = int((y > 0).sum())
    if total_pos == 0:
        return 0.0
    s_min = float(s.min())
    s_max = float(s.max())
    if s_max <= s_min:
        base_prec = float(total_pos) / float(y.size)
        return base_prec * 100.0

    # Uniform bin edges across [s_min, s_max] -> cumulative TP & predicted positives from top bin down
    edges = np.linspace(s_min, s_max, n_bins + 1, dtype=np.float64)
    edges[-1] = np.nextafter(s_max, np.inf)
    bin_idx = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, n_bins - 1)
    pos_counts = np.bincount(bin_idx[y > 0], minlength=n_bins).astype(np.float64)
    all_counts = np.bincount(bin_idx, minlength=n_bins).astype(np.float64)

    cum_tp = np.cumsum(pos_counts[::-1])
    cum_pred = np.cumsum(all_counts[::-1])
    valid = cum_pred > 0.0
    recalls = cum_tp[valid] / float(total_pos)
    precisions = cum_tp[valid] / cum_pred[valid]

    rec_curve = np.concatenate(([0.0], recalls))
    prec_curve = np.concatenate(([precisions[0]] if precisions.size > 0 else [1.0], precisions))
    return float(auc(rec_curve, prec_curve)) * 100.0


def compute_pixel_pr_area_adeval(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    strict_native_only: bool = False,
) -> Tuple[Union[float, str], str]:
    """Compute Pixel PR area using native `adeval` if installed, else explicit binned fallback."""
    if _HAS_ADEVAL:
        import adeval  # type: ignore

        y_bin = np.asarray(y_true, dtype=np.uint8).ravel()
        s_arr = np.asarray(y_score, dtype=np.float32).ravel()
        # Try common adeval PR-area APIs cleanly
        if hasattr(adeval, "pr_auc") and callable(adeval.pr_auc):
            val = float(adeval.pr_auc(y_bin, s_arr)) * 100.0
            return val, "adeval_native"
        if hasattr(adeval, "aupr") and callable(adeval.aupr):
            val = float(adeval.aupr(y_bin, s_arr)) * 100.0
            return val, "adeval_native"
    if strict_native_only:
        return "n/a (adeval package not installed)", "adeval_missing_strict_na"
    return compute_adeval_style_binned_pr_area(y_true, y_score), "binned_1024_fallback_unverified_vs_adeval_pkg"


def compute_tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> float:
    """Exact achievable step-function max TPR subject to FPR <= target_fpr."""
    fpr, tpr, _ = roc_curve(y_true, y_score, drop_intermediate=False)
    valid = fpr <= float(target_fpr)
    if not np.any(valid):
        return 0.0
    return float(np.max(tpr[valid])) * 100.0


def compute_image_metrics_dict(
    y_true: Sequence[int],
    y_score: Sequence[float],
) -> Dict[str, Union[float, str]]:
    """Compute all 6 Team PDF image-level metrics on finite labels/scores."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    if yt.size != ys.size or yt.size == 0:
        raise ValueError(f"Invalid image score lengths: yt={yt.size}, ys={ys.size}")
    if not np.all(np.isfinite(ys)):
        raise ValueError("Non-finite (NaN or Inf) values detected in image scores")
    if len(np.unique(yt)) < 2:
        return {m: NA_PIXEL_ONLY for m in IMAGE_METRICS}

    return {
        "Image AUROC": float(roc_auc_score(yt, ys)) * 100.0,
        "Image F1-max": compute_f1_max_oracle(yt, ys),
        "Image AP": float(average_precision_score(yt, ys)) * 100.0,
        "Image AUPR": compute_aupr_trapezoidal(yt, ys),
        "Image TPR @1% FPR": compute_tpr_at_fpr(yt, ys, 0.01),
        "Image TPR @5% FPR": compute_tpr_at_fpr(yt, ys, 0.05),
    }


def compute_score_distribution_stats(amaps: np.ndarray) -> Dict[str, Any]:
    """Full-category distribution & tie statistics (no sampling) for F2 diagnostics."""
    arr_f32 = np.asarray(amaps, dtype=np.float32).ravel()
    q_probs = [0.0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999, 1.0]
    q_names = ["min", "p01", "p05", "p25", "p50", "p75", "p90", "p95", "p99", "p999", "max"]
    qs = np.quantile(arr_f32.astype(np.float64, copy=False), q_probs)
    stats: Dict[str, Any] = {name: float(val) for name, val in zip(q_names, qs)}
    stats.update({
        "n_pixels": int(arr_f32.size),
        "dtype": str(np.asarray(amaps).dtype),
        "frac_eq_0": float((arr_f32 == 0.0).mean()),
        "frac_eq_1": float((arr_f32 == 1.0).mean()),
        "frac_lt_0p005": float((arr_f32 < 0.005).mean()),
        "frac_lt_0p01": float((arr_f32 < 0.01).mean()),
        "frac_0p05_to_0p95": float(((arr_f32 >= 0.05) & (arr_f32 <= 0.95)).mean()),
        "frac_gt_0p99": float((arr_f32 > 0.99).mean()),
    })
    return stats


def compute_diagnostic_logit_pro(
    masks: np.ndarray,
    amaps: np.ndarray,
    *,
    amaps_f64: Optional[np.ndarray] = None,
    ref_p_auroc: Optional[float] = None,
    ref_p_ap: Optional[float] = None,
    ref_aupro30: Optional[Union[float, str]] = None,
) -> Dict[str, Any]:
    """Compute Class 3 DIAGNOSTIC ONLY logit-calibrated 200-grid PRO + invariance checks."""
    masks_bin, amaps_arr = _normalize_masks_and_amaps(masks, amaps)
    dist_stats = compute_score_distribution_stats(amaps_arr)
    has_f32_ties = (dist_stats["frac_eq_0"] > 0.0) or (dist_stats["frac_eq_1"] > 0.0)

    if amaps_f64 is not None and has_f32_ties:
        _, ref_src = _normalize_masks_and_amaps(masks_bin, amaps_f64)
        src_mode = "live_float64_probability_logit"
        clipped = np.clip(ref_src.astype(np.float64, copy=False), 1e-300, 1.0 - 1e-16)
    else:
        ref_src = amaps_arr
        src_mode = "float32_clipped_logit_1e-7"
        clipped = np.clip(ref_src.astype(np.float64, copy=False), 1e-7, 1.0 - 1e-7)

    logit_map = _scipy_logit(clipped)
    if not np.all(np.isfinite(logit_map)):
        raise ValueError("Non-finite values produced during diagnostic logit calibration")

    pro_logit, diag_logit = cal_pro_official_prelabeled_exact(masks_bin, logit_map, return_diagnostics=True)

    # Verify monotone rank invariance against reference source
    y_flat = masks_bin.ravel()
    invariance_deltas: Dict[str, Optional[float]] = {}
    if int((y_flat > 0).sum()) > 0 and int((y_flat == 0).sum()) > 0:
        logit_flat = logit_map.ravel()
        logit_p_auroc = float(roc_auc_score(y_flat, logit_flat)) * 100.0
        logit_p_ap = float(average_precision_score(y_flat, logit_flat)) * 100.0
        logit_aupro30 = compute_continuous_aupro(masks_bin, logit_map, alphas=(0.30,))[0.30]

        base_p_auroc = ref_p_auroc if (ref_p_auroc is not None and amaps_f64 is None) else (
            float(roc_auc_score(y_flat, ref_src.ravel())) * 100.0
        )
        base_p_ap = ref_p_ap if (ref_p_ap is not None and amaps_f64 is None) else (
            float(average_precision_score(y_flat, ref_src.ravel())) * 100.0
        )
        base_aupro30 = ref_aupro30 if (ref_aupro30 is not None and amaps_f64 is None) else (
            compute_continuous_aupro(masks_bin, ref_src, alphas=(0.30,))[0.30]
        )

        invariance_deltas["P-AUROC_abs_diff"] = abs(logit_p_auroc - float(base_p_auroc))
        invariance_deltas["P-AP_abs_diff"] = abs(logit_p_ap - float(base_p_ap))
        if isinstance(logit_aupro30, (int, float)) and isinstance(base_aupro30, (int, float)):
            invariance_deltas["AUPRO@30_abs_diff"] = abs(float(logit_aupro30) - float(base_aupro30))
        else:
            invariance_deltas["AUPRO@30_abs_diff"] = None

    return {
        "classification": "DIAGNOSTIC ONLY",
        "source_mode": src_mode,
        "float32_ties_present": bool(has_f32_ties),
        "PRO @30% (MRAD 200-grid, logit-calibrated)": pro_logit,
        "logit_grid_diagnostics": diag_logit,
        "distribution_stats": dist_stats,
        "rank_invariance_deltas": invariance_deltas,
        "f2_guardrail": (
            "DIAGNOSTIC ONLY: Never substitute for Class 1 official PRO @30% (MRAD grid) in headline comparisons. "
            "Difference vs Class 1 shows metric-protocol sensitivity on these maps, not causal training proof."
        ),
    }


def evaluate_category_full(
    *,
    category: str,
    gt_labels: Sequence[int],
    pred_scores: Sequence[float],
    gt_masks: Optional[np.ndarray] = None,
    anomaly_maps: Optional[np.ndarray] = None,
    has_pixel_masks: bool = True,
    amaps_f64: Optional[np.ndarray] = None,
    strict_native_adeval: bool = False,
    verify_official_pro_canary: bool = False,
) -> Dict[str, Any]:
    """Evaluate one category across all applicable 14 metrics + Class 3 F2 diagnostics."""
    n_imgs = len(gt_labels)
    if len(pred_scores) != n_imgs or n_imgs == 0:
        raise ValueError(f"[{category}] Invalid sample count: gt={n_imgs}, pred={len(pred_scores)}")

    metrics: Dict[str, Union[float, str]] = {}
    img_res = compute_image_metrics_dict(gt_labels, pred_scores)
    metrics.update(img_res)

    pro_grid_diag: Dict[str, Any] = {}
    diag_only: Dict[str, Any] = {}
    adeval_backend = "not_applicable"
    canary_pro_diff: Optional[float] = None

    if not has_pixel_masks or gt_masks is None or anomaly_maps is None:
        for pm in PIXEL_METRICS:
            metrics[pm] = NA_IMAGE_ONLY
    else:
        masks_bin, amaps_arr = _normalize_masks_and_amaps(gt_masks, anomaly_maps)
        if masks_bin.shape[0] != n_imgs:
            raise ValueError(f"[{category}] Image count ({n_imgs}) != mask count ({masks_bin.shape[0]})")
        y_px = masks_bin.ravel()
        s_px = amaps_arr.ravel()
        if len(np.unique(y_px)) < 2:
            for pm in PIXEL_METRICS:
                metrics[pm] = "n/a (degenerate masks: 0 positive pixels or 0 negative pixels)"
            diag_only = {
                "classification": "DIAGNOSTIC ONLY",
                "distribution_stats": compute_score_distribution_stats(amaps_arr),
                "note": "degenerate pixel masks in category",
            }
        else:
            p_auroc = float(roc_auc_score(y_px, s_px)) * 100.0
            p_f1 = compute_f1_max_oracle(y_px, s_px)
            p_ap = float(average_precision_score(y_px, s_px)) * 100.0
            p_aupr = compute_aupr_trapezoidal(y_px, s_px)
            p_adeval, adeval_backend = compute_pixel_pr_area_adeval(
                y_px, s_px, strict_native_only=strict_native_adeval
            )
            cont_res = compute_continuous_aupro(masks_bin, amaps_arr, alphas=(0.30, 0.05))
            off_pro, pro_grid_diag = cal_pro_official_prelabeled_exact(
                masks_bin, amaps_arr, max_step=200, expect_fpr=0.3, return_diagnostics=True
            )
            if verify_official_pro_canary:
                ref_pro = cal_pro_official_reference(masks_bin, amaps_arr, max_step=200, expect_fpr=0.3)
                if isinstance(off_pro, float) and isinstance(ref_pro, float):
                    canary_pro_diff = abs(off_pro - ref_pro)

            metrics["Pixel AUROC"] = p_auroc
            metrics["Pixel F1-max"] = p_f1
            metrics["Pixel AP"] = p_ap
            metrics["Pixel PR area (adeval)"] = p_adeval
            metrics["Pixel AUPR"] = p_aupr
            metrics["AUPRO @30%"] = cont_res[0.30]
            metrics["PRO @30% (MRAD grid)"] = off_pro
            metrics["AUPRO @5%"] = cont_res[0.05]

            diag_only = compute_diagnostic_logit_pro(
                masks_bin,
                amaps_arr,
                amaps_f64=amaps_f64,
                ref_p_auroc=p_auroc,
                ref_p_ap=p_ap,
                ref_aupro30=cont_res[0.30],
            )
            diag_only["official_200grid_diagnostics"] = pro_grid_diag

    return {
        "category": category,
        "n_images": n_imgs,
        "n_normal": int(sum(1 for x in gt_labels if int(x) == 0)),
        "n_anomaly": int(sum(1 for x in gt_labels if int(x) == 1)),
        "metrics": metrics,
        "adeval_backend": adeval_backend,
        "official_pro_canary_abs_diff": canary_pro_diff,
        "diagnostic_only": diag_only,
    }


def aggregate_macro_metrics(
    per_category_results: Dict[str, Dict[str, Any]],
    *,
    has_image_labels: bool = True,
    has_pixel_masks: bool = True,
) -> Tuple[Dict[str, Union[float, str]], Dict[str, Optional[float]]]:
    """Compute unweighted macro mean and std across valid categories for all 14 metrics."""
    mean_out: Dict[str, Union[float, str]] = {}
    std_out: Dict[str, Optional[float]] = {}

    for m in ALL_14_METRICS:
        if m in IMAGE_METRICS and not has_image_labels:
            mean_out[m] = NA_PIXEL_ONLY
            std_out[m] = None
            continue
        if m in PIXEL_METRICS and not has_pixel_masks:
            mean_out[m] = NA_IMAGE_ONLY
            std_out[m] = None
            continue

        vals: List[float] = []
        na_msgs: List[str] = []
        for cat_res in per_category_results.values():
            v = cat_res["metrics"].get(m)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                vals.append(float(v))
            elif isinstance(v, str):
                na_msgs.append(v)

        if vals:
            mean_out[m] = round(float(np.mean(vals)), 4)
            std_out[m] = round(float(np.std(vals)), 4)
        else:
            mean_out[m] = na_msgs[0] if na_msgs else "n/a (no valid categories)"
            std_out[m] = None

    return mean_out, std_out
