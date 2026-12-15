"""The shared 14-metric evaluator: one definition per metric, used for every method in this repository.

What: turns one class's image scores (and, where the dataset has pixel masks, its anomaly maps and masks) into the 14
metrics of the team's comparison table. Every metric is computed exactly from counts at each distinct score value, so
each definition below can be checked line by line against its reference (the tests do):
  Image (scores (N,), labels (N,) bool):
    I-AUROC      area under the ROC curve from (0, 0)                     = sklearn roc_auc_score
    I-AP         sum over thresholds of (recall gain) x precision          = sklearn average_precision_score
    I-AUPR       trapezoid area under sklearn's precision-recall curve     = sklearn auc(recall, precision) on
                 (it starts at recall 0, precision 1; one point per distinct threshold, highest first)
    I-F1max      max of 2PR / (P + R) over that curve (0 where P + R = 0)
    I-TPR@1%FPR  highest TPR among ROC points (from (0, 0)) with FPR <= 1 %; I-TPR@5%FPR the same at 5 %
  Pixel (maps (N, H, W), masks (N, H, W) bool; all pixels of all test images of the class):
    P-AUROC, P-AP, P-AUPR, P-F1max   as above, over pixels
    P-PRarea-adeval  the adeval package's auroc_and_aupr (v1.1.0, nstrips = 1000): 1001 float32 thresholds evenly
                 spaced between the class's lowest and highest map value, TP/FP = pixels >= threshold, precision 1
                 where nothing is predicted positive, trapezoid over recall
    AUPRO@30, AUPRO@5  MVTec AD's official AU-PRO: 8-connected ground-truth regions; PRO = mean over regions of the
                 covered fraction; FPR over all normal pixels; one point per distinct value from (0, 0); trapezoid up
                 to the limit with linear interpolation there; divided by the limit
    PRO@30-MRADgrid  MRAD's cal_pro_score (CROVO1026/MRAD@1fedf0e6 utils/metrics.py): 200 thresholds
                 np.arange(min, max, (max - min) / 200) in float64, pixel positive if > threshold, keep FPR < 0.3,
                 FPR min-max rescaled to [0, 1], trapezoid; NOT the same as AUPRO@30 (kept for comparison with MRAD)
All values are returned in percent ([0, 100]). A metric that is undefined for the inputs (one image class only, no
defect pixels, constant map, fewer than two grid points) is NaN; `reason()` says why.
Why: before this, AdaptCLIP/AnomalyVFM (fullmetrics.py, 10 metrics), MRAD (unified_metrics.py, 14) and SubspaceAD
(its notebook, 14) used different definitions for some metrics (AUPR ordering, the adeval area, AUPRO thresholds);
numbers from different methods were therefore not strictly comparable (owner request 2026-12-13: one evaluator).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

# 1.1.0 (2026-12-14): compact.save keeps image scores at float64 (1.0.0 rounded them to float32). Scoring a given
# file is unchanged, so 1.0.0 rows of files whose method produced float32 scores stay valid.
# 1.2.0 (2026-12-14): labels come from the canonical test set whenever every image of a file is in it (rows say so
# in label_source); a method's own labels are used only for images outside the canonical set.
# 1.3.0 (2026-12-14): Liver CT is scored with its masks and has a training pool (standard few-shot draws); a mask
# dataset scored without maps is no longer called mask-less in the reason column (wording only, no value changes).
# 1.3.1 (2026-12-15): a mask dataset's maps scored without masks (none given, none in the file) say so in the reason
# column instead of leaving it empty (wording only; no recorded row is affected: checked over every results file).
EVALUATOR_VERSION = "1.3.1"
IMAGE_METRICS = ("I-AUROC", "I-AP", "I-AUPR", "I-F1max", "I-TPR@1%FPR", "I-TPR@5%FPR")
PIXEL_METRICS = ("P-AUROC", "P-AP", "P-AUPR", "P-F1max", "P-PRarea-adeval", "AUPRO@30", "AUPRO@5", "PRO@30-MRADgrid")
METRICS = IMAGE_METRICS + PIXEL_METRICS
# The column names of the team's comparison table (Anomaly_Detection_Benchmark_Complete.xlsx, MRAD's METRICS.md).
TEAM_NAMES = {
    "I-AUROC": "Image AUROC", "I-AP": "Image AP", "I-AUPR": "Image AUPR", "I-F1max": "Image F1-max",
    "I-TPR@1%FPR": "Image TPR @1% FPR", "I-TPR@5%FPR": "Image TPR @5% FPR", "P-AUROC": "Pixel AUROC",
    "P-AP": "Pixel AP", "P-AUPR": "Pixel AUPR", "P-F1max": "Pixel F1-max", "P-PRarea-adeval": "Pixel PR area (adeval)",
    "AUPRO@30": "AUPRO @30%", "AUPRO@5": "AUPRO @5%", "PRO@30-MRADgrid": "PRO @30% (MRAD grid)",
}
ADEVAL_NSTRIPS = 1000
MRAD_GRID_STEPS = 200
MRAD_EXPECT_FPR = 0.3
STRUCTURE = np.ones((3, 3), dtype=int)  # 8-connectivity (MVTec AD, MRAD, SubspaceAD and fullmetrics all use it)
NAN = float("nan")


# ---------------------------------------------------------------- grouping by distinct value
def _float16_keys(v: np.ndarray) -> np.ndarray:
    """Order-preserving keys (0..65535) of finite float16 values; -0.0 is folded into +0.0 first."""
    bits = (v + np.float16(0)).view(np.uint16).astype(np.int32)  # x + 0 turns -0.0 into +0.0
    return np.where(bits & 0x8000, 0xFFFF - bits, bits | 0x8000)


def value_index(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct values (ascending, float64) and, per element, the index of its value.

    values: any shape, finite; float16 is indexed by its bits in O(n), other dtypes by sorting (np.unique).
    Returns (distinct (K,) float64, index (n,) int of values.ravel())."""
    v = np.asarray(values).ravel()
    if not np.isfinite(v).all():
        raise ValueError("scores or maps contain NaN or Inf")
    if v.dtype == np.float16:
        keys = _float16_keys(v)
        present = np.bincount(keys, minlength=65536) > 0
        remap = (np.cumsum(present) - 1).astype(np.int32)
        idx = np.nonzero(present)[0]
        distinct = np.where(idx >= 0x8000, idx - 0x8000, 0xFFFF - idx).astype(np.uint16).view(np.float16)
        return distinct.astype(np.float64), remap[keys]
    distinct, inv = np.unique(v.astype(np.float64), return_inverse=True)
    return distinct, inv.ravel()


def group_by_value(values: np.ndarray, weights: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Distinct values (ascending) and, per weight array (values' shape, bool or real), its sum per distinct value."""
    distinct, index = value_index(values)
    sums = []
    for w in weights:
        w = np.asarray(w).ravel()
        sums.append(np.bincount(index[w], minlength=len(distinct)).astype(np.float64) if w.dtype == bool
                    else np.bincount(index, weights=w.astype(np.float64), minlength=len(distinct)))
    return distinct, sums


# ---------------------------------------------------------------- metrics from per-value counts
def _curve_metrics(pos: np.ndarray, neg: np.ndarray) -> dict[str, float]:
    """AUROC, AP, AUPR, F1max, TPR@1% / @5% FPR from positive / negative counts per distinct value (ascending)."""
    pos, neg = pos[::-1], neg[::-1]  # highest threshold first, as sklearn
    tps, fps = np.cumsum(pos), np.cumsum(neg)
    n_pos, n_neg = tps[-1], fps[-1]
    if n_pos == 0 or n_neg == 0:
        return dict.fromkeys(("AUROC", "AP", "AUPR", "F1max", "TPR@1", "TPR@5"), NAN)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    precision = tps / (tps + fps)
    recall = tps / n_pos
    pr_sum = precision + recall
    f1 = np.where(pr_sum > 0, 2 * precision * recall / np.where(pr_sum > 0, pr_sum, 1.0), 0.0)
    rx = np.concatenate([[0.0], recall])  # sklearn's curve read from recall 0: (0, 1) then highest threshold first
    ry = np.concatenate([[1.0], precision])
    return {
        "AUROC": float(np.trapezoid(tpr, fpr)),
        "AP": float(np.sum(np.diff(rx) * precision)),
        "AUPR": float(np.trapezoid(ry, rx)),
        "F1max": float(max(f1.max(), 0.0)),
        "TPR@1": float(tpr[fpr <= 0.01].max()),
        "TPR@5": float(tpr[fpr <= 0.05].max()),
    }


def image_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """The 6 image metrics in percent. scores (N,) any real dtype (higher = more anomalous); labels (N,) 0/1 or bool."""
    s = np.asarray(scores)
    y = np.asarray(labels).astype(bool).ravel()
    if s.ravel().shape != y.shape:
        raise ValueError(f"scores {s.shape} and labels {y.shape} differ")
    _, (pos, neg) = group_by_value(s.astype(np.float64), [y, ~y])
    c = _curve_metrics(pos, neg)
    return {"I-AUROC": 100 * c["AUROC"], "I-AP": 100 * c["AP"], "I-AUPR": 100 * c["AUPR"],
            "I-F1max": 100 * c["F1max"], "I-TPR@1%FPR": 100 * c["TPR@1"], "I-TPR@5%FPR": 100 * c["TPR@5"]}


def region_weights(masks: np.ndarray) -> tuple[np.ndarray, int]:
    """Weight of each defect pixel: 1 / (area of its 8-connected region x number of regions of the class).

    masks (N, H, W) bool. Returns (weights of masks.ravel()[masks.ravel()] in that order (float64), number of regions).
    The weights sum to 1, so a cumulative sum over pixels above a threshold is the mean covered fraction (PRO)."""
    parts, n_regions = [], 0
    for k in range(masks.shape[0]):
        lab, n = ndimage.label(masks[k], structure=STRUCTURE)
        if n:
            inv = np.zeros(n + 1, dtype=np.float64)
            inv[1:] = 1.0 / np.bincount(lab.ravel())[1:]
            parts.append(inv[lab[masks[k]]])  # raster order of image k's defect pixels, as masks.ravel() has them
            n_regions += n
    w = np.concatenate(parts) if parts else np.zeros(0)
    return (w / n_regions if n_regions else w), n_regions


def _trapezoid_to(x: np.ndarray, y: np.ndarray, x_max: float) -> float:
    """Area under y(x) (x ascending) from x[0] to x_max with linear interpolation at x_max (MVTec AD's trapezoid)."""
    ins = int(np.searchsorted(x, x_max, side="right"))  # points with x <= x_max are x[:ins]
    area = float(np.trapezoid(y[:ins], x[:ins]))
    if x[ins - 1] < x_max and ins < len(x):
        y_at = y[ins - 1] + (y[ins] - y[ins - 1]) * (x_max - x[ins - 1]) / (x[ins] - x[ins - 1])
        area += 0.5 * (y_at + y[ins - 1]) * (x_max - x[ins - 1])
    return float(area)


def adeval_bins(lo: float, hi: float, nstrips: int = ADEVAL_NSTRIPS) -> np.ndarray:
    """adeval 1.1.0 _AccumulateStatCurve thresholds: float32 linspace(0, 1, nstrips + 1) * (hi - lo) + lo."""
    bins = np.linspace(0.0, 1.0, num=nstrips + 1, endpoint=True, dtype=np.float32)
    return bins * np.float32(hi - lo) + np.float32(lo)


def pixel_metrics(maps: np.ndarray, masks: np.ndarray) -> dict[str, float]:
    """The 8 pixel metrics in percent for one class. maps (N, H, W) real, higher = more anomalous; masks (N, H, W)."""
    maps = np.asarray(maps)
    masks = np.asarray(masks).astype(bool)
    if maps.shape != masks.shape or maps.ndim != 3:
        raise ValueError(f"maps {maps.shape} and masks {masks.shape} must both be (N, H, W)")
    out = dict.fromkeys(PIXEL_METRICS, NAN)
    if not masks.any() or masks.all():
        if not np.isfinite(maps).all():
            raise ValueError("maps contain NaN or Inf")
        return out
    rw, n_regions = region_weights(masks)
    distinct, index = value_index(maps)
    m = masks.ravel()
    k = len(distinct)
    pos = np.bincount(index[m], minlength=k).astype(np.float64)
    neg = np.bincount(index, minlength=k).astype(np.float64) - pos
    reg = np.bincount(index[m], weights=rw, minlength=k)
    c = _curve_metrics(pos, neg)
    out.update({"P-AUROC": 100 * c["AUROC"], "P-AP": 100 * c["AP"], "P-AUPR": 100 * c["AUPR"],
                "P-F1max": 100 * c["F1max"]})
    n_pos, n_neg = pos.sum(), neg.sum()
    lo, hi = float(distinct[0]), float(distinct[-1])
    # adeval: counts of pixels >= each float32 threshold (compared in float64, where the float32 bins are exact)
    if hi > lo:
        bins = adeval_bins(lo, hi).astype(np.float64)
        below = np.searchsorted(distinct, bins, side="left")  # distinct values < threshold: distinct[:below]
        cpos, cneg = np.concatenate([[0.0], np.cumsum(pos)]), np.concatenate([[0.0], np.cumsum(neg)])
        tp, fp = n_pos - cpos[below], n_neg - cneg[below]
        prec = np.where(tp + fp > 0, tp / np.where(tp + fp > 0, tp + fp, 1.0), 1.0)
        out["P-PRarea-adeval"] = 100 * float(np.trapezoid(prec[::-1], (tp / n_pos)[::-1]))
    # AUPRO: one (FPR, PRO) point per distinct value, highest first, from (0, 0)
    fpr = np.concatenate([[0.0], np.cumsum(neg[::-1]) / n_neg])
    pro = np.concatenate([[0.0], np.cumsum(reg[::-1])])
    fpr, pro = np.clip(fpr, 0.0, 1.0), np.clip(pro, 0.0, 1.0)
    for name, limit in (("AUPRO@30", 0.3), ("AUPRO@5", 0.05)):
        out[name] = 100 * _trapezoid_to(fpr, pro, limit) / limit
    out["PRO@30-MRADgrid"] = 100 * _mrad_grid_pro(distinct, neg, reg, n_regions)
    return out


def _mrad_grid_pro(distinct: np.ndarray, neg: np.ndarray, reg: np.ndarray, n_regions: int) -> float:
    """MRAD's cal_pro_score on per-value counts: 200-step float64 grid, '> threshold', FPR < 0.3 kept, rescaled."""
    lo, hi = float(distinct[0]), float(distinct[-1])
    if not hi > lo or n_regions == 0:
        return NAN
    ths = np.arange(lo, hi, (hi - lo) / MRAD_GRID_STEPS)
    upto = np.searchsorted(distinct, ths, side="right")  # values <= threshold: distinct[:upto]
    cneg, creg = np.concatenate([[0.0], np.cumsum(neg)]), np.concatenate([[0.0], np.cumsum(reg)])
    fprs = (neg.sum() - cneg[upto]) / neg.sum()
    pros = reg.sum() - creg[upto]
    keep = fprs < MRAD_EXPECT_FPR
    f, p = fprs[keep], pros[keep]
    if f.size < 2 or f.max() == f.min():
        return NAN
    f = (f - f.min()) / (f.max() - f.min())
    return float(-np.trapezoid(p, f))  # f falls as the threshold rises (sklearn's auc takes the same orientation)


def reason(metrics: dict[str, float], pixel_scored: bool, n_normal: int, n_anomalous: int,
           has_masks: bool = True) -> str:
    """Why metrics are missing ('' if none is): the n/a rules of MRAD's METRICS.md, worded once.
    pixel_scored: maps and ground-truth masks were both given; has_masks: the dataset has pixel ground truth at all
    (a dataset with masks scored without maps is not called mask-less: score.score_file adds "maps not saved")."""
    parts = []
    if n_normal == 0:
        parts.append("no normal test image (image metrics undefined)")
    elif n_anomalous == 0:
        parts.append("no anomalous test image (image metrics undefined)")
    if not has_masks:
        parts.append("dataset has no pixel masks (pixel metrics undefined)")
    elif pixel_scored:
        missing = [k for k in PIXEL_METRICS if np.isnan(metrics.get(k, NAN))]
        if missing:
            parts.append(f"{', '.join(missing)} undefined (degenerate masks or constant map)")
    return "n/a: " + "; ".join(parts) if parts else ""


def evaluate_class(scores=None, labels=None, maps=None, masks=None) -> dict[str, float]:
    """All 14 metrics of one class (NaN where the inputs do not define them). See image_metrics / pixel_metrics."""
    out = dict.fromkeys(METRICS, NAN)
    if scores is not None:
        out.update(image_metrics(scores, labels))
    if maps is not None and masks is not None:
        out.update(pixel_metrics(maps, masks))
    return out
