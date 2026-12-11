"""Shared 10-metric evaluator for AdaptCLIP-Repro and AnomalyVFM-Repro (one file, copied byte for byte into both).

What it does: turns one class's image scores and pixel anomaly maps into the 10 metrics the owner chose on
2026-12-07 (I-AUROC, I-AP, I-F1max, P-AUROC, P-AP, P-F1max, AUPRO@30% and @5% FPR, image TPR@1% and @5% FPR),
plus two parity-only columns (I-AUPR-trapz, P-AUPR-trapz) that reproduce AdaptCLIP's recorded "AP" (torchmetrics'
trapezoid area under the precision-recall curve). It also writes the compact 256x256 float16 maps that let later
metrics be computed on a CPU without rerunning a model.

Why one file: both models must be scored by the same code. Each repo keeps its own map resolution and score
(AdaptCLIP 518x518 smoothed maps, AnomalyVFM 96x96 pooled maps), because the parity gate requires the metrics each
repo already recorded to come out again; only the metric code is shared.

Definitions (all exact on the distinct score values, as scikit-learn and torchmetrics do):
- AUROC: trapezoid area under (FPR, TPR) starting at (0, 0).
- AP: average precision, sum over thresholds of (recall gain) x precision (scikit-learn's average_precision_score).
- F1max: max of 2PR / (P + R + 1e-10) over the precision-recall curve (both repos use this +1e-10).
- TPR@x% FPR: the highest TPR among ROC points whose FPR <= x (no interpolation).
- AUPR-trapz: torchmetrics 1.7.3 BinaryPrecisionRecallCurve + auc(recall, precision, reorder=True), i.e. a stable
  sort by recall then the trapezoid rule; within one recall level the points run from lowest to highest precision.
- AUPRO@L: MVTec AD's official definition (8-connected ground-truth regions, per-region overlap averaged over
  regions, FPR over all normal pixels of the class, trapezoid up to FPR = L with linear interpolation at L, divided
  by L). Computed on a sample of thresholds (AUPRO_POINTS per FPR band, taken from the exact distinct values), not
  on every distinct value; the error bound is half the largest FPR step (<= 0.0125 pp at @5%, 0.003 pp at @30%).
Pixel metrics are computed from integer histograms over the top KEY_BITS bits of each float32 score (an
order-preserving key), so memory does not grow with the number of pixels and any class size fits a T4. Two scores
that share all top 24 bits (relative difference below ~3e-5) count as tied; float16 inputs are always exact.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

IMAGE_METRICS = ("I-AUROC", "I-AP", "I-F1max", "I-TPR@1%FPR", "I-TPR@5%FPR")
PIXEL_METRICS = ("P-AUROC", "P-AP", "P-F1max", "AUPRO@30", "AUPRO@5")
METRICS = ("I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max", "AUPRO@30", "AUPRO@5",
           "I-TPR@1%FPR", "I-TPR@5%FPR")
PARITY_METRICS = ("I-AUPR-trapz", "P-AUPR-trapz")  # AdaptCLIP's recorded I-AUPR / P-AUPR definitions
F1_EPS = 1e-10
TPR_AT_FPR = {"I-TPR@1%FPR": 0.01, "I-TPR@5%FPR": 0.05}
AUPRO_LIMITS = {"AUPRO@30": 0.3, "AUPRO@5": 0.05}
AUPRO_POINTS = 4000  # thresholds per FPR band [0, 0.05] and [0.05, 0.3]
KEY_BITS = 24  # 2^24 histogram bins: 128 MB per int64 histogram
MAP_SIZE = 256
CHUNK_PIXELS = 1 << 25  # pixels moved to the device at once (~33 M): bounds memory for any class size
REGION_BLOCK_CELLS = 1 << 24  # regions x thresholds per AUPRO count block (~128 MB of int64)
STRUCTURE = np.ones((3, 3), dtype=int)  # 8-connectivity, as MVTec AD's official AUPRO code


# ---------------------------------------------------------------- curves from per-threshold counts
def curve_metrics(pos: np.ndarray, neg: np.ndarray) -> dict[str, float]:
    """AUROC, AP, F1max, AUPR-trapz and the ROC arrays from positive/negative counts per distinct threshold.

    pos, neg: integer counts per distinct score value, ordered from the highest score to the lowest.
    Returns nan for every metric if the class has no positive or no negative.
    """
    tps = np.cumsum(pos, dtype=np.int64)
    fps = np.cumsum(neg, dtype=np.int64)
    n_pos, n_neg = int(tps[-1]), int(fps[-1])
    if n_pos == 0 or n_neg == 0:
        return {"AUROC": float("nan"), "AP": float("nan"), "F1max": float("nan"), "AUPR-trapz": float("nan"),
                "fpr": np.zeros(1), "tpr": np.zeros(1)}
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    auroc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    precision = tps / (tps + fps)
    recall = tps / n_pos
    ap = float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))
    f1max = float(max(np.max(2 * precision * recall / (precision + recall + F1_EPS)), 0.0))
    # torchmetrics order: per recall level, points from min to max precision; the appended (R=0, P=1) closes level 0
    first = np.concatenate([[True], tps[1:] != tps[:-1]])  # first point of each recall level (highest precision)
    last = np.concatenate([tps[1:] != tps[:-1], [True]])  # last point of each level (lowest precision)
    lv_recall, lv_max, lv_min = recall[first], precision[first], precision[last]
    if lv_recall[0] == 0:  # top thresholds hold only negatives: they join level 0, whose max precision is 1
        lv_recall, lv_max, lv_min = lv_recall[1:], lv_max[1:], lv_min[1:]
    r = np.concatenate([[0.0], lv_recall])
    pmax = np.concatenate([[1.0], lv_max])
    aupr = float(np.sum((pmax[:-1] + lv_min) / 2 * np.diff(r)))
    return {"AUROC": auroc, "AP": ap, "F1max": f1max, "AUPR-trapz": aupr, "fpr": fpr, "tpr": tpr}


def tpr_at_fpr(fpr: np.ndarray, tpr: np.ndarray, max_fpr: float) -> float:
    """Highest TPR among ROC points with FPR <= max_fpr (fpr/tpr as returned by curve_metrics)."""
    if len(fpr) < 2:
        return float("nan")
    return float(np.max(tpr[fpr <= max_fpr + 1e-12]))


def image_metrics(scores, labels) -> dict[str, float]:
    """Image-level metrics (exact, float64) from one score and one 0/1 label per image."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels).ravel().astype(bool)
    if s.shape != y.shape or s.size == 0:
        raise ValueError(f"image_metrics: {s.size} scores vs {y.size} labels")
    if np.isnan(s).any():
        raise ValueError("image_metrics: NaN score")
    _, inverse = np.unique(-s, return_inverse=True)  # groups of equal scores, highest score first
    pos = np.bincount(inverse[y], minlength=inverse.max() + 1).astype(np.int64)
    neg = np.bincount(inverse[~y], minlength=inverse.max() + 1).astype(np.int64)
    c = curve_metrics(pos, neg)
    out = {"I-AUROC": c["AUROC"], "I-AP": c["AP"], "I-F1max": c["F1max"], "I-AUPR-trapz": c["AUPR-trapz"]}
    for name, limit in TPR_AT_FPR.items():
        out[name] = tpr_at_fpr(c["fpr"], c["tpr"], limit)
    return out


# ---------------------------------------------------------------- pixel level
def float_keys(x: torch.Tensor, bits: int = KEY_BITS) -> torch.Tensor:
    """Order-preserving integer key in [0, 2^bits) of each float32 value (higher score -> higher or equal key)."""
    x = x.float().contiguous() + 0.0  # -0.0 + 0.0 = +0.0, so both zeros share one key
    if torch.isnan(x).any():
        raise ValueError("pixel map holds NaN")
    i = x.view(torch.int32).to(torch.int64) & 0xFFFFFFFF  # the raw bits as an unsigned number
    key = torch.where(i >= 0x80000000, 0xFFFFFFFF - i, i + 0x80000000)  # negatives: flip all bits; else set sign
    return key >> (32 - bits)


def _chunks(pairs: Sequence[tuple[torch.Tensor, torch.Tensor]]):
    """Split (maps, masks) pairs into pieces of at most CHUNK_PIXELS pixels, keeping whole images."""
    for maps, masks in pairs:
        if maps.shape != masks.shape or maps.ndim != 3:
            raise ValueError(f"maps {tuple(maps.shape)} and masks {tuple(masks.shape)} must both be (N, H, W)")
        step = max(1, CHUNK_PIXELS // (maps.shape[1] * maps.shape[2]))
        for start in range(0, maps.shape[0], step):
            yield maps[start:start + step], masks[start:start + step]


class ClassAccumulator:
    """Streams one class batch by batch and computes its metrics at the end, without keeping any map.

    Kept per class: image scores and labels; two int32 histograms of the pixel keys (normal / anomalous pixels,
    2 x 64 MB on `device`); for anomalous pixels only, their key and 8-connected region number. Memory therefore
    grows with the anomalous area, not with the number of images (a DAGM class of 2,300 maps at 518x518 needs
    ~2.5 GB per setting as float32 maps, but only a few MB here).
    """

    def __init__(self, device: str | torch.device = "cpu", image: bool = True, pixel: bool = True):
        self.device = torch.device(device)
        self.image, self.pixel = image, pixel
        self.scores: list[np.ndarray] = []
        self.labels: list[np.ndarray] = []
        if pixel:
            self.pos = torch.zeros(1 << KEY_BITS, dtype=torch.int32, device=self.device)
            self.neg = torch.zeros(1 << KEY_BITS, dtype=torch.int32, device=self.device)
        self.anom_keys: list[torch.Tensor] = []
        self.anom_regions: list[torch.Tensor] = []
        self.region_sizes: list[torch.Tensor] = []
        self.n_regions = 0

    def add(self, scores=None, labels=None, maps: torch.Tensor | None = None,
            masks: torch.Tensor | None = None) -> None:
        """Add one batch: scores/labels (N,) and/or maps/masks (N, H, W); a part given as None is skipped."""
        if (scores is not None and not self.image) or (maps is not None and not self.pixel):
            raise ValueError("this accumulator was made without that level")
        if scores is not None:
            s = torch.as_tensor(scores).detach().double().cpu().numpy().reshape(-1)
            y = torch.as_tensor(labels).detach().cpu().numpy().reshape(-1)
            if s.shape != y.shape:
                raise ValueError(f"{s.size} scores vs {y.size} labels")
            self.scores.append(s)
            self.labels.append(y)
        if maps is not None:
            for m, g in _chunks([(maps.detach(), masks.detach())]):
                self._add_pixels(m, g)

    def _add_pixels(self, maps: torch.Tensor, masks: torch.Tensor) -> None:
        keys = float_keys(maps.to(self.device)).flatten()
        mk = masks.to(self.device).bool()
        flat = mk.flatten()
        n_bins = 1 << KEY_BITS
        self.pos += torch.bincount(keys[flat], minlength=n_bins).to(torch.int32)
        self.neg += torch.bincount(keys[~flat], minlength=n_bins).to(torch.int32)
        if not bool(flat.any()):
            return
        regions = np.zeros(tuple(mk.shape), dtype=np.int64)  # 0 = normal pixel; 1..n = region of this chunk
        mk_np, n = mk.cpu().numpy(), 0
        for k in range(mk_np.shape[0]):
            if mk_np[k].any():
                lab, n_k = ndimage.label(mk_np[k], structure=STRUCTURE)
                regions[k] = np.where(lab > 0, lab + n, 0)
                n += n_k
        reg = torch.as_tensor(regions, device=self.device).flatten()[flat] - 1 + self.n_regions  # global 0-based
        self.anom_keys.append(keys[flat].to(torch.int32))
        self.anom_regions.append(reg.to(torch.int32))
        self.region_sizes.append(torch.bincount(reg - self.n_regions, minlength=n))
        self.n_regions += n

    def compute(self, aupro: bool = True) -> dict[str, float]:
        """All metrics of the class (image ones if image=True, pixel ones if pixel=True)."""
        out: dict[str, float] = {}
        if self.image:
            out.update(image_metrics(np.concatenate(self.scores), np.concatenate(self.labels)))
        if self.pixel:
            pos, neg = self.pos.to(torch.int64), self.neg.to(torch.int64)
            present = torch.nonzero(pos + neg).flatten().flip(0)  # distinct keys, highest first
            c = curve_metrics(pos[present].cpu().numpy(), neg[present].cpu().numpy())
            out.update({"P-AUROC": c["AUROC"], "P-AP": c["AP"], "P-F1max": c["F1max"],
                        "P-AUPR-trapz": c["AUPR-trapz"]})
            if aupro:
                out.update(self._aupro(present, neg))
        return out

    def _aupro(self, present: torch.Tensor, neg: torch.Tensor) -> dict[str, float]:
        """AUPRO at every limit of AUPRO_LIMITS from a threshold sample (see the module header)."""
        n_neg = int(neg.sum())
        if self.n_regions == 0 or n_neg == 0:
            return {name: float("nan") for name in AUPRO_LIMITS}
        keys_desc = present.cpu().numpy()  # distinct keys, highest first
        fpr_desc = torch.cumsum(neg[present], 0).cpu().numpy() / n_neg  # FPR at each key, non-decreasing
        low, top = min(AUPRO_LIMITS.values()), max(AUPRO_LIMITS.values())
        grid = np.unique(np.concatenate([np.linspace(0, low, AUPRO_POINTS + 1),
                                         np.linspace(low, top, AUPRO_POINTS + 1)]))
        last = np.searchsorted(fpr_desc, grid, side="right") - 1  # last key whose FPR <= each grid value
        last = last[last >= 0]
        # keep, next to each sampled point, the first point of its equal-FPR run (the run is a vertical step of
        # the curve) and the point right after it (so interpolation at each limit uses the curve's own neighbours)
        run_first = np.searchsorted(fpr_desc, fpr_desc[last], side="left")
        succ = np.minimum(last + 1, len(keys_desc) - 1)
        idx = np.unique(np.concatenate([[0], last, run_first, succ]))  # positions, highest threshold first
        sel = torch.as_tensor(keys_desc[idx][::-1].copy(), device=self.device)  # ascending keys
        m = len(sel)
        keys = torch.cat(self.anom_keys).to(torch.int64)
        regions = torch.cat(self.anom_regions).to(torch.int64)
        sizes = torch.cat(self.region_sizes).double()
        pos_bin = torch.searchsorted(sel, keys, right=True)  # number of sampled thresholds <= key
        pro_sum = torch.zeros(m, dtype=torch.float64, device=self.device)
        block = max(1, REGION_BLOCK_CELLS // (m + 1))  # regions per block: bounds the count matrix
        for a in range(0, self.n_regions, block):
            b = min(a + block, self.n_regions)
            inside = (regions >= a) & (regions < b)
            counts = torch.bincount((regions[inside] - a) * (m + 1) + pos_bin[inside], minlength=(b - a) * (m + 1))
            ge = torch.flip(torch.cumsum(torch.flip(counts.view(b - a, m + 1), [1]), 1), [1])  # pixels, bin >= i
            pro_sum += (ge[:, 1:].double() / sizes[a:b, None]).sum(0)  # column j: share with key >= sel[j]
        fprs = np.concatenate([[0.0], fpr_desc[idx]])  # highest threshold first: FPR grows
        pros = np.concatenate([[0.0], pro_sum.cpu().numpy()[::-1] / self.n_regions])
        return {name: trapezoid_to(fprs, pros, limit) / limit for name, limit in AUPRO_LIMITS.items()}


def pixel_metrics(pairs: Sequence[tuple[torch.Tensor, torch.Tensor]], device: str | torch.device = "cpu",
                  aupro: bool = True) -> dict[str, float]:
    """Pixel-level metrics of one class from (maps, masks) pairs, each (N, H, W); masks are 0/1 or bool."""
    acc = ClassAccumulator(device, image=False, pixel=True)
    for maps, masks in pairs:
        acc.add(maps=maps, masks=masks)
    return acc.compute(aupro=aupro)


def trapezoid_to(x: np.ndarray, y: np.ndarray, x_max: float) -> float:
    """Trapezoid area of y(x) from x[0] to x_max, x ascending; linear interpolation at x_max (MVTec AD's code)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    correction = 0.0
    if x_max not in x:
        ins = int(np.searchsorted(x, x_max, side="right"))
        if not 0 < ins < len(x):
            raise ValueError(f"x_max {x_max} outside the curve [{x[0]}, {x[-1]}]")
        y_interp = y[ins - 1] + (y[ins] - y[ins - 1]) * (x_max - x[ins - 1]) / (x[ins] - x[ins - 1])
        correction = 0.5 * (y_interp + y[ins - 1]) * (x_max - x[ins - 1])
    keep = x <= x_max
    x, y = x[keep], y[keep]
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])) + correction)


def aupro_exact(maps: np.ndarray, masks: np.ndarray, limit: float) -> float:
    """Exact reference AUPRO (every distinct value; MVTec AD's compute_pro + trapezoid). For tests: O(n log n) RAM."""
    maps = np.asarray(maps, dtype=np.float64)
    masks = np.asarray(masks).astype(bool)
    fp_change = np.zeros(maps.shape, dtype=np.float64)
    pro_change = np.zeros(maps.shape, dtype=np.float64)
    n_ok = n_regions = 0
    for k in range(maps.shape[0]):
        lab, n = ndimage.label(masks[k], structure=STRUCTURE)
        n_regions += n
        ok = lab == 0
        n_ok += int(ok.sum())
        fp_change[k][ok] = 1
        for r in range(1, n + 1):
            region = lab == r
            pro_change[k][region] = 1.0 / region.sum()
    order = np.argsort(-maps.ravel(), kind="stable")
    s = maps.ravel()[order]
    fprs = np.cumsum(fp_change.ravel()[order]) / n_ok
    pros = np.cumsum(pro_change.ravel()[order]) / n_regions
    keep = np.append(np.diff(s) != 0, True)  # last index of each group of equal scores
    fprs = np.concatenate([[0.0], np.clip(fprs[keep], 0, 1)])
    pros = np.concatenate([[0.0], np.clip(pros[keep], 0, 1)])
    return trapezoid_to(fprs, pros, limit) / limit


# ---------------------------------------------------------------- per class, per dataset
def evaluate_class(scores=None, labels=None, pairs=None, device: str | torch.device = "cpu",
                   aupro: bool = True) -> dict[str, float]:
    """All applicable metrics of one class in one call: image metrics if scores are given, pixel ones if pairs are."""
    acc = ClassAccumulator(device, image=scores is not None, pixel=pairs is not None)
    if scores is not None:
        acc.add(scores=scores, labels=labels)
    for maps, masks in pairs or []:
        acc.add(maps=maps, masks=masks)
    return acc.compute(aupro=aupro)


def dataset_mean(class_results: dict[str, dict[str, float]]) -> dict[str, float]:
    """Macro mean over classes of every metric (nan stays nan: a missing value is never hidden)."""
    names = sorted({m for r in class_results.values() for m in r})
    return {m: float(np.mean([r.get(m, float("nan")) for r in class_results.values()])) for m in names}


# ---------------------------------------------------------------- compact maps
def to_map_size(maps: torch.Tensor) -> torch.Tensor:
    """(N, H, W) maps -> (N, MAP_SIZE, MAP_SIZE) float16 on the CPU (bilinear; antialiased when shrinking)."""
    x = maps.float()[:, None]
    shrink = x.shape[-1] > MAP_SIZE or x.shape[-2] > MAP_SIZE
    x = F.interpolate(x, size=(MAP_SIZE, MAP_SIZE), mode="bilinear", align_corners=False, antialias=shrink)
    return x[:, 0].half().cpu()


def mask_to_map_size(masks: torch.Tensor) -> torch.Tensor:
    """(N, H, W) 0/1 masks -> (N, MAP_SIZE, MAP_SIZE) bool (nearest neighbour)."""
    return (F.interpolate(masks.float()[:, None], size=(MAP_SIZE, MAP_SIZE), mode="nearest")[:, 0] > 0.5).cpu()


class MapWriter:
    """Collects one class at a time and writes <root>/<class>.npz plus MAPS_MANIFEST.json (SHA-256 of each file).

    npz keys: ids (str), scores (float32), labels (uint8), maps (float16, N x 256 x 256), and, if masks were given,
    masks (uint8, np.packbits of the N x 256 x 256 bool masks along the last axis).
    """

    def __init__(self, root: Path, info: dict):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.info = dict(info)
        self.files: dict[str, dict] = {}
        self._parts: dict[str, list] = {}

    def add(self, cls: str, ids: Sequence[str], scores, labels, maps: torch.Tensor, masks=None) -> None:
        """Add a batch of one class; maps/masks at any resolution (resized here)."""
        if len(ids) != maps.shape[0]:
            raise ValueError(f"{len(ids)} ids for {maps.shape[0]} maps")
        part = (list(ids), np.asarray(scores, dtype=np.float32).reshape(-1), np.asarray(labels, np.uint8).reshape(-1),
                to_map_size(maps).numpy(), None if masks is None else mask_to_map_size(masks).numpy())
        self._parts.setdefault(cls, []).append(part)

    def close_class(self, cls: str) -> Path:
        """Write the class file and forget its maps."""
        parts = self._parts.pop(cls)
        ids = sum((p[0] for p in parts), [])
        if len(set(ids)) != len(ids):
            raise ValueError(f"{cls}: duplicate image ids")
        arrays = {"ids": np.array(ids, dtype=str), "scores": np.concatenate([p[1] for p in parts]),
                  "labels": np.concatenate([p[2] for p in parts]), "maps": np.concatenate([p[3] for p in parts])}
        if parts[0][4] is not None:
            arrays["masks"] = np.packbits(np.concatenate([p[4] for p in parts]), axis=-1)
        safe = cls.replace("/", "_").replace(" ", "_")
        path = self.root / f"{safe}.npz"
        np.savez(path, **arrays)
        self.files[cls] = {"file": path.name, "n": len(ids), "sha256": sha256_of(path), "bytes": path.stat().st_size}
        self.write_manifest()
        return path

    def write_manifest(self) -> Path:
        path = self.root / "MAPS_MANIFEST.json"
        path.write_text(json.dumps({"info": self.info, "map_size": MAP_SIZE, "dtype": "float16",
                                    "classes": self.files}, indent=1, sort_keys=True))
        return path


def load_maps(path: Path) -> dict[str, np.ndarray]:
    """Read one class file written by MapWriter (masks unpacked to bool)."""
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    if "masks" in out:
        out["masks"] = np.unpackbits(out["masks"], axis=-1, count=MAP_SIZE).astype(bool)
    return out


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
