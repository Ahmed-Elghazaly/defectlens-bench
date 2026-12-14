"""Compact per-class output files: the one format every method's outputs are re-scored from.

What: one `<class>.npz` per class with
  ids    (N,) str      image id (relative path within the dataset)
  scores (N,) float64  the method's own image anomaly score (higher = more anomalous), at full precision: rounding
                       to float32 turns near-equal scores into ties and changes the image metrics (MRAD's recorded
                       DAGM Class3 scores: I-AP 71.126 -> 71.106). Files written before evaluator 1.1.0, and by
                       AdaptCLIP-Repro / AnomalyVFM-Repro, hold float32 (those methods' own score precision).
  labels (N,) uint8    1 = anomalous image
  maps   (N, 256, 256) float16  anomaly map, bilinear-resized (antialiased when shrinking), optional
  masks  (N, 256, 32)  uint8    np.packbits of the (N, 256, 256) bool ground-truth masks along the last axis
                                (nearest-neighbour resize, > 0.5), optional
plus `MAPS_MANIFEST.json` (SHA-256 of each file). This is exactly the format AdaptCLIP-Repro and AnomalyVFM-Repro
already write (methods/*/src/*/fullmetrics.py MapWriter), so their saved outputs are read as they are.
Why: scoring every method from the same 256 x 256 float16 maps removes resolution and float-format differences from
the comparison; the original maps' resolution differs per method (96 to 518 px).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

MAP_SIZE = 256


def load(path: Path) -> dict[str, np.ndarray]:
    """One class file -> dict with ids, scores (float64), labels (bool), and maps / masks (bool) when present."""
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out["scores"] = out["scores"].astype(np.float64)
    out["labels"] = out["labels"].astype(bool)
    if "masks" in out:
        out["masks"] = np.unpackbits(out["masks"], axis=-1, count=MAP_SIZE).astype(bool)
    n = len(out["ids"])
    for key in ("scores", "labels", "maps", "masks"):
        if key in out and out[key].shape[0] != n:
            raise ValueError(f"{path}: {key} has {out[key].shape[0]} rows for {n} ids")
    if len(set(out["ids"].tolist())) != n:
        raise ValueError(f"{path}: duplicate image ids")
    return out


def save(path: Path, ids, scores, labels, maps=None, masks=None) -> dict:
    """Write one class file from arrays already at 256 x 256 (maps float16, masks bool). Returns its manifest entry."""
    arrays = {"ids": np.asarray(ids, dtype=str), "scores": np.asarray(scores, dtype=np.float64).ravel(),
              "labels": np.asarray(labels, dtype=np.uint8).ravel()}
    if maps is not None:
        maps = np.asarray(maps)
        if maps.dtype != np.float16 or maps.shape[1:] != (MAP_SIZE, MAP_SIZE):
            raise ValueError(f"maps must be float16 (N, {MAP_SIZE}, {MAP_SIZE}), got {maps.dtype} {maps.shape}")
        arrays["maps"] = maps
    if masks is not None:
        masks = np.asarray(masks).astype(bool)
        if masks.shape[1:] != (MAP_SIZE, MAP_SIZE):
            raise ValueError(f"masks must be (N, {MAP_SIZE}, {MAP_SIZE}), got {masks.shape}")
        arrays["masks"] = np.packbits(masks, axis=-1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return {"file": path.name, "n": len(arrays["ids"]), "sha256": sha256_of(path), "bytes": path.stat().st_size}


def to_float16(maps) -> tuple[np.ndarray, int]:
    """Maps of one class -> float16 without underflow or overflow: multiplied by 2**e so that the largest |value| lies
    in [2**14, 2**15) (e = 0 for an all-zero class). Returns (float16 maps, e).

    Why it changes no metric: every one of the 14 metrics is unchanged when all maps of a class are multiplied by the
    same positive number (the rank metrics by definition; the adeval area and MRAD's grid because their thresholds are
    spaced linearly between the class's minimum and maximum), and multiplying by a power of two is exact in floating
    point. Without it, maps with very small values (e.g. 1e-13) become all zero and very large ones (> 65,504) inf."""
    x = np.asarray(maps, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("maps contain NaN or Inf")
    top = float(np.abs(x).max()) if x.size else 0.0
    e = 0 if top == 0.0 else 14 - int(np.floor(np.log2(top)))
    out = (x * 2.0 ** e).astype(np.float16)
    if not np.isfinite(out).all():
        raise ValueError("float16 conversion overflowed")
    return out, e


def resize_maps(maps) -> np.ndarray:
    """(N, H, W) maps -> (N, 256, 256) float16, exactly as fullmetrics.to_map_size (needs torch)."""
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(np.asarray(maps, dtype=np.float32))[:, None]
    shrink = x.shape[-1] > MAP_SIZE or x.shape[-2] > MAP_SIZE
    x = F.interpolate(x, size=(MAP_SIZE, MAP_SIZE), mode="bilinear", align_corners=False, antialias=shrink)
    return x[:, 0].to(torch.float16).numpy()


def resize_masks(masks) -> np.ndarray:
    """(N, H, W) 0/1 masks -> (N, 256, 256) bool, exactly as fullmetrics.mask_to_map_size (needs torch)."""
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(np.asarray(masks, dtype=np.float32))[:, None]
    return (F.interpolate(x, size=(MAP_SIZE, MAP_SIZE), mode="nearest")[:, 0] > 0.5).numpy()


def write_manifest(root: Path, info: dict, files: dict[str, dict]) -> Path:
    path = Path(root) / "MAPS_MANIFEST.json"
    path.write_text(json.dumps({"info": info, "map_size": MAP_SIZE, "dtype": "float16", "classes": files},
                               indent=1, sort_keys=True))
    return path


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
