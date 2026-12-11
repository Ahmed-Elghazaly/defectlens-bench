"""C4: does AnomalyVFM's own defect map improve its image score? (Mac, CPU, AnomalyVFM's saved zero-shot outputs).

What: AnomalyVFM scores a photo from its summary tokens only; its pixel map is used for localisation. Tiny defects (VisA
PCBs, capsules; MVTec AD screw) light up a few map pixels but can be diluted in a global summary. MRAD and AdaptCLIP add
the map's peak to their image score. This script measures, per class and on the P7-gpu8 released maps, the image AUROC
of: the model's score; the map's maximum; the mean of the map's top 1%; and two parameter-free combinations (score +
map maximum, both in [0, 1]; and the mean of their within-class ranks). Same id order and labels as the maps files.
Input: <maps>/<dataset>/MAPS_MANIFEST.json + <class>.npz (ids, labels, scores (sigmoid), maps (N, 256, 256) float16).
Output: per-class CSV and dataset means printed. Exploratory; no fitted weights.
Usage: python experiments/enhance/c4_mapscore/c4_mapscore.py <maps root> <out.csv> [dataset ...]
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

TOP_FRAC = 0.01  # top 1% of map pixels, as SubspaceAD's image score


def topk_mean(maps: np.ndarray, frac: float = TOP_FRAC) -> np.ndarray:
    """(N, H, W) -> (N,): mean of each map's largest ceil(frac*H*W) values."""
    flat = maps.reshape(len(maps), -1).astype(np.float32)
    k = max(1, int(np.ceil(frac * flat.shape[1])))
    return np.partition(flat, -k, axis=1)[:, -k:].mean(axis=1)


def variants(scores: np.ndarray, maps: np.ndarray) -> dict[str, np.ndarray]:
    """Image scores to compare; all higher = more anomalous."""
    mx = maps.reshape(len(maps), -1).max(axis=1).astype(np.float32)
    top = topk_mean(maps)
    s = scores.astype(np.float32)
    return {"score": s, "map_max": mx, "map_top1": top, "score+max": s + mx,
            "rank_mean": (rankdata(s) + rankdata(top)) / 2}


def run(root: Path, datasets: list[str]) -> list[dict]:
    rows = []
    for ds in datasets:
        man = json.loads((root / ds / "MAPS_MANIFEST.json").read_text())
        for cls, entry in sorted(man["classes"].items()):
            z = np.load(root / ds / entry["file"], allow_pickle=False)
            y = np.asarray(z["labels"]).astype(int)
            for name, v in variants(np.asarray(z["scores"]), np.asarray(z["maps"])).items():
                rows.append({"dataset": ds, "class": cls, "variant": name, "I-AUROC": 100 * roc_auc_score(y, v)})
    return rows


def main(argv: list[str]) -> None:
    root, out = Path(argv[0]), Path(argv[1])
    datasets = argv[2:] or sorted(p.name for p in root.iterdir() if (p / "MAPS_MANIFEST.json").exists())
    rows = run(root, datasets)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    names = list(dict.fromkeys(r["variant"] for r in rows))
    print("dataset".ljust(10) + "".join(n.rjust(11) for n in names))
    for ds in datasets:
        means = [np.mean([r["I-AUROC"] for r in rows if r["dataset"] == ds and r["variant"] == n]) for n in names]
        print(ds.ljust(10) + "".join(f"{m:11.2f}" for m in means))


if __name__ == "__main__":
    main(sys.argv[1:])
