"""What the compare block of AnomalyVFM-Ref sees: its distance map s and its normalised map z, in numbers.

What: reads the traces of the ablation notebook "views" (nine classes, one good photo, draw seed 10; s and z of every
test photo at 48 x 48 patches) and writes benchmark/COMPARE_BLOCK.csv:
  kind photo  the photos of the compare-block figure (thesis/data/examples.json): mean s inside and outside the defect
              (patches covered to more than half by the 256 px mask), and the class's mean s over normal photos
  kind class  image AUROC of the mean of the worst 1% of patches (23 of 2,304), once for s and once for z
Why: z is s relative to the photo's own median and MAD, so a change of the whole photo is visible in s and not in z.
Usage: PYTHONPATH=src python benchmark/compare_block.py [--staging DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "thesis/data")]
from pick_examples import mask_store  # noqa: E402

from defectlens_bench.eval.score import norm_id  # noqa: E402

FIELDS = ["kind", "dataset", "class", "id", "n_images", "s_defect", "s_rest", "s_normal_photos", "auroc_s", "auroc_z"]
TOP = 23


def patch_mask(mask: np.ndarray, side: int) -> np.ndarray:
    """(H, H) binary mask -> (side, side): patches of which the mask covers more than half."""
    where = np.arange(mask.shape[0]) * side // mask.shape[0]
    hit, n = np.zeros((side, side)), np.zeros((side, side))
    np.add.at(hit, (where[:, None], where[None]), np.asarray(mask, dtype=np.float64))
    np.add.at(n, (where[:, None], where[None]), 1.0)
    return hit / n > 0.5


def top_mean(maps: np.ndarray) -> np.ndarray:
    return np.sort(maps.reshape(len(maps), -1).astype(np.float64), axis=1)[:, -TOP:].mean(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", type=Path, default=ROOT.parent / "defectlens-bench-artifacts")
    trace = ap.parse_args().staging / "benchmark/results/ablation_views/trace"
    grid = json.loads((ROOT / "thesis/data/examples.json").read_text())["grid"]
    store, rows = mask_store(), []
    for f in sorted(trace.glob("*.npz")):
        ds, c = f.stem.split("__", 1)
        with np.load(f, allow_pickle=False) as z:
            s, zz, y, ids = z["s"], z["z"], z["labels"], [str(i) for i in z["ids"]]
        rows.append({"kind": "class", "dataset": ds, "class": c, "n_images": len(ids),
                     "auroc_s": f"{100 * roc_auc_score(y, top_mean(s)):.4f}",
                     "auroc_z": f"{100 * roc_auc_score(y, top_mean(zz)):.4f}"})
        for g in grid:
            if (g["dataset"], g["class"], g["what"]) != (ds, c, "typical"):
                continue
            i = ids.index(g["id"])
            m = patch_mask(store.masks_for(ds, c, [norm_id(g["id"], ds)])[0], s.shape[1])
            rows.append({"kind": "photo", "dataset": ds, "class": c, "id": g["id"], "n_images": 1,
                         "s_defect": f"{s[i][m].mean():.4f}", "s_rest": f"{s[i][~m].mean():.4f}",
                         "s_normal_photos": f"{s[y == 0].mean():.4f}"})
    if sum(r["kind"] == "photo" for r in rows) != 5:
        raise SystemExit("the five photos of the figure were not all traced")
    with open(ROOT / "benchmark/COMPARE_BLOCK.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: v for k, v in r.items() if k != "id"})


if __name__ == "__main__":
    main()
