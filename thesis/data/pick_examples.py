"""Choose the photos of the qualitative figures by a fixed rule, so that no example is picked by eye.

Classes: named in CLASSES before any map was looked at. In each class the defective test photos are ranked by the pixel
AP of AnomalyVFM-Ref's own map (k = 1, seed 10; canonical 256 px mask):
  typical    the photo at the median of the ranking
  failure    the photo at the 5th percentile: a clear failure, not the single worst photo
Also written: the 8 test photos the transductive setting takes as references for BrainMRI, and the median defective
photo of BrainMRI by the transductive image score.
Output: thesis/data/examples.json, for the image-pack notebook (benchmark/kaggle/figure_pack) and
make_photo_figures.py.
Usage: PYTHONPATH=src python thesis/data/pick_examples.py
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from defectlens_bench.eval.score import MaskStore  # noqa: E402

STAGING = ROOT.parent / "defectlens-bench-artifacts"
RAW = {"liver_ct": "enhance_liver/kaggle_v2/raw", "brainmri": "enhance_zeroshot/kaggle_v1/raw"}
CLASSES = {  # (dataset, class): what the figure shows
    ("mvtec", "hazelnut"): "typical", ("mvtec", "transistor"): "typical", ("visa", "pcb1"): "typical",
    ("mpdd", "metal_plate"): "typical", ("btad", "01"): "typical", ("liver_ct", "liver_ct"): "typical",
    ("mpdd", "bracket_black"): "failure", ("btad", "03"): "failure"}
KEY = "1|10"


def raw_file(ds: str, c: str) -> dict:
    f = STAGING / "benchmark/results" / RAW.get(ds, "enhance/kaggle_v1/raw") / f"{ds}__{c}.npz"
    with np.load(f, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def upsample(maps: np.ndarray) -> np.ndarray:
    """(N, m, m) -> (N, 256, 256), as the runner resizes them for the evaluator."""
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(np.asarray(maps, dtype=np.float32))[:, None]
    return F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)[:, 0].numpy()


def average_precision(scores: np.ndarray, mask: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(mask.reshape(-1), scores.reshape(-1)))


def mask_store() -> MaskStore:
    """The canonical masks: the list is in git, the arrays are in the staging mirror; joined in a temporary folder."""
    rel = "benchmark/canonical_masks/canonical_masks"
    tmp = Path(tempfile.mkdtemp(prefix="masks_"))
    for d in (STAGING / rel).iterdir():
        (tmp / d.name).symlink_to(d)
    (tmp / "MASKS_MANIFEST.json").write_text((ROOT / rel / "MASKS_MANIFEST.json").read_text())
    return MaskStore(tmp)


def references(ds: str, c: str, shots: int) -> list[str]:
    with open(ROOT / "benchmark/draws.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if (r["dataset"], r["class"], r["shots"], r["seed"]) ==
                (ds, c, str(shots), "10")]
    return [r["path"] for r in sorted(rows, key=lambda r: int(r["rank"]))]


def main() -> None:
    store = mask_store()
    out = []
    for (ds, c), what in CLASSES.items():
        z = raw_file(ds, c)
        maps = upsample(z["maps"][[str(k) for k in z["maps_keys"]].index(KEY)])
        masks = store.masks_for(ds, c, z["ids"])
        bad = [i for i in range(len(z["ids"])) if z["labels"][i] and masks[i].any()]
        ap = {i: average_precision(maps[i], masks[i]) for i in bad}
        order = sorted(bad, key=lambda i: ap[i])
        i = order[int(round((0.5 if what == "typical" else 0.05) * (len(order) - 1)))]
        out.append({"dataset": ds, "class": c, "what": what, "id": str(z["ids"][i]), "index": int(i),
                    "pixel_ap": round(ap[i], 4), "class_median_ap": round(float(np.median(list(ap.values()))), 4),
                    "references": references(ds, c, 4)})
        print(f"{ds:10s} {c:14s} {what:8s} {str(z['ids'][i]):42s} AP {ap[i]:.3f} (class median "
              f"{out[-1]['class_median_ap']:.3f}, {len(bad)} defective)")
    z = raw_file("brainmri", "brainmri")
    logit = z["zt_parts"].sum(1)
    bad = [i for i in np.argsort(logit) if z["labels"][i]]
    i = int(bad[len(bad) // 2])
    top = [int(j) for j in z["order"][:9] if j != i][:8]
    brain = {"dataset": "brainmri", "class": "brainmri", "id": str(z["ids"][i]), "index": i,
             "references": [{"id": str(z["ids"][j]), "defective": int(z["labels"][j])} for j in top]}
    print("brainmri", brain["id"], [r["defective"] for r in brain["references"]])
    (ROOT / "thesis/data/examples.json").write_text(json.dumps({"grid": out, "transductive": brain}, indent=1) + "\n")


if __name__ == "__main__":
    main()
