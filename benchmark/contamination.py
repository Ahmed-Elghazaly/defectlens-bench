"""How many defective photos the transductive setting takes as "normal" references: benchmark/CONTAMINATION.csv.

What: without real good photos, AnomalyVFM-Ref uses the 8 test photos of a class that it scores most normal at k = 0
(for a test photo that is itself one of the 8, the 9th takes its place). The enhancement runs saved that ranking (raw
files, "order"), so counting the defective ones among the first 8 needs no new run.
Columns: test photos and defective ones of the class; refs = 8; defective_refs = defective photos among the first 8;
worst_photo = the most defective references any single test photo gets (the replacement rule included);
first_defective_rank = position (1 = most normal) of the first defective photo in the ranking.
comparison_auroc = image AUROC (%) of the add-on's residual alone (distance to the 8 references), k0_auroc = of the
model without references, both_auroc = of the transductive model + add-on: a weak comparison pulls the sum down.
Classes with defective test photos only (some medical sets) have 8 of 8 by construction.
Usage: PYTHONPATH=src python benchmark/contamination.py [--staging DIR]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("enhance/kaggle_v1", "enhance_zeroshot/kaggle_v1", "enhance_liver/kaggle_v2")
REFS = 8  # = benchmark/kaggle/enhance/main.py ZT_K
FIELDS = ["dataset", "class", "test_photos", "defective", "refs", "defective_refs", "worst_photo",
          "first_defective_rank", "comparison_auroc", "k0_auroc", "both_auroc"]
SIGNAL, LAM = "mid_top1", 4.0  # = benchmark/kaggle/enhance/main.py ZT_SIGNAL, LAM_ZT (EXP-S1)


def count(order: np.ndarray, labels: np.ndarray, refs: int = REFS) -> dict:
    """order (N,): photo indices, most normal first; labels (N,): 1 = defective."""
    order, bad = [int(i) for i in order], np.asarray(labels).astype(bool)
    if sorted(order) != list(range(len(bad))) or len(order) <= refs:
        raise ValueError("order is not a ranking of the class's test photos")
    first = order[:refs]
    sets = [first] + [[j for j in order[:refs + 1] if j != i] for i in first]  # photos outside the 8, then each inside
    ranks = [r for r, i in enumerate(order, 1) if bad[i]]
    return {"test_photos": len(bad), "defective": int(bad.sum()), "refs": refs,
            "defective_refs": int(bad[first].sum()), "worst_photo": max(int(bad[s].sum()) for s in sets),
            "first_defective_rank": ranks[0] if ranks else ""}


def aurocs(z) -> dict:
    """The three image AUROCs of one raw file ("" when the class has no normal or no defective photo)."""
    from sklearn.metrics import roc_auc_score

    y = z["labels"]
    r = z["zt_feats"][:, [str(n) for n in z["zt_names"]].index(SIGNAL)].astype(np.float64)
    k0 = z["parts"][:, [str(k) for k in z["keys"]].index("0|")].astype(np.float64).sum(axis=1)
    both = z["zt_parts"][:, 0] + z["zt_parts"][:, 1] + LAM * r
    return {name: f"{100 * roc_auc_score(y, x):.12g}" if y.any() and not y.all() else ""
            for name, x in (("comparison_auroc", r), ("k0_auroc", k0), ("both_auroc", both))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", type=Path, default=ROOT.parent / "defectlens-bench-artifacts")
    a = ap.parse_args()
    rows = []
    for folder in FOLDERS:
        files = sorted((a.staging / "benchmark/results" / folder / "raw").glob("*.npz"))
        if not files:
            raise SystemExit(f"no raw files in {folder}")
        for f in files:
            ds, c = f.stem.split("__", 1)
            with np.load(f, allow_pickle=False) as z:
                rows.append({"dataset": ds, "class": c, **count(z["order"], z["labels"]), **aurocs(z)})
    with open(ROOT / "benchmark/CONTAMINATION.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for ds in sorted({r["dataset"] for r in rows}):
        mine = [r for r in rows if r["dataset"] == ds]
        print(f"{ds:15s} {len(mine):2d} classes  {sum(r['defective_refs'] for r in mine):3d} of {8 * len(mine):3d}  "
              + ", ".join(f"{r['class']} {r['defective_refs']}" for r in mine if r["defective_refs"]))


if __name__ == "__main__":
    main()
