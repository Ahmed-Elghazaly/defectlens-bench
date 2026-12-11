"""Apply EXP-V1h-extra-scores' registered rule (runs on the Mac, CPU, seconds): does a second, different score add to
V1 + the nearest-match add-on?

Where it sits: items 1 and 2 of the owner's 2026-12-10 ranked list ("do 1,2,3 now"). Two candidates, each tested on
saved per-photo scores only (nothing here reads a model):
  #2 lpca  V1 + a x knn(mid, v4, max) + b x lpca(block 18, v4, top-1%)  - the bake-off's stage-1 scores (draw 42,
           k = 1, 2, 4); a, b from 2^-12 ... 2^12.
  #1 pca   V1 + a x knn(block 12, top-1%) + c x r_pca                     - W1b's V1 logit parts and residual features
           (draws 42-46) with T0 / T0b's SubspaceAD score on DINOv2-G (r_pca, 1 good photo, the same photo as V1's
           k = 1), matched by photo id and draw; k = 1 only; a from 2^-4 ... 2^4, c from 2^-12 ... 2^4.
Weights are chosen jointly on MPDD + VisA; the baseline is the same fusion without the added score (its own a chosen the
same way). Rule: promoted if the paired class-cluster bootstrap 95% interval of the gain excludes 0 on all four datasets
or on the held-out pair (MVTec AD + BTAD) and no dataset falls more than 1.0 at any k.
Usage: python extra_scores.py --stage1 <bake-off run> --w1b <W1b run> --t0 <t0 image_scores.csv> --t0b <t0b
       image_scores.csv> [--out decision.json]
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sa = _load(HERE / "scorers_analyse.py", "v1h_scorers_analyse")  # load, auroc, an (scores_by_class), pa (mean, boot_ci)
pa = sa.pa

DATASETS, DEV, HELD = sa.DATASETS, sa.DEV, sa.HELD
LOSS_MAX = 1.0
GRID_WIDE = tuple(2.0 ** e for e in range(-12, 13))
GRID_KNN = tuple(2.0 ** e for e in range(-4, 5))
GRID_PCA = tuple(2.0 ** e for e in range(-12, 5))


def table(data: dict, a: float, b: float) -> dict[tuple[str, int], dict[str, float]]:
    """{(dataset, k): {class: AUROC of v1 + a x s1 + b x s2, mean over draws}}. data[(ds, cls)] = {labels, keys
    [(k, draw)], v1, s1, s2 (N, S)}."""
    acc: dict = defaultdict(lambda: defaultdict(list))
    for (ds, cls), e in data.items():
        for j, (k, _draw) in enumerate(e["keys"]):
            acc[(ds, k)][cls].append(sa.auroc(e["v1"][:, j] + a * e["s1"][:, j] + b * e["s2"][:, j], e["labels"]))
    return {key: {cls: pa.mean(v) for cls, v in per.items()} for key, per in acc.items()}


def mean_over(t: dict, datasets: tuple, ks: tuple) -> float:
    return pa.mean(pa.mean(pa.mean(t[(ds, k)].values()) for k in ks) for ds in datasets)


def select(data: dict, ks: tuple, grid_a: tuple, grid_b: tuple) -> tuple[float, float, dict]:
    """The (a, b) with the highest MPDD + VisA mean (ties: the earlier pair, i.e. smaller weights) and its table."""
    best = None
    for a in grid_a:
        for b in grid_b:
            t = table(data, a, b)
            v = mean_over(t, DEV, ks)
            if best is None or v > best[0] + 1e-12:
                best = (v, a, b, t)
    return best[1], best[2], best[3]


def judge(cand: dict, base: dict, ks: tuple) -> dict:
    """The registry rule (paired over classes, mean over ks), as scorers_analyse.judge but for any set of k."""
    gains = {ds: {c: pa.mean(cand[(ds, k)][c] - base[(ds, k)][c] for k in ks) for c in cand[(ds, ks[0])]}
             for ds in DATASETS}
    four = pa.mean(pa.mean(g.values()) for g in gains.values())
    held = pa.mean(pa.mean(gains[ds].values()) for ds in HELD)
    ci4, cih = pa.boot_ci(gains), pa.boot_ci({ds: gains[ds] for ds in HELD})
    worst = min(pa.mean(cand[(ds, k)].values()) - pa.mean(base[(ds, k)].values()) for ds in DATASETS for k in ks)
    return {"gain_four": four, "ci95_four": list(ci4), "gain_held_out": held, "ci95_held_out": list(cih),
            "worst_dataset_k": worst, "promoted": bool(four > 0 and (ci4[0] > 0 or cih[0] > 0) and worst >= -LOSS_MAX)}


def summary(t: dict, ks: tuple) -> dict:
    return {"datasets": {ds: {str(k): pa.mean(t[(ds, k)].values()) for k in ks} for ds in DATASETS},
            "four": mean_over(t, DATASETS, ks), "held_out": mean_over(t, HELD, ks)}


def evaluate(data: dict, ks: tuple, grid_a: tuple, grid_b: tuple) -> dict:
    """Baseline (b = 0) and candidate, each with weights chosen on MPDD + VisA, and the rule."""
    a0, _, base = select(data, ks, grid_a, (0.0,))
    a, b, cand = select(data, ks, grid_a, grid_b)
    return {"baseline": {"a": a0, **summary(base, ks)}, "candidate": {"a": a, "b": b, **summary(cand, ks)},
            "rule": judge(cand, base, ks)}


def data_lpca(stage1: Path, w1b: Path) -> dict:
    """#2's inputs from the bake-off run (scorers_analyse.load supplies V1's logit from W1b by id and setting)."""
    raw, _ = sa.load(stage1, w1b)
    return {key: {"labels": e["labels"], "keys": e["keys"], "v1": e["v1"], "s1": e["cand"]["knn/mid/v4/max"],
                  "s2": e["cand"]["lpca/b18/v4/top1"]} for key, e in raw.items()}


def data_pca(w1b: Path, score_files: list[Path]) -> dict:
    """#1's inputs: W1b's k = 1 settings (V1 logit = parts 0 + 1, knn = block12_top1) and r_pca by (id, draw)."""
    import numpy as np

    rp: dict = {}
    for f in score_files:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                rp[(r["dataset"], r["class"], r["id"], str(r["seed"]))] = float(r["r_pca"])
    col = sa.an.feature_names("rawhead").index("block12_top1")
    out = {}
    for (ds, cls), path in sa.an.scores_by_class(w1b).items():
        z = np.load(path)
        ids = [str(i) for i in z["ids"]]
        keep = [j for j, s in enumerate(z["settings"]) if str(s).startswith("1|")]
        keys = [(1, str(z["settings"][j]).split("|")[1]) for j in keep]
        s2 = np.empty((len(ids), len(keep)))
        for c, (_k, draw) in enumerate(keys):
            for i, pid in enumerate(ids):
                key = (ds, cls, pid, draw)
                if key not in rp:
                    raise KeyError(f"no r_pca for {key} (registry stop rule)")
                s2[i, c] = rp[key]
        parts = z["parts"][:, keep, :].astype(np.float64)
        out[(ds, cls)] = {"labels": z["labels"].astype(int), "keys": keys, "v1": parts[:, :, 0] + parts[:, :, 1],
                          "s1": z["feats"][:, keep, col].astype(np.float64), "s2": s2}
    return out


def main(argv: list[str]) -> dict:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("--stage1", required=True)
    p.add_argument("--w1b", required=True)
    p.add_argument("--t0", required=True)
    p.add_argument("--t0b", required=True)
    p.add_argument("--out")
    a = p.parse_args(argv)
    out = {"registry": "EXP-V1h-extra-scores",
           "lpca": evaluate(data_lpca(Path(a.stage1), Path(a.w1b)), (1, 2, 4), GRID_WIDE, GRID_WIDE),
           "pca": evaluate(data_pca(Path(a.w1b), [Path(a.t0), Path(a.t0b)]), (1,), GRID_KNN, GRID_PCA)}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k]["rule"] for k in ("lpca", "pca")}, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
