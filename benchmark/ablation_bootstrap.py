"""Paired bootstrap of the ablation rows against the full model: benchmark/ABLATION_BOOTSTRAP.csv.

What: for each changed model, the difference full model - changed model in image AUROC, as the mean of the six core sets
(every set the same weight; EXP-A1's and EXP-A2's metric), at k = 1, 2, 4 and as the mean of the three k, with the 95%
percentile interval of 1,000 draws. A draw resamples every class's normal and defective test photos (stratified) and is
used for both models, all three reference draws and every k (paired), as in bootstrap.py. The add-on's weight of each
model is the one of ablation_table.py: 4 for models with a compare block, EXP-S1's rule for the two without.
How: an AUROC is a mean over (defective, normal) pairs of "defective scores higher" (ties one half), so a resample is
two count vectors around one pair matrix, and the pair matrices of the three reference draws can be averaged first.
Scope: the interval covers the choice of test photos, not the training seed (ablation_table.py's seed rows show that).
Usage: PYTHONPATH=src python benchmark/ablation_bootstrap.py [--staging DIR]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
import ablation_table as at  # noqa: E402

N_BOOT = 1000
PAIRS = [  # (changed run, with the add-on)
    ("vfm", True), ("vfm-code", True), ("rot1", True), ("nomad", True), ("nodrop", True), ("rot1", False),
    ("nomad", False), ("nodrop", False), ("s13", True), ("s14", True)]
FIELDS = ["changed", "add_on", "lam", "k", "full", "changed_value", "diff", "lo", "hi", "significant", "n_boot"]


def scores(z: dict, k: int, seed: int, lam: float | None) -> np.ndarray:
    j = [str(x) for x in z["keys"]].index(f"{k}|{seed}")
    x = z["parts"][:, j, 0].astype(np.float64) + z["parts"][:, j, 1].astype(np.float64)
    if lam is not None:
        x = x + lam * z["feats"][:, j, [str(n) for n in z["feat_names"]].index(at.SIGNAL)].astype(np.float64)
    return x


def pair_matrix(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(defective, normal) -> 1 where the defective photo scores higher, 1/2 at a tie."""
    pos, neg = x[y == 1][:, None], x[y == 0][None]
    return (pos > neg) + 0.5 * (pos == neg)


def draw_counts(y: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[np.ndarray, np.ndarray]:
    """How often each defective / normal photo is in each draw; row 0 is the original test set."""
    out = []
    for n in (int((y == 1).sum()), int((y == 0).sum())):
        c = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64)
        out.append(np.vstack([np.ones(n), c]))
    return out[0], out[1]


def resampled(matrix: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """AUROC (%) of every draw."""
    return 100 * ((pos @ matrix) * neg).sum(axis=1) / matrix.size


def core_curves(run: dict, lam: float | None, counts: dict) -> dict[int, np.ndarray]:
    """k -> (1 + draws,) core mean of the image AUROC."""
    out = {}
    for k in at.KS:
        per_set = {ds: [] for ds in at.CORE}
        for key, z in run.items():
            m = np.mean([pair_matrix(scores(z, k, s, lam), z["labels"]) for s in at.SEEDS], axis=0)
            per_set[key[0]].append(resampled(m, *counts[key]))
        out[k] = np.mean([np.mean(v, axis=0) for v in per_set.values()], axis=0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", type=Path, default=ROOT.parent / "defectlens-bench-artifacts")
    staging = ap.parse_args().staging
    ref = at.load_run(staging, at.RUNS["ref"])
    rng = np.random.default_rng(0)
    counts = {key: draw_counts(ref[key]["labels"], rng, N_BOOT) for key in sorted(ref)}
    full = {on: core_curves(ref, at.LAM if on else None, counts) for on in (True, False)}
    rows = []
    for name, on in PAIRS:
        run = at.load_run(staging, at.RUNS[name])
        if run is None:
            print("not imported yet:", at.RUNS[name])
            continue
        for key in ref:
            if not (np.array_equal(run[key]["ids"], ref[key]["ids"])
                    and np.array_equal(run[key]["labels"], ref[key]["labels"])):
                raise SystemExit(f"{name} {key}: other test photos than the full model's")
        lam = None if not on else at.choose_lam(run, at.SIGNAL) if name.startswith("vfm") else at.LAM
        mine = core_curves(run, lam, counts)
        for k in (*at.KS, "mean"):
            a, b = (np.mean(list(c.values()), axis=0) if k == "mean" else c[k] for c in (full[on], mine))
            d = a - b
            lo, hi = np.percentile(d[1:], [2.5, 97.5])
            rows.append({"changed": name, "add_on": "yes" if on else "no", "lam": "" if lam is None else lam, "k": k,
                         "full": f"{a[0]:.4f}", "changed_value": f"{b[0]:.4f}", "diff": f"{d[0]:.4f}",
                         "lo": f"{lo:.4f}", "hi": f"{hi:.4f}", "significant": bool(lo > 0 or hi < 0),
                         "n_boot": N_BOOT})
    with open(ROOT / "benchmark/ABLATION_BOOTSTRAP.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"full - {r['changed']:9s} add-on {r['add_on']:3s} k={r['k']!s:4s} {float(r['diff']):+.2f} "
              f"[{float(r['lo']):+.2f}, {float(r['hi']):+.2f}]{'  *' if r['significant'] else ''}")


if __name__ == "__main__":
    main()
