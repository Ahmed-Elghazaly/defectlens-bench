"""Cost of every method at test time: benchmark/SPEED.csv from the speed runs (benchmark/results/speed/kaggle_v*/).

What is measured and how: the docstring of benchmark/kaggle/speed/main.py (one T4, 83 photos of MVTec AD "bottle", one
at a time, 3 passes, medians). This script keeps the numbers, adds the precision each method's scoring code runs in (it
changes the time a lot, so the table must show it) and proves that the timed code is the benchmark's code: the image
scores of the timed photos are compared with the benchmark's saved ones (score_max_diff; more than TOLERANCE stops it).
AdaptCLIP's notebook has no photos.json: its loader's order is the order of its saved scores (another order would fail
the comparison).
Usage: PYTHONPATH=src python benchmark/speed_table.py [--staging DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from defectlens_bench.eval.score import norm_id

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "benchmark/results/speed"
DS, CLS = "mvtec", "bottle"
TOLERANCE = 1e-3  # largest |difference| of an image score relative to the class's score range
PRECISION = {"AnomalyVFM": "fp16 autocast", "SubspaceAD": "fp16 autocast", "MRAD": "fp32", "AdaptCLIP": "fp32"}
FIELDS = ["method", "k", "precision", "params_m", "trained_m", "load_ms", "model_ms", "total_ms", "refs_s",
          "memory_mb", "peak_gb", "score_max_diff", "gpu", "torch"]
SIGNAL, LAM = "block18_top1", 4.0  # = benchmark/kaggle/enhance/main.py


def by_id(ids, scores) -> dict[str, float]:
    return {norm_id(str(i), DS): float(s) for i, s in zip(ids, scores, strict=True)}


def adaptclip_scores() -> dict[str, tuple]:
    """{k: (ids, scores, labels)} of the VisA-trained model on the timed class, as the bootstrap reads them."""
    sys.path.insert(0, str(ROOT / "benchmark"))
    import bootstrap_run

    saved = bootstrap_run.Scores(bootstrap_run.load_rows())
    v = "retrain-b2-seed10-aux-visa"
    return {k: saved.get(("adaptclip", v, DS, CLS, k, "10")) for k in ("0", "1", "4")}


def saved_scores(method: str, k: int, results: Path, git: Path) -> dict[str, float]:
    """The benchmark's own image scores of the timed class (few-shot: draw seed 10)."""
    if method.startswith("AnomalyVFM"):
        with np.load(results / f"enhance/kaggle_v1/raw/{DS}__{CLS}.npz", allow_pickle=False) as z:
            j = [str(x) for x in z["keys"]].index("0|" if k == 0 else f"{k}|10")
            x = z["parts"][:, j].astype(np.float64).sum(axis=1)
            if k:
                x = x + LAM * z["feats"][:, j, [str(n) for n in z["feat_names"]].index(SIGNAL)]
            return by_id(z["ids"], x)
    if method.startswith("SubspaceAD"):
        f = results / f"subspacead_ownkey/kaggle_v1/scores/R-standard-draws-ownkey/{DS}/{k}shot_seed10/{CLS}.npz"
    elif method.startswith("AdaptCLIP"):
        ids, scores, _ = adaptclip_scores()[str(k)]
        return by_id(ids, scores)
    else:
        head = "ft" if "FT" in method else "clip"
        recs = json.loads((git / f"mrad/kaggle_v2/mrad_outputs/stage1/{DS}/scores_mrad_{head}.json").read_text())
        recs = [r for r in recs if r["cls"] == CLS]
        return by_id([r["sample_id"] for r in recs], [r["score"] for r in recs])
    with np.load(f, allow_pickle=False) as z:
        return by_id(z["ids"], z["scores"])


def score_diff(mine: list[float], ids: list[str], want: dict[str, float]) -> float:
    """Largest |difference| over the timed photos, relative to the range of the saved scores."""
    a, b = np.asarray(mine, dtype=np.float64), np.asarray([want[norm_id(i, DS)] for i in ids])
    return float(np.abs(a - b).max() / (b.max() - b.min()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", type=Path, default=ROOT.parent / "defectlens-bench-artifacts")
    a = ap.parse_args()
    rows = []
    for run in sorted(RUNS.glob("kaggle*")):
        photos = run / "photos.json"
        listed = json.loads(photos.read_text())["ids"] if photos.exists() else None
        for f in sorted(run.glob("*.json")):
            d = json.loads(f.read_text())
            if f.name in ("photos.json", "STATUS.json") or "gpu" not in d:
                continue
            for r in d["rows"]:
                want = saved_scores(r["method"], r["k"], a.staging / "benchmark/results", ROOT / "benchmark/results")
                diff = score_diff(r["scores"], listed or list(want)[:len(r["scores"])], want)
                if diff > TOLERANCE:
                    raise SystemExit(f"{r['method']}: scores differ from the benchmark's by {diff:.2e} of their range")
                rows.append({"precision": next(p for m, p in PRECISION.items() if r["method"].startswith(m)),
                             "score_max_diff": f"{diff:.2e}", "gpu": d["gpu"], "torch": d["torch"],
                             **{x: (f"{r[x]:.4f}" if isinstance(r.get(x), float) else r.get(x, "")) for x in
                                ("method", "k", "params_m", "trained_m", "load_ms", "model_ms", "total_ms", "refs_s",
                                 "memory_mb", "peak_gb")}})
    with open(ROOT / "benchmark/SPEED.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['method']:36s} {r['precision']:14s} {float(r['model_ms']):6.0f} ms  {float(r['peak_gb']):.2f} GB  "
              f"{float(r['params_m']):6.0f} M  score diff {r['score_max_diff']}")


if __name__ == "__main__":
    main()
