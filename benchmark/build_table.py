"""Merge every scoring run into one benchmark table and a coverage list.

What: reads benchmark/results/*/per_class.csv (one folder per scoring run), aggregates all rows together (so seeds
of one setting scored in different runs are averaged together: class mean per seed, then mean and sample SD over
seeds), and writes
  benchmark/summary.csv  one row per (source, variant, dataset, shots): the 14 metrics, their SDs, seed counts
  benchmark/STATUS.csv   per row: image / pixel metrics present, canonical test set, standard few-shot draws
Why: one place to read every method on the same evaluator (benchmark/README.md).
Usage: PYTHONPATH=src python benchmark/build_table.py
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from defectlens_bench.eval.protocol import FEW_SHOT_DATASETS  # noqa: E402
from defectlens_bench.eval.score import SUMMARY_FIELDS, aggregate, write_csv  # noqa: E402

STANDARD_SEEDS = {"10", "20", "30"}
STATUS_FIELDS = ["source", "variant", "dataset", "shots", "seeds", "image_metrics", "pixel_metrics", "test_set",
                 "few_shot_draws", "note"]


def load_rows() -> list[dict]:
    rows = []
    for f in sorted((ROOT / "benchmark/results").glob("*/per_class.csv")):
        with open(f, newline="") as fh:
            rows += [{**r, "_run": f.parent.name} for r in csv.DictReader(fh)]
    return rows


def draws_status(r: dict) -> str:
    if int(r["shots"]) == 0:
        return "n/a (zero-shot)"
    if r["dataset"] not in FEW_SHOT_DATASETS:
        return "not canonical (no train split)"
    if set(r["seeds"].split()) == STANDARD_SEEDS and r["source"] == "adaptclip":
        return "standard (benchmark/draws.csv)"
    return "own draws"


def main() -> None:
    rows = load_rows()
    summary = aggregate(rows)
    write_csv(ROOT / "benchmark/summary.csv", summary, SUMMARY_FIELDS)
    status = []
    for r in summary:
        has = {lvl: any(not math.isnan(float(r[m])) for m in ms) for lvl, ms in
               (("image", ("I-AUROC",)), ("pixel", ("P-AUROC", "AUPRO@30")))}
        status.append({**{k: r[k] for k in ("source", "variant", "dataset", "shots", "seeds", "note")},
                       "image_metrics": f"yes ({r['n_seeds_image']} seeds)" if has["image"] else "no",
                       "pixel_metrics": f"yes ({r['n_seeds_pixel']} seeds)" if has["pixel"] else "no",
                       "test_set": "canonical" if r["testset"] == "canonical" else f"other: {r['testset'][:120]}",
                       "few_shot_draws": draws_status(r)})
    write_csv(ROOT / "benchmark/STATUS.csv", status, STATUS_FIELDS)
    print(f"{len(rows)} class rows -> {len(summary)} summary rows")


if __name__ == "__main__":
    main()
