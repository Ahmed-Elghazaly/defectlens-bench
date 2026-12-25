"""Our model trained with three seeds (12, 13, 14) next to the other methods: benchmark/SEEDS.csv.

What: per regime (zero-shot, few-shot k = 1, 2, 4 on the standard draws, transductive), metric and core industrial set
(and their mean): the value of each training seed, mean and SD over the three, the other methods' values, and per method
"stable", EXP-A3's rule: all three seeds are above it. "above" counts the seeds that are. Few-shot values are the mean
over the three draws of good photos first, so the SD here is the training's, not the draws'.
Seed 12 is the benchmark's own model (results/enhance), seeds 13 and 14 are the ablation runs of the same recipe
(results/ablation_ref-s13, -s14). The settings of the add-on were chosen with seed 12 only and are the same for all
three (EXP-S1).
Usage: PYTHONPATH=src python benchmark/seed_table.py
"""

from __future__ import annotations

import csv
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
import make_results as mr  # noqa: E402

TRAINING = {12: ("V1", None), 13: ("V1s13", "ablation_ref-s13"), 14: ("V1s14", "ablation_ref-s14")}
CORE = mr.CORE_INDUSTRIAL
METRICS = ("I-AUROC", "P-AUROC", "P-AP", "AUPRO@30")
OTHERS_ZS = ("AdaptCLIP", "AnomalyVFM (released)", "MRAD-TF", "MRAD-FT", "MRAD-CLIP")
FIELDS = ["regime", "k", "model", "metric", "dataset", "s12", "s13", "s14", "mean", "sd", "other", "other_value",
          "above", "stable"]


def value(sm: dict, source: str, choosers: list, ds: str, shots: int, seeds, metric: str) -> float:
    """One cell of the benchmark tables (mean over the draws), or NaN."""
    got = mr.pick(sm, source, choosers, ds, shots, seeds)
    return statistics.mean(m[metric] for m in got[1].values()) if got else math.nan


def core_mean(per_set: list[float]) -> float:
    return statistics.mean(per_set) if not any(map(math.isnan, per_set)) else math.nan


def jobs() -> list[tuple]:
    """(regime, k in the tables, shots in per_class.csv, seeds of the draws, our variants' endings, other methods)."""
    few = [m for m in mr.FEW_SHOT if m[0] in ("AdaptCLIP", "SubspaceAD")]
    return [("zero-shot", 0, 0, None, {"AnomalyVFM-Ref": "-k0"}, [m for m in mr.ZERO_SHOT if m[0] in OTHERS_ZS]),
            *[("few-shot", k, k, mr.STANDARD_SEEDS, {"AnomalyVFM-Ref": "-standard-draws",
                                                     "AnomalyVFM-Ref + add-on": "+addon-standard-draws"}, few)
              for k in mr.SHOTS],
            ("transductive", 8, 0, None, {"AnomalyVFM-Ref": "-transductive-k8",
                                          "AnomalyVFM-Ref + add-on": "+addon-transductive-k8"},
             [m for m in mr.TRANSDUCTIVE if m[0].startswith("SubspaceAD")])]


def build(sm: dict) -> list[dict]:
    out = []
    for regime, k, shots, draws, ours, others in jobs():
        for model, ending in ours.items():
            for metric in METRICS:
                mine = {s: [value(sm, "enhancements", [mr.same(name + ending)], ds, shots, draws, metric)
                            for ds in CORE] for s, (name, _) in TRAINING.items()}
                rival = {c: [value(sm, src, ch, ds, shots, draws, metric) for ds in CORE] for c, src, ch in others}
                for i, ds in enumerate((*CORE, "core")):
                    v = [core_mean(mine[s]) if ds == "core" else mine[s][i] for s in TRAINING]
                    if any(map(math.isnan, v)):
                        raise RuntimeError(f"{regime} k = {k} {model} {metric} {ds}: a training seed is missing: {v}")
                    for other, vals in rival.items():
                        w = core_mean(vals) if ds == "core" else vals[i]
                        above = sum(x > w for x in v)
                        out.append({"regime": regime, "k": k, "model": model, "metric": metric, "dataset": ds,
                                    **{f"s{s}": f"{x:.4f}" for s, x in zip(TRAINING, v, strict=True)},
                                    "mean": f"{statistics.mean(v):.4f}", "sd": f"{statistics.stdev(v):.4f}",
                                    "other": other, "other_value": "" if math.isnan(w) else f"{w:.4f}",
                                    "above": "" if math.isnan(w) else above,
                                    "stable": "" if math.isnan(w) else above == len(v)})
    return out


def load() -> list[dict]:
    rows = mr.load_rows()
    for _, folder in TRAINING.values():
        if folder:
            with open(ROOT / "benchmark/results" / folder / "per_class.csv", newline="") as fh:
                rows += list(csv.DictReader(fh))
    return rows


def main() -> None:
    rows = build(mr.seed_means(load()))
    with open(ROOT / "benchmark/SEEDS.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["metric"] in ("I-AUROC", "AUPRO@30"):
            print(f"{r['regime']:12s} k={r['k']} {r['model']:24s} {r['metric']:8s} {r['dataset']:14s}"
                  f"{float(r['s12']):7.2f}{float(r['s13']):7.2f}{float(r['s14']):7.2f}  sd {float(r['sd']):.2f}  "
                  f"{r['other']} {float(r['other_value'] or 'nan'):.2f}  {r['above']}/3")


if __name__ == "__main__":
    main()
