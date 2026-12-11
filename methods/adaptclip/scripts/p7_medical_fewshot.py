"""Why few-shot scores below zero-shot on HeadCT, BrainMRI and Br35H (REPORT section D; owner request 2026-12-07).

What: reads gpu9-v2's saved per-image score files (outputs/gpu9-v2/P7/mvtec2<set>/<k>shot_seed<s>/) and, per setting,
prints the image AUROC of the actual score and of two swaps that change one part at a time, plus how unusual each
reference scan is (its zero-shot score's rank among the test normals). The fusion is the official one
(multi_eval.py): zero-shot = mean(va, ta, map peak); few-shot = harmonic(mean(va, ta, pqa), map peak). The script
first checks that these formulas reproduce the saved scores.
Why: no GPU is needed; every input is a committed output of a recorded run.
Run: uv run python scripts/p7_medical_fewshot.py outputs/gpu9-v2/P7
"""

import csv
import glob
import sys

import numpy as np

from adaptclip_repro import fullmetrics


def load(d: str):
    rows = sorted(csv.DictReader(open(glob.glob(f"{d}/*_image_scores.csv")[0])), key=lambda r: r["img_path"])
    parts = {k: np.array([float(r[k]) for r in rows]) if rows[0][k] != "" else None
             for k in ("score", "va_score", "ta_score", "pqa_score", "map_max")}
    return parts, np.array([int(r["label"]) for r in rows]), rows


def auc(s, y) -> float:
    return fullmetrics.image_metrics(s, y)["I-AUROC"] * 100


def harm(a, b):
    return 2 / (1 / a + 1 / b)


def main(root: str) -> None:
    for ds in ("headct", "brainmri", "br35h"):
        z, y, rows0 = load(f"{root}/mvtec2{ds}/0shot_seed10")
        va, ta, mm0 = z["va_score"], z["ta_score"], z["map_max"]
        assert np.abs((va + ta + mm0) / 3 - z["score"]).max() < 1e-6  # zero-shot formula reproduces the file
        name = {r["img_path"].rsplit("/", 1)[-1]: r for r in rows0}
        normals = np.array([float(r["score"]) for r in rows0 if r["label"] == "0"])
        print(f"== {ds}: zero-shot {auc(z['score'], y):.2f}; va {auc(va, y):.2f}, ta {auc(ta, y):.2f}, "
              f"map peak {auc(mm0, y):.2f}")
        print("   setting        actual | zero-shot map | few-shot map, no pqa | pqa | map | reference rank (%)")
        for d in sorted(glob.glob(f"{root}/mvtec2{ds}/[124]shot_seed*")):
            k, yk, rows = load(d)
            assert [r["img_path"] for r in rows] == [r["img_path"] for r in rows0] and (yk == y).all()
            assert np.abs(harm((va + ta + k["pqa_score"]) / 3, k["map_max"]) - k["score"]).max() < 1e-6
            refs = [x.strip().rsplit("/", 1)[-1] for x in open(glob.glob(f"{d}/*prompts.txt")[0]) if x.strip()]
            assert all(name[r]["label"] == "0" for r in refs)  # normal-only references
            ranks = [round(100 * (normals < float(name[r]["score"])).mean()) for r in refs]
            print(f"   {d.rsplit('/', 1)[-1]:13s} {auc(k['score'], y):6.2f} | "
                  f"{auc(harm((va + ta + k['pqa_score']) / 3, mm0), y):13.2f} | "
                  f"{auc((va + ta + k['map_max']) / 3, y):20.2f} | {auc(k['pqa_score'], y):5.2f} | "
                  f"{auc(k['map_max'], y):5.2f} | {ranks}")


if __name__ == "__main__":
    main(sys.argv[1])
