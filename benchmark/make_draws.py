"""Write benchmark/draws.csv: the standard few-shot reference images (which normal training photos each k-shot run
uses), taken from AdaptCLIP-Repro's recorded Phase-7 lists (run gpu9-v2, seeds 10 / 20 / 30, k = 1, 2, 4).

Why: few-shot numbers are comparable across methods only if every method sees the same reference photos. AdaptCLIP's
lists are the only complete recorded set (its official sampler, seeds 10 / 20 / 30); adopting them means AdaptCLIP's
existing few-shot results already follow the standard and other methods' new runs use the same photos.
Only the datasets with a training pool of normal images are written (protocol.FEW_SHOT_DATASETS); HeadCT / BrainMRI /
Br35H (references from the test set) and KSDD (strips) are left out.
Liver CT (no AdaptCLIP run) uses AdaptCLIP's own sampler (third_party/AdaptCLIP/dataset/dataset.py PromptDataset:
torch.manual_seed(seed); torch.randint(0, n, (k,)) over the training list) on its training list sorted by file name
(benchmark/kaggle/liver_prep: train_good.txt), so an AdaptCLIP run given that list picks the same images. Like
AdaptCLIP's recorded lists, a draw can repeat an image (16 of the 531 recorded lists do; every method sees the same).
Usage: python benchmark/make_draws.py   (rewrites benchmark/draws.csv; deterministic)
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from defectlens_bench.eval.protocol import FEW_SHOT_DATASETS, canonical, norm_id  # noqa: E402

P7 = ROOT / "methods/adaptclip/outputs/gpu9-v2/P7"
LIVER_TRAIN = ROOT / "benchmark/kaggle/liver_prep/run_v1/train_good.txt"
SEEDS, SHOTS = (10, 20, 30), (1, 2, 4)


def adaptclip_sampler(names: list[str], k: int, seed: int) -> list[str]:
    """AdaptCLIP's few-shot pick of k images from an ordered list (with replacement, as its PromptDataset)."""
    import torch

    torch.manual_seed(seed)
    return [names[i] for i in torch.randint(0, len(names), (k,)).tolist()]


def liver_rows(names: list[str]) -> list[dict]:
    """draws.csv rows of Liver CT: AdaptCLIP's sampler on the sorted training list (paths below Liver_AD/hist_DIY)."""
    names = sorted(names)
    return [{"dataset": "liver_ct", "class": "liver_ct", "shots": k, "seed": seed, "rank": i, "id": n,
             "path": f"train/good/{n}"} for seed in SEEDS for k in SHOTS
            for i, n in enumerate(adaptclip_sampler(names, k, seed))]


def main() -> None:
    rows = []
    for f in sorted(P7.glob("*2*/*shot_seed*/*_test_prompts.txt")):
        aux_target, run = f.parent.parent.name, f.parent.name
        target = aux_target.split("2", 1)[1]
        shots, seed = map(int, re.fullmatch(r"(\d+)shot_seed(\d+)", run).groups())
        lines = [x.strip() for x in f.read_text().splitlines() if x.strip()]
        by_class: dict[str, list[str]] = {}
        for x in lines:
            by_class.setdefault(x.split("/")[0], []).append(x)
        for cls, paths in by_class.items():
            ds, c = canonical(target, cls)
            if ds not in FEW_SHOT_DATASETS:
                continue
            if len(paths) != shots:
                raise SystemExit(f"{f}: {cls} has {len(paths)} references for {shots} shots")
            rows += [{"dataset": ds, "class": c, "shots": shots, "seed": seed, "rank": i, "id": norm_id(p),
                      "path": p} for i, p in enumerate(paths)]
    if "liver_ct" in FEW_SHOT_DATASETS:
        rows += liver_rows([x for x in LIVER_TRAIN.read_text().splitlines() if x])
    rows.sort(key=lambda r: (r["dataset"], r["class"], r["shots"], r["seed"], r["rank"]))
    with open(ROOT / "benchmark/draws.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "rows;", sorted({r["dataset"] for r in rows}))


if __name__ == "__main__":
    main()
