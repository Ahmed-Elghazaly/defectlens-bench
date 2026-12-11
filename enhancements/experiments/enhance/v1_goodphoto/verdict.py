"""Apply EXP-V1-goodphoto's registered decision rule to V1's Kaggle output (runs on the Mac, CPU, seconds).

What: V1's notebook writes per-class image AUROC for k = 0, 1, 2, 4 good photos (metrics_image.csv). Its own summary
only compares with AnomalyVFM, because SubspaceAD's numbers live in T0's output. This script joins the two and applies
the rule exactly as written in experiments/registry.yaml (EXP-V1-goodphoto), before anyone looks at the numbers:
  primary   V1(k=1) vs the better of AnomalyVFM (k=0, T0 variant Z) and SubspaceAD 1-shot (T0 variant R_pca);
            pass if the gain is >= 1.0 on at least one of MPDD and VisA and >= -0.5 on every dataset;
  guard     V1(k=0) within 0.5 of AnomalyVFM on every dataset;
  secondary V1(k=1) vs every other variant in the file (T0: F1_pca, F1_knn, F3_*; T0b: G1-G3, F3, R_boot, B_*;
            the transductive ones are only reported).
The same script judges EXP-V1b-confirm (held-out MVTec AD + BTAD) with T0b's metrics_image.csv, which has T0's
columns (dataset, class, seed, variant, I-AUROC) and the variants Z and R_pca.
Metric convention (same as V1 and T0): per class, image AUROC in percent; a dataset value is the mean over classes,
then the mean over the 5 good-photo draws (seeds 42-46; T0 picked the same photos per seed).
Also reported, as information and not part of the rule: the paired per-class difference V1(k=1) - better single
model with a class-cluster bootstrap 95% interval (B = 1000), so a 1-point mean is not read as more than it is.
Usage: python experiments/enhance/v1_goodphoto/verdict.py <v1 metrics_image.csv> <t0 metrics_image.csv> [out.json]
"""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

GAIN_MIN = 1.0  # registry: >= 1.0 on at least one dataset
LOSS_MAX = 0.5  # registry: loses by no more than 0.5 on the other
ZS_GUARD = 0.5  # registry: V1(k=0) within 0.5 of AnomalyVFM
BOOT_B = 1000  # AGENTS.md §5: cluster bootstrap, B = 1000
BOOT_SEED = 0


def _read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def v1_class_table(rows: list[dict]) -> dict:
    """{(dataset, k): {class: I-AUROC averaged over draws}} from V1's metrics_image.csv.

    k = 0 has no draw (seed column empty), so its value is the single row; k >= 1 averages the 5 draws per class.
    Raises if a (dataset, k) has classes with different draw counts (a partial run must not pass silently)."""
    acc: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[(r["dataset"], int(r["k"]))][r["class"]].append(float(r["I-AUROC"]))
    out = {}
    for key, per_class in acc.items():
        counts = {len(v) for v in per_class.values()}
        if len(counts) != 1:
            raise ValueError(f"{key}: classes have different numbers of draws {sorted(counts)}")
        out[key] = {c: sum(v) / len(v) for c, v in per_class.items()}
    return out


def t0_class_table(rows: list[dict]) -> dict:
    """{(dataset, variant): {class: I-AUROC averaged over T0's 5 draws}} from T0's metrics_image.csv."""
    acc: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[(r["dataset"], r["variant"])][r["class"]].append(float(r["I-AUROC"]))
    return {key: {c: sum(v) / len(v) for c, v in pc.items()} for key, pc in acc.items()}


def dataset_mean(per_class: dict) -> float:
    """Mean over classes of draw-averaged AUROC. Equal to 'class mean per draw, then mean over draws' when every
    class has the same draws, which v1_class_table enforces."""
    return sum(per_class.values()) / len(per_class)


def paired_boot_ci(diffs: list[float], b: int = BOOT_B, seed: int = BOOT_SEED) -> tuple[float, float]:
    """95% percentile interval of the mean of per-class differences, resampling classes (the clusters) with
    replacement. Few classes (MPDD has 6) make this wide; it is information, not part of the rule."""
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(b))
    return means[int(0.025 * b)], means[int(0.975 * b) - 1]


def verdict(v1_rows: list[dict], t0_rows: list[dict]) -> dict:
    """The registered decision for every dataset present in both files, plus secondaries and the k curve."""
    v1 = v1_class_table(v1_rows)
    t0 = t0_class_table(t0_rows)
    datasets = sorted({ds for ds, _ in v1} & {ds for ds, _ in t0})
    if not datasets:
        raise ValueError("no dataset is present in both files")
    res: dict = {"datasets": {}, "rule": {"gain_min": GAIN_MIN, "loss_max": LOSS_MAX, "zs_guard": ZS_GUARD}}
    gains, guards = {}, {}
    for ds in datasets:
        z, r = t0[(ds, "Z")], t0[(ds, "R_pca")]
        v1k1, v1k0 = v1[(ds, 1)], v1[(ds, 0)]
        classes = sorted(v1k1)
        if set(classes) != set(z) or set(classes) != set(r) or set(classes) != set(v1k0):
            raise ValueError(f"{ds}: class lists differ between V1 and T0")
        zs, rs = dataset_mean(z), dataset_mean(r)
        better = max(zs, rs)
        best_name = "Z" if zs >= rs else "R_pca"
        gains[ds] = dataset_mean(v1k1) - better
        guards[ds] = dataset_mean(v1k0) - zs
        diffs = [v1k1[c] - (z if best_name == "Z" else r)[c] for c in classes]
        row = {
            "V1_k": {str(k): dataset_mean(v1[(ds, k)]) for (d, k) in sorted(v1) if d == ds},
            "Z": zs, "R_pca": rs, "better_single": better, "better_name": best_name,
            "gain_k1": gains[ds], "gain_k1_boot95": paired_boot_ci(diffs),
            "zero_shot_delta": guards[ds],
            "reference_effect_k1_minus_k0": dataset_mean(v1k1) - dataset_mean(v1k0),
            "per_class_k1_minus_better": dict(zip(classes, diffs, strict=True)),
        }
        for sec in sorted(v for d, v in t0 if d == ds and v not in ("Z", "R_pca")):  # T0: F1_*, F3_*; T0b: G1, F3, ...
            row[f"vs_{sec}"] = dataset_mean(v1k1) - dataset_mean(t0[(ds, sec)])
        res["datasets"][ds] = row
    res["pass"] = max(gains.values()) >= GAIN_MIN and min(gains.values()) >= -LOSS_MAX
    res["zero_shot_guard_pass"] = all(abs(v) <= ZS_GUARD for v in guards.values())
    return res


def main(argv: list[str]) -> None:
    v1_csv, t0_csv = Path(argv[0]), Path(argv[1])
    out = verdict(_read(v1_csv), _read(t0_csv))
    text = json.dumps(out, indent=1)
    if len(argv) > 2:
        Path(argv[2]).write_text(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
