"""The B1-split-gate rule (experiments/registry.yaml, decided before the run): is the two-GPU split run (patch 0009)
the same run as one-GPU run A, up to the GPU's own run-to-run noise?

Why: GPU training is not bit-reproducible (G3: a resumed run differed by up to 2.4e-7), so the split run cannot be
required to equal A exactly. A second one-GPU run B measures that noise; the split run must stay within a small
multiple of it, and the random-number positions, which are exact by construction, must match exactly.
Inputs: the --rng-log CSVs of A, B and the split run's ranks; weights_check.compare_pkls results (B vs A, split vs A).
Rule: (a) every micro-batch computed exactly once in the split run; (b) its CUDA generator offsets before and
after equal A's; (c) model.pkl: if B equals A bit for bit, the split run must too, else
max|split - A| <= 3 * max|B - A|; (d) every micro-batch loss (total, image, mask):
|split - A| <= 3 * max|B - A| + 1e-6 * |A|.
"""

import csv
from pathlib import Path

FACTOR = 3.0  # registry B1-split-gate
REL_FLOOR = 1e-6
LOSSES = ("loss", "img_loss", "mask_loss")


def read_rng_logs(paths: list[Path]) -> dict[tuple[int, int], dict]:
    """(step, micro-batch) -> row, over one or more rank files; a micro-batch logged twice is an error."""
    rows: dict[tuple[int, int], dict] = {}
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                key = (int(row["step"]), int(row["accumulation_index"]))
                if key in rows:
                    raise ValueError(f"micro-batch {key} appears twice (in {path})")
                rows[key] = row
    return rows


def verdict(a: dict, b: dict, split: dict, pkl_ab: dict, pkl_as: dict, factor: float = FACTOR,
            rel_floor: float = REL_FLOOR) -> dict:
    """Apply the rule; return the verdict with every number it used."""
    checks: dict = {}
    checks["same_micro_batches"] = set(a) == set(b) == set(split) and len(a) > 0
    keys = sorted(set(a) & set(split))
    checks["offsets_equal"] = all((split[k]["offset_before"], split[k]["offset_after"])
                                  == (a[k]["offset_before"], a[k]["offset_after"]) for k in keys) and len(keys) > 0
    if "error" in pkl_ab or "error" in pkl_as:  # e.g. different tensor names: not comparable, not the same run
        checks["weights_within_noise"] = False
    elif pkl_ab["identical"]:
        checks["weights_within_noise"] = bool(pkl_as["identical"])
    else:
        checks["weights_within_noise"] = pkl_as["max_abs_diff"] <= factor * pkl_ab["max_abs_diff"]
    noise = max(abs(float(b[k][m]) - float(a[k][m])) for k in sorted(set(a) & set(b)) for m in LOSSES)
    worst = max(abs(float(split[k][m]) - float(a[k][m])) - (factor * noise + rel_floor * abs(float(a[k][m])))
                for k in keys for m in LOSSES)
    checks["losses_within_noise"] = worst <= 0
    return {"pass": all(checks.values()), "checks": checks, "factor": factor,
            "weights_max_abs_diff": {"B_vs_A": pkl_ab.get("max_abs_diff"), "split_vs_A": pkl_as.get("max_abs_diff")},
            "weights_identical": {"B_vs_A": pkl_ab["identical"], "split_vs_A": pkl_as["identical"]},
            "loss_noise_B_vs_A": noise, "loss_worst_margin": worst}
