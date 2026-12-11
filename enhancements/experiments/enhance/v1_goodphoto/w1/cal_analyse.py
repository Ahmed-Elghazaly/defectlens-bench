"""Apply EXP-V1f-cal's registered rule (runs on the Mac, CPU, seconds): does dividing the raw good-photo residual by
the good photos' own residual (leave-one-out, or nuisance copies) beat the plain residual when it is added to V1's logit?

Where it sits: step 2 of the owner's 2026-12-10 order. The probe showed that V1 + lam x (raw residual) beats V1, but one
global lam hurts the classes whose good photos do not show their normal variation (MPDD brackets). The calibration run
(w1.py TRAIN = 'calib') measured, from the good photos alone, how large that residual already is between normal photos;
this script turns it into a per-class, per-draw weight and judges it.

Inputs (nothing here reads a model):
  --scores  W1b's run folder (outputs/enhance/v1e/full/v1d): w*/scores/<dataset>__<class>.npz with, per test photo and
            setting 'k|draw', V1 run v3's logit parts (columns 0 + 1 = V1's logit; equal to the pack's base, checked by
            w1/analyse.py) and the 6 raw residual features (w1.feature_names('rawhead') order).
  --calib   the calibration run's calib.csv: one row per (dataset, class, draw, k, good photo j, kind, copy) with the
            same 6 features; kinds self (reading check), loo (k >= 2), aug.
Forms (registry EXP-V1f-cal): U = V1 + lam s; C_aug = V1 + lam s / mu_aug; C_loo = V1 + lam s / mu_loo (k >= 2 only);
  s = the test photo's feature, mu = the mean of the same feature over that kind's rows of the same class, draw and k.
  lam from 2^-4 ... 2^4, chosen per form and signal on MPDD + VisA (mean over the form's k); the lam one global choice
  over all four datasets would pick is reported as a secondary view (owner rule 2026-12-09).
Rule (primary signal block12_top1): a calibrated form is promoted over U if its four-dataset mean over its k is higher,
  the paired class-cluster bootstrap 95% interval of the gain excludes 0 on all four datasets or on the held-out pair
  (MVTec AD + BTAD), and no dataset falls more than 1.0 below U at any of its k.
Usage: python cal_analyse.py --scores <W1b run folder> --calib <calib.csv> [--out decision.json]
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


an = _load(HERE / "analyse.py", "v1f_w1_analyse")  # scores_by_class, feature_names, BRACKETS, pa (auroc, boot_ci, mean)
pa = an.pa

DATASETS = ("mpdd", "visa", "mvtec_ad", "btad")
DEV, HELD = ("mpdd", "visa"), ("mvtec_ad", "btad")
LAMS = tuple(2.0 ** e for e in range(-4, 5))  # registry: 2^-4 ... 2^4
SIGNALS = ("block12_top1", "final_top1", "block18_top1")
PRIMARY = "block12_top1"  # the probe's best signal (picked after seeing test data: stated in the registry)
FORMS = {"U": (1, 2, 4), "C_aug": (1, 2, 4), "C_loo": (2, 4)}  # form: the k it is defined at
KIND = {"C_aug": "aug", "C_loo": "loo"}
LOSS_MAX = 1.0  # registry: no dataset more than 1.0 below U at any k
MU_MIN = 1e-6  # a calibration mean at or below this cannot divide (it would mean identical tokens)


def load_scores(folder: Path) -> dict[tuple[str, str], dict]:
    """{(dataset, class): {labels (N,), keys [(k, draw)], v1 (N, S) logits, feats {name: (N, S)}}} for k >= 1."""
    import numpy as np

    names = an.feature_names("rawhead")
    out = {}
    for (ds, cls), path in an.scores_by_class(folder).items():
        z = np.load(path)
        if z["feats"].shape[-1] != len(names):
            raise ValueError(f"{path}: {z['feats'].shape[-1]} features, rawhead has {len(names)}")
        keep = [j for j, s in enumerate(z["settings"]) if int(str(s).split("|")[0]) > 0]
        parts = z["parts"][:, keep, :].astype(np.float64)
        feats = z["feats"][:, keep, :].astype(np.float64)
        out[(ds, cls)] = {"labels": z["labels"].astype(int),
                          "keys": [(int(str(z["settings"][j]).split("|")[0]), str(z["settings"][j]).split("|")[1])
                                   for j in keep],
                          "v1": parts[:, :, 0] + parts[:, :, 1],
                          "feats": {n: feats[:, :, c] for c, n in enumerate(names)}}
    return out


def load_mu(path: Path) -> dict[tuple[str, str, str, int, str], dict[str, float]]:
    """{(dataset, class, draw, k, kind): {feature: mean over that kind's rows}} from calib.csv (loo: over the k good
    photos; aug: over the k photos and their copies). 'self' rows are kept for the reading check."""
    names = an.feature_names("rawhead")
    sums: dict = defaultdict(lambda: [0.0] * len(names))
    counts: dict = defaultdict(int)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["dataset"], r["class"], str(r["draw"]), int(r["k"]), r["kind"])
            counts[key] += 1
            for i, n in enumerate(names):
                sums[key][i] += float(r[n])
    return {key: {n: sums[key][i] / counts[key] for i, n in enumerate(names)} for key in counts}


def term(entry: dict, ds: str, cls: str, col: int, form: str, sig: str, mu: dict):
    """The added term before lam for one setting column: s (U) or s / mu (calibrated); None where the form is not
    defined (C_loo at k = 1)."""
    k, draw = entry["keys"][col]
    if k not in FORMS[form]:
        return None
    s = entry["feats"][sig][:, col]
    if form == "U":
        return s
    key = (ds, cls, draw, k, KIND[form])
    if key not in mu:
        raise KeyError(f"no calibration rows for {key}")
    m = mu[key][sig]
    if not m > MU_MIN:
        raise ValueError(f"{key}: calibration mean {m} of {sig} cannot divide")
    return s / m


def class_table(data: dict, mu: dict, form: str, sig: str, lam: float) -> dict[tuple[str, int], dict[str, float]]:
    """{(dataset, k): {class: AUROC of V1 + lam x term, mean over the draws}} for the form's k."""
    acc: dict = defaultdict(lambda: defaultdict(list))
    for (ds, cls), entry in data.items():
        for col, (k, _draw) in enumerate(entry["keys"]):
            t = term(entry, ds, cls, col, form, sig, mu)
            if t is not None:
                acc[(ds, k)][cls].append(pa.auroc(entry["v1"][:, col] + lam * t, entry["labels"]))
    return {key: {cls: pa.mean(v) for cls, v in per.items()} for key, per in acc.items()}


def mean_over(table: dict, datasets: tuple, ks: tuple) -> float:
    """Mean over datasets of (mean over k of the dataset's class mean)."""
    return pa.mean(pa.mean(pa.mean(table[(ds, k)].values()) for k in ks) for ds in datasets)


def select(data: dict, mu: dict, form: str, sig: str, datasets: tuple) -> tuple[float, dict]:
    """The lam of LAMS with the highest mean over datasets and the form's k (ties: the smaller lam), and its table."""
    best = None
    for lam in LAMS:
        table = class_table(data, mu, form, sig, lam)
        value = mean_over(table, datasets, FORMS[form])
        if best is None or value > best[0] + 1e-12:
            best = (value, lam, table)
    return best[1], best[2]


def summary(table: dict, ks: tuple) -> dict:
    """{dataset: {k: class mean}} plus the four-dataset and held-out means over ks."""
    return {"datasets": {ds: {str(k): pa.mean(table[(ds, k)].values()) for k in ks} for ds in DATASETS},
            "four": mean_over(table, DATASETS, ks), "held_out": mean_over(table, HELD, ks), "dev": mean_over(table, DEV, ks)}


def judge(cal: dict, base: dict, ks: tuple) -> dict:
    """The registry rule for one calibrated table against U's table on the calibrated form's k."""
    gains = {ds: {cls: pa.mean(cal[(ds, k)][cls] - base[(ds, k)][cls] for k in ks) for cls in cal[(ds, ks[0])]}
             for ds in DATASETS}
    four, held = pa.mean(pa.mean(g.values()) for g in gains.values()), pa.mean(pa.mean(gains[ds].values()) for ds in HELD)
    ci_four, ci_held = pa.boot_ci(gains), pa.boot_ci({ds: gains[ds] for ds in HELD})
    worst = min(pa.mean(cal[(ds, k)].values()) - pa.mean(base[(ds, k)].values()) for ds in DATASETS for k in ks)
    promoted = four > 0 and (ci_four[0] > 0 or ci_held[0] > 0) and worst >= -LOSS_MAX
    return {"gain_four": four, "ci95_four": ci_four, "gain_held_out": held, "ci95_held_out": ci_held,
            "worst_dataset_k": worst, "promoted": bool(promoted)}  # numpy comparisons give numpy bools: json needs bool


def self_check(mu: dict) -> float:
    """The largest mean residual of the 'self' rows (the bank holds the photo itself: must be ~0)."""
    return max((v for key, feats in mu.items() if key[4] == "self" for v in feats.values()), default=float("nan"))


def run(scores: Path, calib: Path) -> dict:
    data, mu = load_scores(scores), load_mu(calib)
    out: dict = {"registry": "EXP-V1f-cal", "scores": str(scores), "calib": str(calib), "self_max": self_check(mu),
                 "v1": summary(class_table(data, mu, "U", PRIMARY, 0.0), (1, 2, 4)), "signals": {}}
    for sig in SIGNALS:
        entry: dict = {}
        tables = {}
        for form, ks in FORMS.items():
            lam, table = select(data, mu, form, sig, DEV)
            lam_all, _ = select(data, mu, form, sig, DATASETS)
            tables[form] = table
            entry[form] = {"lam_dev": lam, "lam_all_four": lam_all, **summary(table, ks),
                           "brackets": {c: {str(k): table[("mpdd", k)][c] for k in ks}
                                        for c in an.BRACKETS if c in table[("mpdd", ks[0])]}}
        for form in KIND:
            entry[form]["rule"] = judge(tables[form], tables["U"], FORMS[form])
        out["signals"][sig] = entry
    out["promoted"] = [f for f in KIND if out["signals"][PRIMARY][f]["rule"]["promoted"]]
    return out


def main(argv: list[str]) -> dict:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("--scores", required=True)
    p.add_argument("--calib", required=True)
    p.add_argument("--out")
    a = p.parse_args(argv)
    out = run(Path(a.scores), Path(a.calib))
    text = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(text)
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
