"""EXP-S1: choose the add-on's settings on MVTec AD + VisA only, by the rule registered before this script ran.

What and why: the add-on's signal, form and weight were first chosen on MPDD + VisA and then reported on them. Here they
are chosen again on MVTec AD + VisA with the development draws (seeds 42-46); MPDD, BTAD, DTD-Synthetic, KolektorSDD2,
DAGM and Liver CT take no part, so they report the choice without having made it. The script reads the files of the two
selection sets only (SELECT); nothing of the others is opened.
Few-shot: s = one of 6 residual features of a test photo (final layer, block 12, block 18; top-1% mean or max);
  U = logit + lam s; C = logit + lam s / mu, mu = the same feature's leave-one-out mean over the references (k >= 2).
  One signal for all k: its best lam of U at k = 1, its best (form, lam) over the mean of k = 2 and 4; the signal with
  the highest mean over k = 1, 2, 4 wins.
Transductive: m = 1, 2, 4 or 8 references (the most normal-looking test photos), 8 signals, lam.
Ties: the smaller lam, then the fewer references.
Inputs: W1b's scores (V1's logit parts and features; outputs/enhance/v1e/full/v1d), the calibration rows
  (outputs/enhance/v1f/full/v1d/calib.csv), the pack's transductive logits (v1c/full-v2/v1c) and their features
  (v1j/full-v2/v1d). Score files are arrays outside git: --staging, the mirror of the repository's big files.
Usage: python heldout_select.py --staging ~/Downloads/defectlens-bench-artifacts [--out decision.json]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ENH = Path(__file__).resolve().parents[4]  # enhancements/
SELECT = ("mvtec_ad", "visa")
N_CLASSES = {"mvtec_ad": 15, "visa": 12}
DRAWS, KS, MS = ("42", "43", "44", "45", "46"), (1, 2, 4), (1, 2, 4, 8)
LAMS = tuple(2.0**e for e in range(-4, 5))
OLD = {"signal": "block12_top1", "k1": {"form": "U", "lam": 0.5}, "k24": {"form": "C", "lam": 0.25},
       "transductive": {"m": 8, "signal": "b12_top1", "lam": 0.5}}


def class_files(folder: Path) -> dict[tuple[str, str], Path]:
    """{(dataset, class): npz} of the selection sets in a run's w0/ and w1/ scores folders."""
    out = {}
    for ds in SELECT:
        found = sorted(folder.glob(f"w[01]/scores/{ds}__*.npz"))
        if len(found) != N_CLASSES[ds]:
            raise RuntimeError(f"{folder}: {len(found)} classes of {ds}, {N_CLASSES[ds]} expected")
        out.update({(ds, p.stem.split("__", 1)[1]): p for p in found})
    return out


def mean_auroc(per_class: dict[tuple[str, str], float]) -> float:
    """Mean over the selection sets of the class mean."""
    return float(np.mean([np.mean([v for (d, _), v in per_class.items() if d == ds]) for ds in SELECT]))


def best(table: dict, order) -> tuple:
    """The key with the highest value; ties go to the smallest order(key)."""
    top = max(table.values())
    return min((k for k, v in table.items() if v >= top - 1e-9), key=order)


def few_shot(scores: Path, calib: Path) -> dict:
    """Every candidate's selection score {(signal, form, lam, k): I-AUROC} and the registered choice."""
    mu = defaultdict(list)
    with open(calib, newline="") as f:
        for r in csv.DictReader(f):
            if r["kind"] == "loo" and r["dataset"] in SELECT:
                for name in list(r)[7:]:
                    mu[(r["dataset"], r["class"], r["draw"], int(r["k"]), name)].append(float(r[name]))
    names = ["final_top1", "final_max", "block12_top1", "block12_max", "block18_top1", "block18_max"]
    acc: dict = defaultdict(dict)
    base: dict = defaultdict(dict)
    for (ds, c), path in class_files(scores).items():
        z = np.load(path)
        y, settings = z["labels"], [str(s) for s in z["settings"]]
        cell: dict = defaultdict(list)
        for d in DRAWS:
            for k in KS:
                j = settings.index(f"{k}|{d}")
                logit = z["parts"][:, j, :2].astype(np.float64).sum(1)
                cell[("none", "", 0.0, k)].append(100 * roc_auc_score(y, logit))
                for i, name in enumerate(names):
                    s = z["feats"][:, j, i].astype(np.float64)
                    forms = {"U": s}
                    if k >= 2:
                        forms["C"] = s / np.mean(mu[(ds, c, d, k, name)])
                    for form, x in forms.items():
                        for lam in LAMS:
                            cell[(name, form, lam, k)].append(100 * roc_auc_score(y, logit + lam * x))
        for key, vals in cell.items():
            (base if key[0] == "none" else acc)[key][(ds, c)] = float(np.mean(vals))
    table = {key: mean_auroc(v) for key, v in acc.items()}
    choice = {}
    for name in names:
        one = {lam: table[(name, "U", lam, 1)] for lam in LAMS}
        lam1 = best(one, lambda x: x)
        more = {(form, lam): np.mean([table[(name, form, lam, k)] for k in (2, 4)]) for form in "UC" for lam in LAMS}
        form, lam24 = best(more, lambda x: (x[1], x[0]))
        choice[name] = {"k1": {"form": "U", "lam": lam1, "score": one[lam1]},
                        "k24": {"form": form, "lam": lam24, "score": float(more[(form, lam24)])},
                        "mean": float((one[lam1] + 2 * more[(form, lam24)]) / 3)}
    win = best({n: v["mean"] for n, v in choice.items()}, names.index)
    old = [table[(OLD["signal"], "U", 0.5, 1)], *(table[(OLD["signal"], "C", 0.25, k)] for k in (2, 4))]
    return {"signal": win, **{k: choice[win][k] for k in ("k1", "k24")}, "mean": choice[win]["mean"],
            "without_add_on": float(np.mean([mean_auroc(base[("none", "", 0.0, k)]) for k in KS])),
            "old_settings_mean": float(np.mean(old)), "per_signal": choice}


def transductive(logits: Path, feats: Path) -> dict:
    """The same for the transductive setting: {(m, signal, lam): I-AUROC} and the registered choice."""
    acc: dict = defaultdict(dict)
    base: dict = defaultdict(dict)
    files = class_files(feats)
    for key, path in class_files(logits).items():
        a, b = np.load(path), np.load(files[key])
        if list(a["ids"]) != list(b["ids"]) or not np.array_equal(a["labels"], b["labels"]):
            raise RuntimeError(f"{key}: photo ids or labels differ between the two runs")
        fs, bs = [str(s) for s in a["feat_settings"]], [str(s) for s in b["settings"]]
        names = [str(s) for s in b["feat_names"]]
        for m in MS:
            logit = a["feats"][:, fs.index(f"zt|{m}|"), :2].astype(np.float64).sum(1)
            base[m][key] = 100 * roc_auc_score(a["labels"], logit)
            for i, name in enumerate(names):
                s = b["feats"][:, bs.index(f"zt|{m}|"), i].astype(np.float64)
                for lam in LAMS:
                    acc[(m, name, lam)][key] = 100 * roc_auc_score(a["labels"], logit + lam * s)
    table = {key: mean_auroc(v) for key, v in acc.items()}
    names = sorted({k[1] for k in table}, key=lambda n: (n != "b12_top1", n))
    m, name, lam = best(table, lambda x: (x[2], x[0], names.index(x[1])))
    return {"m": m, "signal": name, "lam": lam, "score": table[(m, name, lam)],
            "without_add_on": {str(x): mean_auroc(base[x]) for x in MS},
            "old_settings_score": table[(8, "b12_top1", 0.5)],
            "best_per_m": {str(x): max(v for k, v in table.items() if k[0] == x) for x in MS},
            "best_per_signal": {n: max(v for k, v in table.items() if k[1] == n) for n in names}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--staging", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    big, small = a.staging / "enhancements" / "outputs" / "enhance", ENH / "outputs" / "enhance"
    out = {"registry": "EXP-S1-heldout-selection", "selection_sets": SELECT, "draws": DRAWS,
           "few_shot": few_shot(big / "v1e" / "full" / "v1d", small / "v1f" / "full" / "v1d" / "calib.csv"),
           "transductive": transductive(big / "v1c" / "full-v2" / "v1c", big / "v1j" / "full-v2" / "v1d"),
           "old_settings": OLD}
    text = json.dumps(out, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
