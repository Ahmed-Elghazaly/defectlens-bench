"""Apply EXP-V1p-probe's registered decision rule to the probe notebook's output (runs on the Mac, CPU, seconds).

What: probe.py saves, for every test photo of MPDD, VisA, MVTec AD and BTAD and every setting (k = 1, 4 good photos;
draws 42-46), V1's logit and the candidate signals for P1 and P2 (signals/<dataset>__<class>.npz). This script turns
them into the decisions written in experiments/registry.yaml before the run:
  alone    each signal's image AUROC on its own (dataset mean: class mean per draw, then mean over the draws);
  fused    V1's logit + lam * signal, lam from LAMBDAS chosen once per signal on the MPDD + VisA mean of k = 1 and
           k = 4 (ties -> the smaller lam), reported on all four datasets at that lam;
  carried  a signal goes into the P1/P2 retrain if (a) fused at its lam it raises the MPDD + VisA mean at k = 1 and
           at k = 4 and drops no dataset of the four by more than LOSS_MAX at k = 1 or 4, or (b) alone it ranks
           MVTec AD transistor 'misplaced' or MPDD bracket_brown at least HARD_GAIN points above both V1 and chance
           (50) at k = 1. 'Both' was added before the run: V1 is below chance on 'misplaced' (29.9), so a signal
           that orders photos at random would otherwise pass.
Reported, not ruled: per-defect-type AUROC on the classes V1 loses (HARD), paired class-cluster bootstrap 95%
intervals (B = 1000) of the fused MPDD + VisA gains, and (with --pack) the parity of V1's scores with the pack run.
Usage: python experiments/enhance/v1_goodphoto/probe/analyse.py <w*/signals/*.npz> [--pack <pack w*/scores/*.npz>]
       [--out decision.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEV = ("mpdd", "visa")
DATASETS = ("mpdd", "visa", "mvtec_ad", "btad")
RULE_K = (1, 4)
LAMBDAS = (0, 0.5, 1, 2, 5, 10, 20, 50, 100)  # registry: weight of a signal added to V1's logit; 0 = V1 alone
LOSS_MAX = 0.5  # registry: no dataset may drop by more than 0.5 points
HARD_GAIN = 10.0  # registry: 'sees what V1 misses' = alone at least 10 points above V1 and chance on a hard case
CHANCE = 50.0  # AUROC of a score that orders photos at random
HARD_RULE = (("mvtec_ad", "transistor", "misplaced"), ("mpdd", "bracket_brown", None))  # None = the whole class
HARD = (("mvtec_ad", "transistor"), ("mvtec_ad", "metal_nut"), ("mvtec_ad", "cable"), ("mpdd", "bracket_brown"),
        ("mpdd", "bracket_black"), ("visa", "pcb1"), ("visa", "pcb2"), ("visa", "pcb3"), ("btad", "02"))


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pa = _load(HERE.parent / "pack" / "analyse.py", "v1c_analyse_for_probe")  # auroc, boot_ci, mean (the pack's own)
pr = _load(HERE / "probe.py", "v1p_probe_for_analyse")  # parity_with_pack


def load(files: list[Path]) -> list[dict]:
    """One dict per class: dataset, class, labels (N,), types (N,) defect folder of each photo ('good' / 'ok' for
    normal ones), settings, signals and values (N, settings, signals)."""
    import numpy as np

    out = []
    for f in sorted(files):
        z = np.load(f)
        ds, cls = f.stem.split("__", 1)
        out.append({"dataset": ds, "class": cls, "labels": z["labels"].astype(int),
                    "types": [Path(str(i)).parts[-2] for i in z["ids"]],
                    "settings": [str(s) for s in z["settings"]], "signals": [str(s) for s in z["signals"]],
                    "values": z["values"].astype(np.float64)})
    return out


def class_aurocs(classes: list[dict], score) -> dict:
    """{(dataset, k): {class: AUROC averaged over the draws}} of score(values (N, signals)) -> (N,) per setting;
    refuses classes with unequal numbers of draws for a k."""
    acc: dict = defaultdict(lambda: defaultdict(list))
    for c in classes:
        for j, key in enumerate(c["settings"]):
            k = int(key.split("|")[0])
            acc[(c["dataset"], k)][c["class"]].append(pa.auroc(score(c["values"][:, j, :], c), c["labels"]))
    out = {}
    for key, per_class in acc.items():
        if len({len(v) for v in per_class.values()}) != 1:
            raise ValueError(f"{key}: classes have different numbers of draws")
        out[key] = {cls: pa.mean(v) for cls, v in per_class.items()}
    return out


def means(table: dict) -> dict:
    """{'<dataset>/<k>': class mean} of a class_aurocs table."""
    return {f"{ds}/{k}": pa.mean(t.values()) for (ds, k), t in sorted(table.items())}


def column(name: str):
    """score function: one signal's column."""
    return lambda v, c: v[:, c["signals"].index(name)]


def fused(name: str, lam: float):
    """score function: V1's logit + lam * signal."""
    return lambda v, c: v[:, c["signals"].index("v1")] + lam * v[:, c["signals"].index(name)]


def dev_value(table: dict) -> float:
    """The selection value: mean over DEV datasets and RULE_K of the dataset means."""
    return pa.mean(pa.mean(table[(ds, k)].values()) for ds in DEV for k in RULE_K)


def choose_lambda(classes: list[dict], name: str) -> tuple[float, dict]:
    """(lam, {lam: dev value}): the LAMBDAS value with the best dev_value; ties go to the smaller lam."""
    curve = {lam: dev_value(class_aurocs(classes, fused(name, lam))) for lam in LAMBDAS}
    best = max(curve.values())
    return min(lam for lam, v in curve.items() if v == best), curve


def type_auroc(classes: list[dict], ds: str, cls: str, score, k: int) -> dict:
    """{defect type: AUROC of the normal photos vs that type's photos, averaged over the draws} for one class."""
    import numpy as np

    c = next(c for c in classes if c["dataset"] == ds and c["class"] == cls)
    normal = np.asarray(c["labels"]) == 0
    types = np.asarray(c["types"])
    out: dict = defaultdict(list)
    for j, key in enumerate(c["settings"]):
        if int(key.split("|")[0]) != k:
            continue
        s = score(c["values"][:, j, :], c)
        for t in sorted(set(types[~normal])):
            keep = normal | (types == t)
            out[t].append(pa.auroc(s[keep], c["labels"][keep]))
    return {t: pa.mean(v) for t, v in out.items()}


def hard_value(classes: list[dict], case: tuple, score, k: int = 1) -> float | None:
    """AUROC of one HARD_RULE case (a defect type, or the whole class when the type is None); None if absent."""
    ds, cls, t = case
    if not any(c["dataset"] == ds and c["class"] == cls for c in classes):
        return None
    if t is None:
        return class_aurocs([c for c in classes if c["dataset"] == ds and c["class"] == cls], score)[(ds, k)][cls]
    return type_auroc(classes, ds, cls, score, k).get(t)


def judge(classes: list[dict]) -> dict:
    """The registry rule; returns V1's means, each signal alone and fused, the hard cases and the carried list."""
    present = sorted({c["dataset"] for c in classes})
    names = classes[0]["signals"]  # the run's own signal names (the notebook's SIGNALS)
    if any(c["signals"] != names for c in classes):
        raise ValueError("classes disagree on the signal names")
    v1_table = class_aurocs(classes, column("v1"))
    out: dict = {"datasets": present, "v1": means(v1_table), "alone": {}, "fused": {}, "hard": {}, "carried": []}
    for name in names:
        if name == "v1":
            continue
        out["alone"][name] = means(class_aurocs(classes, column(name)))
        lam, curve = choose_lambda(classes, name)
        table = class_aurocs(classes, fused(name, lam))
        per = {f"{ds}/{k}": pa.mean(table[(ds, k)].values()) - pa.mean(v1_table[(ds, k)].values())
               for ds in present for k in RULE_K}
        dev_gain = {k: pa.mean(per[f"{ds}/{k}"] for ds in DEV) for k in RULE_K}
        ci = {k: pa.boot_ci({ds: {cls: table[(ds, k)][cls] - v1_table[(ds, k)][cls] for cls in table[(ds, k)]}
                             for ds in DEV}) for k in RULE_K}
        rule_a = bool(lam > 0 and all(g > 0 for g in dev_gain.values()) and min(per.values()) >= -LOSS_MAX)
        hard = {}
        for case in HARD_RULE:
            alone_v, v1_v = hard_value(classes, case, column(name)), hard_value(classes, case, column("v1"))
            if alone_v is not None and v1_v is not None:  # both or neither: the same class and photos
                hard["/".join(x for x in case if x)] = {"alone": alone_v, "v1": v1_v,
                                                        "gain": alone_v - max(v1_v, CHANCE)}
        rule_b = any(h["gain"] >= HARD_GAIN for h in hard.values())
        out["fused"][name] = {"lambda": lam, "dev_curve": {str(k): v for k, v in curve.items()},
                              "delta": per, "dev_gain": {str(k): v for k, v in dev_gain.items()},
                              "dev_ci95": {str(k): v for k, v in ci.items()}, "hard_rule": hard,
                              "rule_a": rule_a, "rule_b": rule_b}
        if rule_a or rule_b:
            out["carried"].append(name)
    for ds, cls in HARD:
        if any(c["dataset"] == ds and c["class"] == cls for c in classes):
            out["hard"][f"{ds}/{cls}"] = {name: {str(k): type_auroc(classes, ds, cls, column(name), k)
                                                 for k in RULE_K} for name in names}
    return out


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("signals", nargs="+", help="the probe's w*/signals/*.npz (both workers)")
    p.add_argument("--pack", nargs="*", help="the pack run's w*/scores/*.npz, for the parity check")
    p.add_argument("--out")
    a = p.parse_args(argv)
    files = [Path(f) for f in a.signals]
    out = judge(load(files))
    if a.pack:
        out["parity_pack"] = pr.parity_with_pack(files, {Path(f).name: Path(f) for f in a.pack})
    text = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
