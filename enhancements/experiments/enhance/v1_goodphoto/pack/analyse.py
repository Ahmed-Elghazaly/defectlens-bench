"""Apply EXP-V1c-pack's registered decision rule to the pack notebook's output (runs on the Mac, CPU, seconds).

What: pack.py writes per-class image AUROC for every variant (base, rot12, s1024, size2, pack, zt), k and good-photo
draw (metrics_image.csv, both GPUs merged). This script turns them into the decisions written in
experiments/registry.yaml before the run:
  P3   a component (rot12; size2 = the 1024 px input averaged with 768 px) joins the pack if it raises the
       MPDD + VisA mean at both k = 1 and k = 4 over base (same draws) and no dataset of the four drops by more than
       0.5 at k = 1 or k = 4; the pack is then the passing components together (both -> variant 'pack');
  P7   zt's k is the one with the best MPDD + VisA mean; zt enters the Z-T track if, at that k, it beats base k = 0
       by >= 0.5 on MPDD + VisA and drops no dataset by more than 0.5.
Reported, not ruled: every dataset mean per variant and k (k = 8, 16 for base), paired class-cluster bootstrap 95%
intervals (B = 1000) of each delta, how many of zt's good photos were defective, and (optional) the base rows of
MVTec AD and BTAD against V1b's rows from the same weights.
Re-weighting (--scores, found after V1b, 2026-12-09; exploratory): V1's image logit is p + extra, extra = w . [top 1%
mean z, max z] with w ~0.009 after training (zero start, 200 steps of lr 1e-4), so the good photo barely moves the
image score. From the saved parts, p + lam * extra is scored for each lam in LAMBDAS (lam = 1 is V1); lam is chosen
once on MPDD + VisA (mean of k = 1 and k = 4 for base) and the four datasets are reported at that lam.
Metric convention (V1's): per class image AUROC in percent; a dataset value is the class mean per draw, then the mean
over the draws (k = 0 and zt have no draw).
Usage: python experiments/enhance/v1_goodphoto/pack/analyse.py <v1c metrics_image.csv> [--zt zt_refs.csv]
       [--v1b v1b metrics_image.csv] [--scores w*/scores/*.npz] [--out decision.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAIN_MIN_ZT = 0.5  # registry: zt beats base k=0 by >= 0.5 on MPDD + VisA
LOSS_MAX = 0.5  # registry: no dataset drops by more than 0.5
RULE_K = (1, 4)  # registry: a component must help at k = 1 and k = 4
COMPONENTS = ("rot12", "size2")  # size2 judges the 1024 px input; s1024 alone is a diagnostic
DEV = ("mpdd", "visa")
BOOT_B, BOOT_SEED = 1000, 0  # AGENTS.md §5: cluster bootstrap, B = 1000
LAMBDAS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)  # weight on V1's extra logit; 1 = V1 as trained
REWEIGHT_VARIANTS = ("base", "rot12", "s1024", "zt")  # settings with their own logit parts (not the averages)


def _pack_module():
    spec = importlib.util.spec_from_file_location("v1c_pack_for_analyse", HERE / "pack.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


pk = _pack_module()


def class_table(rows: list[dict]) -> dict:
    """{(dataset, variant, k): {class: I-AUROC averaged over the draws}}; refuses unequal draw counts in a setting."""
    acc: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[(r["dataset"], r["variant"], int(r["k"]))][r["class"]].append(float(r["I-AUROC"]))
    out = {}
    for key, per_class in acc.items():
        if len({len(v) for v in per_class.values()}) != 1:
            raise ValueError(f"{key}: classes have different numbers of draws")
        out[key] = {c: sum(v) / len(v) for c, v in per_class.items()}
    return out


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def delta(table: dict, ds: str, a: tuple, b: tuple) -> dict:
    """Per-class difference a - b (variant, k) on dataset ds, for the classes both have."""
    ta, tb = table[(ds, *a)], table[(ds, *b)]
    return {c: ta[c] - tb[c] for c in ta if c in tb}


def boot_ci(per_dataset: dict[str, dict[str, float]], b: int = BOOT_B, seed: int = BOOT_SEED) -> tuple[float, float]:
    """95% interval of the mean over datasets of the class-mean difference, resampling classes within each dataset
    (paired: a class's difference is resampled as one unit)."""
    rng = random.Random(seed)
    lists = [list(d.values()) for d in per_dataset.values()]
    stats = sorted(mean(mean(rng.choice(v) for _ in v) for v in lists) for _ in range(b))
    return stats[int(0.025 * b)], stats[int(0.975 * b) - 1]


def judge(rows: list[dict], datasets: tuple) -> dict:
    """The registry rule on merged rows; returns means, deltas with intervals, and the decisions."""
    table = class_table(rows)
    means = {f"{ds}/{v}/{k}": mean(t.values()) for (ds, v, k), t in sorted(table.items()) if ds in datasets}
    out: dict = {"means": means, "components": {}, "zt": {}}
    for comp in COMPONENTS:
        entry: dict = {}
        for k in (1, 2, 4):
            if not all((ds, comp, k) in table and (ds, "base", k) in table for ds in datasets):
                continue
            per = {ds: delta(table, ds, (comp, k), ("base", k)) for ds in datasets}
            dev = {ds: per[ds] for ds in DEV}
            entry[str(k)] = {"per_dataset": {ds: mean(per[ds].values()) for ds in datasets},
                             "dev": mean(mean(d.values()) for d in dev.values()), "dev_ci95": boot_ci(dev)}
        ok = all(str(k) in entry and entry[str(k)]["dev"] > 0
                 and min(entry[str(k)]["per_dataset"].values()) >= -LOSS_MAX for k in RULE_K)
        out["components"][comp] = {"joins_pack": ok, "by_k": entry}
    joined = [c for c in COMPONENTS if out["components"][c]["joins_pack"]]
    out["pack"] = {(): "base", ("rot12",): "rot12", ("size2",): "size2", ("rot12", "size2"): "pack"}[tuple(joined)]
    zt_ks = sorted({k for (ds, v, k) in table if v == "zt" and all((d, "zt", k) in table for d in datasets)})
    if zt_ks and all((ds, "base", 0) in table for ds in datasets):
        per_k = {}
        for k in zt_ks:
            per = {ds: delta(table, ds, ("zt", k), ("base", 0)) for ds in datasets}
            dev = {ds: per[ds] for ds in DEV}
            per_k[str(k)] = {"per_dataset": {ds: mean(per[ds].values()) for ds in datasets},
                             "dev": mean(mean(d.values()) for d in dev.values()), "dev_ci95": boot_ci(dev)}
        best = max(zt_ks, key=lambda k: (mean(mean(table[(ds, "zt", k)].values()) for ds in DEV), -k))
        b = per_k[str(best)]
        out["zt"] = {"by_k": per_k, "chosen_k": best,
                     "enters_zt_track": b["dev"] >= GAIN_MIN_ZT and min(b["per_dataset"].values()) >= -LOSS_MAX}
    return out


def zt_contamination(zt_rows: list[dict], ks=(1, 2, 4, 8)) -> dict:
    """{dataset: {k: share of defective photos among each class's k most normal test photos}} (labels are used only
    here, to describe what zt picked; zt itself never sees them)."""
    by: dict = defaultdict(lambda: defaultdict(list))
    for r in zt_rows:
        by[r["dataset"]][r["class"]].append((int(r["rank"]), int(r["label"])))
    out: dict = {}
    for ds, classes in by.items():
        out[ds] = {}
        for k in ks:
            picks = [y for ranks in classes.values() for rank, y in ranks if rank < k]
            if picks:
                out[ds][str(k)] = sum(picks) / len(picks)
    return out


def auroc(scores, labels) -> float:
    """Image AUROC in percent: the Mann-Whitney statistic with average ranks for ties (= sklearn's roc_auc_score)."""
    import numpy as np

    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels).astype(bool)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):  # average rank over each run of tied scores
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    return 100 * (ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def reweight(npz_files: list[Path], lambdas=LAMBDAS) -> dict:
    """Mean I-AUROC of p + lam * extra per dataset, variant, k and lam (class mean per draw, then draw mean), from
    the pack's scores/<dataset>__<class>.npz; also z_max alone (the photo evidence without V1's head). lam is chosen
    on MPDD + VisA by the mean of base k = 1 and k = 4 (ties: the smaller lam)."""
    import numpy as np

    acc: dict = defaultdict(list)  # (ds, variant, k, lam, draw) -> per-class AUROCs
    for path in npz_files:
        ds = path.stem.split("__")[0]
        z = np.load(path)
        names, labels = list(z["feat_names"]), z["labels"]
        ip, ie, iz = names.index("p_logit"), names.index("extra"), names.index("z_max")
        for j, setting_key in enumerate(z["feat_settings"]):
            variant, k, draw = str(setting_key).split("|")
            if variant not in REWEIGHT_VARIANTS or k == "0":
                continue
            f = z["feats"][:, j, :].astype(np.float64)
            for lam in lambdas:
                acc[(ds, variant, int(k), lam, draw)].append(auroc(f[:, ip] + lam * f[:, ie], labels))
            acc[(ds, variant, int(k), "z_max", draw)].append(auroc(f[:, iz], labels))
    per_draw: dict = defaultdict(list)
    for (ds, variant, k, lam, _), vals in acc.items():
        per_draw[(ds, variant, k, lam)].append(mean(vals))
    means = {key: mean(v) for key, v in per_draw.items()}
    datasets = sorted({key[0] for key in means})
    table = {f"{ds}/{variant}/{k}/{lam}": v for (ds, variant, k, lam), v in sorted(means.items(), key=str)}
    out: dict = {"means": table}
    if all(ds in datasets for ds in DEV):
        def dev_score(lam):
            return mean(means[(ds, "base", k, lam)] for ds in DEV for k in RULE_K if (ds, "base", k, lam) in means)

        best = max(lambdas, key=lambda lam: (dev_score(lam), -lam))
        out["chosen_lambda"] = best
        out["at_chosen"] = {f"{ds}/{variant}/{k}": {"v1": means[(ds, variant, k, 1)], "chosen": v}
                            for (ds, variant, k, lam), v in sorted(means.items(), key=str)
                            if lam == best and (ds, variant, k, 1) in means}
    return out


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("rows")
    p.add_argument("--zt")
    p.add_argument("--v1b")
    p.add_argument("--scores", nargs="*", help="the pack's scores/*.npz files (both workers)")
    p.add_argument("--out")
    args = p.parse_args(argv)
    rows = pk.read_rows(Path(args.rows))
    datasets = tuple(ds for ds in pk.DATASETS if any(r["dataset"] == ds for r in rows))
    result = judge(rows, datasets)
    result["datasets"] = list(datasets)
    if args.zt:
        result["zt_defective_share"] = zt_contamination(pk.read_rows(Path(args.zt)))
    if args.v1b:
        result["parity_v1b"] = pk.parity_with_v1(rows, pk.read_rows(Path(args.v1b)))
    if args.scores:
        result["reweight"] = reweight([Path(s) for s in args.scores])
    text = json.dumps(result, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
