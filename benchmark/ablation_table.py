"""The ablation table of AnomalyVFM-Ref: each design choice changed alone, on the benchmark's protocol.

What: image AUROC at k = 1, 2, 4 (standard draws, seeds 10 / 20 / 30) on the six core industrial sets, as the mean of
all six and as the mean of the four that took no part in choosing the add-on's settings (MPDD, BTAD, DTD-Synthetic,
KolektorSDD2; EXP-S1 chose on MVTec AD + VisA). Every row is computed here from the runs' saved logit parts and residual
features (raw/<dataset>__<class>.npz), so rows that change only the add-on need no GPU:
  the add-on's block (final / 12 / 18), its statistic (mean of the top 1% / maximum), its weight;
rows with other weights or references come from the ablation runs (benchmark/kaggle/ablation, results/ablation_<arm>).
A row that changes the residual map uses the weight EXP-S1's rule picks for it on MVTec AD + VisA (enhancements/outputs/
enhance/s1/decision.json), so no row is handicapped by another row's weight; the original AnomalyVFM's weight is chosen
by the same rule on its own standard-draw scores of MVTec AD + VisA (it has no development draws).
Check: every model's row with the add-on must equal the one in its run's own per_class.csv.
The second file holds the model without the add-on, whose changes also change the maps: image AUROC and three map
metrics at k = 0, 1, 2, 4 (mean of the six sets), from the runs' per_class.csv, and in how many of the 49 classes each
value is above the original AnomalyVFM's (above_k*).
Usage: PYTHONPATH=src python benchmark/ablation_table.py [--staging DIR]   -> benchmark/ABLATION.csv, ABLATION_MAPS.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
CORE = ("mvtec", "visa", "mpdd", "btad", "dtd_synthetic", "ksdd2")
N_CLASSES = {"mvtec": 15, "visa": 12, "mpdd": 6, "btad": 3, "dtd_synthetic": 12, "ksdd2": 1}
SELECT = ("mvtec", "visa")
UNSEEN = tuple(d for d in CORE if d not in SELECT)
KS, SEEDS = (1, 2, 4), (10, 20, 30)
LAMS = tuple(2.0**e for e in range(-4, 5))
SIGNAL, LAM = "block18_top1", 4.0  # the add-on (EXP-S1; = benchmark/kaggle/enhance/main.py)
RUNS = {"ref": "enhance", "vfm": "ablation_vfm", "vfm-code": "ablation_vfm-code", "rot1": "ablation_ref-rot1",
        "nomad": "ablation_ref-nomad", "nodrop": "ablation_ref-nodrop", "s13": "ablation_ref-s13",
        "s14": "ablation_ref-s14"}
MAP_RUNS = {"ref": "V1", "rot1": "V1rot1", "nomad": "V1nomad", "nodrop": "V1nodrop", "s13": "V1s13", "s14": "V1s14",
            "vfm-code": "AnomalyVFMcode", "vfm": "AnomalyVFM"}  # the variants' first part in per_class.csv
MAP_METRICS = ("I-AUROC", "P-AUROC", "P-AP", "AUPRO@30")
MAP_FIELDS = ["run", "metric", "k0", "k1", "k2", "k4", "above_k0", "above_k1", "above_k2", "above_k4"]
FIELDS = ["group", "row", "run", "signal", "lam", *(f"core_k{k}" for k in KS), *(f"unseen_k{k}" for k in KS),
          *(f"{d}_k{k}" for d in CORE for k in KS)]


def load_run(staging: Path, name: str) -> dict | None:
    """{(dataset, class): arrays} of a run's raw files (None if the run is not imported yet)."""
    folder = staging / "benchmark" / "results" / name
    runs = sorted(folder.glob("kaggle_v*/raw"))
    if not runs:
        return None
    out = {}
    for f in sorted(runs[-1].glob("*.npz")):
        ds, c = f.stem.split("__", 1)
        if ds in CORE:
            with np.load(f, allow_pickle=False) as z:
                out[(ds, c)] = {k: z[k] for k in ("ids", "keys", "parts", "feats", "feat_names", "labels")}
    got = {d: sum(k[0] == d for k in out) for d in CORE}
    if got != N_CLASSES:
        raise RuntimeError(f"{name}: classes {got}, {N_CLASSES} expected")
    return out


def table(run: dict, signal: str | None, lam: float, datasets=CORE) -> dict:
    """{(dataset, k): I-AUROC in %}: class mean per draw, then the mean over the draws; signal None: no add-on."""
    out = {}
    for ds in datasets:
        for k in KS:
            vals = []
            for (d, _), z in run.items():
                if d != ds:
                    continue
                keys, names = [str(x) for x in z["keys"]], [str(x) for x in z["feat_names"]]
                for s in SEEDS:
                    j = keys.index(f"{k}|{s}")
                    x = z["parts"][:, j, 0].astype(np.float64) + z["parts"][:, j, 1].astype(np.float64)
                    if signal is not None:
                        x = x + lam * z["feats"][:, j, names.index(signal)].astype(np.float64)
                    vals.append(100 * roc_auc_score(z["labels"], x))
            out[(ds, k)] = float(np.mean(vals))
    return out


def choose_lam(run: dict, signal: str) -> float:
    """EXP-S1's rule with one weight for every k, on MVTec AD + VisA of this run: the smallest of the best weights."""
    score = {lam: np.mean(list(table(run, signal, lam, SELECT).values())) for lam in LAMS}
    top = max(score.values())
    return min(lam for lam, v in score.items() if v >= top - 1e-9)


def as_row(group: str, row: str, run: str, signal: str | None, lam: float | None, t: dict) -> dict:
    means = {f"{name}_k{k}": np.mean([t[(d, k)] for d in sets]) for name, sets in (("core", CORE), ("unseen", UNSEEN))
             for k in KS}
    return {"group": group, "row": row, "run": run, "signal": signal or "", "lam": "" if lam is None else lam,
            **{k: f"{v:.4f}" for k, v in means.items()}, **{f"{d}_k{k}": f"{v:.4f}" for (d, k), v in t.items()}}


def check_rows(t: dict, folder: str, variant: str) -> None:
    """The add-on row computed here from a run's raw files must be the run's own (per_class.csv)."""
    with open(ROOT / "benchmark/results" / folder / "per_class.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["variant"] == variant]
    for (ds, k), v in t.items():
        want = np.mean([float(r["I-AUROC"]) for r in rows if r["dataset"] == ds and r["shots"] == str(k)])
        if not abs(want - v) <= 1e-5:  # also stops at NaN (no such rows)
            raise RuntimeError(f"{folder} {ds} k = {k}: {v} here, {want} in per_class.csv")


def map_rows(rows: list[dict], run: str, label: str, original: dict | None = None) -> list[dict]:
    """Core means of the model without the add-on. The two models without a compare block have k = 0 only: their maps
    and logits do not depend on the references. original: {(metric, dataset, class): value} of AnomalyVFM."""
    out = []
    for metric in MAP_METRICS:
        line = {"run": run, "metric": metric}
        for k in (0, *KS):
            name = f"{label}-k0" if k == 0 else f"{label}-standard-draws"
            mine = [r for r in rows if (r["variant"], r["shots"]) == (name, str(k)) and r["dataset"] in CORE]
            if k and not mine and label.startswith("AnomalyVFM"):
                continue
            want = sum(N_CLASSES.values()) * (len(SEEDS) if k else 1)
            if len(mine) != want:
                raise RuntimeError(f"{run} {name} k = {k}: {len(mine)} rows, {want} expected")
            per_set = [np.mean([float(r[metric]) for r in mine if r["dataset"] == d]) for d in CORE]
            line[f"k{k}"] = f"{np.mean(per_set):.4f}"
            if original:
                per_class: dict[tuple, list] = {}
                for r in mine:
                    per_class.setdefault((metric, r["dataset"], r["class"]), []).append(float(r[metric]))
                line[f"above_k{k}"] = sum(np.mean(v) > original[key] for key, v in per_class.items())
        out.append(line)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", type=Path, default=ROOT.parent / "defectlens-bench-artifacts")
    a = ap.parse_args()
    few = json.loads((ROOT / "enhancements/outputs/enhance/s1/decision.json").read_text())["few_shot"]
    if (few["signal"], few["k1"]["lam"], few["k24"]["lam"]) != (SIGNAL, LAM, LAM):
        raise RuntimeError("the add-on's settings are not EXP-S1's")
    runs = {n: load_run(a.staging, folder) for n, folder in RUNS.items()}
    ref = runs["ref"]
    rows = []

    def add(group: str, label: str, name: str, signal: str | None = SIGNAL, lam=LAM) -> None:
        run = runs[name]
        if run is None:
            print(f"not imported yet: {RUNS[name]} ({label})")
            return
        if lam == "choose":
            lam = choose_lam(run, signal)
        rows.append(as_row(group, label, RUNS[name], signal, lam if signal else None,
                           table(run, signal, lam if signal else 0.0)))

    add("model", "full model", "ref")
    for name, label in MAP_RUNS.items():
        if runs[name] is not None and not name.startswith("vfm"):  # the two without a compare block: their own weight
            check_rows(table(runs[name], SIGNAL, LAM), RUNS[name], f"{label}+addon-standard-draws")
    add("model", "without the add-on", "ref", None)
    for name, label in (("vfm", "original AnomalyVFM + add-on"), ("vfm-code", "our AnomalyVFM retrain + add-on")):
        add("model", label, name, SIGNAL, "choose")
    for block, label in (("final", "final layer"), ("block12", "block 12"), ("block18", "block 18")):
        for stat, how in (("top1", "top 1% mean"), ("max", "maximum")):
            s = f"{block}_{stat}"
            c = few["per_signal"][s]
            if s == SIGNAL:
                add("add-on map", f"{label}, {how} (used)", "ref")
            elif c["k1"]["form"] == c["k24"]["form"] == "U":
                t = table(ref, s, c["k1"]["lam"])
                t.update({k: v for k, v in table(ref, s, c["k24"]["lam"]).items() if k[1] > 1})
                lam = c["k1"]["lam"] if c["k1"]["lam"] == c["k24"]["lam"] else f"{c['k1']['lam']}/{c['k24']['lam']}"
                rows.append(as_row("add-on map", f"{label}, {how}", RUNS["ref"], s, lam, t))
            else:
                raise RuntimeError(f"{s}: a calibrated form was selected; this table has none")
    for lam in (1.0, 2.0, 4.0, 8.0, 16.0):
        add("add-on weight", f"weight {lam:g}" + (" (used)" if lam == LAM else ""), "ref", SIGNAL, lam)
    for name, label in (("rot1", "one view per reference (no rotations)"), ("nomad", "no median / MAD normalisation"),
                        ("nodrop", "every training photo with a reference")):
        add("compare block", label, name)
        add("compare block, without the add-on", label, name, None)
    for name, label in (("s13", "training seed 13"), ("s14", "training seed 14")):
        add("training seed", label, name)
        add("training seed, without the add-on", label, name, None)
    out = ROOT / "benchmark" / "ABLATION.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    maps, by_run = [], {}
    for name in MAP_RUNS:
        f = ROOT / "benchmark/results" / RUNS[name] / "per_class.csv"
        if f.is_file():
            with open(f, newline="") as fh:
                by_run[name] = list(csv.DictReader(fh))
    original = {(m, r["dataset"], r["class"]): float(r[m]) for r in by_run["vfm"] if r["variant"] == "AnomalyVFM-k0"
                for m in MAP_METRICS}
    for name, rs in by_run.items():
        maps += map_rows(rs, name, MAP_RUNS[name], original)
    with open(ROOT / "benchmark" / "ABLATION_MAPS.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, MAP_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(maps)
    for r in maps:
        print(f"{r['run']:9s} {r['metric']:9s}" + " ".join(f"{float(r[k]):6.2f}" if r.get(k) else "    --"
                                                           for k in MAP_FIELDS[2:6])
              + "  classes above the original: " + " ".join(str(r.get(k, "--")) for k in MAP_FIELDS[6:]))
    for r in rows:
        print(f"{r['group'][:26]:26s} {r['row'][:40]:40s} {str(r['lam']):8s}"
              + " ".join(f"{float(r[f'core_k{k}']):6.2f}" for k in KS) + "  |"
              + " ".join(f"{float(r[f'unseen_k{k}']):6.2f}" for k in KS))


if __name__ == "__main__":
    main()
