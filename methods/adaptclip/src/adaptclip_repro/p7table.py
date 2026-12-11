"""Phase 7 combined table and ledger rows: AdaptCLIP (ours) and AnomalyVFM (released RADIO, our code-config retrain),
17 datasets, the shared 10 metrics (fullmetrics.py), one evaluator for both.

What: reads the pulled Kaggle outputs (small CSV files only, never the maps):
- AdaptCLIP gpu9: <p7>/<direction>/<k>shot_seed<s>/*_fullmetrics.csv (fractions, class rows + "mean"); few-shot
  values are the mean over seeds 10/20/30 (the authors' way, as RESULTS.csv);
- AnomalyVFM gpu8: <dir>/<model>/fullmetrics.csv (fractions; dataset, category, ..., "Average" rows).
Writes RESULTS.csv-style rows for this repo (points, x100) and a markdown table laid out like the Comparison file
(dataset x metric rows, method x shot columns, percentages with two decimals; a dash where a metric does not apply).
Why: owner 2026-12-07, "one combined results table that can sit next to" the Comparison file; one fact in one place,
so the table is generated from the outputs, never typed.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import fullmetrics, protocol

# AnomalyVFM test.py dataset names -> ours
VFM_NAMES = {"mvtec_ad": "mvtec", "cvc_clinicdb": "clinicdb", "cvc_colondb": "colondb", "thyro": "tn3k"}
ORDER = ["mvtec", "visa", "btad", "mpdd", "ksdd", "dtd", "ksdd2", "dagm", "headct", "brainmri", "br35h", "isic",
         "clinicdb", "colondb", "kvasir", "endo", "tn3k"]
LABELS = {"mvtec": "MVTec AD", "visa": "VisA", "btad": "BTAD", "mpdd": "MPDD", "ksdd": "KSDD", "dtd": "DTD-Synthetic",
          "ksdd2": "KSDD2", "dagm": "DAGM", "headct": "HeadCT", "brainmri": "BrainMRI", "br35h": "Br35H",
          "isic": "ISIC", "clinicdb": "CVC-ClinicDB", "colondb": "CVC-ColonDB", "kvasir": "Kvasir", "endo": "Endo",
          "tn3k": "TN3K"}
METRIC_LABELS = {"I-AUROC": "Image AUROC", "I-AP": "Image AP", "I-F1max": "Image F1-max", "P-AUROC": "Pixel AUROC",
                 "P-AP": "Pixel AP", "P-F1max": "Pixel F1-max", "AUPRO@30": "AUPRO @30% FPR",
                 "AUPRO@5": "AUPRO @5% FPR", "I-TPR@1%FPR": "Image TPR @1% FPR", "I-TPR@5%FPR": "Image TPR @5% FPR"}


def read_adaptclip_seeds(p7: Path) -> dict[tuple[str, int, str, str], list[float]]:
    """(dataset, shots, class or 'mean', metric) -> the per-seed values in points, from every direction folder."""
    values = defaultdict(list)
    for path in sorted(p7.glob("*/*shot_seed*/*_fullmetrics.csv")):
        direction = path.parent.parent.name
        if direction not in protocol.DIRECTIONS:
            continue
        shots = int(path.parent.name.split("shot_")[0])
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                for metric in fullmetrics.METRICS:
                    if row.get(metric) in (None, ""):  # image-only / pixel-only sets write only their own columns
                        continue
                    values[(protocol.DIRECTIONS[direction].test, shots, row["Name"], metric)].append(
                        float(row[metric]) * 100)
    return dict(values)


def read_adaptclip(p7: Path) -> dict[tuple[str, int, str, str], float]:
    """Seed-mean value in points per (dataset, shots, class or 'mean', metric)."""
    return {k: sum(v) / len(v) for k, v in read_adaptclip_seeds(p7).items()}


def read_adaptclip_spread(p7: Path) -> dict[tuple[str, int, str, str], float]:
    """Sample standard deviation (ddof=1, points) across seeds, only where more than one seed ran (owner 2026-12-07:
    show how much a few-shot result moves with the choice of reference images)."""
    return {k: float(np.std(v, ddof=1)) for k, v in read_adaptclip_seeds(p7).items() if len(v) > 1}


# Image-level 95% intervals (owner 2026-12-07): percentile bootstrap over test images, fixed seed so reruns agree
BOOT_N = 1000
BOOT_SEED = 0


def image_intervals(groups: dict[str, tuple[np.ndarray, np.ndarray]], n: int = BOOT_N,
                    seed: int = BOOT_SEED) -> dict[str, tuple[float, float]]:
    """metric -> (2.5th, 97.5th percentile) in points of the class-mean image metrics, groups = class -> (scores,
    labels). Each resample redraws images with replacement within each class, normal and anomalous separately (counts
    kept, so every resample has both kinds and the metric is defined). Classes with only one label are left out, as
    the point values leave them out; none left -> {}."""
    rng = np.random.default_rng(seed)
    usable = [(np.asarray(s, float), np.asarray(y).astype(bool)) for s, y in groups.values()]
    usable = [(s, y) for s, y in usable if y.any() and (~y).any()]
    if not usable:
        return {}
    draws = defaultdict(list)
    for _ in range(n):
        per_class = defaultdict(list)
        for s, y in usable:
            pos, neg = s[y], s[~y]
            rs = np.r_[rng.choice(pos, pos.size), rng.choice(neg, neg.size)]
            ry = np.r_[np.ones(pos.size, bool), np.zeros(neg.size, bool)]
            for m, v in fullmetrics.image_metrics(rs, ry).items():
                per_class[m].append(v)
        for m, vs in per_class.items():
            draws[m].append(float(np.mean(vs)) * 100)
    return {m: (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
            for m, d in draws.items() if m in fullmetrics.IMAGE_METRICS}


def _groups(rows, key) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    out = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for r in rows:
        ds, cls = key(r)
        out[ds][cls][0].append(float(r["score"]))
        out[ds][cls][1].append(int(r["label"]))
    return {ds: {c: (np.array(s), np.array(y)) for c, (s, y) in cl.items()} for ds, cl in out.items()}


def read_adaptclip_image_scores(p7: Path) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """dataset -> class -> (scores, labels) of the zero-shot run (seed 10), from *_image_scores.csv."""
    rows = []
    for path in sorted(p7.glob("*/0shot_seed10/*_image_scores.csv")):
        direction = path.parent.parent.name
        if direction in protocol.DIRECTIONS:
            with open(path, newline="") as f:
                rows += [dict(r, _ds=protocol.DIRECTIONS[direction].test) for r in csv.DictReader(f)]
    return _groups(rows, lambda r: (r["_ds"], r["cls_name"]))


def read_anomalyvfm_image_scores(path: Path) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """dataset (our names) -> class -> (scores, labels), from one model's image_scores.csv."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return _groups(rows, lambda r: (VFM_NAMES.get(r["dataset"], r["dataset"]), r["category"]))


def read_anomalyvfm(path: Path) -> dict[tuple[str, str, str], float]:
    """(dataset in our names, class or 'mean', metric) -> value in points, from one --full-metrics CSV."""
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ds = VFM_NAMES.get(row["dataset"], row["dataset"])
            cls = "mean" if row["category"] == "Average" else row["category"]
            for metric in fullmetrics.METRICS:
                if row.get(metric) in (None, ""):  # a column the file does not carry: metric not reported
                    continue
                out[(ds, cls, metric)] = float(row[metric]) * 100
    return out


# Our B2 checkpoints as earlier RESULTS.csv rows name them (seed 10, epoch 15; SHA-256 in DATA.csv)
CHECKPOINTS = {"mvtec": "ours (B2 seed 10, gpu2-v1) 12_4_128_train_on_mvtec_3adapters_batch8/epoch_15.pth",
               "visa": "ours (B2 seed 10, gpu3-v1) 12_4_128_train_on_visa_3adapters_batch8/epoch_15.pth"}


def results_rows(values: dict, run: str) -> list[dict]:
    """All Phase 7 rows of one gpu9 run: run id <run>-P7-ours-<direction> (one per dataset, as earlier runs)."""
    rows = []
    for name, direction in protocol.DIRECTIONS.items():
        mine = {k: v for k, v in values.items() if k[0] == direction.test}
        if not mine or direction.test == "mvtec" and direction.train != "visa" or (
                direction.test != "mvtec" and direction.train != "mvtec"):
            continue
        rows += ledger_rows(mine, f"{run}-P7-ours-{name}", CHECKPOINTS[direction.train],
                            {direction.test: direction.train})
    return rows


def append_results(path: Path, rows: list[dict]) -> int:
    """Append rows to RESULTS.csv in its column order; refuses run ids already present (no double entries)."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        header, present = reader.fieldnames, {r["run_id"] for r in reader}
    clash = sorted({r["run_id"] for r in rows} & present)
    if clash:
        raise ValueError(f"run ids already in {path}: {clash}")
    with open(path, "a", newline="") as f:
        csv.DictWriter(f, header).writerows(rows)
    return len(rows)


def ledger_rows(values: dict, run_id: str, checkpoint: str, train_of: dict[str, str]) -> list[dict]:
    """RESULTS.csv rows (this repo's columns) for an AdaptCLIP Phase 7 run; nan (metric not defined) is left out.
    seed is 10 for 0-shot and 'mean' for few-shot (mean of seeds 10/20/30), as earlier rows."""
    rows = []
    for (ds, shots, cls, metric), v in sorted(values.items()):
        if math.isnan(v):
            continue
        rows.append({"run_id": run_id, "checkpoint": checkpoint, "train_dataset": train_of[ds], "test_dataset": ds,
                     "shots": shots, "seed": 10 if shots == 0 else "mean", "category": cls, "metric": metric,
                     "value": round(v, 4), "paper_table": "", "paper_mean": "", "paper_pm": "", "delta": "",
                     "notes": "Phase 7 shared evaluator (fullmetrics.py); seed mean over 10/20/30" if shots
                     else "Phase 7 shared evaluator (fullmetrics.py)"})
    return rows


# Where the columns do not share a test protocol (checked 2026-12-07 from both runs' image score files)
DATASET_NOTES = (
    "KSDD: not the same test set. AdaptCLIP follows its paper (AdaCLIP's sdd-pre.py: each of the 399 images cut into"
    " three strips, test = 286 normal + 54 anomalous strips, src/adaptclip_repro/ksdd.py); AnomalyVFM follows its"
    " paper (the 399 whole images). Compare the KSDD rows within a method only.",
    "HeadCT, BrainMRI, Br35H have no train split: AdaptCLIP's few-shot references are drawn from the test set's normal"
    " images and stay in the test set (official sampler; DECISIONS 2026-12-01).",
)


def fmt(v: float | None, sd: float | None = None) -> str:
    if v is None or math.isnan(v):
        return "—"
    return f"{v:.2f}%" if sd is None else f"{v:.2f}% ± {sd:.2f}"


def _defined(get, ds: str, metric: str) -> bool:
    v = None if get is None else get(ds, metric)
    return v is not None and not math.isnan(v)


def markdown(adapt: dict, vfm: dict[str, dict], runs: dict[str, str], spread: dict | None = None,
             intervals: dict[str, dict[str, dict]] | None = None) -> str:
    """The combined table: one row per (dataset, metric) that any method reports, columns AdaptCLIP 0/1/2/4-shot and
    each AnomalyVFM model 0-shot (dataset means); few-shot cells carry the seed spread when given. intervals = column
    name -> dataset -> metric -> (lo, hi) adds a second table of image-level 95% bootstrap intervals."""
    spread = spread or {}
    cols = [("AdaptCLIP (ours) 0-shot", lambda d, m: adapt.get((d, 0, "mean", m)))]
    cols += [(f"AdaptCLIP (ours) {k}-shot", lambda d, m, k=k: adapt.get((d, k, "mean", m))) for k in (1, 2, 4)]
    sds = [lambda d, m: None] + [lambda d, m, k=k: spread.get((d, k, "mean", m)) for k in (1, 2, 4)]
    cols += [(f"AnomalyVFM {name} 0-shot", lambda d, m, t=t: t.get((d, "mean", m))) for name, t in vfm.items()]
    lines = ["| Dataset | Metric | " + " | ".join(c for c, _ in cols) + " |",
             "| --- | --- | " + " | ".join("---:" for _ in cols) + " |"]
    for ds in ORDER:
        for metric in fullmetrics.METRICS:
            cells = [get(ds, metric) for _, get in cols]
            if all(c is None or math.isnan(c) for c in cells):
                continue
            sd = [get(ds, metric) for get in sds] + [None] * (len(cols) - len(sds))
            lines.append(f"| {LABELS[ds]} | {METRIC_LABELS[metric]} | "
                         + " | ".join(fmt(c, e) for c, e in zip(cells, sd, strict=True)) + " |")
    notes = ["", "Run ids: " + "; ".join(f"{k}: {v}" for k, v in runs.items()) + ".",
             "All values: dataset mean over classes, one shared evaluator (fullmetrics.py) for every column. AdaptCLIP"
             " (ours): our B2 checkpoint (seed 10, epoch 15) trained on MVTec AD, except the MVTec AD rows (trained on"
             " VisA); few-shot references are normal images only. AnomalyVFM: zero-shot only. A dash: not run (few-shot"
             " on sets without normal images) or not defined (pixel metrics on image-only sets, image metrics on"
             " pixel-only sets).",
             *DATASET_NOTES]
    if spread:
        notes.append("Few-shot cells: mean over seeds 10/20/30 ± sample standard deviation across those seeds (points).")
    if intervals:
        names = list(intervals)
        point = dict(cols)  # column name -> getter of the main-table value
        notes += ["", f"Image-level 95% intervals (zero-shot; percentile bootstrap, {BOOT_N} resamples of the test images"
                  f" within each class, normal and anomalous separately, seed {BOOT_SEED}):", "",
                  "| Dataset | Metric | " + " | ".join(names) + " |",
                  "| --- | --- | " + " | ".join("---:" for _ in names) + " |"]
        for ds in ORDER:
            for metric in fullmetrics.IMAGE_METRICS:
                # an interval only where the main table has a value: AnomalyVFM's score files carry placeholder
                # labels on pixel-only sets, where its own CSV leaves image metrics undefined
                got = [intervals[n].get(ds, {}).get(metric) if _defined(point.get(n), ds, metric) else None
                       for n in names]
                if any(got):
                    notes.append(f"| {LABELS[ds]} | {METRIC_LABELS[metric]} | " + " | ".join(
                        "—" if g is None else f"[{g[0]:.2f}, {g[1]:.2f}]" for g in got) + " |")
    return "\n".join(lines + notes) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adaptclip-p7", type=Path, required=True, help="gpu9 output folder P7/")
    parser.add_argument("--anomalyvfm", type=Path, required=True, help="AnomalyVFM gpu8 output folder")
    parser.add_argument("--adaptclip-run", required=True)
    parser.add_argument("--anomalyvfm-run", required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--append-results", type=Path, help="also append AdaptCLIP rows to this RESULTS.csv")
    args = parser.parse_args()
    adapt = read_adaptclip(args.adaptclip_p7)
    vfm = {"released RADIO": read_anomalyvfm(args.anomalyvfm / "released" / "fullmetrics.csv"),
           "code retrain (seed 12)": read_anomalyvfm(args.anomalyvfm / "code" / "fullmetrics.csv")}
    intervals = {"AdaptCLIP (ours) 0-shot": {ds: image_intervals(g) for ds, g in
                                             read_adaptclip_image_scores(args.adaptclip_p7).items()}}
    for name, folder in (("released RADIO", "released"), ("code retrain (seed 12)", "code")):
        intervals[f"AnomalyVFM {name} 0-shot"] = {ds: image_intervals(g) for ds, g in read_anomalyvfm_image_scores(
            args.anomalyvfm / folder / "image_scores.csv").items()}
    args.table.write_text(markdown(adapt, vfm, {"AdaptCLIP": args.adaptclip_run, "AnomalyVFM": args.anomalyvfm_run},
                                   spread=read_adaptclip_spread(args.adaptclip_p7), intervals=intervals))
    print(f"wrote {args.table}")
    if args.append_results:
        print(f"appended {append_results(args.append_results, results_rows(adapt, args.adaptclip_run))} rows")


if __name__ == "__main__":
    main()
