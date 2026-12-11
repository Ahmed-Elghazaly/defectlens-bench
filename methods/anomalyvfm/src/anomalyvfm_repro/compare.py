"""Compare a test.py results.csv with a reference, and turn the comparison into RESULTS.csv rows.

Why: Step A's yardstick is the authors' own per-class numbers in third_party/AnomalyVFM/results/<backbone>/<group>/
<dataset>/result.csv (K§1.3). Step B (B3) also compares a retrained model with our own run of the released
checkpoint (any results CSV, --reference) and with the paper's Table 2 (dataset means of 4 metrics, --paper).
Gaps are reported per class and for the class mean, never hidden (AGENTS.md §1.5). The CSVs use the same columns
(test.py's RETURN_VALUES); values are fractions (the paper's percent are divided by 100); deltas are ours minus
the reference.
"""

import argparse
import csv
from pathlib import Path

from anomalyvfm_repro.upstream import REPO_ROOT, TREES

METRICS = ["AUROC-IMG", "F1-IMG", "AP-IMG", "AUROC-PIXEL", "F1-PIXEL", "AP-PIXEL", "AUPRO-0.3"]
LEDGER_HEADER = ["run_id", "checkpoint_or_config", "backbone", "dataset", "category", "metric", "value", "reference",
                 "reference_value", "delta", "notes"]


# The authors' results files sit in results/<backbone>/<group>/<dataset>/; test.py computes only image metrics for
# the image-level medical sets and only pixel metrics for the pixel-level ones (it writes 0.0 for the others), so a
# comparison covers only the metrics of the dataset's group.
GROUPS = {"medical_image": ["headct", "brainmri", "br35h"],
          "medical_pixel": ["isic", "cvc_clinicdb", "cvc_colondb", "kvasir", "endo", "thyro"]}
GROUP_METRICS = {"industrial": METRICS, "medical_image": METRICS[:3], "medical_pixel": METRICS[3:]}

PAPER_FILE = REPO_ROOT / "reference" / "paper_numbers.csv"
PAPER_REFERENCE = "paper Table 2 AnomalyVFM Z-S (reference/paper_numbers.csv)"  # the ledger's reference column
PAPER_REFERENCE_T3 = "paper Table 3 AnomalyVFM Z-S (reference/paper_numbers.csv)"  # the medical sets
PAPER_METRICS = {"I-AUROC": "AUROC-IMG", "I-F1-max": "F1-IMG", "P-AUROC": "AUROC-PIXEL", "P-F1-max": "F1-PIXEL"}
PAPER_DATASETS = {"mvtec_ad": "MVTec AD", "visa": "VisA", "btad": "BTAD", "mpdd": "MPDD", "ksdd": "KSDD",
                  "dtd": "DTD-Synthetic", "headct": "HeadCT", "brainmri": "BrainMRI", "br35h": "BR35H",
                  "isic": "ISIC", "cvc_clinicdb": "ClinicDB", "cvc_colondb": "ColonDB", "kvasir": "Kvasir",
                  "endo": "Endo", "thyro": "TN3K"}  # our dataset name -> the paper's (reference/paper_numbers.csv)
B3_BAND_PP = 1.0  # registry B3-eval: shown for orientation only, not a pass rule


def group_of(dataset: str) -> str:
    return next((g for g, names in GROUPS.items() if dataset in names), "industrial")


def metrics_of(dataset: str) -> list[str]:
    return GROUP_METRICS[group_of(dataset)]


def paper_reference(dataset: str) -> str:
    """The ledger's reference name for the paper table that reports `dataset` (Table 3: the medical sets)."""
    return PAPER_REFERENCE if group_of(dataset) == "industrial" else PAPER_REFERENCE_T3


def reference_file(backbone: str, dataset: str, group: str | None = None) -> Path:
    group = group or group_of(dataset)
    return TREES["AnomalyVFM"].checkout / "results" / backbone / group / dataset / "result.csv"


def read_results(path: Path, dataset: str) -> dict[str, dict[str, float]]:
    """category -> metric -> value for one dataset; 'Average' rows are skipped (we recompute the mean)."""
    out: dict[str, dict[str, float]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["Dataset"] != dataset or row["Category"] == "Average":
                continue
            if row["Category"] in out:
                raise ValueError(f"{path}: {dataset}/{row['Category']} appears twice (appended to an old file?)")
            out[row["Category"]] = {m: float(row[m]) for m in METRICS}
    if not out:
        raise ValueError(f"{path}: no rows for dataset {dataset!r}")
    return out


def with_mean(results: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Add the class mean under 'mean' (test.py's dataset value is the same plain mean over classes)."""
    n = len(results)
    return {**results, "mean": {m: sum(r[m] for r in results.values()) / n for m in METRICS}}


def compare(ours: dict, theirs: dict, metrics: list[str] = METRICS) -> list[dict]:
    """One row per (category incl. mean, metric in `metrics`) with value, reference value and delta."""
    if set(ours) != set(theirs):
        raise ValueError(f"category sets differ: only ours {sorted(set(ours) - set(theirs))}, "
                         f"only theirs {sorted(set(theirs) - set(ours))}")
    a, b = with_mean(ours), with_mean(theirs)
    return [{"category": c, "metric": m, "value": a[c][m], "reference_value": b[c][m], "delta": a[c][m] - b[c][m]}
            for c in [*sorted(ours), "mean"] for m in metrics]


def paper_means(dataset: str, table: str | None = None, method: str = "AnomalyVFM", setting: str = "Z-S",
                path: Path = PAPER_FILE) -> dict[str, float]:
    """Our metric name -> the paper's dataset mean as a fraction. Table 2 prints only these 4 metrics (Table 3: the
    2 of them that fit the set), in percent with one decimal, so a delta against it carries up to ±0.05 pp of
    rounding."""
    if dataset not in PAPER_DATASETS:
        raise ValueError(f"no paper name known for dataset {dataset!r} (known: {sorted(PAPER_DATASETS)})")
    table = table or ("T2" if group_of(dataset) == "industrial" else "T3")
    want = (table, PAPER_DATASETS[dataset], "mean", method, setting)
    out: dict[str, float] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if (row["table"], row["dataset"], row["category"], row["method"], row["setting"]) != want:
                continue
            if row["metric"] in PAPER_METRICS:
                m = PAPER_METRICS[row["metric"]]
                if m in out:
                    raise ValueError(f"{path}: {want} {row['metric']} appears twice")
                out[m] = float(row["value"]) / 100
    missing = [m for m in PAPER_METRICS.values() if m in metrics_of(dataset) and m not in out]
    if missing:
        raise ValueError(f"{path}: {want} lacks {missing}")
    return out


def compare_to_paper(ours: dict, dataset: str, **paper_kw) -> list[dict]:
    """Rows for our class mean against the paper's dataset mean (no per-class numbers in Table 2)."""
    mean, ref = with_mean(ours)["mean"], paper_means(dataset, **paper_kw)
    return [{"category": "mean", "metric": m, "value": mean[m], "reference_value": ref[m], "delta": mean[m] - ref[m]}
            for m in METRICS if m in ref]


def summary(rows: list[dict], band_pp: float = B3_BAND_PP) -> dict:
    """B3's view of a comparison: mean deltas in pp, whether each is within the orientation band, the largest class
    gap (None when the reference has no classes). Deliberately no verdict: B3 has no pass rule."""
    means = {r["metric"]: 100 * r["delta"] for r in rows if r["category"] == "mean"}
    per_class = [r for r in rows if r["category"] != "mean"]
    worst = max(per_class, key=lambda r: abs(r["delta"])) if per_class else None
    return {"band_pp": band_pp, "mean_delta_pp": means,
            "within_band": {m: abs(d) <= band_pp for m, d in means.items()},
            "largest_class_gap": worst and {"category": worst["category"], "metric": worst["metric"],
                                            "delta_pp": 100 * worst["delta"]}}


A1_TOLERANCE_PP = 0.2  # registry A1-released: decided before the run


def verdict(rows: list[dict], tol_pp: float = A1_TOLERANCE_PP) -> dict:
    """The registered A1 rule: "matches" if every dataset-mean metric is within tol_pp percentage points."""
    means = {r["metric"]: 100 * r["delta"] for r in rows if r["category"] == "mean"}
    per_class = [r for r in rows if r["category"] != "mean"]
    worst = max(per_class, key=lambda r: abs(r["delta"]))
    return {"verdict": "matches" if all(abs(d) <= tol_pp for d in means.values()) else "differs",
            "tolerance_pp": tol_pp, "mean_delta_pp": means,
            "largest_class_gap": {"category": worst["category"], "metric": worst["metric"],
                                  "delta_pp": 100 * worst["delta"]}}


def ledger_rows(run_id: str, checkpoint: str, backbone: str, dataset: str, rows: list[dict], reference: str,
                notes: str = "") -> list[list[str]]:
    return [[run_id, checkpoint, backbone, dataset, r["category"], r["metric"], repr(r["value"]), reference,
             repr(r["reference_value"]), repr(r["delta"]), notes] for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours", type=Path, required=True, help="results.csv written by test.py")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ledger", type=Path, help="append the rows to this RESULTS.csv")
    parser.add_argument("--notes", default="", help="the ledger rows' notes column")
    ref_kind = parser.add_mutually_exclusive_group()  # default: the authors' results file for backbone/dataset
    ref_kind.add_argument("--reference", type=Path, help="another results CSV, e.g. our run of the released model")
    ref_kind.add_argument("--paper", action="store_true", help="the paper's dataset means (Table 2, or 3: medical)")
    args = parser.parse_args()
    ours = read_results(args.ours, args.dataset)
    if args.paper:
        rows, ref_name = compare_to_paper(ours, args.dataset), paper_reference(args.dataset)
    else:
        ref = args.reference or reference_file(args.backbone, args.dataset)
        rows = compare(ours, read_results(ref, args.dataset), metrics_of(args.dataset))
        root = REPO_ROOT if args.reference else TREES["AnomalyVFM"].checkout
        ref_name = str(ref.resolve().relative_to(root.resolve()) if ref.resolve().is_relative_to(root.resolve())
                       else ref)
    for r in rows:
        if r["metric"] in ("AUROC-IMG", "F1-IMG", "AUROC-PIXEL", "F1-PIXEL"):
            print(f"{r['category']:>14} {r['metric']:>12} ours {100 * r['value']:6.2f}  reference "
                  f"{100 * r['reference_value']:6.2f}  delta {100 * r['delta']:+6.2f} pp")
    if args.ledger:
        with open(args.ledger, "a", newline="") as f:
            csv.writer(f).writerows(ledger_rows(args.run_id, args.checkpoint, args.backbone, args.dataset, rows,
                                                ref_name, args.notes))


if __name__ == "__main__":
    main()
