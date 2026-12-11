"""Phase 7 parity gate: the shared evaluator's numbers must reproduce what this repo already recorded.

What: reads the CSV that test.py writes with --full-metrics (patch 0010; fractions, one row per category plus an
"Average" row per dataset) and compares it with the earlier run of the same model on the same dataset in
ledgers/RESULTS.csv (fractions; "mean" rows). Each recorded metric maps to its shared name: AUROC-IMG -> I-AUROC,
AP-IMG -> I-AP, F1-IMG -> I-F1max, F1-PIXEL -> P-F1max (both sklearn-exact in test.py), AUROC-PIXEL -> P-AUROC,
AP-PIXEL -> P-AP, AUPRO-0.3 -> AUPRO@30 (test.py: ADEval with 200 threshold bins, so these three can differ a little
from the exact values).
Rule (registry P7-parity, written before the run; owner 2026-12-07 "within the earlier tolerance"): every compared
value, class rows and dataset means, within 0.2 points (the A1 rule's tolerance). Any miss fails the gate and is
reported with its numbers; nothing is retuned.
Why: same maps, same definitions, so a miss means the shared evaluator or its wiring is wrong.
"""

import argparse
import csv
import json
from pathlib import Path

LEDGER_TO_FULL = {"AUROC-IMG": "I-AUROC", "AP-IMG": "I-AP", "F1-IMG": "I-F1max", "F1-PIXEL": "P-F1max",
                  "AUROC-PIXEL": "P-AUROC", "AP-PIXEL": "P-AP", "AUPRO-0.3": "AUPRO@30"}
TOLERANCE_PP = 0.2
# The earlier runs of the two Phase 7 models (owner 2026-12-07 item 3) per test.py dataset name; ClinicDB and Kvasir
# from GPU session 6 (whole sets; session 5 had PraNet's subsets, report.SUPERSEDED).
REFERENCE_RUNS = {
    "released": {"mvtec_ad": "A1-gpu1-v2-radio", "visa": "A1-gpu1-v2-radio",
                 **{d: "P4-gpu4-v1-released" for d in ("btad", "mpdd", "ksdd", "dtd")},
                 **{d: "M-gpu5-v1-released" for d in ("headct", "brainmri", "br35h", "isic", "cvc_colondb", "endo",
                                                      "thyro")},
                 "cvc_clinicdb": "M-gpu6-v1-released", "kvasir": "M-gpu6-v1-released"},
    "code": {"mvtec_ad": "B3-gpu2-v1-code", "visa": "B3-gpu2-v1-code",
             **{d: "P4-gpu4-v1-code" for d in ("btad", "mpdd", "ksdd", "dtd")},
             **{d: "M-gpu5-v1-code" for d in ("headct", "brainmri", "br35h", "isic", "cvc_colondb", "endo", "thyro")},
             "cvc_clinicdb": "M-gpu6-v1-code", "kvasir": "M-gpu6-v1-code"},
}


def read_full(path: Path) -> dict[tuple[str, str, str], float]:
    """(dataset, category, shared metric) -> value (fraction); the "Average" row is stored as category "mean"."""
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            cat = "mean" if row["category"] == "Average" else row["category"]
            for metric, value in row.items():
                if metric not in ("dataset", "category"):
                    out[(row["dataset"], cat, metric)] = float(value)
    return out


def read_ledger(results_csv: Path, run_id: str, dataset: str) -> dict[tuple[str, str, str], float]:
    """(dataset, category, ledger metric) -> recorded value (fraction) of one run on one dataset."""
    out = {}
    with open(results_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row["run_id"] == run_id and row["dataset"] == dataset:
                out[(dataset, row["category"], row["metric"])] = float(row["value"])
    if not out:
        raise ValueError(f"run {run_id} has no {dataset} rows in {results_csv}")
    return out


def compare(full: dict, ledger: dict, tol: float = TOLERANCE_PP) -> dict:
    """Every recorded value with its delta in points; pass iff all are present and within tol."""
    rows, missing = [], []
    for (ds, cat, metric), recorded in sorted(ledger.items()):
        if metric not in LEDGER_TO_FULL:
            continue
        key = (ds, cat, LEDGER_TO_FULL[metric])
        if key not in full or full[key] != full[key]:  # absent or nan
            missing.append(list(key))
            continue
        delta = (full[key] - recorded) * 100
        rows.append({"dataset": ds, "category": cat, "metric": metric, "recorded": recorded, "now": full[key],
                     "delta_pp": delta, "pass": abs(delta) <= tol + 1e-9})
    worst = max(rows, key=lambda r: abs(r["delta_pp"]), default=None)
    return {"tolerance_pp": tol, "n_compared": len(rows), "missing": missing,
            "n_fail": sum(not r["pass"] for r in rows), "max_abs_delta_pp": abs(worst["delta_pp"]) if worst else None,
            "worst": worst, "pass": bool(rows) and not missing and all(r["pass"] for r in rows), "rows": rows}


def gate(full_csv: Path, model: str, results_csv: Path) -> dict:
    """Parity verdict per dataset of one model's --full-metrics CSV (datasets without a reference are skipped)."""
    full = read_full(full_csv)
    verdicts = {}
    for ds in sorted({k[0] for k in full}):
        run_id = REFERENCE_RUNS[model].get(ds)
        if run_id is None:
            continue
        v = compare({k: x for k, x in full.items() if k[0] == ds}, read_ledger(results_csv, run_id, ds))
        verdicts[ds] = dict(v, reference_run=run_id)
    return verdicts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full-csv", type=Path, required=True)
    parser.add_argument("--model", required=True, choices=sorted(REFERENCE_RUNS))
    parser.add_argument("--results", type=Path, default=Path("ledgers/RESULTS.csv"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verdicts = gate(args.full_csv, args.model, args.results)
    args.out.write_text(json.dumps(verdicts, indent=1))
    summary = {ds: {k: v[k] for k in ("reference_run", "n_compared", "n_fail", "max_abs_delta_pp", "pass")}
               for ds, v in verdicts.items()}
    print(json.dumps(summary))
    failed = [ds for ds, v in verdicts.items() if not v["pass"]]
    if failed:
        raise SystemExit(f"PARITY FAIL for {args.model}: {failed}; see {args.out}")


if __name__ == "__main__":
    main()
