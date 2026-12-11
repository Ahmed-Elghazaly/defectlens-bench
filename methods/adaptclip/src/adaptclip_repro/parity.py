"""Phase 7 parity gate: the shared evaluator's numbers must reproduce what this repo already recorded.

What: for one dataset of a Phase 7 run, reads every <k>shot_seed<s>/*_fullmetrics.csv, averages the seeds per
(shots, class, metric) as RESULTS.csv does (the authors' way: mean over seeds 10/20/30), and compares each value x100
with the row of the earlier run of our checkpoint in ledgers/RESULTS.csv. Recorded I-AUPR / P-AUPR are torchmetrics'
trapezoid areas, so they are compared with fullmetrics' parity columns I-AUPR-trapz / P-AUPR-trapz.
Why: owner 2026-12-07: "on every dataset already measured, the metrics each repo already recorded must come out
equal (within the earlier tolerance)"; any mismatch stops and is reported. Same maps and same definitions, so the
expected differences are rounding only (float32 vs float64, 24-bit key ties).
Only shots the new run evaluated are compared (Kvasir/Endo are zero-shot only in Phase 7).
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

LEDGER_TO_FULL = {"I-AUROC": "I-AUROC", "I-AUPR": "I-AUPR-trapz", "I-F1max": "I-F1max",
                  "P-AUROC": "P-AUROC", "P-AUPR": "P-AUPR-trapz", "P-F1max": "P-F1max"}
TOLERANCE_PP = 0.2  # points, every class and mean row; registry P7-parity (AnomalyVFM-Repro's A1 rule)
# Earlier runs of OUR checkpoints (owner 2026-12-07 item 3: not the authors' weights); Br35H with normal-only
# references (gpu8-v1), as Phase 7 uses them.
REFERENCE_RUNS = {
    "visa": "gpu2-v1-B3-mvtec2visa", "mvtec": "gpu3-v1-B3-visa2mvtec", "dtd": "gpu5-v1-P5-mvtec2dtd",
    "ksdd": "gpu5-v1-P5-mvtec2ksdd", "btad": "gpu5-v2-P5-mvtec2btad", "mpdd": "gpu5-v2-P5-mvtec2mpdd",
    "br35h": "gpu8-v1-P5nref-ours-mvtec2br35h", "kvasir": "gpu7-v2-P5-ours-mvtec2kvasir",
    "endo": "gpu7-v2-P5-ours-mvtec2endo",
}


def read_full(direction_dir: Path) -> dict[tuple[int, str, str], float]:
    """(shots, class, metric) -> mean over seeds of the fullmetrics value, in points (x100)."""
    values = defaultdict(list)
    files = sorted(direction_dir.glob("*shot_seed*/*_fullmetrics.csv"))
    if not files:
        raise FileNotFoundError(f"no *_fullmetrics.csv under {direction_dir}")
    for path in files:
        shots = int(path.parent.name.split("shot_")[0])
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                for metric, value in row.items():
                    if metric != "Name":
                        values[(shots, row["Name"], metric)].append(float(value) * 100)
    return {k: sum(v) / len(v) for k, v in values.items()}


def read_ledger(results_csv: Path, run_id: str) -> dict[tuple[int, str, str], float]:
    """(shots, class, ledger metric) -> recorded value (points) of one run id."""
    out = {}
    with open(results_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row["run_id"] == run_id:
                out[(int(row["shots"]), row["category"], row["metric"])] = float(row["value"])
    if not out:
        raise ValueError(f"run {run_id} not in {results_csv}")
    return out


def compare(full: dict, ledger: dict, tol: float = TOLERANCE_PP) -> dict:
    """Every recorded value of the shots `full` covers, with its delta; pass iff all are present and within tol."""
    shots_run = {k[0] for k in full}
    rows, missing = [], []
    for (shots, cls, metric), recorded in sorted(ledger.items()):
        if shots not in shots_run or metric not in LEDGER_TO_FULL:
            continue
        key = (shots, cls, LEDGER_TO_FULL[metric])
        if key not in full:
            missing.append(list(key))
            continue
        delta = full[key] - recorded
        rows.append({"shots": shots, "category": cls, "metric": metric, "recorded": recorded, "now": full[key],
                     "delta": delta, "pass": abs(delta) <= tol + 1e-9})
    worst = max(rows, key=lambda r: abs(r["delta"]), default=None)
    return {"tolerance_pp": tol, "n_compared": len(rows), "missing": missing,
            "n_fail": sum(not r["pass"] for r in rows), "max_abs_delta": abs(worst["delta"]) if worst else None,
            "worst": worst, "pass": bool(rows) and not missing and all(r["pass"] for r in rows), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--direction-dir", type=Path, required=True, help="folder holding <k>shot_seed<s>/")
    parser.add_argument("--dataset", required=True, choices=sorted(REFERENCE_RUNS))
    parser.add_argument("--results", type=Path, default=Path("ledgers/RESULTS.csv"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verdict = compare(read_full(args.direction_dir), read_ledger(args.results, REFERENCE_RUNS[args.dataset]))
    verdict["reference_run"] = REFERENCE_RUNS[args.dataset]
    args.out.write_text(json.dumps(verdict, indent=1))
    print(json.dumps({k: verdict[k] for k in ("reference_run", "n_compared", "n_fail", "max_abs_delta", "pass")}))
    if not verdict["pass"]:
        raise SystemExit(f"PARITY FAIL for {args.dataset}: see {args.out}")


if __name__ == "__main__":
    main()
