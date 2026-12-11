"""Phase 7 ledger rows: the shared 10 metrics of GPU session 8 into ledgers/RESULTS.csv.

What: reads one model's --full-metrics CSV (patch 0010; fractions, "Average" rows) and, when given, the session's
parity.json, and appends one RESULTS.csv row per (dataset, category, metric) that is defined (nan = not defined
for that set's level). Category "Average" becomes "mean" as in earlier rows; the shared metric names are kept (I-AUROC,
..., AUPRO@5). Where the parity gate compared a value, the row carries the earlier run id, its recorded value and the
delta (fractions), so the ledger itself shows the parity evidence. ColonDB's main rows (figshare copy) carry none:
its parity ran on PraNet's copy (separate run id suffix _pranet_colondb).
Why: AGENTS.md "no number without a run": every Phase 7 number in the combined table comes from these rows.
"""

import argparse
import csv
import json
import math
from pathlib import Path

from . import parity

FULL_TO_LEDGER = {v: k for k, v in parity.LEDGER_TO_FULL.items()}


def rows_for(full_csv: Path, run_id: str, checkpoint: str, verdicts: dict | None = None) -> list[dict]:
    """RESULTS.csv rows of one --full-metrics CSV; verdicts = parity.json's entry for this model (or None)."""
    compared = {}
    for ds, v in (verdicts or {}).items():
        for r in v["rows"]:
            compared[(ds, r["category"], parity.LEDGER_TO_FULL[r["metric"]])] = (v["reference_run"], r["recorded"])
    out = []
    for (ds, cat, metric), value in sorted(parity.read_full(full_csv).items()):
        if math.isnan(value):
            continue
        ref, ref_value = compared.get((ds, cat, metric), ("", None))
        out.append({"run_id": run_id, "checkpoint_or_config": checkpoint, "backbone": "radio", "dataset": ds,
                    "category": cat, "metric": metric, "value": value, "reference": ref,
                    "reference_value": "" if ref_value is None else ref_value,
                    "delta": "" if ref_value is None else value - ref_value,
                    "notes": "P7 shared evaluator (fullmetrics.py)" + (f"; parity vs {ref} ({FULL_TO_LEDGER[metric]})"
                                                                       if ref else "")})
    return out


def append(results_csv: Path, rows: list[dict]) -> int:
    """Append in the ledger's column order; refuses a run id already present."""
    with open(results_csv, newline="") as f:
        reader = csv.DictReader(f)
        header, present = reader.fieldnames, {r["run_id"] for r in reader}
    clash = sorted({r["run_id"] for r in rows} & present)
    if clash:
        raise ValueError(f"run ids already in {results_csv}: {clash}")
    with open(results_csv, "a", newline="") as f:
        csv.DictWriter(f, header).writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full-csv", type=Path, required=True)
    parser.add_argument("--model", required=True, choices=sorted(parity.REFERENCE_RUNS))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--parity-json", type=Path)
    parser.add_argument("--results", type=Path, default=Path("ledgers/RESULTS.csv"))
    args = parser.parse_args()
    verdicts = json.loads(args.parity_json.read_text())[args.model] if args.parity_json else None
    if verdicts is not None and "pranet" not in args.run_id:
        verdicts = {ds: v for ds, v in verdicts.items() if ds != "cvc_colondb"}  # parity ran on PraNet's copy
    print(f"appended {append(args.results, rows_for(args.full_csv, args.run_id, args.checkpoint, verdicts))} rows")


if __name__ == "__main__":
    main()
