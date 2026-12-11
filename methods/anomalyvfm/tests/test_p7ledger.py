"""Phase 7 ledger rows: nan skipped, Average -> mean, parity evidence attached, no double append."""

import csv

import pytest

from anomalyvfm_repro import p7ledger


def test_rows_carry_parity_evidence_and_skip_undefined(tmp_path):
    full = tmp_path / "f.csv"
    full.write_text("dataset,category,I-AUROC,P-AP\nbtad,01,0.95,nan\nbtad,Average,0.94,nan\n")
    verdicts = {"btad": {"reference_run": "P4-gpu4-v1-code", "rows": [
        {"category": "mean", "metric": "AUROC-IMG", "recorded": 0.9395}]}}
    rows = p7ledger.rows_for(full, "P7-gpu8-v1-code", "ours code", verdicts)
    assert [(r["category"], r["metric"]) for r in rows] == [("01", "I-AUROC"), ("mean", "I-AUROC")]
    assert rows[1]["reference"] == "P4-gpu4-v1-code" and rows[1]["delta"] == pytest.approx(0.0005)
    assert rows[0]["reference"] == "" and "parity vs" not in rows[0]["notes"]


def test_append_refuses_an_existing_run_id(tmp_path):
    ledger = tmp_path / "R.csv"
    with open(ledger, "w", newline="") as f:
        csv.writer(f).writerow(["run_id", "checkpoint_or_config", "backbone", "dataset", "category", "metric",
                                "value", "reference", "reference_value", "delta", "notes"])
    full = tmp_path / "f.csv"
    full.write_text("dataset,category,I-AUROC\ndagm,Class1,0.9\n")
    rows = p7ledger.rows_for(full, "P7-gpu8-v1-released", "released")
    assert p7ledger.append(ledger, rows) == 1
    with pytest.raises(ValueError, match="already"):
        p7ledger.append(ledger, rows)
