"""The report is generated from RESULTS.csv only, and section A is replaced without touching other sections."""

import json
from pathlib import Path

import pandas as pd

from adaptclip_repro import compare, report


def test_section_a_from_ledger_and_replacement(tmp_path):
    rows = []
    for k in (0, 1, 2, 4):
        for cat in ("candle", "mean"):
            for m in report.METRICS:
                rows.append({"run_id": "gpu1-v2-A2-mvtec2visa", "checkpoint": "ck", "train_dataset": "mvtec",
                             "test_dataset": "visa", "shots": k, "seed": "mean", "category": cat, "metric": m,
                             "value": 90.04, "paper_table": 14, "paper_mean": 90.0, "paper_pm": "", "delta": 0.04,
                             "notes": ""})
    ledger = tmp_path / "RESULTS.csv"
    pd.DataFrame(rows, columns=compare.RESULT_COLUMNS).to_csv(ledger, index=False)
    verdict = {str(k): {m: {"ours": 90.0, "paper": 90.0, "delta": 0.0, "pass": True} for m in ("I-AUROC", "P-AUPR")}
               for k in (0, 1, 2, 4)}
    (tmp_path / "v.json").write_text(json.dumps(verdict))
    text = report.build(ledger, {"gpu1-v2-A2-mvtec2visa": tmp_path / "v.json", "gpu2-v1-A2-visa2mvtec": tmp_path / "none"})
    assert "| Trained on MVTec AD (authors' checkpoint) → tested on VisA | 1 | 90.0 / 90.0 (+0.0)" in text
    assert "| candle | 90.0 / 90.0 (+0.0)" in text and "not measured yet" in text


def test_section_b_puts_retrained_next_to_authors_and_paper(tmp_path):
    rows = []
    for run_id, value in (("gpu2-v1-B3-mvtec2visa", 88.0), ("gpu1-v2-A2-mvtec2visa", 90.0)):
        for k in (0, 1):
            for cat in ("candle", "pcb1", "mean"):
                for m in report.METRICS:
                    v = value - (5.0 if (cat, run_id[:4]) == ("pcb1", "gpu2") else 0.0)
                    rows.append({"run_id": run_id, "checkpoint": "ck", "train_dataset": "mvtec", "test_dataset": "visa",
                                 "shots": k, "seed": "mean", "category": cat, "metric": m, "value": v,
                                 "paper_table": 14, "paper_mean": 91.0, "paper_pm": "", "delta": v - 91.0, "notes": ""})
    ledger = tmp_path / "RESULTS.csv"
    pd.DataFrame(rows, columns=compare.RESULT_COLUMNS).to_csv(ledger, index=False)
    text = report.build_b(ledger)
    assert "| Retrained on MVTec AD (ours, seed 10) → tested on VisA | 1 | 88.0 / 90.0 / 91.0 | 88.0 / 90.0 / 91.0 |" in text
    assert "Retrained on VisA (ours, seed 10) → tested on MVTec AD | – | not measured yet" in text
    assert "to the authors' checkpoint (retrained − authors'): pcb1 " in text and "-7.0" in text


def test_plain_cli_reproduces_the_committed_report(tmp_path, monkeypatch):
    """Regression (2026-12-07 issue sweep): without --verdict the CLI used to write "not measured yet" over Step A;
    the recorded verdict files are now the default, so a plain run reproduces docs/REPORT.md (P7 rows included)."""
    root = Path(__file__).resolve().parents[1]
    copy = tmp_path / "REPORT.md"
    copy.write_text((root / "docs" / "REPORT.md").read_text())
    monkeypatch.chdir(root)
    monkeypatch.setattr("sys.argv", ["report", "--report", str(copy)])
    report.main()
    assert copy.read_text() == (root / "docs" / "REPORT.md").read_text()
