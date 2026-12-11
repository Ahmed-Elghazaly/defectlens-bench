"""Phase 7 parity gate (parity.py): seed means, metric mapping, shots filter, tolerance, missing values."""

import csv
import json

import pytest

from adaptclip_repro import parity


def write_full(root, shots, seed, rows):
    d = root / f"{shots}shot_seed{seed}"
    d.mkdir(parents=True)
    names = sorted({m for r in rows.values() for m in r})
    with open(d / f"x_{seed}seed_{shots}shot_test_fullmetrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Name"] + names)
        for cls, r in rows.items():
            w.writerow([cls] + [repr(r[m]) for m in names])


def write_ledger(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "shots", "category", "metric", "value"])
        w.writerows(rows)


def test_seed_mean_mapping_and_pass(tmp_path):
    for seed, v in ((10, 0.90), (20, 0.92), (30, 0.94)):
        write_full(tmp_path, 1, seed, {"a": {"I-AUROC": v, "I-AUPR-trapz": 0.5, "I-AP": 0.1}})
    write_full(tmp_path, 0, 10, {"a": {"I-AUROC": 0.8, "I-AUPR-trapz": 0.4, "I-AP": 0.1}})
    full = parity.read_full(tmp_path)
    assert full[(1, "a", "I-AUROC")] == pytest.approx(92.0)
    ledger_csv = tmp_path / "R.csv"
    write_ledger(ledger_csv, [("r", 1, "a", "I-AUROC", 92.05), ("r", 1, "a", "I-AUPR", 50.0),
                              ("r", 0, "a", "I-AUROC", 80.0), ("r", 2, "a", "I-AUROC", 1.0), ("other", 0, "a", "I-AUROC", 3)])
    v = parity.compare(full, parity.read_ledger(ledger_csv, "r"))
    assert v["pass"] and v["n_compared"] == 3  # the 2-shot row is not in this run: skipped, not failed
    assert v["max_abs_delta"] == pytest.approx(0.05)
    json.dumps(v)  # serialisable


def test_fail_and_missing(tmp_path):
    write_full(tmp_path, 0, 10, {"a": {"I-AUROC": 0.8}})
    v = parity.compare(parity.read_full(tmp_path), {(0, "a", "I-AUROC"): 80.3, (0, "a", "I-F1max"): 70.0})
    assert not v["pass"] and v["n_fail"] == 1 and v["missing"] == [[0, "a", "I-F1max"]]


def test_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        parity.read_full(tmp_path)
    write_ledger(tmp_path / "R.csv", [("r", 0, "a", "I-AUROC", 1.0)])
    with pytest.raises(ValueError):
        parity.read_ledger(tmp_path / "R.csv", "nope")


def test_reference_runs_exist_in_the_ledger():
    from pathlib import Path

    ledger = Path(__file__).parents[1] / "ledgers" / "RESULTS.csv"
    for dataset, run in parity.REFERENCE_RUNS.items():
        rows = parity.read_ledger(ledger, run)
        assert all(m in parity.LEDGER_TO_FULL for (_, _, m) in rows), dataset
