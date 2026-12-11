"""Phase 7 parity gate (registry P7-parity): mapping, tolerance, missing values and the reference runs."""

import csv
import json
import math
from pathlib import Path

import pytest

from anomalyvfm_repro import parity

REPO = Path(__file__).resolve().parents[1]


def write_full(path: Path, rows: list[dict]) -> Path:
    names = ["dataset", "category", "I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max", "AUPRO@30"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, names, restval="nan")
        w.writeheader()
        w.writerows(rows)
    return path


def ledger(path: Path, run_id: str, dataset: str, values: dict) -> Path:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "dataset", "category", "metric", "value"])
        for (cat, metric), v in values.items():
            w.writerow([run_id, dataset, cat, metric, v])
    return path


def test_within_tolerance_passes_and_average_maps_to_mean(tmp_path):
    full = write_full(tmp_path / "f.csv", [
        {"dataset": "btad", "category": "01", "I-AUROC": 0.9500, "AUPRO@30": 0.7},
        {"dataset": "btad", "category": "Average", "I-AUROC": 0.9500, "AUPRO@30": 0.7}])
    led = ledger(tmp_path / "r.csv", "P4-gpu4-v1-code", "btad", {
        ("01", "AUROC-IMG"): 0.9510, ("mean", "AUROC-IMG"): 0.9481, ("mean", "AUPRO-0.3"): 0.7019})
    v = parity.gate(full, "code", led)["btad"]
    assert v["pass"] and v["n_compared"] == 3 and v["max_abs_delta_pp"] == pytest.approx(0.19)


def test_a_miss_over_tolerance_or_a_missing_value_fails(tmp_path):
    full = write_full(tmp_path / "f.csv", [{"dataset": "btad", "category": "01", "I-AUROC": 0.95}])
    led = ledger(tmp_path / "r.csv", "P4-gpu4-v1-code", "btad", {("01", "AUROC-IMG"): 0.9479})
    v = parity.gate(full, "code", led)["btad"]
    assert not v["pass"] and v["n_fail"] == 1 and v["worst"]["delta_pp"] == pytest.approx(0.21)
    led = ledger(tmp_path / "r2.csv", "P4-gpu4-v1-code", "btad", {("01", "AP-PIXEL"): 0.5})
    v = parity.gate(full, "code", led)["btad"]  # P-AP is nan in the shared CSV: missing, so it fails
    assert not v["pass"] and v["missing"] == [["btad", "01", "P-AP"]]


def test_new_datasets_have_no_reference_and_are_skipped(tmp_path):
    full = write_full(tmp_path / "f.csv", [{"dataset": "dagm", "category": "Class1", "I-AUROC": 0.5}])
    assert parity.gate(full, "released", tmp_path / "unused.csv") == {}


def test_reference_runs_exist_in_the_ledger_for_every_measured_dataset():
    with open(REPO / "ledgers" / "RESULTS.csv", newline="") as f:
        have = {(r["run_id"], r["dataset"]) for r in csv.DictReader(f)}
    for model, runs in parity.REFERENCE_RUNS.items():
        assert len(runs) == 15  # every Phase 7 set but KSDD2 and DAGM
        for ds, run_id in runs.items():
            assert (run_id, ds) in have, (model, ds, run_id)


def test_every_ledger_metric_has_a_shared_name():
    from anomalyvfm_repro import fullmetrics
    assert set(parity.LEDGER_TO_FULL.values()) <= set(fullmetrics.METRICS)


def test_cli_exits_nonzero_on_failure(tmp_path, monkeypatch):
    full = write_full(tmp_path / "f.csv", [{"dataset": "btad", "category": "01", "I-AUROC": 0.9}])
    led = ledger(tmp_path / "r.csv", "P4-gpu4-v1-code", "btad", {("01", "AUROC-IMG"): 0.95})
    monkeypatch.setattr("sys.argv", ["parity", "--full-csv", str(full), "--model", "code", "--results", str(led),
                                     "--out", str(tmp_path / "v.json")])
    with pytest.raises(SystemExit, match="PARITY FAIL"):
        parity.main()
    assert not json.loads((tmp_path / "v.json").read_text())["btad"]["pass"]
    assert math.isclose(json.loads((tmp_path / "v.json").read_text())["btad"]["worst"]["delta_pp"], -5.0)
