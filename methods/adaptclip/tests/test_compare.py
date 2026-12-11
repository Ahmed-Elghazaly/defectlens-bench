"""A3 comparison: our per-seed tables vs the paper, the authors-way mean, and the pass rule."""

from pathlib import Path

import pandas as pd
import pytest

from adaptclip_repro import compare, protocol

PAPER = Path(__file__).resolve().parents[1] / "reference" / "paper_numbers.csv"
METRICS = list(compare.PAPER_METRIC)


def write_fake_run(root: Path, direction: str, avg_i_auroc: dict[int, float], avg_p_ap: dict[int, float]):
    """Per-setting folders whose 'Avg' row carries the given dataset means (other values arbitrary)."""
    dataset = protocol.DIRECTIONS[direction].test
    classes = pd.read_csv(PAPER, dtype=str).query(f"table == '{compare.PER_CLASS_TABLE[dataset]}'")["category"]
    classes = [c for c in dict.fromkeys(classes) if c != "mean"]
    for k, seeds in protocol.SHOT_SEEDS.items():
        for s in seeds:
            folder = root / direction / f"{k}shot_seed{s}"
            folder.mkdir(parents=True)
            rows = [[c] + [50.0] * len(METRICS) for c in classes]
            avg = [50.0] * len(METRICS)
            avg[METRICS.index("I-AUROC")] = avg_i_auroc[k] + {10: 0.04, 20: 0.0, 30: -0.04}[s]
            avg[METRICS.index("P-AP")] = avg_p_ap[k]
            full = pd.DataFrame(rows + [["Avg"] + avg], columns=["Name"] + METRICS)
            full.to_csv(folder / f"{protocol.log_stem(dataset, s, k)}_metrics_full.csv", index=False)
            full.round(1).to_csv(folder / f"{dataset}_{s}seed_{k}shot.csv", index=False)


def test_pass_and_fail_rule(tmp_path):
    # paper (Tables 1-2, VisA tested, trained on MVTec): 0-shot 84.8 / 26.1, 1-shot 90.5 / 38.9, ...
    write_fake_run(tmp_path, "mvtec2visa", {0: 84.8, 1: 90.0, 2: 92.2, 4: 93.1}, {0: 26.1, 1: 38.9, 2: 40.7, 4: 41.8})
    rows, verdict = compare.compare(tmp_path, "mvtec2visa", PAPER, "test", "ckpt")
    assert verdict["pass"]
    assert verdict[1]["I-AUROC"] == {"ours": 90.0, "paper": 90.5, "delta": -0.5, "pass": True, "table5": 92.0}
    mean_row = next(r for r in rows if r["shots"] == 1 and r["category"] == "mean" and r["metric"] == "I-AUROC")
    assert mean_row["paper_table"] == "14" and mean_row["paper_mean"] == pytest.approx(90.5)
    assert mean_row["value"] == pytest.approx(90.0) and mean_row["seed"] == "mean"
    assert len([r for r in rows if r["paper_table"] == "14"]) == len(rows)  # every value has its paper value

    write_fake_run(tmp_path / "b", "mvtec2visa", {0: 83.7, 1: 90.5, 2: 92.2, 4: 93.1}, {0: 26.1, 1: 38.9, 2: 40.7, 4: 41.8})
    _, verdict = compare.compare(tmp_path / "b", "mvtec2visa", PAPER, "test", "ckpt")
    assert not verdict["pass"] and not verdict[0]["I-AUROC"]["pass"] and verdict[0]["I-AUROC"]["delta"] == -1.1


def test_results_rows_append_in_ledger_order(tmp_path):
    write_fake_run(tmp_path, "visa2mvtec", {0: 93.5, 1: 94.5, 2: 95.7, 4: 96.6}, {0: 38.3, 1: 53.7, 2: 55.1, 4: 57.2})
    rows, verdict = compare.compare(tmp_path, "visa2mvtec", PAPER, "r1", "ckpt")
    assert verdict["pass"]
    ledger = tmp_path / "RESULTS.csv"
    ledger.write_text(",".join(compare.RESULT_COLUMNS) + "\n")
    compare.append_results(rows, ledger)
    df = pd.read_csv(ledger)
    assert len(df) == len(rows) == 4 * 16 * 6 and set(df["paper_table"]) == {13}


def test_single_class_dataset_uses_its_class_as_the_mean(tmp_path):
    # KSDD has one class: the official tables then print no 'Avg' row in the full file, only the class row,
    # and the paper's dataset mean (Tables 1-2) equals the class value (Table 21): 0-shot 98.1 / 58.3
    for k, seeds in protocol.SHOT_SEEDS.items():
        for s in seeds:
            folder = tmp_path / "mvtec2ksdd" / f"{k}shot_seed{s}"
            folder.mkdir(parents=True)
            row = [98.14 if k == 0 else 97.0] + [50.0] * (len(METRICS) - 1)  # METRICS[0] is I-AUROC
            full = pd.DataFrame([["electrical commutators"] + row], columns=["Name"] + METRICS)
            full.to_csv(folder / f"{protocol.log_stem('ksdd', s, k)}_metrics_full.csv", index=False)
            rounded = pd.concat([full, full.assign(Name="Mean")]).round(1)
            rounded.to_csv(folder / f"ksdd_{s}seed_{k}shot.csv", index=False)
    rows, verdict = compare.compare(tmp_path, "mvtec2ksdd", PAPER, "r", "ckpt")
    assert METRICS[0] == "I-AUROC"
    assert verdict[0]["I-AUROC"] == {"ours": 98.1, "paper": 98.1, "delta": 0.0, "pass": True}
    # the class row is reported once, under its own name, next to Table 21
    assert {r["category"] for r in rows} == {"electrical commutators"}
    assert all(r["paper_table"] == "21" for r in rows)
