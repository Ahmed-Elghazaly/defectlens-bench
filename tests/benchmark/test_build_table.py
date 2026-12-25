"""Tests of benchmark/build_table.py's few-shot draw labels (STATUS.csv column few_shot_draws)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark"))
import build_table  # noqa: E402


@pytest.mark.parametrize("source, variant, dataset, shots, seeds, expected", [
    ("subspacead", "T-batch-zero-shot", "mvtec", "0", "0", "transductive"),
    ("subspacead", "T-batch-zero-shot-rerun", "visa", "0", "0", "transductive"),
    ("enhancements", "V1-transductive-k8", "mvtec", "0", "0", "transductive"),
    ("enhancements", "V1+addon-transductive-k8", "btad", "0", "0", "transductive"),
    ("mrad", "stage1-models-tf-rerun", "mvtec", "0", "0", "n/a (zero-shot)"),
    ("enhancements", "V1-k0", "mvtec", "0", "0", "n/a (zero-shot)"),
    ("adaptclip", "retrain-b2-seed10-aux-mvtec", "visa", "4", "10 20 30", "standard"),
    ("subspacead", "R-standard-draws", "dagm", "1", "10 20 30", "standard"),
    ("enhancements", "V1+addon-standard-draws", "ksdd2", "2", "10 20 30", "standard"),
    ("enhancements", "V1-standard-draws", "mvtec", "2", "10 20", "own draws"),  # a seed missing: not the standard set
    ("subspacead", "R-own-draws", "mvtec", "1", "0 1 2 3 4", "own draws"),
    ("subspacead", "R-own-draws", "headct", "1", "0 1 2 3 4", "not canonical"),
    ("adaptclip", "retrain-b2-seed10-aux-mvtec", "br35h", "1", "10 20 30", "not canonical"),
])
def test_draws_status(source, variant, dataset, shots, seeds, expected):
    r = {"source": source, "variant": variant, "dataset": dataset, "shots": shots, "seeds": seeds}
    assert build_table.draws_status(r).startswith(expected)


def test_a_setting_scored_twice_is_refused():
    r = {"source": "adaptclip", "variant": "v", "dataset": "visa", "class": "candle", "shots": "1", "seed": "20"}
    build_table.check_unique([r, {**r, "seed": "30"}, {**r, "class": "pcb1"}])  # distinct settings pass
    with pytest.raises(SystemExit, match="1 settings"):
        build_table.check_unique([{**r, "_run": "image_scores"}, {**r, "_run": "p7_maps"}])


def test_the_current_results_have_one_row_per_setting():
    build_table.check_unique(build_table.load_rows())


def test_ablation_arms_stay_out_of_the_benchmark_tables(tmp_path, monkeypatch):
    fields = ["source", "variant", "dataset", "class", "shots", "seed"]
    for name in ("enhance", "ablation_ref-rot1"):
        folder = tmp_path / "benchmark/results" / name
        folder.mkdir(parents=True)
        (folder / "per_class.csv").write_text(",".join(fields) + f"\nenhancements,{name},mvtec,bottle,1,10\n")
    monkeypatch.setattr(build_table, "ROOT", tmp_path)
    assert [r["variant"] for r in build_table.load_rows()] == ["enhance"]
