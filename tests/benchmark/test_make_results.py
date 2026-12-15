"""Tests of benchmark/make_results.py's significance mark (◆): read from BOOTSTRAP.csv, given to a row's best cell only
when it is above every other filled column with an interval excluding 0 and the bootstrap's values are the cells'."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmark")]
import make_results as mr  # noqa: E402

KEY = ("few-shot", 1, "mvtec")


def sig(*pairs):
    """{(regime, shots, ds, a, b): (a, b, diff, significant)} from (col_a, col_b, value_a, value_b, significant)."""
    return {(*KEY, ca, cb): (va, vb, va - vb, s) for ca, cb, va, vb, s in pairs}


def test_best_marked_when_above_every_other_column():
    values = {"X": 95.0, "Y": 93.0, "Z": 90.0}
    s = sig(("X", "Y", 95.0, 93.0, True), ("Z", "X", 90.0, 95.0, True))  # either order of a pair is read
    assert mr.best_mark(values, s, *KEY) == "X"


def test_no_mark_when_one_pair_is_not_significant():
    values = {"X": 95.0, "Y": 94.9, "Z": 90.0}
    s = sig(("X", "Y", 95.0, 94.9, False), ("X", "Z", 95.0, 90.0, True))
    assert mr.best_mark(values, s, *KEY) is None


def test_no_mark_when_a_pair_was_not_computed():
    values = {"X": 95.0, "Y": 93.0, "Z": 90.0}
    assert mr.best_mark(values, sig(("X", "Y", 95.0, 93.0, True)), *KEY) is None


def test_no_mark_when_bootstrap_values_are_not_the_cells():
    values = {"X": 95.0, "Y": 93.0}
    assert mr.best_mark(values, sig(("X", "Y", 95.5, 93.0, True)), *KEY) is None  # e.g. another seed was paired
    assert mr.best_mark(values, sig(("X", "Y", 95.0005, 93.0, True)), *KEY) == "X"  # CSV rounding


def test_no_mark_for_a_single_column_or_the_wrong_direction():
    assert mr.best_mark({"X": 95.0}, {}, *KEY) is None
    values = {"X": 95.0, "Y": 93.0}
    s = {(*KEY, "X", "Y"): (95.0, 93.0, -2.0, True)}  # inconsistent sign: refuse rather than mark
    assert mr.best_mark(values, s, *KEY) is None


def test_load_significance_keeps_computed_pairs_only(tmp_path):
    f = tmp_path / "BOOTSTRAP.csv"
    fields = ["regime", "shots", "dataset", "method_a", "method_b", "a", "b", "diff", "significant", "note"]
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerow({"regime": "few-shot", "shots": "1", "dataset": "mvtec", "method_a": "X", "method_b": "Y",
                    "a": "95.0", "b": "93.0", "diff": "2.0", "significant": "True", "note": ""})
        w.writerow({"regime": "few-shot", "shots": "1", "dataset": "visa", "method_a": "X", "method_b": "Y",
                    "note": "no per-image scores"})
    got = mr.load_significance(f)
    assert got == {("few-shot", 1, "mvtec", "X", "Y"): (95.0, 93.0, 2.0, True)}
    assert mr.load_significance(tmp_path / "missing.csv") == {}


def few_shot_rows(cells):
    """Rows of one MVTec AD class at k = 1, all standard seeds, from (source, variant, I-AUROC)."""
    return [{**{m: "" for m in mr.METRICS}, "source": src, "variant": variant, "dataset": "mvtec", "class": "bottle",
             "shots": "1", "seed": seed, "testset": "canonical", "I-AUROC": str(val)}
            for src, variant, val in cells for seed in mr.STANDARD_SEEDS]


def test_table_puts_the_mark_on_the_best_cell():
    rows = few_shot_rows([("adaptclip", "retrain-b2-seed10-aux-visa", 95.0),  # MVTec AD: the VisA-trained model
                          ("enhancements", "V1+addon-standard-draws", 96.0)])
    s = sig(("V1 + add-on", "AdaptCLIP", 96.0, 95.0, True))
    methods = [m for m in mr.FEW_SHOT if m[0] in ("AdaptCLIP", "V1 + add-on")]
    lines = mr.table(mr.seed_means(rows), methods, "I-AUROC", 1, mr.STANDARD_SEEDS, ("mvtec",), "few-shot", s)
    assert lines[2].endswith("| 95.00 ± 0.00 | 96.00 ± 0.00 ◆ |")
    plain = mr.table(mr.seed_means(rows), methods, "I-AUROC", 1, mr.STANDARD_SEEDS, ("mvtec",))
    assert "◆" not in "\n".join(plain)


def test_table_gives_no_mark_between_variants_of_one_method():
    rows = few_shot_rows([("enhancements", "V1-standard-draws", 95.0),
                          ("enhancements", "V1+addon-standard-draws", 96.0)])
    s = sig(("V1 + add-on", "V1", 96.0, 95.0, True))
    methods = [m for m in mr.FEW_SHOT if m[0] in ("V1", "V1 + add-on")]
    lines = mr.table(mr.seed_means(rows), methods, "I-AUROC", 1, mr.STANDARD_SEEDS, ("mvtec",), "few-shot", s)
    assert "◆" not in "\n".join(lines)


def test_a_variant_of_the_same_method_does_not_block_the_mark():
    values = {"AVFM released": 95.0, "AVFM retrain": 94.98, "Other": 90.0}
    method = {"AVFM released": "anomalyvfm", "AVFM retrain": "anomalyvfm", "Other": "mrad"}
    s = sig(("AVFM released", "AVFM retrain", 95.0, 94.98, False), ("AVFM released", "Other", 95.0, 90.0, True))
    assert mr.best_mark(values, s, *KEY, method) == "AVFM released"
    assert mr.best_mark(values, s, *KEY) is None  # without method names every column is a rival


def test_another_method_within_noise_still_blocks_the_mark():
    values = {"V1": 95.0, "AVFM": 94.9, "V1 + add-on": 94.0}
    method = {"V1": "enhancements", "V1 + add-on": "enhancements", "AVFM": "anomalyvfm"}
    s = sig(("V1", "AVFM", 95.0, 94.9, False), ("V1", "V1 + add-on", 95.0, 94.0, True))
    assert mr.best_mark(values, s, *KEY, method) is None


def test_only_variants_of_one_method_give_no_mark():
    values = {"V1": 95.0, "V1 + add-on": 96.0}
    method = {"V1": "enhancements", "V1 + add-on": "enhancements"}
    assert mr.best_mark(values, sig(("V1 + add-on", "V1", 96.0, 95.0, True)), *KEY, method) is None


def test_groups_a_member_cannot_define_are_not_shown():
    assert mr.defines("P-AUROC", "kvasir") and not mr.defines("P-AUROC", "headct")  # masks
    assert mr.defines("I-AUROC", "headct") and not mr.defines("I-AUROC", "kvasir")  # normal test images
    rows = few_shot_rows([("enhancements", "V1-standard-draws", 95.0)])
    methods = [m for m in mr.ZERO_SHOT if m[0] == "V1"]
    pixel = mr.table(mr.seed_means(rows), methods, "P-AUROC", 0, None, tuple(mr.DATASETS))
    image = mr.table(mr.seed_means(rows), methods, "I-AUROC", 0, None, tuple(mr.DATASETS))
    assert not any("Medical, image-level" in ln for ln in pixel)  # HeadCT / BrainMRI / Br35H have no masks
    assert not any("Medical, pixel-level" in ln for ln in image)  # the polyp sets etc. have no normal images
    core = next(v for k, v in mr.GROUPS.items() if k.startswith("Industrial, core"))
    assert all(mr.defines(m, d) for d in core for m in ("P-AUROC", "I-AUROC"))  # their groups stay in both tables


def test_seed_spread_shows_each_training_seed_and_their_mean():
    rows = []
    for variant, val in (("stage3-ft-plus-rerun", 93.0), ("stage3-ft-plus-s222", 84.0), ("stage3-ft-plus-s333", 93.0)):
        rows.append({**{m: "" for m in mr.METRICS}, "source": "mrad", "variant": variant, "dataset": "btad",
                     "class": "01", "shots": "0", "seed": "0", "testset": "canonical", "I-AUROC": str(val)})
    lines = mr.seed_spread(mr.seed_means(rows), "I-AUROC")
    row = next(ln for ln in lines if ln.startswith("| BTAD"))
    assert row == "| BTAD | 93.00 | 84.00 | 93.00 | 90.00 ± 5.20 |"
    assert mr.seed_spread(mr.seed_means([]), "I-AUROC") == []  # no rows: no section
