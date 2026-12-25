"""contamination.count on a toy ranking, and the replacement rule for a test photo that is itself a reference."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("contamination", ROOT / "benchmark/contamination.py")
con = importlib.util.module_from_spec(spec)
spec.loader.exec_module(con)


def test_counts_defective_references():
    order = np.array([3, 1, 0, 2, 4])  # most normal first
    got = con.count(order, np.array([0, 1, 0, 0, 1]), refs=2)  # defective: 1 and 4
    assert (got["defective_refs"], got["defective"], got["test_photos"], got["first_defective_rank"]) == (1, 2, 5, 2)


def test_replacement_photo_can_add_a_defective_one():
    # references 0 and 1 (both good), the 3rd photo is defective: photo 0 itself gets 1 and 2 as references
    got = con.count(np.array([0, 1, 2, 3]), np.array([0, 0, 1, 0]), refs=2)
    assert (got["defective_refs"], got["worst_photo"]) == (0, 1)


def test_no_defective_photo():
    got = con.count(np.arange(4), np.zeros(4), refs=2)
    assert (got["defective_refs"], got["first_defective_rank"]) == (0, "")


@pytest.mark.parametrize("order", [[0, 0, 1], [0, 1]])
def test_rejects_a_broken_ranking(order):
    with pytest.raises(ValueError):
        con.count(np.array(order), np.zeros(3), refs=1)


def test_result_file_agrees_with_the_benchmark_rows():
    """k0_auroc and both_auroc are the benchmark's own V1-k0 and transductive add-on rows."""
    import csv

    rows = {}
    for f in ("enhance", "enhance_zeroshot", "enhance_liver"):
        with open(ROOT / "benchmark/results" / f / "per_class.csv", newline="") as fh:
            rows.update({(r["variant"], r["dataset"], r["class"]): r["I-AUROC"] for r in csv.DictReader(fh)
                         if r["variant"] in ("V1-k0", "V1+addon-transductive-k8")})
    with open(ROOT / "benchmark/CONTAMINATION.csv", newline="") as fh:
        got = [r for r in csv.DictReader(fh) if r["k0_auroc"]]
    assert len(got) == 64
    for r in got:
        assert float(r["k0_auroc"]) == pytest.approx(float(rows[("V1-k0", r["dataset"], r["class"])]), abs=1e-3)
        want = float(rows[("V1+addon-transductive-k8", r["dataset"], r["class"])])
        assert float(r["both_auroc"]) == pytest.approx(want, abs=1e-3)
