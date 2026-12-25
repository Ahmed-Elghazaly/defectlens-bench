"""speed_table: the score comparison that proves the timed code is the benchmark's, on toy scores."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("speed_table", ROOT / "benchmark/speed_table.py")
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)
IDS = [f"/bottle/test/good/00{i}.png" for i in range(3)]


def test_difference_is_relative_to_the_score_range():
    want = sp.by_id(IDS, [0.0, 5.0, 10.0])
    assert sp.score_diff([0.0, 5.0, 10.0], IDS, want) == 0.0
    assert sp.score_diff([0.0, 5.0, 9.0], IDS, want) == pytest.approx(0.1)


def test_photos_are_matched_by_id_not_by_position():
    want = sp.by_id(IDS[::-1], [10.0, 5.0, 0.0])
    assert sp.score_diff([0.0, 5.0, 10.0], IDS, want) == 0.0


def test_every_method_has_a_precision():
    import csv

    with open(ROOT / "benchmark/SPEED.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["precision"] for r in rows if r["method"].startswith("MRAD")} == {"fp32"}
    assert all(float(r["score_max_diff"]) <= sp.TOLERANCE and float(r["model_ms"]) > 0 for r in rows)
