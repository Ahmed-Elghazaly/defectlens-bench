"""The image-pack notebook copies exactly the photos that thesis/data/pick_examples.py chose."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_photo_list_equals_the_chosen_examples():
    spec = importlib.util.spec_from_file_location("figure_pack", ROOT / "benchmark/kaggle/figure_pack/main.py")
    pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack)
    ex = json.loads((ROOT / "thesis/data/examples.json").read_text())
    want = [(g["dataset"], g["class"], g["id"]) for g in ex["grid"]]
    brain = ex["transductive"]
    want += [(brain["dataset"], brain["class"], i) for i in [brain["id"], *(r["id"] for r in brain["references"])]]
    assert [tuple(p) for p in pack.PHOTOS] == want
