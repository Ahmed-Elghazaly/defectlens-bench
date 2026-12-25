"""The add-on recomputed from saved logit parts: the right columns and settings."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))


@pytest.fixture(scope="module")
def ra():
    spec = importlib.util.spec_from_file_location("reapply_addon_test", ROOT / "benchmark/reapply_addon.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def raw():
    parts = np.arange(12, dtype=np.float64).reshape(2, 3, 2)  # photos x draws x (AnomalyVFM's logit, the correction)
    feats = np.arange(12, dtype=np.float64).reshape(2, 3, 2) / 10
    return {"keys": np.array(["1|10", "2|10", "4|10"]), "parts": parts, "feats": feats,
            "feat_names": np.array(["block12_top1", "block18_top1"]), "mu_keys": np.array(["10|2", "10|4"]),
            "mu": np.array([0.5, 0.25]), "zt_parts": np.array([[1.0, 2.0], [3.0, 4.0]]),
            "zt_feats": np.array([[0.1, 0.2], [0.3, 0.4]]), "zt_names": np.array(["b12_top1", "mid_top1"])}


ENH = SimpleNamespace(SIGNAL="block18_top1", LAM=4.0, ZT_SIGNAL="mid_top1", LAM_ZT=4.0)


def row(variant, shots, seed="10"):
    return {"variant": variant, "shots": shots, "seed": seed}


def test_first_settings(ra, raw):
    k1 = ra.old_scores(raw, row("V1+addon-standard-draws", "1"))
    assert k1 == pytest.approx([0 + 1 + 0.5 * 0.0, 6 + 7 + 0.5 * 0.6])
    k4 = ra.old_scores(raw, row("V1+addon-standard-draws", "4"))
    assert k4 == pytest.approx([4 + 5 + 0.25 * 0.4 / 0.25, 10 + 11 + 0.25 * 1.0 / 0.25])
    zt = ra.old_scores(raw, row("V1+addon-transductive-k8", "8", "0"))
    assert zt == pytest.approx([3 + 0.05, 7 + 0.15])


def test_final_settings_and_note(ra, raw):
    s, note = ra.new_scores(raw, row("V1+addon-standard-draws", "2"), ENH)
    assert s == pytest.approx([2 + 3 + 4 * 0.3, 8 + 9 + 4 * 0.9])
    assert note.startswith("V1's logit + 4.0 x block18_top1")
    s, note = ra.new_scores(raw, row("V1+addon-transductive-k8", "8", "0"), ENH)
    assert s == pytest.approx([3 + 0.8, 7 + 1.6])
    assert note.startswith("V1 transductive logit + 4.0 x mid_top1")
