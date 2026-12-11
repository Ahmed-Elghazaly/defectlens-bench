"""Tests of experiments/enhance/v1_goodphoto/w1/scorers_analyse.py, the decision script of EXP-V1g-scorers (TASK-66).

What is checked: the vectorised AUROC equals the pack's tie-aware AUROC; V1's logit is taken from W1b's run by photo id
and setting (k = 0 and extra draws ignored), and mismatched ids or a missing setting are errors; on a toy where one
non-knn candidate separates the photos and knn does not, it wins, is fused with the largest useful lam and replaces
knn; the decision file is written as valid JSON.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("v1g_scorers_analyse", ROOT / "experiments/enhance/v1_goodphoto/w1/"
                                               "scorers_analyse.py")
sa = importlib.util.module_from_spec(_spec)
sys.modules["v1g_scorers_analyse"] = sa
_spec.loader.exec_module(sa)
_w1spec = importlib.util.spec_from_file_location("v1g_w1_for_names", ROOT / "experiments/enhance/v1_goodphoto/w1/w1.py")
w1 = importlib.util.module_from_spec(_w1spec)
sys.modules["v1g_w1_for_names"] = w1
_w1spec.loader.exec_module(w1)

COMBOS = w1.sc_combos()
GOOD = COMBOS.index("anoco/b18/r30")
KEYS = ["1|42", "2|42", "4|42"]


def make_runs(tmp: Path, ids_off: str | None = None) -> tuple[Path, Path]:
    """Bake-off and W1b-like runs for 2 classes per dataset: V1 is weak, 'anoco/b18/r30' top-1% separates the photos,
    every other candidate is noise."""
    rng = np.random.default_rng(0)
    labels = np.array([0] * 20 + [1] * 20)
    n = len(labels)
    for ds in sa.DATASETS:
        for cls in ("a", "b"):
            ids = np.array([f"/{cls}/test/{i}.png" for i in range(n)])
            scores = rng.normal(0, 1, (n, len(KEYS), len(COMBOS), 2)).astype(np.float32)
            scores[:, :, GOOD, 0] = labels[:, None] * 2.0 + rng.normal(0, 0.3, (n, len(KEYS)))
            out = tmp / "sc" / "w0" / "scores"
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / f"{ds}__{cls}.npz", ids=ids, labels=labels.astype(np.uint8), settings=np.array(KEYS),
                     combos=np.array(COMBOS), scores=scores)
            w_keys = ["0|"] + KEYS + ["1|43", "2|43", "4|43"]
            parts = np.zeros((n, len(w_keys), 3), dtype=np.float32)
            parts[:, :, 0] = rng.normal(0, 1, (n, len(w_keys))) + 0.3 * labels[:, None]
            parts[:, :, 1] = 0.1
            wout = tmp / "v1" / "w1" / "scores"
            wout.mkdir(parents=True, exist_ok=True)
            w_ids = ids.copy()
            if ids_off == f"{ds}/{cls}":
                w_ids[0] = "/other.png"
            np.savez(wout / f"{ds}__{cls}.npz", ids=w_ids, labels=labels.astype(np.uint8), settings=np.array(w_keys),
                     parts=parts, feats=np.zeros((n, len(w_keys), 6), dtype=np.float32))
    return tmp / "sc", tmp / "v1"


def test_vectorised_auroc_equals_the_packs():
    rng = np.random.default_rng(1)
    for _ in range(20):
        s = rng.integers(0, 6, 50).astype(float)  # many ties
        y = rng.integers(0, 2, 50)
        y[:2] = [0, 1]
        assert sa.auroc(s, y) == pytest.approx(sa.pa.auroc(s, y), abs=1e-9)


def test_v1_logit_comes_from_w1b_by_id_and_setting(tmp_path):
    scores, v1 = make_runs(tmp_path)
    data, names = sa.load(scores, v1)
    assert len(names) == 48 and names[0] == "knn/final/v4/top1"
    e = data[("btad", "a")]
    w = np.load(v1 / "w1" / "scores" / "btad__a.npz")
    assert np.allclose(e["v1"][:, 1], w["parts"][:, 2, 0].astype(np.float64) + 0.1, atol=1e-6)  # '2|42' = column 2
    assert e["keys"] == [(1, "42"), (2, "42"), (4, "42")]


def test_mismatched_ids_or_settings_are_errors(tmp_path):
    scores, v1 = make_runs(tmp_path, ids_off="visa/b")
    with pytest.raises(ValueError, match="ids differ"):
        sa.load(scores, v1)
    z = dict(np.load(scores / "w0" / "scores" / "mpdd__a.npz"))
    z["settings"] = np.array(["1|42", "2|42", "4|99"])
    np.savez(scores / "w0" / "scores" / "mpdd__a.npz", **z)
    with pytest.raises((KeyError, ValueError)):
        sa.load(scores, v1)


def test_the_separating_candidate_wins_and_replaces_knn(tmp_path):
    scores, v1 = make_runs(tmp_path)
    out = sa.main(["--scores", str(scores), "--v1", str(v1), "--out", str(tmp_path / "d.json")])
    assert out["winner"] == "anoco/b18/r30/top1"
    assert out["baseline"].startswith("knn/")
    assert out["rule"]["replaces_knn"] is True and out["rule"]["ci95_four"][0] > 0
    win = out["candidates"]["anoco/b18/r30/top1"]
    assert win["alone"]["four"] > 99 and win["fused"]["four"] > out["v1_alone"]["four"] + 20
    assert win["fused"]["lam_dev"] >= 1
    saved = json.loads((tmp_path / "d.json").read_text())
    assert saved["winner"] == out["winner"] and saved["best_per_scorer"]["anoco"] == "anoco/b18/r30/top1"
