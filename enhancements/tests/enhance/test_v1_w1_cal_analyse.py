"""Tests of experiments/enhance/v1_goodphoto/w1/cal_analyse.py, the decision script of EXP-V1f-cal (TASK-65).

What is checked: the calibration means are plain means over a kind's rows; the added term is s (U) or s / mu (C_aug,
C_loo) exactly, undefined for C_loo at k = 1, and a missing or zero mean is an error; lam is chosen on MPDD + VisA only;
on a toy where one class needs a large residual weight and another a small one, the calibrated form (whose mu tells
them apart) is promoted and U is the baseline; the self reading check reports the largest 'self' mean.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "experiments/enhance/v1_goodphoto/w1/cal_analyse.py"
_spec = importlib.util.spec_from_file_location("v1f_cal_analyse_tests", SCRIPT)
ca = importlib.util.module_from_spec(_spec)
sys.modules["v1f_cal_analyse_tests"] = ca
_spec.loader.exec_module(ca)

NAMES = ca.an.feature_names("rawhead")
SIG = NAMES.index("block12_top1")
DRAWS = ("42", "43")
KS = (1, 2, 4)


def write_class(folder: Path, ds: str, cls: str, kind: str, seed: int) -> None:
    """One toy class (20 normal + 20 anomalous photos). kind 'res': V1 is noise, the residual separates the classes at
    the scale 0.01; kind 'v1': V1 separates them, the residual is large noise."""
    rng = np.random.default_rng(seed)
    labels = np.array([0] * 20 + [1] * 20)
    settings = ["0|"] + [f"{k}|{d}" for d in DRAWS for k in KS]
    n, s_n = len(labels), len(settings)
    parts = np.zeros((n, s_n, 3), dtype=np.float32)
    feats = np.zeros((n, s_n, len(NAMES)), dtype=np.float32)
    for j in range(s_n):
        if kind == "res":
            v1 = rng.normal(0, 1, n)
            s = 0.01 * (1 + labels) + rng.normal(0, 0.001, n)
        else:
            v1 = 3.0 * labels + rng.normal(0, 0.5, n)
            s = 1.0 + rng.normal(0, 0.5, n)
        parts[:, j, 0], parts[:, j, 1] = v1 - 0.25, 0.25  # V1's logit = column 0 + column 1
        if j:
            feats[:, j, :] = 0.5  # other features: constant
            feats[:, j, SIG] = s
    out = folder / "w0" / "scores"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{ds}__{cls}.npz", ids=np.array([f"/{cls}/test/{i}.png" for i in range(n)]),
             labels=labels.astype(np.uint8), settings=np.array(settings), prob=np.zeros((n, s_n), dtype=np.float32),
             parts=parts, feats=feats)


def make_toy(tmp: Path, layout: dict[str, list[tuple[str, str, float]]]) -> tuple[Path, Path]:
    scores = tmp / "run"
    rows = []
    seed = 0
    for ds, classes in layout.items():
        for cls, kind, mu in classes:
            seed += 1
            write_class(scores, ds, cls, kind, seed)
            for d in DRAWS:
                for k in KS:
                    for j in range(k):
                        base = {"dataset": ds, "class": cls, "draw": d, "k": k, "j": j}
                        rows.append({**base, "kind": "self", "aug": "", **{n: 0.0 for n in NAMES}})
                        if k >= 2:
                            rows.append({**base, "kind": "loo", "aug": "", **{n: mu for n in NAMES}})
                        for a, f in ((0, 0.5), (1, 1.5)):  # aug mean = mu exactly
                            rows.append({**base, "kind": "aug", "aug": a, **{n: f * mu for n in NAMES}})
    calib = tmp / "calib.csv"
    with open(calib, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return scores, calib


MIXED = {ds: [("a", "res", 0.01), ("b", "v1", 10.0), ("c", "res", 0.01)] for ds in ca.DATASETS}


def test_mu_is_the_mean_of_a_kinds_rows(tmp_path):
    _, calib = make_toy(tmp_path, MIXED)
    mu = ca.load_mu(calib)
    assert mu[("mpdd", "a", "42", 4, "aug")]["block12_top1"] == pytest.approx(0.01)
    assert mu[("visa", "b", "43", 2, "loo")]["final_top1"] == pytest.approx(10.0)
    assert ("mpdd", "a", "42", 1, "loo") not in mu  # no leave-one-out with one good photo
    assert ca.self_check(mu) == 0.0


def test_term_is_s_or_s_over_mu_exactly(tmp_path):
    scores, calib = make_toy(tmp_path, MIXED)
    data, mu = ca.load_scores(scores), ca.load_mu(calib)
    entry = data[("btad", "b")]
    col = entry["keys"].index((2, "43"))
    s = entry["feats"]["block12_top1"][:, col]
    assert np.array_equal(ca.term(entry, "btad", "b", col, "U", "block12_top1", mu), s)
    assert np.allclose(ca.term(entry, "btad", "b", col, "C_aug", "block12_top1", mu), s / 10.0)
    assert np.allclose(ca.term(entry, "btad", "b", col, "C_loo", "block12_top1", mu), s / 10.0)
    col1 = entry["keys"].index((1, "43"))
    assert ca.term(entry, "btad", "b", col1, "C_loo", "block12_top1", mu) is None
    assert np.allclose(entry["v1"][:, col], np.load(scores / "w0" / "scores" / "btad__b.npz")["parts"][:, col + 1, :2]
                       .astype(np.float64).sum(axis=1))  # V1 = parts 0 + 1; k = 0 dropped
    del mu[("btad", "b", "43", 2, "aug")]
    with pytest.raises(KeyError):
        ca.term(entry, "btad", "b", col, "C_aug", "block12_top1", mu)
    mu[("btad", "b", "43", 2, "loo")]["block12_top1"] = 0.0
    with pytest.raises(ValueError):
        ca.term(entry, "btad", "b", col, "C_loo", "block12_top1", mu)


def test_lam_is_chosen_on_mpdd_and_visa_only(tmp_path):
    layout = {"mpdd": [("a", "res", 0.01)], "visa": [("a", "res", 0.01)],
              "mvtec_ad": [("b", "v1", 10.0)], "btad": [("b", "v1", 10.0)]}
    scores, calib = make_toy(tmp_path, layout)
    data, mu = ca.load_scores(scores), ca.load_mu(calib)
    lam_dev, _ = ca.select(data, mu, "U", "block12_top1", ca.DEV)
    lam_held, _ = ca.select(data, mu, "U", "block12_top1", ca.HELD)
    assert lam_dev == max(ca.LAMS)  # the residual-only dev classes want the largest weight
    assert lam_held == min(ca.LAMS)  # the V1 classes want the smallest


def test_calibration_is_promoted_where_one_global_weight_cannot_serve_both(tmp_path):
    scores, calib = make_toy(tmp_path, MIXED)
    out = ca.run(scores, calib)
    prim = out["signals"]["block12_top1"]
    assert out["promoted"] == ["C_aug", "C_loo"]
    assert prim["C_aug"]["four"] > prim["U"]["four"] + 10  # U cannot weight 'a' up and 'b' down at once
    assert prim["C_aug"]["rule"]["ci95_four"][0] > 0 and prim["C_aug"]["rule"]["worst_dataset_k"] > 0
    assert prim["C_aug"]["lam_dev"] >= 4 and prim["U"]["lam_dev"] <= 2  # mu lets the calibrated form use a large weight
    assert set(prim["C_loo"]["datasets"]["mpdd"]) == {"2", "4"}
    assert out["v1"]["four"] == pytest.approx(ca.mean_over(ca.class_table(ca.load_scores(scores), ca.load_mu(calib),
                                                                          "U", "block12_top1", 0.0),
                                                           ca.DATASETS, (1, 2, 4)))
    assert out["self_max"] == 0.0


def test_main_writes_the_decision_file(tmp_path):
    import json

    scores, calib = make_toy(tmp_path, MIXED)
    out_file = tmp_path / "decision.json"
    out = ca.main(["--scores", str(scores), "--calib", str(calib), "--out", str(out_file)])
    saved = json.loads(out_file.read_text())
    assert saved["promoted"] == out["promoted"] == ["C_aug", "C_loo"]
    assert saved["signals"]["block12_top1"]["C_aug"]["rule"]["promoted"] is True
