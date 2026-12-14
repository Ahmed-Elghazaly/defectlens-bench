"""Tests of benchmark/bootstrap.py (paired, stratified cluster bootstrap of the I-AUROC difference)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark"))
import bootstrap as bs  # noqa: E402


def make(rng, n=60, shift=1.0, noise=1.0):
    labels = np.r_[np.zeros(n // 2, bool), np.ones(n // 2, bool)]
    base = rng.normal(size=n)
    return labels, base, base + shift * labels + noise * rng.normal(size=n)


@pytest.mark.parametrize("seed", range(5))
def test_auroc_equals_scikit_learn_with_ties(seed):
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    labels = rng.random(40) < 0.4
    scores = np.round(rng.normal(size=40), 1)  # many ties
    assert bs.auroc(scores, labels) == pytest.approx(100 * roc_auc_score(labels, scores))


def test_point_values_are_the_class_mean_of_the_evaluators_auroc():
    from defectlens_bench.eval.metrics import image_metrics

    rng = np.random.default_rng(0)
    a, b = {}, {}
    for c in ("x", "y"):
        lab, sb, sa = make(rng)
        ids = [f"{c}{i}" for i in range(lab.size)]
        a[c], b[c] = (ids, sa, lab), (ids, sb, lab)
    r = bs.paired_diff(a, b, n_boot=50)
    want = np.mean([image_metrics(a[c][1], a[c][2])["I-AUROC"] for c in a])
    assert r["a"] == pytest.approx(want) and r["diff"] == pytest.approx(r["a"] - r["b"])


def test_a_clearly_better_method_is_significant_and_identical_methods_are_not():
    rng = np.random.default_rng(1)
    lab, weak, strong = make(rng, n=200, shift=2.5)
    ids = [str(i) for i in range(lab.size)]
    r = bs.paired_diff({"c": (ids, strong, lab)}, {"c": (ids, weak, lab)}, n_boot=300)
    assert r["significant"] and r["lo"] > 0
    same = bs.paired_diff({"c": (ids, weak, lab)}, {"c": (ids, weak, lab)}, n_boot=300)
    assert (same["diff"], same["lo"], same["hi"], same["significant"]) == (0.0, 0.0, 0.0, False)


def test_swapping_the_methods_flips_the_interval():
    rng = np.random.default_rng(2)
    lab, sb, sa = make(rng, n=80, shift=0.3)
    ids = [str(i) for i in range(lab.size)]
    r = bs.paired_diff({"c": (ids, sa, lab)}, {"c": (ids, sb, lab)}, n_boot=200, seed=3)
    s = bs.paired_diff({"c": (ids, sb, lab)}, {"c": (ids, sa, lab)}, n_boot=200, seed=3)
    assert (s["diff"], s["lo"], s["hi"]) == pytest.approx((-r["diff"], -r["hi"], -r["lo"]))


def test_pairing_narrows_the_interval_when_both_methods_share_hard_images():
    """Two methods that differ by a constant on every image: the paired interval is a point (no shared noise left)."""
    rng = np.random.default_rng(4)
    lab, _, sa = make(rng, n=100)
    ids = [str(i) for i in range(lab.size)]
    r = bs.paired_diff({"c": (ids, sa + 5.0, lab)}, {"c": (ids, sa, lab)}, n_boot=200)
    assert r["lo"] == r["hi"] == pytest.approx(0.0)  # a monotone shift does not change the ranking


def test_images_are_matched_by_normalized_id_and_mismatches_refused():
    rng = np.random.default_rng(5)
    lab, sb, sa = make(rng, n=20)
    ids = [f"/root/test/{i}.png" for i in range(lab.size)]
    other = [f"/other/copy/test/{i}.png" for i in range(lab.size)][::-1]
    norm = lambda p: p.rsplit("/", 1)[-1]  # noqa: E731
    r = bs.paired_diff({"c": (ids, sa, lab)}, {"c": (other, sb[::-1], lab[::-1])}, norm=norm, n_boot=20)
    assert r["b"] == pytest.approx(bs.auroc(sb, lab))
    with pytest.raises(ValueError, match="different images"):
        bs.paired_diff({"c": (ids, sa, lab)}, {"c": (ids[:-1] + ["x"], sb, lab)}, n_boot=5)
    with pytest.raises(ValueError, match="labels differ"):
        bs.paired_diff({"c": (ids, sa, lab)}, {"c": (ids, sb, ~lab)}, n_boot=5)


def test_classes_without_both_labels_are_left_out():
    rng = np.random.default_rng(6)
    lab, sb, sa = make(rng, n=40)
    ids = [str(i) for i in range(lab.size)]
    only_bad = (ids, sa, np.ones(lab.size, bool))
    r = bs.paired_diff({"c": (ids, sa, lab), "d": only_bad}, {"c": (ids, sb, lab), "d": only_bad}, n_boot=20)
    assert r["classes"] == 1
