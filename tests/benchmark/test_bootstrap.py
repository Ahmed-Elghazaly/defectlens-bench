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


def runs_of(rng, n_runs, n=60, shift=1.0):
    """{run: (ids, scores, labels)} for one class: n_runs runs of one method on the same images."""
    labels = np.r_[np.zeros(n // 2, bool), np.ones(n // 2, bool)]
    ids = np.array([f"img{i:03d}" for i in range(n)])
    return {r: (ids, rng.normal(size=n) + shift * labels, labels) for r in range(n_runs)}


@pytest.mark.parametrize("seed", range(3))
def test_runs_with_one_run_equal_paired_diff_exactly(seed):
    rng = np.random.default_rng(seed)
    a = {c: runs_of(rng, 1) for c in ("x", "y")}
    b = {c: runs_of(rng, 1, shift=0.5) for c in ("x", "y")}
    one = bs.paired_diff({c: a[c][0] for c in a}, {c: b[c][0] for c in b}, n_boot=200)
    many = bs.paired_diff_runs(a, b, n_boot=200)
    for k in ("a", "b", "diff", "lo", "hi", "classes", "significant"):
        assert many[k] == one[k]
    assert many["runs"] == 1


def test_runs_share_one_resample_per_class():
    # two identical runs must give exactly the one-run result: with one shared draw the mean of equal values is that
    # value; resampling each run separately would not reproduce it
    rng = np.random.default_rng(7)
    a1, b1 = runs_of(rng, 1), runs_of(rng, 1, shift=0.3)
    a2 = {0: a1[0], 1: a1[0]}
    b2 = {0: b1[0], 1: b1[0]}
    one = bs.paired_diff_runs({"x": a1}, {"x": b1}, n_boot=300)
    two = bs.paired_diff_runs({"x": a2}, {"x": b2}, n_boot=300)
    assert (two["diff"], two["lo"], two["hi"]) == (one["diff"], one["lo"], one["hi"])
    assert two["runs"] == 2


def test_runs_point_value_is_mean_over_runs_of_dataset_value():
    rng = np.random.default_rng(3)
    a = {c: runs_of(rng, 3) for c in ("x", "y")}
    b = {c: runs_of(rng, 3, shift=0.2) for c in ("x", "y")}
    res = bs.paired_diff_runs(a, b, n_boot=10)
    per_run = [np.mean([bs.auroc(a[c][r][1], a[c][r][2]) for c in a]) for r in range(3)]
    assert res["a"] == pytest.approx(np.mean(per_run), abs=1e-12)


def test_runs_identical_methods_give_zero_interval():
    rng = np.random.default_rng(1)
    a = {"x": runs_of(rng, 3)}
    res = bs.paired_diff_runs(a, a, n_boot=100)
    assert res["diff"] == res["lo"] == res["hi"] == 0.0
    assert not res["significant"]


def test_runs_clear_gain_is_significant():
    rng = np.random.default_rng(2)
    a = {c: runs_of(rng, 3, n=200, shift=2.0) for c in ("x", "y")}
    b = {c: runs_of(rng, 3, n=200, shift=0.2) for c in ("x", "y")}
    res = bs.paired_diff_runs(a, b, n_boot=300)
    assert res["lo"] > 0 and res["significant"]


def test_runs_reorder_images_within_a_run():
    rng = np.random.default_rng(4)
    a, b = runs_of(rng, 2), runs_of(rng, 2, shift=0.4)
    perm = rng.permutation(60)
    b_perm = {r: (ids[perm], s[perm], lab[perm]) for r, (ids, s, lab) in b.items()}
    assert bs.paired_diff_runs({"x": a}, {"x": b}, n_boot=100) == bs.paired_diff_runs({"x": a}, {"x": b_perm},
                                                                                       n_boot=100)


def test_runs_refuse_different_runs_or_labels():
    rng = np.random.default_rng(5)
    a, b = runs_of(rng, 3), runs_of(rng, 2)
    with pytest.raises(ValueError, match="different runs"):
        bs.paired_diff_runs({"x": a}, {"x": b})
    ids, s, lab = a[1]
    bad = {**a, 1: (ids, s, ~lab)}
    with pytest.raises(ValueError, match="labels differ"):
        bs.paired_diff_runs({"x": bad}, {"x": a})
