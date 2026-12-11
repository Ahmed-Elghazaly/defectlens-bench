"""Tests for experiments/enhance/v1_goodphoto/verdict.py (EXP-V1-goodphoto's rule applied on the Mac).

Exact toy numbers check the rule's boundaries (gain exactly 1.0, loss exactly 0.5), the metric convention (class mean
of draw-averaged AUROC) and the refusals (partial runs, mismatched classes). The real-format test reads the V1 smoke
and T0 files when they exist locally (git-ignored outputs)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("v1_verdict", ROOT / "experiments/enhance/v1_goodphoto/verdict.py")
vd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vd)

SEEDS = ("42", "43", "44", "45", "46")


def t0_rows(ds: str, values: dict[str, dict[str, float]]) -> list[dict]:
    """values: {variant: {class: auroc}}; the same value for every draw."""
    return [{"dataset": ds, "class": c, "seed": s, "variant": v, "I-AUROC": str(a)}
            for v, pc in values.items() for c, a in pc.items() for s in SEEDS]


def v1_rows(ds: str, k0: dict[str, float], k1: dict[str, list[float]]) -> list[dict]:
    """k0: {class: auroc}; k1: {class: [auroc per draw]}."""
    rows = [{"dataset": ds, "class": c, "k": "0", "seed": "", "I-AUROC": str(a)} for c, a in k0.items()]
    rows += [{"dataset": ds, "class": c, "k": "1", "seed": s, "I-AUROC": str(a)}
             for c, vals in k1.items() for s, a in zip(SEEDS, vals, strict=True)]
    return rows


def two_datasets(gain_a: float, gain_b: float, guard: float = 0.0):
    """Dataset 'a': Z is better (90 vs 80); dataset 'b': R_pca is better (85 vs 95). V1(k=1) = better + gain."""
    t0 = t0_rows("a", {"Z": {"x": 90, "y": 90}, "R_pca": {"x": 80, "y": 80}, "F1_pca": {"x": 89, "y": 89}})
    t0 += t0_rows("b", {"Z": {"x": 85, "y": 85}, "R_pca": {"x": 95, "y": 95}})
    v1 = v1_rows("a", {"x": 90 + guard, "y": 90 + guard}, {"x": [90 + gain_a] * 5, "y": [90 + gain_a] * 5})
    v1 += v1_rows("b", {"x": 85 + guard, "y": 85 + guard}, {"x": [95 + gain_b] * 5, "y": [95 + gain_b] * 5})
    return v1, t0


def test_pass_at_exact_boundaries():
    v1, t0 = two_datasets(1.0, -0.5)
    out = vd.verdict(v1, t0)
    assert out["datasets"]["a"]["gain_k1"] == pytest.approx(1.0)
    assert out["datasets"]["b"]["gain_k1"] == pytest.approx(-0.5)
    assert out["pass"] is True


def test_fail_when_no_dataset_gains_one_point():
    v1, t0 = two_datasets(0.99, 0.5)
    assert vd.verdict(v1, t0)["pass"] is False


def test_fail_when_one_dataset_loses_more_than_half_a_point():
    v1, t0 = two_datasets(3.0, -0.51)
    assert vd.verdict(v1, t0)["pass"] is False


def test_better_single_model_is_chosen_per_dataset():
    v1, t0 = two_datasets(1.0, 1.0)
    out = vd.verdict(v1, t0)["datasets"]
    assert (out["a"]["better_name"], out["a"]["better_single"]) == ("Z", 90)
    assert (out["b"]["better_name"], out["b"]["better_single"]) == ("R_pca", 95)


def test_zero_shot_guard():
    v1, t0 = two_datasets(2.0, 0.0, guard=-0.5)
    assert vd.verdict(v1, t0)["zero_shot_guard_pass"] is True
    v1, t0 = two_datasets(2.0, 0.0, guard=-0.51)
    assert vd.verdict(v1, t0)["zero_shot_guard_pass"] is False


def test_draws_are_averaged_per_class_then_classes_averaged():
    t0 = t0_rows("a", {"Z": {"x": 50, "y": 50}, "R_pca": {"x": 50, "y": 50}})
    v1 = v1_rows("a", {"x": 50, "y": 50}, {"x": [60, 70, 80, 90, 100], "y": [50] * 5})
    out = vd.verdict(v1, t0)["datasets"]["a"]
    assert out["V1_k"]["1"] == pytest.approx((80 + 50) / 2)  # x averages to 80 over draws
    assert out["reference_effect_k1_minus_k0"] == pytest.approx(15.0)


def test_secondary_vs_fusion_is_reported_but_not_in_the_rule():
    v1, t0 = two_datasets(1.0, 0.0)
    out = vd.verdict(v1, t0)["datasets"]["a"]
    assert out["vs_F1_pca"] == pytest.approx(91 - 89)
    assert "vs_F1_pca" not in vd.verdict(v1, t0)["datasets"]["b"]


def test_partial_run_is_refused():
    v1, t0 = two_datasets(1.0, 0.0)
    v1 = [r for r in v1 if not (r["class"] == "x" and r["seed"] == "46" and r["dataset"] == "a")]
    with pytest.raises(ValueError, match="different numbers of draws"):
        vd.verdict(v1, t0)


def test_class_mismatch_is_refused():
    v1, t0 = two_datasets(1.0, 0.0)
    t0 = [r for r in t0 if not (r["dataset"] == "a" and r["class"] == "y" and r["variant"] == "R_pca")]
    with pytest.raises(ValueError, match="class lists differ"):
        vd.verdict(v1, t0)


def test_no_shared_dataset_is_refused():
    v1, _ = two_datasets(1.0, 0.0)
    t0 = t0_rows("c", {"Z": {"x": 1}, "R_pca": {"x": 1}})
    with pytest.raises(ValueError, match="no dataset"):
        vd.verdict(v1, t0)


def test_bootstrap_interval_of_constant_differences_is_a_point():
    assert vd.paired_boot_ci([1.5] * 6) == (1.5, 1.5)


def test_bootstrap_interval_contains_the_mean_and_is_ordered():
    diffs = [-2.0, 0.5, 1.0, 3.0, 4.0, -1.0]
    lo, hi = vd.paired_boot_ci(diffs)
    assert lo <= sum(diffs) / len(diffs) <= hi
    assert lo >= min(diffs) and hi <= max(diffs)


def test_real_formats_v1_smoke_and_t0():
    v1_csv = ROOT / "outputs/enhance/v1/smoke-v1/metrics_image.csv"
    t0_csv = ROOT / "outputs/enhance/t0/full-v3/t0/metrics_image.csv"
    if not (v1_csv.exists() and t0_csv.exists()):
        pytest.skip("local Kaggle outputs not present (git-ignored)")
    t0 = vd._read(t0_csv)
    v1 = vd._read(v1_csv)
    # The smoke evaluated only the first class per dataset, so restrict T0 to those classes to exercise the join.
    keep = {(r["dataset"], r["class"]) for r in v1}
    out = vd.verdict(v1, [r for r in t0 if (r["dataset"], r["class"]) in keep])
    assert set(out["datasets"]) == {"mpdd", "visa"}
    for row in out["datasets"].values():
        assert set(row["V1_k"]) == {"0", "1", "2", "4"}
