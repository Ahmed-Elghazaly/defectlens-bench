"""Tests of experiments/enhance/v1_goodphoto/w1/analyse.py, the decision script of EXP-V1d-rawhead (W1, TASK-63).

What is checked: the rule is applied exactly as registered on toy runs with known gains (the four-dataset rise at k = 1
and 4, the MPDD bar, k = 0 within 0.5 both ways with 0.5 itself allowed, the winner between flags); rows are paired
class by class on the same draws, and a run missing a row or a draw is refused (a smoke run is judged on what it has
and never promoted); logits are read from both npz layouts (W1's parts, the pack's base features) and per-type AUROC
is exact on toy photos; the head's feature names follow head_stats' order; the constants agree with the registry text.
On the real files (skipped when outputs/ is absent): the pack's base rows equal V1 run v3's own rows, and the broken
first smoke run is read without error and not promoted.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ANALYSE = ROOT / "experiments/enhance/v1_goodphoto/w1/analyse.py"
REGISTRY = ROOT / "experiments/registry.yaml"
PACK_RUN = ROOT / "outputs/enhance/v1c/full-v2/v1c"
V1_RUN = ROOT / "outputs/enhance/v1/full-v3/v1/metrics_image.csv"
SMOKE_V1 = ROOT / "outputs/enhance/v1d/smoke-v1/v1d"
CLASSES = {"mpdd": ("bracket_black", "bracket_brown"), "visa": ("candle", "pcb1"),
           "mvtec_ad": ("bottle", "transistor"), "btad": ("01", "02")}
DRAWS = ("42", "43")
IMAGE_COLS = ("dataset", "class", "variant", "k", "seed", "I-AUROC", "I-AP", "I-F1max")
PIXEL_COLS = ("dataset", "class", "variant", "k", "seed", "P-AUROC", "P-AP", "P-F1max", "AUPRO@30", "AUPRO@5")


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


an = _load(ANALYSE, "w1_analyse_under_test")
torch_available = importlib.util.find_spec("torch") is not None


def settings():
    """(k, seed) of every image setting: k = 0 without a draw, then k = 1, 2, 4 for each draw."""
    yield 0, ""
    for k in (1, 2, 4):
        for d in DRAWS:
            yield k, d


def v1_value(ds: str, cls: str, k: int, seed: str) -> float:
    """A distinct V1 I-AUROC per row; MPDD sits near 89 at k = 1 and 92 at k = 4 (above the reported bars)."""
    return 88.0 + list(CLASSES).index(ds) + 0.5 * CLASSES[ds].index(cls) + k + (0.25 if seed == "43" else 0.0)


def write_csv(path: Path, cols, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def image_rows(variant: str, value) -> list[dict]:
    return [{"dataset": ds, "class": cls, "variant": variant, "k": k, "seed": seed,
             "I-AUROC": value(ds, cls, k, seed), "I-AP": 50.0, "I-F1max": 50.0}
            for ds, classes in CLASSES.items() for cls in classes for k, seed in settings()]


def pixel_rows(variant: str, shift: float) -> list[dict]:
    return [{"dataset": ds, "class": cls, "variant": variant, "k": k, "seed": seed,
             **{m: 60.0 + 2 * k + shift for m in PIXEL_COLS[5:]}}
            for ds, classes in CLASSES.items() for cls in classes for k, seed in ((0, ""), (1, "42"), (4, "42"))]


def train_log(path: Path, flag: str, last_w: list[float], losses=(0.5, 0.4)) -> None:
    n = len(last_w)
    rows = [{"step": i, "loss": loss, "img_w": json.dumps([0.001, 0.002]),
             "head_w": json.dumps([0.0] * n if i < len(losses) - 1 else last_w)} for i, loss in enumerate(losses)]
    write_csv(path, ("step", "loss", "img_w", "head_w"), rows)


def make_base(root: Path) -> Path:
    """A pack-run folder: V1 as variant 'base' plus decoys the checker must ignore (another variant, k = 8)."""
    base = root / "pack"
    rows = image_rows("base", v1_value) + image_rows("rot12", lambda *a: 1.0)
    rows += [{"dataset": "mpdd", "class": "bracket_black", "variant": "base", "k": 8, "seed": "42", "I-AUROC": 1.0,
              "I-AP": 1.0, "I-F1max": 1.0}]
    write_csv(base / "metrics_image.csv", IMAGE_COLS, rows)
    write_csv(base / "metrics_pixel.csv", PIXEL_COLS, pixel_rows("base", 0.0) + pixel_rows("rot12", -50.0))
    return base


def make_run(root: Path, flag: str, gain=lambda ds, k: 1.0 if k else 0.0, mode: str = "full", ok: bool = True,
             drop=None, keep=None, n_weights=None, pixel_shift: float = 0.5) -> Path:
    """A W1 output folder whose rows are V1's plus gain(dataset, k); drop = a (dataset, class, k, seed) row to omit;
    keep(row) = which rows to write (a smoke run's subset)."""
    run = root / f"run_{flag}"
    rows = [r for r in image_rows(flag, lambda ds, cls, k, seed: v1_value(ds, cls, k, seed) + gain(ds, k))
            if (drop is None or (r["dataset"], r["class"], r["k"], r["seed"]) != drop) and (keep is None or keep(r))]
    write_csv(run / "metrics_image.csv", IMAGE_COLS, rows)
    write_csv(run / "metrics_pixel.csv", PIXEL_COLS, pixel_rows(flag, pixel_shift))
    n = n_weights if n_weights is not None else len(an.feature_names(flag))
    train_log(run / "train_log.csv", flag, [0.1 * (i + 1) * (-1) ** i for i in range(n)])
    (run / "STATUS.json").write_text(json.dumps({"ok": ok, "mode": mode, "flag": flag, "phase": "done"}))
    return run


# ------------------------------------------------------------------ the rule on toy runs
def test_promoted_with_exact_gains(tmp_path):
    out = an.judge_flag(make_run(tmp_path, "rawhead"), "rawhead", make_base(tmp_path), False)
    for k in ("1", "2", "4"):
        assert out["by_k"][k]["four"]["gain"] == pytest.approx(1.0)
        assert out["by_k"][k]["four"]["ci95"] == pytest.approx((1.0, 1.0))  # every class gains 1: no spread
        for ds in CLASSES:
            assert out["by_k"][k]["datasets"][ds]["gain"] == pytest.approx(1.0)
    # MPDD k = 1: classes 88 + {0, 0.5} + 1 + {0, 0.25} -> V1 89.375, W1 90.375
    assert out["by_k"]["1"]["datasets"]["mpdd"]["v1"] == pytest.approx(89.375)
    assert out["by_k"]["1"]["datasets"]["mpdd"]["w1"] == pytest.approx(90.375)
    assert out["rule"] == {"complete": True, "rises_over_v1": {"1": True, "4": True},
                           "mpdd_above_best_reported": {"1": True, "4": True},
                           "k0_within_0.5": dict.fromkeys(CLASSES, True), "promoted": True}
    assert out["smoke"] is False
    assert out["stop_rule_k0_over_1.0"] == dict.fromkeys(CLASSES, False)


def test_four_dataset_mean_is_the_mean_of_dataset_means(tmp_path):
    gains = {"mpdd": 4.0, "visa": -1.0, "mvtec_ad": 0.5, "btad": 0.0}
    out = an.judge_flag(make_run(tmp_path, "rawhead", gain=lambda ds, k: gains[ds] if k else 0.0), "rawhead",
                        make_base(tmp_path), False)
    assert out["by_k"]["1"]["four"]["gain"] == pytest.approx(sum(gains.values()) / 4)
    v1_four = sum(out["by_k"]["4"]["datasets"][ds]["v1"] for ds in CLASSES) / 4
    assert out["by_k"]["4"]["four"]["v1"] == pytest.approx(v1_four)
    assert out["k1_k4_four_dataset_mean"]["w1"] == pytest.approx(
        (out["by_k"]["1"]["four"]["w1"] + out["by_k"]["4"]["four"]["w1"]) / 2)
    assert out["k1_k4_four_dataset_mean"]["w1_minus_probe"] == pytest.approx(
        out["k1_k4_four_dataset_mean"]["w1"] - 94.64)


def test_not_promoted_when_k4_falls(tmp_path):
    out = an.judge_flag(make_run(tmp_path, "rawhead", gain=lambda ds, k: {1: 1.0, 2: 1.0, 4: -0.1}.get(k, 0.0)),
                        "rawhead", make_base(tmp_path), False)
    assert out["rule"]["rises_over_v1"] == {"1": True, "4": False}
    assert out["rule"]["promoted"] is False


def test_zero_gain_is_not_a_rise(tmp_path):
    out = an.judge_flag(make_run(tmp_path, "rawhead", gain=lambda ds, k: 0.0), "rawhead", make_base(tmp_path), False)
    assert out["rule"]["rises_over_v1"] == {"1": False, "4": False}
    assert out["rule"]["promoted"] is False


def test_mpdd_bar_blocks_promotion_even_when_the_mean_rises(tmp_path):
    # MPDD k = 1 falls 5 (89.375 -> 84.375 < 84.6) while the others gain 3: the four-dataset mean still rises by 1
    out = an.judge_flag(make_run(tmp_path, "rawhead", gain=lambda ds, k: (-5.0 if ds == "mpdd" else 3.0) if k else 0),
                        "rawhead", make_base(tmp_path), False)
    assert out["by_k"]["1"]["four"]["gain"] == pytest.approx(1.0)
    assert out["by_k"]["1"]["datasets"]["mpdd"]["w1"] == pytest.approx(84.375)
    assert out["rule"]["mpdd_above_best_reported"]["1"] is False
    assert out["rule"]["promoted"] is False


@pytest.mark.parametrize(("shift", "within", "stop"), [(0.5, True, False), (-0.5, True, False), (0.6, False, False),
                                                        (-0.6, False, False), (1.2, False, True), (-1.01, False, True)])
def test_k0_tolerance_is_two_sided_and_allows_exactly_half_a_point(tmp_path, shift, within, stop):
    run = make_run(tmp_path, "rawhead", gain=lambda ds, k: (shift if ds == "visa" else 0.0) if k == 0 else 1.0)
    out = an.judge_flag(run, "rawhead", make_base(tmp_path), False)
    assert out["rule"]["k0_within_0.5"]["visa"] is within
    assert out["rule"]["k0_within_0.5"]["mpdd"] is True
    assert out["rule"]["promoted"] is within
    assert out["stop_rule_k0_over_1.0"]["visa"] is stop


def test_full_run_missing_a_row_is_refused(tmp_path):
    run = make_run(tmp_path, "rawhead", drop=("visa", "pcb1", 2, "43"))
    with pytest.raises(ValueError, match="missing"):
        an.judge_flag(run, "rawhead", make_base(tmp_path), False)


def test_unequal_draws_between_classes_are_refused():
    run = {("visa", "a", 1, "42"): 1.0, ("visa", "a", 1, "43"): 1.0, ("visa", "b", 1, "42"): 1.0}
    with pytest.raises(ValueError, match="different numbers of draws"):
        an.pair(run, dict(run), partial=True)


def test_pair_averages_only_the_draws_both_have():
    base = {("visa", "a", 1, "42"): 90.0, ("visa", "a", 1, "43"): 80.0, ("visa", "a", 0, ""): 70.0}
    run = {("visa", "a", 1, "42"): 91.0, ("visa", "a", 0, ""): 71.0}
    assert an.pair(run, base, partial=True) == {("visa", 1): {"a": (91.0, 90.0)}, ("visa", 0): {"a": (71.0, 70.0)}}
    with pytest.raises(ValueError):
        an.pair(run, base, partial=False)


def test_index_ignores_other_variants_and_ks_and_refuses_duplicates():
    rows = [{"dataset": "visa", "class": "a", "variant": "base", "k": "1", "seed": "42", "I-AUROC": "90"},
            {"dataset": "visa", "class": "a", "variant": "rot12", "k": "1", "seed": "42", "I-AUROC": "10"},
            {"dataset": "visa", "class": "a", "variant": "base", "k": "8", "seed": "42", "I-AUROC": "10"},
            {"dataset": "other", "class": "a", "variant": "base", "k": "1", "seed": "42", "I-AUROC": "10"},
            {"dataset": "visa", "class": "b", "k": "0", "seed": "", "I-AUROC": "80"}]  # no variant column = base
    assert an.index(rows, "base", "I-AUROC") == {("visa", "a", 1, "42"): 90.0, ("visa", "b", 0, ""): 80.0}
    with pytest.raises(ValueError, match="duplicate"):
        an.index(rows + rows[:1], "base", "I-AUROC")


def test_smoke_run_is_judged_on_what_it_has_and_never_promoted(tmp_path):
    def first_class_draw_42(r):  # what a smoke run scores: the first class of each dataset, draw 42
        return r["class"] == CLASSES[r["dataset"]][0] and r["seed"] in ("", "42")

    run = make_run(tmp_path, "rawrel", mode="smoke", keep=first_class_draw_42)
    with pytest.raises(ValueError, match="allow-smoke"):
        an.judge_flag(run, "rawrel", make_base(tmp_path), False)
    out = an.judge_flag(run, "rawrel", make_base(tmp_path), True)
    assert out["smoke"] is True
    assert set(out["per_class"]["visa"]) == {"candle"}  # judged on the class it has
    assert out["by_k"]["1"]["four"]["gain"] == pytest.approx(1.0)  # the gains are there...
    assert out["rule"]["promoted"] is False  # ...but a smoke run never decides
    assert "not a decision" in out["rule"]["note"]


def test_run_not_ok_or_of_another_flag_is_refused(tmp_path):
    base = make_base(tmp_path)
    with pytest.raises(ValueError, match="not ok"):
        an.judge_flag(make_run(tmp_path, "rawhead", ok=False), "rawhead", base, False)
    with pytest.raises(ValueError, match="STATUS flag"):
        an.judge_flag(make_run(tmp_path, "rawrel"), "rawhead", base, False)


def test_incomplete_run_cannot_be_promoted():
    by_k = {"1": {"datasets": {}, "four": {"gain": 1.0}}, "4": {"datasets": {}}}  # k = 4 lacks a dataset, no k = 0
    assert an.rule(by_k) == {"complete": False, "promoted": False}
    assert an.rank_value(by_k) is None


@pytest.mark.parametrize(("promoted", "values", "expected"), [
    ({"rawhead": True, "rawrel": True}, {"rawhead": 95.0, "rawrel": 95.5}, "rawrel"),
    ({"rawhead": True, "rawrel": False}, {"rawhead": 94.0, "rawrel": 99.0}, "rawhead"),
    ({"rawhead": False, "rawrel": False}, {"rawhead": 99.0, "rawrel": 99.0}, None),
    ({"rawhead": True, "rawrel": True}, {"rawhead": 95.0, "rawrel": 95.0}, "rawhead"),  # a tie: FLAGS order
])
def test_winner_is_the_higher_promoted_flag(promoted, values, expected):
    flags = {f: {"rule": {"promoted": promoted[f]}, "k1_k4_four_dataset_mean": {"w1": values[f]}} for f in promoted}
    assert an.winner(flags) == expected


def test_both_flags_end_to_end_through_main(tmp_path):
    base = make_base(tmp_path)
    head = make_run(tmp_path, "rawhead", gain=lambda ds, k: 1.0 if k else 0.0)
    rel = make_run(tmp_path, "rawrel", gain=lambda ds, k: 2.0 if k else 0.1)
    out_file = tmp_path / "decision.json"
    out = an.main(["--run", f"rawhead={head}", "--run", f"rawrel={rel}", "--base", str(base), "--out", str(out_file)])
    assert out["winner"] == "rawrel"
    assert json.loads(out_file.read_text())["winner"] == "rawrel"
    assert out["flags"]["rawrel"]["by_k"]["4"]["four"]["gain"] == pytest.approx(2.0)
    with pytest.raises(SystemExit):
        an.main(["--run", f"other={head}", "--base", str(base)])


def test_registry_id_follows_the_training_mode(tmp_path):
    base = make_base(tmp_path)
    head = make_run(tmp_path, "rawhead")
    assert an.main(["--run", f"rawhead={head}", "--base", str(base)])["registry"] == "EXP-V1d-rawhead"
    status = json.loads((head / "STATUS.json").read_text())
    (head / "STATUS.json").write_text(json.dumps({**status, "v1_weights": "/kaggle/input/x/v1_trainable.pt"}))
    assert an.main(["--run", f"rawhead={head}", "--base", str(base)])["registry"] == "EXP-V1e-w1b"
    rel = make_run(tmp_path, "rawrel")  # a W1 run next to a W1b run: refused
    with pytest.raises(SystemExit, match="different registry entries"):
        an.main(["--run", f"rawhead={head}", "--run", f"rawrel={rel}", "--base", str(base)])


def toy_signal_npz(path: Path, n_feats: int) -> None:
    """One class, 2 normal + 2 anomalous photos, settings k = 0 and k = 1 (2 draws): V1's logit ranks perfectly, the
    head's logit inverts the ranking, feature 0 ranks perfectly, feature 1 inverts it, the rest are ties."""
    import numpy as np

    labels = np.array([0, 0, 1, 1], dtype=np.uint8)
    sign = labels.astype(np.float32) * 2 - 1  # -1 normal, +1 anomalous
    settings = np.array(["0|", "1|42", "1|43"])
    parts = np.zeros((4, 3, 3), dtype=np.float32)
    feats = np.zeros((4, 3, n_feats), dtype=np.float32)
    for j in (1, 2):
        parts[:, j, 0], parts[:, j, 1], parts[:, j, 2] = sign, 0.1 * sign, -sign
        feats[:, j, 0], feats[:, j, 1] = 0.3 + 0.1 * sign, 0.3 - 0.1 * sign
    parts[:, 0, 0] = 5.0 * sign  # k = 0 is skipped: no residuals at k = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.array([f"/a/test/{t}/{i}.png" for i, t in enumerate(("good", "good", "x", "x"))]),
             labels=labels, settings=settings, prob=np.zeros((4, 3), dtype=np.float32), parts=parts, feats=feats)


def test_signal_auroc_separates_inputs_from_the_head(tmp_path):
    n = len(an.feature_names("rawhead"))
    toy_signal_npz(tmp_path / "w0" / "scores" / "mpdd__a.npz", n)
    out = an.signal_auroc(an.scores_by_class(tmp_path), "rawhead")
    assert list(out) == ["mpdd"] and list(out["mpdd"]) == ["1"]  # k = 0 skipped
    row = out["mpdd"]["1"]
    assert row["v1"] == pytest.approx(100.0) and row["head"] == pytest.approx(0.0)
    assert row["final_top1"] == pytest.approx(100.0) and row["final_max"] == pytest.approx(0.0)
    assert row["block12_top1"] == pytest.approx(50.0)  # all tied: chance
    with pytest.raises(ValueError, match="features"):  # a rawhead npz read as rawrel
        an.signal_auroc(an.scores_by_class(tmp_path), "rawrel")


def test_signal_auroc_skips_runs_without_features(tmp_path):
    import numpy as np

    path = tmp_path / "w0" / "scores" / "mpdd__a.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, labels=np.array([0, 1]), feat_settings=np.array(["base|1|42"]))
    assert an.signal_auroc(an.scores_by_class(tmp_path), "rawhead") == {}


# ------------------------------------------------------------------ pixel, brackets, head
def test_pixel_gains_and_missing_rows(tmp_path):
    out = an.judge_flag(make_run(tmp_path, "rawhead", pixel_shift=0.75), "rawhead", make_base(tmp_path), False)
    assert set(out["pixel"]) == {"0", "1", "4"}
    for k in out["pixel"]:
        for ds in CLASSES:
            for m in PIXEL_COLS[5:]:
                assert out["pixel"][k][ds][m]["gain"] == pytest.approx(0.75)
    rows = [r for r in pixel_rows("rawhead", 0.0) if not (r["class"] == "candle" and r["k"] == 4)]
    with pytest.raises(ValueError, match="missing"):
        an.pixel(rows, pixel_rows("base", 0.0), "rawhead", partial=False)


def test_brackets_are_reported_per_class(tmp_path):
    out = an.judge_flag(make_run(tmp_path, "rawhead"), "rawhead", make_base(tmp_path), False)
    assert set(out["brackets"]) == {"bracket_black", "bracket_brown"}
    assert out["brackets"]["bracket_brown"]["1"]["v1"] == pytest.approx((89.5 + 89.75) / 2)
    assert out["brackets"]["bracket_brown"]["1"]["gain"] == pytest.approx(1.0)


def test_head_report_names_weights_and_checks_losses(tmp_path):
    w = [0.5, -1.25, 0.0, 2.0, -0.1, 0.3]
    train_log(tmp_path / "a.csv", "rawhead", w)
    rep = an.head_report(tmp_path / "a.csv", "rawhead")
    assert rep["weights"] == dict(zip(an.feature_names("rawhead"), w, strict=True))
    assert rep["max_abs"] == 2.0
    assert rep["step"] == 1
    assert rep["all_losses_finite"] is True
    assert rep["v1_img_w"] == [0.001, 0.002]
    train_log(tmp_path / "b.csv", "rawhead", w, losses=(0.5, float("nan"), 0.4))
    assert an.head_report(tmp_path / "b.csv", "rawhead")["all_losses_finite"] is False
    with pytest.raises(ValueError, match="head weights"):
        an.head_report(tmp_path / "a.csv", "rawrel")  # 6 weights for 12 features


def test_feature_names_counts_and_unknown_flag():
    assert an.feature_names("rawhead") == ["final_top1", "final_max", "block12_top1", "block12_max", "block18_top1",
                                           "block18_max"]
    assert len(an.feature_names("rawrel")) == 12
    assert an.feature_names("rawrel")[:4] == ["final_top1", "final_max", "final_median", "final_mad"]
    with pytest.raises(ValueError):
        an.feature_names("raw")


@pytest.mark.skipif(not torch_available, reason="torch not installed")
@pytest.mark.parametrize("flag", ["rawhead", "rawrel"])
def test_feature_names_follow_head_stats_order(flag):
    import torch

    class FakeV1:  # V1's top-k mean: mean of the top ceil(frac * n) values
        @staticmethod
        def topk_mean_t(m, frac):
            return m.topk(max(1, math.ceil(frac * m.numel()))).values.mean()

    # three maps with disjoint value ranges, so each feature identifies its map and statistic
    maps = [torch.arange(200, dtype=torch.float32) / 1000 + 10 * i for i in range(3)]
    feats = an.w1.head_stats(FakeV1, maps, flag).tolist()
    expect = {"top1": lambda m: float(m.topk(2).values.mean()), "max": lambda m: float(m.max()),
              "median": lambda m: float(m.median()), "mad": lambda m: float((m - m.median()).abs().median())}
    index = {"final": 0, "block12": 1, "block18": 2}
    for name, value in zip(an.feature_names(flag), feats, strict=True):
        where, stat = name.split("_")
        assert value == pytest.approx(expect[stat](maps[index[where]]), abs=1e-5), name


# ------------------------------------------------------------------ npz reading, per-type AUROC
def _w1_npz(path: Path, logits: dict[str, list[float]], types: list[str]) -> None:
    np = pytest.importorskip("numpy")
    keys = list(logits)
    n = len(types)
    parts = np.zeros((n, len(keys), 3), dtype=np.float32)
    for j, key in enumerate(keys):  # split each logit over the three parts: their sum must be read back
        total = np.asarray(logits[key], dtype=np.float32)
        parts[:, j, 0], parts[:, j, 1], parts[:, j, 2] = total / 2, total / 4, total / 4
    ids = [f"/transistor/test/{t}/{i:03d}.png" for i, t in enumerate(types)]
    np.savez(path, ids=np.asarray(ids), labels=np.asarray([t != "good" for t in types], dtype=np.uint8),
             settings=np.asarray(keys), prob=np.zeros((n, len(keys)), np.float32), parts=parts,
             feats=np.zeros((n, len(keys), 6), np.float32))


def _pack_npz(path: Path, logits: dict[str, list[float]], types: list[str]) -> None:
    np = pytest.importorskip("numpy")
    keys = list(logits)
    n = len(types)
    feats = np.zeros((n, len(keys), 5), dtype=np.float32)
    for j, key in enumerate(keys):  # p_logit + extra = the logit; the z features must not be added
        total = np.asarray(logits[key], dtype=np.float32)
        feats[:, j, 0], feats[:, j, 1], feats[:, j, 2] = total - 1, 1.0, 100.0
    ids = [f"/transistor/test/{t}/{i:03d}.png" for i, t in enumerate(types)]
    np.savez(path, ids=np.asarray(ids), labels=np.asarray([t != "good" for t in types], dtype=np.uint8),
             settings=np.asarray(keys), scores=np.zeros((n, len(keys)), np.float32),
             feat_settings=np.asarray(keys), feat_names=np.asarray(["p_logit", "extra", "z_top1", "z_max", "z_top5"]),
             feats=feats)


TYPES = ["good", "good", "good", "good", "misplaced", "misplaced", "cut_lead", "cut_lead"]
UP = [0.0, 0.1, 0.2, 0.3, 1.0, 2.0, -1.0, -2.0]  # misplaced above every normal photo, cut_lead below
DOWN = [0.0, 0.1, 0.2, 0.3, -1.0, -2.0, 1.0, 2.0]


def test_load_logits_reads_both_layouts(tmp_path):
    np = pytest.importorskip("numpy")
    _w1_npz(tmp_path / "w.npz", {"0|": UP, "1|42": DOWN}, TYPES)
    _pack_npz(tmp_path / "p.npz", {"base|0|": UP, "base|1|42": DOWN, "rot12|1|42": UP, "base|8|42": UP}, TYPES)
    w, p = an.load_logits(tmp_path / "w.npz"), an.load_logits(tmp_path / "p.npz")
    assert set(w["logits"]) == {(0, ""), (1, "42")}
    assert set(p["logits"]) == {(0, ""), (1, "42")}  # rot12 is not V1; k = 8 is outside the rule
    np.testing.assert_allclose(w["logits"][(1, "42")], DOWN, rtol=1e-6)
    np.testing.assert_allclose(p["logits"][(0, "")], UP, rtol=1e-6)
    assert w["types"] == TYPES
    assert w["labels"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]


def test_type_auroc_is_exact_and_averages_draws(tmp_path):
    _w1_npz(tmp_path / "w.npz", {"1|42": UP, "1|43": DOWN}, TYPES)
    e = an.load_logits(tmp_path / "w.npz")
    assert an.type_auroc(e, "misplaced", 1) == pytest.approx(50.0)  # 100 at draw 42, 0 at draw 43
    assert an.type_auroc(e, "cut_lead", 1) == pytest.approx(50.0)
    assert an.type_auroc(e, "bent_lead", 1) is None  # no such photos
    assert an.type_auroc(e, "misplaced", 4) is None  # no such setting


def test_hard_types_use_only_the_draws_both_runs_have(tmp_path):
    (tmp_path / "w1/scores").mkdir(parents=True)
    (tmp_path / "p/w1/scores").mkdir(parents=True)
    _w1_npz(tmp_path / "w1/scores/mvtec_ad__transistor.npz", {"1|42": UP, "1|43": DOWN}, TYPES)
    _pack_npz(tmp_path / "p/w1/scores/mvtec_ad__transistor.npz", {"base|1|42": DOWN}, TYPES)
    out = an.hard_types(an.scores_by_class(tmp_path), an.scores_by_class(tmp_path / "p"))
    assert out == {"mvtec_ad/transistor/misplaced": {"1": {"w1": 100.0, "v1": 0.0, "gain": 100.0}}}


def test_reading_check_finds_a_wrong_csv(tmp_path):
    (tmp_path / "w0/scores").mkdir(parents=True)
    _w1_npz(tmp_path / "w0/scores/mvtec_ad__transistor.npz", {"0|": UP, "1|42": DOWN}, TYPES)
    npz = an.scores_by_class(tmp_path)
    right = {("mvtec_ad", "transistor", 0, ""): 50.0, ("mvtec_ad", "transistor", 1, "42"): 50.0}
    assert an.reading_check(npz, right) == {"checked": 2, "max_abs_diff": 0.0}
    wrong = {**right, ("mvtec_ad", "transistor", 1, "42"): 51.0}
    assert an.reading_check(npz, wrong)["max_abs_diff"] == pytest.approx(1.0)


def test_a_class_scored_by_both_gpus_is_refused(tmp_path):
    for w in ("w0", "w1"):
        (tmp_path / w / "scores").mkdir(parents=True)
        (tmp_path / w / "scores" / "visa__candle.npz").write_bytes(b"")
    with pytest.raises(ValueError, match="scored twice"):
        an.scores_by_class(tmp_path)


# ------------------------------------------------------------------ the constants are the registry's
def test_constants_match_the_registry_entry():
    text = REGISTRY.read_text()
    start = text.index("- id: EXP-V1d-rawhead")
    entry = text[start:text.index("\n- id:", start + 1)]
    assert "84.6 at k = 1, 87.2 at k = 4" in entry and an.MPDD_BEST == {1: 84.6, 4: 87.2}
    assert "k = 0 stays within 0.5 of V1 on every dataset" in entry and an.K0_TOL == 0.5
    assert "differ from V1 run v3's by more than 1.0" in entry and an.K0_STOP == 1.0
    assert "four-dataset mean 94.64" in entry and an.PROBE_REF == 94.64
    assert "at k = 1 and at k = 4" in entry and an.RULE_K == (1, 4)
    assert "transistor 'misplaced' and MPDD brackets per class" in entry


# ------------------------------------------------------------------ real files (skipped without outputs/)
# defectlens-bench: the score files (*.npz) live on Hugging Face; fetch them with tools/fetch_artifacts.py
@pytest.mark.skipif(not (PACK_RUN / "metrics_image.csv").exists() or not V1_RUN.exists()
                    or not any(PACK_RUN.rglob("*.npz")), reason="no pack outputs (or score files not fetched)")
def test_real_pack_base_rows_equal_v1_run_v3():
    pytest.importorskip("numpy")
    out = an.base_checks(PACK_RUN, V1_RUN)
    assert out["pack_vs_v1_run_v3"]["checked"] == 288  # every MPDD and VisA row of V1 run v3
    assert out["pack_vs_v1_run_v3"]["max_abs_diff"] == 0.0
    assert out["pack_npz_vs_csv"]["checked"] > 0
    assert out["pack_npz_vs_csv"]["max_abs_diff"] < 1e-9


@pytest.mark.skipif(not (SMOKE_V1 / "STATUS.json").exists() or not (PACK_RUN / "metrics_image.csv").exists()
                    or not any(SMOKE_V1.rglob("*.npz")), reason="no smoke outputs (or score files not fetched)")
def test_real_first_smoke_run_is_read_and_not_promoted():
    pytest.importorskip("numpy")
    out = an.judge_flag(SMOKE_V1, "rawrel", PACK_RUN, True)
    assert out["smoke"] is True and out["rule"]["promoted"] is False
    assert out["reading_check"]["checked"] > 0 and out["reading_check"]["max_abs_diff"] < 1e-9
    assert len(out["head"]["weights"]) == 12
    assert set(out["by_k"]["1"]["datasets"]) == set(CLASSES)
