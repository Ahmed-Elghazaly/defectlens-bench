"""ablation_table: the class-then-draw means, the add-on's formula and EXP-S1's rule for the weight, on toy runs."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ablation_table", ROOT / "benchmark/ablation_table.py")
tab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tab)
KEYS = ["0|", *(f"{k}|{s}" for k in tab.KS for s in tab.SEEDS)]
NAMES = ["block12_top1", "block18_top1"]


def toy(seed: int, signal: float, n: int = 40) -> dict:
    """One class: logits without information, block18_top1 = signal x label + noise."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    feats = rng.normal(size=(n, len(KEYS), 2)).astype(np.float32)
    feats[:, :, 1] += signal * y[:, None]
    return {"keys": np.array(KEYS), "parts": rng.normal(size=(n, len(KEYS), 2)).astype(np.float32), "feats": feats,
            "feat_names": np.array(NAMES), "labels": y.astype(np.uint8)}


def test_table_is_the_mean_over_classes_and_draws():
    run = {("mvtec", "a"): toy(0, 1.0), ("mvtec", "b"): toy(1, 1.0)}
    got = tab.table(run, "block18_top1", 2.0, ("mvtec",))
    want = []
    for z in run.values():
        for s in tab.SEEDS:
            j = KEYS.index(f"2|{s}")
            x = z["parts"][:, j].astype(np.float64).sum(1) + 2.0 * z["feats"][:, j, 1].astype(np.float64)
            want.append(100 * roc_auc_score(z["labels"], x))
    assert got[("mvtec", 2)] == pytest.approx(np.mean(want), abs=1e-9)
    assert set(got) == {("mvtec", k) for k in tab.KS}


def test_no_signal_means_the_plain_logit():
    run = {("visa", "a"): toy(2, 3.0)}
    assert tab.table(run, None, 0.0, ("visa",)) == tab.table(run, "block18_top1", 0.0, ("visa",))


def test_weight_rule_prefers_an_informative_signal_and_the_smallest_tie():
    strong = {("mvtec", "a"): toy(3, 50.0), ("visa", "a"): toy(4, 50.0)}
    lam = tab.choose_lam(strong, "block18_top1")
    best = max(np.mean(list(tab.table(strong, "block18_top1", v, tab.SELECT).values())) for v in tab.LAMS)
    ties = [v for v in tab.LAMS
            if np.mean(list(tab.table(strong, "block18_top1", v, tab.SELECT).values())) >= best - 1e-9]
    assert lam == min(ties)


def test_runner_and_table_use_the_same_add_on():
    text = (ROOT / "benchmark/kaggle/enhance/main.py").read_text()
    assert f'SIGNAL, LAM = "{tab.SIGNAL}", {tab.LAM}' in text


def rows_of(label: str, few: bool, value=lambda ds, k: 90.0) -> list[dict]:
    out = []
    for ds, n in tab.N_CLASSES.items():
        for c in range(n):
            for k, seed in [(0, 0), *((k, s) for k in tab.KS for s in tab.SEEDS if few)]:
                name = f"{label}-k0" if k == 0 else f"{label}-standard-draws"
                out.append({"variant": name, "shots": str(k), "seed": str(seed), "dataset": ds, "class": str(c),
                            **dict.fromkeys(tab.MAP_METRICS, "50"), "I-AUROC": str(value(ds, k))})
    return out


def test_map_rows_weigh_every_dataset_the_same():
    got = tab.map_rows(rows_of("V1x", True, lambda ds, k: 60.0 + k if ds == "ksdd2" else 90.0 + k), "x", "V1x")
    assert [r["metric"] for r in got] == list(tab.MAP_METRICS)
    assert float(got[0]["k0"]) == pytest.approx(85.0) and float(got[0]["k4"]) == pytest.approx(89.0)


def test_map_rows_of_a_model_without_a_compare_block_stop_at_k0():
    assert set(tab.map_rows(rows_of("AnomalyVFM", False), "vfm", "AnomalyVFM")[0]) == {"run", "metric", "k0"}


def test_map_rows_refuse_a_missing_class():
    with pytest.raises(RuntimeError, match="rows"):
        tab.map_rows(rows_of("V1x", True)[:-1], "x", "V1x")


def test_map_rows_count_the_classes_above_the_original():
    rows = rows_of("V1x", True, lambda ds, k: 90.0 + k)
    original = {(m, r["dataset"], r["class"]): 91.5 if m == "I-AUROC" else 50.0
                for r in rows for m in tab.MAP_METRICS}
    got = tab.map_rows(rows, "x", "V1x", original)
    assert [got[0][f"above_k{k}"] for k in (0, 1, 2, 4)] == [0, 0, 49, 49]
    assert got[1]["above_k4"] == 0  # equal is not above
