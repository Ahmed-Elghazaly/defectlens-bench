"""The training-seed table: the seeds' own values, SD over training seeds only, and the all-seeds-above rule."""

import importlib.util
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def st():
    spec = importlib.util.spec_from_file_location("seed_table_test", ROOT / "benchmark/seed_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cell(v):
    return {**{m: v for m in ("I-AUROC", "I-AP", "P-AUROC", "P-AP", "AUPRO@30")}, "_canonical": True}


def world(st, ours, other):
    """Every row the table reads: ours = value per training seed, the draws at -1, 0, +1 around it; other = one value
    for every other method."""
    sm = {}
    for ds in st.CORE:
        for (name, _), v in zip(st.TRAINING.values(), ours, strict=True):
            sm[("enhancements", f"{name}-k0", ds, 0, "0")] = cell(v)
            for end in ("-transductive-k8", "+addon-transductive-k8"):
                sm[("enhancements", name + end, ds, 0, "0")] = cell(v)
            for k in st.mr.SHOTS:
                for d, s in zip((-1, 0, 1), st.mr.STANDARD_SEEDS, strict=True):
                    for end in ("-standard-draws", "+addon-standard-draws"):
                        sm[("enhancements", name + end, ds, k, s)] = cell(v + d)
        for _, source, choosers in (*st.mr.ZERO_SHOT, *st.mr.TRANSDUCTIVE):
            if source != "enhancements":
                sm[(source, choosers[0](ds), ds, 0, "0")] = cell(other)
        for _, source, choosers in st.mr.FEW_SHOT:
            if source != "enhancements":
                for k in st.mr.SHOTS:
                    for s in st.mr.STANDARD_SEEDS:
                        sm[(source, choosers[0](ds), ds, k, s)] = cell(other)
    return sm


def test_sd_is_over_training_seeds_not_draws(st):
    rows = st.build(world(st, (90.0, 91.0, 92.0), 80.0))
    assert {(r["mean"], r["sd"]) for r in rows} == {("91.0000", "1.0000")}
    assert all(r["stable"] is True and r["above"] == 3 for r in rows)


def test_a_lead_needs_all_three_seeds(st):
    rows = st.build(world(st, (90.0, 91.0, 92.0), 90.5))
    assert all(r["stable"] is False and r["above"] == 2 for r in rows)
    tie = st.build(world(st, (90.0, 91.0, 92.0), 90.0))  # equal is not above
    assert all(r["stable"] is False and r["above"] == 2 for r in tie)


def test_every_regime_model_and_set_is_there(st):
    rows = st.build(world(st, (90.0, 91.0, 92.0), 80.0))
    assert len(rows) == 4 * 7 * (5 + 2 * 3 * 2 + 2)  # metrics x (six sets + mean) x (model, other method) pairs


def test_a_missing_seed_stops_and_a_missing_rival_is_empty(st):
    sm = world(st, (90.0, 91.0, 92.0), 80.0)
    ds = st.CORE[0]
    del sm[("enhancements", "V1s14-k0", ds, 0, "0")]
    with pytest.raises(RuntimeError, match="missing"):
        st.build(sm)
    sm = world(st, (90.0, 91.0, 92.0), 80.0)
    sm = {k: v for k, v in sm.items() if not (k[0] == "subspacead" and k[2] == ds and k[3] == 0)}
    rows = [r for r in st.build(sm) if r["regime"] == "transductive" and r["dataset"] in (ds, "core")]
    assert rows and all(r["other_value"] == r["stable"] == "" for r in rows)
    assert math.isnan(st.core_mean([1.0, math.nan]))
