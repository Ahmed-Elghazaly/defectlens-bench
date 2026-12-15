"""Tests of benchmark/bootstrap_pixel_run.py (pairing pixel-AUROC draws) and kaggle/pixel_draws (finding files)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmark")]
import bootstrap_pixel_run as bp  # noqa: E402
import make_results as mr  # noqa: E402


def rows_for(values: dict[tuple[str, str], list[float]]) -> list[dict]:
    """Zero-shot BTAD rows (3 classes) of (source, variant) -> P-AUROC per class."""
    out = []
    for (src, var), vals in values.items():
        for cls, v in zip(("01", "02", "03"), vals, strict=True):
            out.append({**{m: "" for m in mr.METRICS}, "source": src, "variant": var, "dataset": "btad",
                        "class": cls, "shots": "0", "seed": "0" if src != "adaptclip" else "10",
                        "testset": "canonical", "P-AUROC": str(v), "I-AUROC": "90"})
    return out


def draws_for(rows, shift=0.0, spread=0.1, seed=0):
    rng = np.random.default_rng(seed)
    return {bp.key(r): {"point": float(r["P-AUROC"]) + shift,
                        "draws": float(r["P-AUROC"]) + spread * rng.normal(size=1000)} for r in rows}


A = ("adaptclip", "retrain-b2-seed10-aux-mvtec")
V = ("anomalyvfm", "released-radio")


def test_pair_uses_exact_values_and_paired_draws():
    rows = rows_for({A: [95.0, 96.0, 97.0], V: [90.0, 91.0, 92.0]})
    out, off = bp.pair(rows, draws_for(rows))
    (r,) = [x for x in out if x["dataset"] == "btad"]
    assert off == [] and r["note"] == "" and r["classes"] == 3
    assert abs(r["diff"] - 5.0) < 1e-9 and r["lo"] > 0 and r["significant"]


def test_a_binned_point_off_its_row_is_refused():
    rows = rows_for({A: [95.0, 96.0, 97.0], V: [90.0, 91.0, 92.0]})
    d = draws_for(rows)
    d[bp.key(rows[0])]["point"] += 0.5
    out, off = bp.pair(rows, d)
    assert len(off) == 1 and out[0]["note"].startswith("pixel draws missing or off")


def test_missing_draws_skip_the_pair():
    rows = rows_for({A: [95.0, 96.0, 97.0], V: [90.0, 91.0, 92.0]})
    d = draws_for(rows)
    del d[bp.key(rows[-1])]
    out, _ = bp.pair(rows, d)
    assert out[0]["note"] and "diff" not in out[0]


def test_addon_rows_use_v1s_maps():
    assert bp.maps_key("enhancements|V1+addon-transductive-k8|btad|01|0|0") == \
        "enhancements|V1-transductive-k8|btad|01|0|0"
    assert bp.maps_key("mrad|stage1-models-ft-rerun|btad|01|0|0") == "mrad|stage1-models-ft-rerun|btad|01|0|0"


def test_kaggle_job_finds_a_file_under_a_new_mount(tmp_path):
    spec = importlib.util.spec_from_file_location("pixel_kernel", ROOT / "benchmark/kaggle/pixel_draws/main.py")
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    old = "/kaggle/input/notebooks/nanonanite/defectlens-bench-mrad/maps/x/a.npz"
    new = tmp_path / "defectlens-bench-mrad"
    got = k.resolve(old, {"defectlens-bench-mrad": new})
    assert got[0] == Path(old) and new / "maps" / "x" / "a.npz" in got
