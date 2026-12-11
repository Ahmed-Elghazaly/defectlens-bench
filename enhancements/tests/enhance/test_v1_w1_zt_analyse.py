"""Tests of experiments/enhance/v1_goodphoto/w1/zt_analyse.py (EXP-V1j-zt-addon, TASK-67).

What is checked: V1's zt logit is read from the pack run as p_logit + extra for 'zt|k|' (other variants ignored); an
informative add-on signal is promoted over V1 zt alone and a decision file is written; mismatched photo ids stop the
analysis.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("v1j_zt", ROOT / "experiments/enhance/v1_goodphoto/w1/zt_analyse.py")
za = importlib.util.module_from_spec(_spec)
sys.modules["v1j_zt"] = za
_spec.loader.exec_module(za)
NAMES = [f"{lay}_{s}" for lay in ("final", "b12", "b18", "mid") for s in ("top1", "max")]


def make(tmp: Path, bad_ids: bool = False) -> tuple[Path, Path]:
    rng = np.random.default_rng(0)
    labels = np.array([0] * 20 + [1] * 20)
    n = len(labels)
    for ds in za.ex.DATASETS:
        for cls in ("a", "b", "c"):
            ids = np.array([f"/{cls}/test/{i}.png" for i in range(n)])
            fs = ["base|0|"] + [f"zt|{k}|" for k in za.KS]
            pf = np.zeros((n, len(fs), 5), dtype=np.float32)
            pf[:, :, 0] = rng.normal(0, 1, (n, len(fs))) + 0.2 * labels[:, None]
            pf[:, :, 1] = 0.05
            pf[:, 0, 0] = 100.0  # the k = 0 base row must never be read as zt
            (tmp / "pack" / "w0" / "scores").mkdir(parents=True, exist_ok=True)
            np.savez(tmp / "pack" / "w0" / "scores" / f"{ds}__{cls}.npz", ids=ids, labels=labels.astype(np.uint8),
                     settings=np.array(fs), scores=np.zeros((n, len(fs))), feat_settings=np.array(fs),
                     feat_names=np.array(["p_logit", "extra", "z_top1", "z_max", "z_top5"]), feats=pf)
            zf = rng.normal(0, 1, (n, 4, 8)).astype(np.float32)
            zf[:, :, NAMES.index("b12_top1")] = labels[:, None] * 3.0 + rng.normal(0, 0.3, (n, 4))
            (tmp / "zt" / "w1" / "scores").mkdir(parents=True, exist_ok=True)
            zids = ids.copy()
            if bad_ids and ds == "btad" and cls == "a":
                zids[3] = "/x.png"
            np.savez(tmp / "zt" / "w1" / "scores" / f"{ds}__{cls}.npz", ids=zids, labels=labels.astype(np.uint8),
                     settings=np.array([f"zt|{k}|" for k in za.KS]), feats=zf, feat_names=np.array(NAMES))
    return tmp / "zt", tmp / "pack"


def test_v1_zt_logit_is_p_logit_plus_extra(tmp_path):
    zt, pack = make(tmp_path)
    data, names = za.load(zt, pack)
    assert names == NAMES
    p = np.load(pack / "w0" / "scores" / "visa__b.npz")
    assert np.allclose(data[("visa", "b")]["v1"][:, 2], p["feats"][:, 3, 0].astype(np.float64) + 0.05)  # zt|4|


def test_an_informative_add_on_is_promoted(tmp_path):
    zt, pack = make(tmp_path)
    out = za.main(["--zt", str(zt), "--pack", str(pack), "--out", str(tmp_path / "d.json")])
    assert out["promoted"] is True and out["signals"]["b12_top1"]["lam_dev"] >= 1
    assert json.loads((tmp_path / "d.json").read_text())["k8_vs_reported_best"]["mpdd"]["reported"] == 79.0


def test_mismatched_ids_stop(tmp_path):
    zt, pack = make(tmp_path, bad_ids=True)
    with pytest.raises(ValueError, match="ids differ"):
        za.load(zt, pack)
