"""Tests for the cost runner (benchmark/kaggle/speed/main.py): the timed path gives the benchmark's scores (AnomalyVFM-
Ref on the enhancement tests' tiny model), the wrappers around SubspaceAD's functions and AdaptCLIP's engine time every
photo once per pass and restore what they replaced (stand-ins with the real call signatures), parameters are counted
once per tensor, and the notebooks carry the inputs their methods read."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_ablation_runner import _load, abl, tiny  # noqa: E402, F401  (tiny: the rehearsal fixture)

KAGGLE = ROOT / "benchmark" / "kaggle"
sp = _load(KAGGLE / "speed" / "main.py", "bench_speed_main")


def test_parameters_are_counted_once():
    a, b = torch.nn.Linear(10, 10), torch.nn.Linear(10, 10)
    both = torch.nn.Sequential(a, b)
    got = sp.n_params([both, a], [b, a.weight])
    assert got["params_m"] == pytest.approx(220e-6) and got["trained_m"] == pytest.approx(210e-6)


def test_ref_rows_time_the_benchmarks_own_scores(tiny, monkeypatch):  # noqa: F811
    monkeypatch.setattr(sp, "REPEATS", 2)
    monkeypatch.setattr(sp, "N_IMAGES", 12)
    refs = tiny["refs"][10]
    job = {"files": tiny["test"], "refs": {"1_10": refs[:1], "4_10": refs}}
    rows = sp.ref_rows(abl, job, tiny["trained"], Path("."), torch.device("cpu"), tiny["builder"], tiny["h"].SPEC)
    assert [r["k"] for r in rows] == [0, 1, 4] and all(len(r["total_s_all"]) == 24 for r in rows)
    raw, _ = tiny["score"]("ref-rot1", tiny["trained"], views=(0, 90, 180, 270))
    enh = sys.modules["abl_enh"]
    keys, last = [str(k) for k in raw["keys"]], [str(n) for n in raw["feat_names"]].index("block3_top1")
    for r in rows:
        col = keys.index(f"{r['k']}|10" if r["k"] else "0|")
        want = raw["parts"][:, col, :2].sum(1) + (enh.LAM * raw["feats"][:, col, last] if r["k"] else 0)
        assert np.allclose(r["scores"], want, atol=5e-3)
    assert rows[2]["memory_mb"] == pytest.approx(4 * rows[1]["memory_mb"]) and rows[1]["refs_s"] > 0
    assert rows[0]["params_m"] > rows[0]["trained_m"] > 0


def test_subspacead_rows_use_its_functions(monkeypatch):
    monkeypatch.setattr(sp, "REPEATS", 2)
    monkeypatch.setattr(sp, "WARMUP", 1)
    views = []
    model = torch.nn.Linear(2, 2)
    model.config = SimpleNamespace(hidden_size=2)

    def load_view(p, size, angle=None):
        views.append((str(p), angle))
        return np.zeros((3, size, size), np.uint8)

    S = {"CFG": {"IMG_SIZE": 8, "N_AUG": 30, "BATCH": 4, "TAU": 0.99}, "get_model": lambda d: model, "grid": lambda: 2,
         "load_view": load_view, "rotation_angles": lambda key, n: [None, *range(n)],
         "extract": lambda m, x, d: torch.ones(x.shape[0], 4, 2),
         "fit_pca": lambda a, b, n, tau, d: (torch.zeros(2), torch.zeros(2, 1), n),
         "score_batch": lambda f, mus, cs: torch.ones(f.shape[0], 1, 4),
         "postprocess": lambda maps, d, size: (maps.reshape(len(maps), -1).mean(1), None)}
    job = {"files": ["a", "b", "c"], "refs": {"1_10": ["r0"], "4_10": ["r0", "r1", "r2", "r3"]},
           "ref_keys": {f"r{i}": "k" for i in range(4)}}
    rows = sp.subspacead_rows(None, job, None, torch.device("cpu"), S)
    assert [r["scores"] for r in rows] == [[1.0, 1.0, 1.0]] * 2 and [len(r["total_s_all"]) for r in rows] == [6, 6]
    assert sum(v[0].startswith("r") for v in views) == 31 * (1 + 1 + 4)  # warm-up, k = 1, k = 4


def test_adaptclip_rows_stop_after_the_class_and_restore_the_engine(monkeypatch, tmp_path):
    monkeypatch.setattr(sp, "N_IMAGES", 7)
    photos = [{"img": torch.zeros(3, 4, 4), "cls_name": ["bottle"]} for _ in range(7)]
    photos += [{"img": torch.zeros(3, 4, 4), "cls_name": ["cable"]}]
    mods = [torch.nn.Linear(2, 2) for _ in range(4)]
    calls = []

    def score_batch(items, model, va, ta, pq, settings):
        calls.append(items["cls_name"][0])
        return None, None, [(torch.zeros(1, 4, 4), torch.tensor([0.25 * settings[0][0]]))]

    def build(model, loader, device, obj_list, *rest):
        return {c: torch.zeros(1, 5) for c in obj_list}, {c: [torch.zeros(5), torch.zeros(5)] for c in obj_list}

    me = SimpleNamespace(score_batch=score_batch, load_upstream=lambda p: SimpleNamespace(build_prompt_memory=build))

    def run(upstream, dataset, data_path, ckpt, runs, save_root, official, full):
        up = me.load_upstream(upstream)
        assert dataset == "mvtec" and not save_root.exists()
        save_root.mkdir(parents=True)
        if runs[0][0]:
            up.build_prompt_memory(None, None, "cpu", ["bottle", "cable"])
        for p in photos:
            me.score_batch(p, *mods, runs)

    me.run = run
    monkeypatch.setitem(sys.modules, "dataset", SimpleNamespace(Dataset=lambda **kw: photos))
    monkeypatch.setitem(sys.modules, "tools", SimpleNamespace(get_transform=lambda image_size: (None, None)))
    protocol = SimpleNamespace(BATCH_SIZE=8, IMAGE_SIZE=518)
    rows = sp.adaptclip_rows(me, protocol, Path("u"), Path("d"), Path("c"), tmp_path)
    assert protocol.BATCH_SIZE == 1 and me.score_batch is score_batch and "cable" not in calls
    assert [r["scores"] for r in rows] == [[0.0] * 7, [0.25] * 7, [1.0] * 7]
    assert all(len(r["total_s_all"]) == 3 * (7 - sp.WARMUP) == len(r["load_s_all"]) for r in rows)
    assert "refs_s" not in rows[0] and rows[1]["memory_mb"] == pytest.approx(15 * 4 / 1e6)
    assert rows[0]["params_m"] == pytest.approx(24e-6) and rows[0]["trained_m"] == pytest.approx(18e-6)


def test_mrad_rows_add_forward_and_head_and_skip_the_warm_up(monkeypatch, tmp_path):
    monkeypatch.setattr(sp, "N_IMAGES", 4)
    flags = []

    class Photos:
        def __getitem__(self, i):
            return i

    class Evaluator:
        def submit_category(self):
            return "own"

    def head_fn(**kw):
        flags.append(kw["compute_f64_diagnostic"])
        return {"fused_score": {"mrad-tf": 0.0, "mrad-ft": 1.0, "mrad-clip": 2.0}[kw["head"]]}

    clip, extra = torch.nn.Linear(3, 3), torch.nn.Linear(2, 2)
    ev = SimpleNamespace(encode_shared_backbone_features=lambda m, x: x, forward_head_from_shared=head_fn)
    lib = SimpleNamespace(load=lambda name: (clip, None))
    pro = SimpleNamespace(BoundedAsyncCategoryEvaluator=Evaluator)
    base = SimpleNamespace(NormalizedAnomalyDatasetV2=Photos)
    for name, mod in {"AnomalyCLIP_lib": lib, "src_v2": SimpleNamespace(async_pro=pro, eval_all_heads=ev),
                      "src_v2.datasets": SimpleNamespace(base=base), "src_v2.datasets.base": base}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    own, wrapped = Evaluator.submit_category, []

    def worker(gpu, jobs, code, data, masks):
        wrapped.append(Evaluator.submit_category is own)
        Evaluator.submit_category = lambda self: "wrapped"
        m, _ = lib.load("x")
        bank = {b: torch.zeros(4) for b in ("cache_keys", "cache_values", "cache_keys_patch", "cache_values_patch")}
        photos = Photos()
        for i in range(4):
            x = ev.encode_shared_backbone_features(m, photos[i])
            for h in ("mrad-tf", "mrad-ft", "mrad-clip"):
                ev.forward_head_from_shared(head=h, shared=x, compute_f64_diagnostic=True, **bank,
                                            head_modules=None if h == "mrad-tf" else {"proj": extra})

    rows = sp.mrad_rows(SimpleNamespace(worker=worker, MRAD_ROOT=tmp_path), *[tmp_path] * 4)
    assert wrapped == [True] * (sp.REPEATS + 1) and not any(flags)
    assert [r["scores"] for r in rows] == [[1.0] * 4, [2.0] * 4] and len(rows[0]["total_s_all"]) == 4 * sp.REPEATS
    assert rows[0]["params_m"] == pytest.approx(18e-6) and rows[0]["trained_m"] == pytest.approx(6e-6)


def test_notebooks_carry_the_inputs_of_their_methods():
    d = json.loads((KAGGLE / "speed/methods4/kernel-metadata.json").read_text())
    src = set(d["kernel_sources"] + d["dataset_sources"])
    mrad = json.loads((KAGGLE / "mrad/kernel-metadata.json").read_text())
    assert set(mrad["kernel_sources"] + mrad["dataset_sources"]) <= src
    assert {"nanonanite/anomalyvfm-repro-weights", "nanonanite/defectlens-v1-goodphoto"} <= src
    d = json.loads((KAGGLE / "speed/adaptclip/kernel-metadata.json").read_text())
    assert not any("anomalyvfm" in s for s in d["kernel_sources"] + d["dataset_sources"])
