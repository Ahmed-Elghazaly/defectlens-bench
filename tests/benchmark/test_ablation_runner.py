"""Tests for the ablation and training-seed runner (benchmark/kaggle/ablation/main.py; registry EXP-A1, A2, A3).

What is checked: every arm changes only what it names (names, values in V1's module, order of the training photos); a
CPU rehearsal with the enhancement tests' tiny model runs the arms' training and scoring: AnomalyVFM's own checkpoint
layout gives V1 at its zero start (no effect of the references on score or map), one view instead of four changes the
features and not k = 0, the raw distance reaches the compare block, the calibration without augmented copies gives the
same leave-one-out means; class_rows gives a silent arm its k = 0 maps for the add-on rows; the launchers name known
arms and cover each one once; the notebooks' sources hold what their arms read.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
ROOT = Path(__file__).resolve().parents[2]
ABL = ROOT / "benchmark" / "kaggle" / "ablation"
ENH_TESTS = ROOT / "enhancements" / "tests" / "enhance"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


abl = _load(ABL / "main.py", "bench_ablation_main")


def _v1(name: str):
    _, w1_path, v1_path = abl.files()
    return _load(w1_path, f"{name}_w1").load_v1(v1_path, f"{name}_v1")


# ------------------------------------------------------------------ names and changes
def test_every_arm_has_its_own_row_names():
    names = [v for a in abl.ARMS.values() for v in abl.variants(a["label"]).values()]
    assert len(set(names)) == len(names) and not any(n.startswith(("V1-", "V1+")) for n in names)
    assert abl.variants("AnomalyVFM")["addon"] == "AnomalyVFM+addon-standard-draws"
    assert abl.variants("V1s13")["k0"] == "V1s13-k0"


def test_patches_change_only_what_the_arm_names():
    plain = _v1("abl_t0")
    s = torch.rand(1, 50)
    names = [f"train/bad/{i:05d}.png" for i in range(400)]
    for name, arm in abl.ARMS.items():
        v1 = _v1("abl_t1")
        abl.patch_v1(v1, arm)
        train = arm.get("train", {})
        assert (train.get("seed", 12), train.get("ref_drop", 0.3)) == (v1.SEED, v1.REF_DROP)
        assert torch.equal(v1.robust_z(s), s if arm.get("raw_distance") else plain.robust_z(s)), name
        has = [v1.ref_plan(n)[0] for n in names]
        base = [plain.ref_plan(n)[0] for n in names]
        if name == "ref-nodrop":
            assert all(has)
            assert v1.ref_plan(names[0])[1].random() == plain.ref_plan(names[0])[1].random()  # same augmentation
        elif "seed" in arm.get("train", {}):
            assert has != base and 0.6 < np.mean(has) < 0.8
        else:
            assert has == base


def test_sample_order_is_a_reproducible_permutation_for_seeds_only():
    names = [str(i) for i in range(100)]
    for name, arm in abl.ARMS.items():
        got = abl.sample_order(names, arm)
        assert sorted(got) == sorted(names) and got == abl.sample_order(names, arm)
        assert (got != names) == ("seed" in arm.get("train", {})), name
    assert abl.sample_order(names, abl.ARMS["ref-s13"]) != abl.sample_order(names, abl.ARMS["ref-s14"])


def test_first_loss_is_v1s_recorded_one():
    log = ROOT / "enhancements" / "outputs" / "enhance" / "v1" / "full-v3" / "v1" / "train_log.csv"
    assert float(log.read_text().splitlines()[1].split(",")[1]) == abl.V1_FIRST_LOSS


# ------------------------------------------------------------------ rehearsal with the tiny model
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    tpr = _load(ENH_TESTS / "test_v1_probe.py", "abl_probe_tests")
    h, make = tpr._tiny()
    if not h.UPSTREAM.exists():
        pytest.skip("AnomalyVFM upstream tree is not on this machine")
    tmp = tmp_path_factory.mktemp("abl")
    rng = np.random.default_rng(3)
    from PIL import Image

    def photo(path: Path, defect: bool) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(h._photo(rng, defect)[0]).save(path)
        return str(path)

    test = [photo(tmp / "test" / f"{i:03d}.png", i >= 6) for i in range(12)]
    refs = {s: [photo(tmp / "train" / f"{s}_{i}.png", False) for i in range(4)] for s in (10, 20)}

    def builder(spec):  # the stand-in has 4 blocks
        sys.modules["abl_w1"].TAP_BLOCKS = (1, 2)
        parts = make(spec)
        v1 = sys.modules["abl_v1"]  # the arm's own (patched) module builds the compare block
        return (*parts[:3], v1.make_compare_block(spec["feat"], spec["hidden"]), parts[4])

    model, decoder, predictor, compare, _ = make(h.SPEC)
    official = tmp / "model.pkl"
    torch.save({"model_state_dict": model.state_dict(), "decoder_state_dict": decoder.state_dict(),
                "predictor_state_dict": predictor.state_dict()}, official)
    trained = tpr._weights(h, make, tmp / "v1_trainable.pt") or tmp / "v1_trainable.pt"

    def score(name, weights, **kw):
        arm = abl.ARMS[name]
        enh, w1, v1, spec, parts = abl.build(name, weights, Path("."), torch.device("cpu"), builder, h.SPEC)
        enh.SIGNAL = "block2_top1"  # the stand-in's first tapped block (features are named after the taps)
        w1.CAL_AUGS = kw.pop("augs", w1.CAL_AUGS)
        w1.RIGHT = kw.pop("views", w1.RIGHT)
        raw = enh.v1_class(w1, v1, parts, test, refs, spec, torch.device("cpu"), seeds=(10, 20), chunk=8, zt=False,
                           pixel_ks=(0,) if arm.get("silent") else None)
        return raw, (w1, v1, parts, spec)

    return {"h": h, "tmp": tmp, "score": score, "official": official, "trained": trained, "test": test, "refs": refs,
            "builder": builder}


def test_silent_arm_is_anomalyvfm_plus_features(tiny):
    raw, _ = tiny["score"]("vfm", tiny["official"])
    assert list(raw["keys"])[:3] == ["0|", "1|10", "2|10"] and raw["keys"].size == 7
    assert np.all(raw["parts"][:, :, 1:] == 0) and np.all(raw["parts"][:, :, 0] == raw["parts"][:, :1, 0])
    assert list(raw["map_keys"]) == ["0|"] and raw["maps"].shape[:2] == (1, 12)
    assert np.all(raw["feats"][:, 0] == 0) and np.all(raw["feats"][:, 1:] > 0)
    assert raw["mu_all"].shape == (4, 6) and np.allclose(raw["mu_all"][:, 2], raw["mu"])
    assert "zt_parts" not in raw


def test_one_view_changes_references_only_and_never_lowers_a_residual(tiny):
    one, _ = tiny["score"]("ref-rot1", tiny["trained"])
    four, _ = tiny["score"]("ref-rot1", tiny["trained"], views=(0, 90, 180, 270))
    assert np.array_equal(one["parts"][:, 0], four["parts"][:, 0])
    assert np.all(one["feats"] >= four["feats"] - 1e-5) and (one["feats"] > four["feats"] + 1e-6).any()
    assert not np.array_equal(one["parts"][:, 1:, 1], four["parts"][:, 1:, 1])


def test_leave_one_out_means_do_not_depend_on_the_augmented_copies(tiny):
    a, _ = tiny["score"]("ref-rot1", tiny["trained"], views=(0, 90, 180, 270), augs=0)
    b, _ = tiny["score"]("ref-rot1", tiny["trained"], views=(0, 90, 180, 270), augs=2)
    assert np.array_equal(a["mu"], b["mu"]) and np.array_equal(a["mu_all"], b["mu_all"])


def test_raw_distance_reaches_the_compare_block(tiny):
    raw, _ = tiny["score"]("ref-nomad", tiny["trained"])
    z, _ = tiny["score"]("ref-nodrop", tiny["trained"])  # the same weights with V1's z-score
    assert np.array_equal(raw["parts"][:, 0], z["parts"][:, 0]) and np.array_equal(raw["feats"], z["feats"])
    assert not np.allclose(raw["parts"][:, 1:, 1], z["parts"][:, 1:, 1])
    assert not np.allclose(raw["maps"][1:], z["maps"][1:]) and np.array_equal(raw["maps"][0], z["maps"][0])


def test_trace_gives_the_maps_behind_the_features(tiny):
    raw, (w1, v1, parts, spec) = tiny["score"]("ref-rot1", tiny["trained"], views=(0, 90, 180, 270))
    tr = abl.trace_class(w1, v1, parts, tiny["test"], tiny["refs"][10][:1], spec, torch.device("cpu"))
    g = spec["grid"]
    assert tr["s"].shape == (12, g, g) and tr["best"].max() < 4 * g * g
    col, names = list(raw["keys"]).index("1|10"), list(raw["feat_names"])
    assert np.allclose(tr["s"].reshape(12, -1).max(1), raw["feats"][:, col, names.index("final_max")], atol=1e-5)
    assert np.allclose(tr["r12"].reshape(12, -1).max(1), raw["feats"][:, col, names.index("block2_max")], atol=1e-3)
    z = v1.robust_z(torch.from_numpy(tr["s"].reshape(12, -1))).numpy()
    assert np.allclose(tr["z"].reshape(12, -1), z, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("name", ["ref-nomad", "ref-nodrop", "ref-s13"])
def test_training_rehearsal_of_each_change(tiny, tmp_path, name):
    h = tiny["h"]
    v1 = _load(abl.files()[1], "abl_w1").load_v1(abl.files()[2], "abl_v1")
    abl.patch_v1(v1, abl.ARMS[name])
    args = h._train_args(tmp_path, tmp_path / "out")
    samples = Path(args.samples)
    samples.write_text("\n".join(abl.sample_order(samples.read_text().split(), abl.ARMS[name])))
    assert v1.train_worker(args, builder=tiny["builder"])["steps"] == 2
    state = torch.load(tmp_path / "out" / "v1_trainable.pt")
    assert state["compare"]["w2.weight"].abs().sum() > 0
    raw, _ = tiny["score"](name, tmp_path / "out" / "v1_trainable.pt")
    assert np.isfinite(raw["parts"]).all() and raw["maps"].shape[0] == 7


# ------------------------------------------------------------------ rows
def test_silent_arm_rows_carry_the_k0_maps(tmp_path):
    from sklearn.metrics import roc_auc_score

    from defectlens_bench.eval.metrics import PIXEL_METRICS

    runner_tests = _load(ROOT / "tests" / "benchmark" / "test_kaggle_runners.py", "abl_runner_tests")
    enh = _load(abl.files()[0], "abl_enh_rows")
    raw = {k: v for k, v in runner_tests._raw_class(np.random.default_rng(1)).items() if not k.startswith("zt_")}
    raw.update(map_keys=np.array(["0|"]), maps=raw["maps"][:1])
    raw["parts"][:, :, 1:] = 0
    raw["parts"][:, 1:, 0] = raw["parts"][:, :1, 0]
    job = {"loader": "btad", "cls": "01", "ds": "btad", "c": "01", "ids": [str(i) for i in raw["ids"]],
           "labels": [int(x) for x in raw["labels"]]}
    enh.VARIANTS = abl.variants("AnomalyVFM")
    rows, slim = enh.class_rows(raw, job, None, None, tmp_path, keep_seed=10)
    assert [r["variant"] for r in rows] == ["AnomalyVFM-k0"] + ["AnomalyVFM+addon-standard-draws"] * 2
    for r in rows[1:]:
        assert all(r[m] == rows[0][m] or (r[m] != r[m] and rows[0][m] != rows[0][m]) for m in PIXEL_METRICS)
    fused = raw["parts"][:, 1, 0].astype(np.float64)
    fused += enh.LAM * raw["feats"][:, 1, list(raw["feat_names"]).index(enh.SIGNAL)].astype(np.float64)
    assert abs(rows[1]["I-AUROC"] - 100 * roc_auc_score(raw["labels"], fused)) < 1e-9
    assert list(slim["maps_keys"]) == ["0|"] and slim["maps"].shape[0] == 1 and "zt_maps" not in slim


# ------------------------------------------------------------------ notebooks
def _launchers():
    return sorted(p for p in ABL.glob("*/main.py"))


def _settings(path: Path) -> dict:
    ns: dict = {}
    text = path.read_text()
    exec(compile(text[text.index("SETTINGS = "):text.index("\ncode = ")], str(path), "exec"), ns)  # noqa: S102
    return ns["SETTINGS"]


def test_launchers_cover_every_arm_once():
    runs = [a for p in _launchers() if p.parent.name != "smoke" for a in _settings(p)["RUN"]]
    assert sorted(runs) == sorted(abl.ARMS)
    for p in _launchers():
        s = _settings(p)
        assert set(s) <= {"RUN", "SMOKE", "TRACE"} and set(s["RUN"]) <= set(abl.ARMS)
        assert s.get("SMOKE", False) == (p.parent.name == "smoke")


def test_notebook_sources_hold_what_the_arms_read():
    for p in _launchers():
        arms = [abl.ARMS[a] for a in _settings(p)["RUN"]]
        for meta in p.parent.rglob("kernel-metadata.json"):
            d = json.loads(meta.read_text())
            src = {s.split("/")[1] for s in d["kernel_sources"] + d["dataset_sources"]}
            assert {"anomalyvfm-repro-code", "defectlens-bench-eval-code", "defectlens-bench-canonical-masks",
                    "anomalyvfm-repro-weights", "anomalyvfm-repro-evalsets", "adaptclip-repro-data"} <= src
            assert d["enable_gpu"] == "true" and d["is_private"] == "true" and d["machine_shape"] == "NvidiaTeslaT4"
            if any(a.get("weights") == "code" for a in arms):
                assert "anomalyvfm-repro-gpu2" in src
            if any("train" in a for a in arms):
                assert {"anomalyvfm-repro-sample", "defectlens-v1-twins"} <= src
            if any(a.get("weights") == "v1" for a in arms) or _settings(p).get("TRACE"):
                assert "defectlens-v1-goodphoto" in src


def test_bundle_carries_the_runner():
    assert '"enhance", "subspacead", "mrad", "ablation"' in (ROOT / "benchmark/kaggle/make_code_bundle.py").read_text()
