"""Tests for experiments/enhance/t0b_gated/main.py (T0b, registry EXP-T0b-gated).

The reused T0 code must stay byte-identical (source compared); the new parts (MVTec AD / BTAD data handling, the
bootstrapped normality, the label-free gates and fusions) get exact toy tests; a CPU rehearsal runs the whole
pipeline on synthetic photos in both layouts (MVTec good/, BTAD ok/ko) with a tiny random DINOv2-with-registers.
Run: uv run --no-project --python 3.12 --with pytest --with torch --with torchvision --with transformers
     --with opencv-python-headless --with scikit-learn --with scipy --with pandas pytest tests/enhance -q
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("cv2")
pytest.importorskip("sklearn")
pd = pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[2]
FULLMETRICS = Path(__file__).resolve().parents[3] / "methods/anomalyvfm/src/anomalyvfm_repro/fullmetrics.py"
ADAPTCLIP = Path(__file__).resolve().parents[3] / "methods/adaptclip/outputs"


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look the module up while the class is built
    spec.loader.exec_module(mod)
    return mod


tb = _load("experiments/enhance/t0b_gated/main.py", "t0b_main")
t0 = _load("experiments/enhance/t0_fusion/main.py", "t0_main_for_t0b")
REUSED = ("sha256_of", "stable_seed", "load_module", "topk_mean", "logit", "zero_shot_feature", "kill_rule", "Status",
          "single", "extract_tar", "image_files", "pick_references", "make_views", "load_backbone", "extract",
          "extract_paths", "fit_pca", "pca_residual", "knn_distance", "patch_scores", "postprocess", "write_csv")


# ------------------------------------------------------------------ the reused T0 code and the pins
def test_mode_is_a_known_value():
    assert tb.MODE in ("smoke", "full")


@pytest.mark.parametrize("name", REUSED)
def test_reused_t0_code_is_identical(name):
    assert inspect.getsource(getattr(tb, name)) == inspect.getsource(getattr(t0, name))


def test_shared_settings_equal_t0():
    for k in ("MODEL_ID", "MODEL_REVISION", "RES", "LAYERS", "AUG_COUNT", "NO_AUG_CLASSES", "PCA_EV", "TOP_FRAC",
              "K_SHOT", "SEEDS", "PIXEL_SEED", "KILL_GAIN", "KILL_LOSS", "FULLMETRICS_SHA256", "BUNDLE_KIND",
              "FULLMETRICS_REL", "IMAGE_EXT"):
        assert getattr(tb, k) == getattr(t0, k), k
    assert tb.DATASETS == ("mvtec_ad", "btad") and tb.PRIMARY == "G1" and tb.BOOT_Q == 0.2


@pytest.mark.skipif(not ADAPTCLIP.exists(), reason="the owner's AdaptCLIP-Repro outputs are not on this machine")
def test_archive_pins_equal_the_data_manifests():
    d = json.loads((ADAPTCLIP / "D1-data-v1/DATA_MANIFEST.json").read_text())["files"]
    d2 = json.loads((ADAPTCLIP / "data2-v1/DATA2_MANIFEST.json").read_text())["files"]
    assert tb.MVTEC_TAR_SHA256 == d["mvtec"]["sha256"] and tb.BTAD_ZIP_SHA256 == d2["btad"]["sha256"]


# ------------------------------------------------------------------ data layouts
def _touch(path: Path) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((8, 8, 3), 100, dtype=np.uint8)).save(path)


def test_check_ids_accepts_btad_ok_ko(tmp_path):
    for sub in ("ok", "ko"):
        for i in range(2):
            _touch(tmp_path / "01" / "test" / sub / f"{i:04d}.bmp")
    ids = ["/01/test/ko/0001.bmp", "/01/test/ok/0000.bmp", "/01/test/ko/0000.bmp", "/01/test/ok/0001.bmp"]
    paths = tb.check_ids(tmp_path, "01", ids, [1, 0, 1, 0])
    assert [p.relative_to(tmp_path).as_posix() for p in paths] == [i.lstrip("/") for i in ids]
    with pytest.raises(RuntimeError):
        tb.check_ids(tmp_path, "01", ids, [0, 0, 1, 0])  # a ko photo labelled normal


def test_check_ids_mvtec_layout_and_mismatch(tmp_path):
    _touch(tmp_path / "bottle" / "test" / "good" / "000.png")
    _touch(tmp_path / "bottle" / "test" / "broken" / "000.png")
    assert len(tb.check_ids(tmp_path, "bottle", ["/bottle/test/good/000.png", "/bottle/test/broken/000.png"],
                            [0, 1])) == 2
    with pytest.raises(RuntimeError):
        tb.check_ids(tmp_path, "bottle", ["/bottle/test/good/000.png"], [0])


def test_normal_train_dir(tmp_path):
    (tmp_path / "a" / "train" / "good").mkdir(parents=True)
    (tmp_path / "b" / "train" / "ok").mkdir(parents=True)
    (tmp_path / "c" / "train" / "good").mkdir(parents=True)
    (tmp_path / "c" / "train" / "ok").mkdir(parents=True)
    assert tb.normal_train_dir(tmp_path, "a").name == "good" and tb.normal_train_dir(tmp_path, "b").name == "ok"
    with pytest.raises(RuntimeError):
        tb.normal_train_dir(tmp_path, "c")  # two normal folders: ambiguous


def test_extract_zip_rejects_escaping_members(tmp_path):
    import zipfile

    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(RuntimeError):
        tb.extract_zip(bad, tmp_path / "x")


# ------------------------------------------------------------------ bootstrapped normality
def test_pseudo_folds_exact():
    fold, pseudo = tb.pseudo_folds(np.array([0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.0]), q=0.2)
    # ranking (lowest first): idx 9, 1, 5, 3, 7, 2, 8, 4, 6, 0 -> folds 0, 1, 0, 1, ...
    assert pseudo.tolist() == [i in (9, 1) for i in range(10)]
    want = {9: 0, 1: 1, 5: 0, 3: 1, 7: 0, 2: 1, 8: 0, 4: 1, 6: 0, 0: 1}
    assert fold.tolist() == [want[i] for i in range(10)]


def test_pseudo_folds_rounds_up_and_ties_are_stable():
    fold, pseudo = tb.pseudo_folds(np.zeros(7), q=0.2)  # ceil(1.4) = 2; equal scores keep file order
    assert pseudo.tolist() == [True, True, False, False, False, False, False]
    assert fold.tolist() == [0, 1, 0, 1, 0, 1, 0]


def test_boot_scores_never_use_the_scored_photo():
    """A pseudo-normal photo with a direction nobody else has: if its own fold's subspace scored it, the residual
    would be ~0; scored by the other fold it must stay large."""
    rng = np.random.default_rng(0)
    d = 12
    base = rng.normal(size=(2, d))
    ref = torch.from_numpy((rng.normal(size=(6, 2, 2, 2)) @ base).astype(np.float32))  # views span 2 directions
    test = torch.from_numpy((rng.normal(size=(6, 2, 2, 2)) @ base).astype(np.float32))
    unique = np.zeros(d, dtype=np.float32)
    unique[-1] = 50.0
    test[0] = test[0] + torch.from_numpy(unique)  # photo 0 alone carries a strong new direction
    fold = np.array([0, 1, 0, 1, 0, 1])
    pseudo = np.array([True, True, False, False, False, False])
    s = tb.boot_patch_scores(ref, test, fold, pseudo, "cpu")
    assert s.shape == (6, 2, 2) and s[0].mean() > 100 * max(s[1:].mean(), 1e-6)


def test_boot_scores_learn_normal_variation_from_pseudo_photos():
    """Normal variation absent from the good photo but present in pseudo-normal photos of both folds is learned."""
    rng = np.random.default_rng(1)
    d = 10
    b_ref, b_new = rng.normal(size=(2, d)), rng.normal(size=(1, d))
    ref = torch.from_numpy((rng.normal(size=(5, 2, 2, 2)) @ b_ref).astype(np.float32))
    test = torch.from_numpy((rng.normal(size=(8, 2, 2, 2)) @ b_ref + rng.normal(size=(8, 2, 2, 1)) @ b_new)
                            .astype(np.float32))
    fold = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    pseudo = np.array([True, True, True, True, False, False, False, False])
    boot = tb.boot_patch_scores(ref, test, fold, pseudo, "cpu")
    plain = tb.patch_scores("pca", ref, test, "cpu")
    assert boot[4:].mean() < 1e-3 * plain[4:].mean()


def test_boot_scores_need_a_pseudo_photo_in_each_fold():
    ref = torch.zeros(1, 1, 1, 3)
    test = torch.ones(2, 1, 1, 3)
    with pytest.raises(RuntimeError):
        tb.boot_patch_scores(ref, test, np.array([0, 1]), np.array([True, False]), "cpu")


# ------------------------------------------------------------------ gates and fusions
def test_spearman_and_gates():
    z = np.arange(10, dtype=float)
    assert tb.spearman(z, z) == pytest.approx(1.0) and tb.spearman(z, np.ones(10)) == 0.0
    assert tb.pseudo_gate(z, z) == pytest.approx(1.0) and tb.pseudo_gate(z, -z) == 0.0
    assert tb.pseudo_gate(np.arange(3.0), np.arange(3.0), q=0.9) == 0.0  # the two ends would overlap


def test_fusion_variants_behave_as_designed():
    rng = np.random.default_rng(2)
    zf = rng.normal(size=40)
    v, gates = tb.fusion_variants(zf, -zf, zf)  # R disagrees completely, R_boot agrees completely
    assert gates["gate_spearman"] == 0.0 and gates["gate_pseudo"] == 0.0 and gates["gate_spearman_boot"] > 0.99
    assert np.array_equal(np.argsort(v["G1"]), np.argsort(zf))  # gate 0: G1 ranks exactly like Z
    assert np.allclose(v["F3"], tb.rank(zf) + tb.rank(-zf))
    assert np.allclose(v["B_G1"], tb.rank(zf) * (1 + gates["gate_spearman_boot"]))
    assert set(v) == {"Z", "R_pca", "R_boot", "F3", "G1", "G2", "G3", "B_F3", "B_G1"}
    assert set(v) == {"Z", "R_pca", *tb.SECONDARY, tb.PRIMARY}


# ------------------------------------------------------------------ CPU rehearsal of the whole run
def _dataset(root: Path, cls: str, normal: str, defect: str, ext: str, rng) -> list:
    from PIL import Image

    def photo(defect_: bool):
        img = (rng.normal(120, 12, size=(64, 64, 3))).clip(0, 255).astype(np.uint8)
        mask = np.zeros((64, 64), dtype=bool)
        if defect_:
            y, x = rng.integers(8, 40, size=2)
            img[y:y + 14, x:x + 14] = 250
            mask[y:y + 14, x:x + 14] = True
        return img, mask

    for i in range(4):
        p = root / cls / "train" / normal / f"{i:03d}{ext}"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(photo(False)[0]).save(p)
    items = []
    for sub, label in ((normal, 0), (defect, 1)):
        for i in range(6):
            img, mask = photo(label == 1)
            p = root / cls / "test" / sub / f"{i:03d}{ext}"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(p)
            items.append((f"/{cls}/test/{sub}/{i:03d}{ext}", label, np.kron(mask, np.ones((4, 4), dtype=bool))))
    return items


def _maps_file(folder: Path, cls: str, items, rng) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    labels = np.array([y for _, y, _ in items], dtype=np.uint8)
    masks = np.stack([m for _, _, m in items])
    path = folder / f"{cls}.npz"
    np.savez(path, ids=np.array([i for i, _, _ in items], dtype=str), labels=labels,
             scores=np.clip(0.45 + 0.1 * labels + rng.normal(0, 0.08, size=len(items)), 0.01, 0.99).astype(np.float32),
             maps=np.clip(0.3 + 0.3 * masks + rng.normal(0, 0.1, size=masks.shape), 0, 1).astype(np.float16),
             masks=np.packbits(masks, axis=-1))
    (folder / "MAPS_MANIFEST.json").write_text(json.dumps({"classes": {cls: {
        "file": path.name, "n": len(items), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}}))


def _tiny_backbone():
    from transformers import (
        BitImageProcessor,
        Dinov2WithRegistersConfig,
        Dinov2WithRegistersModel,
    )

    torch.manual_seed(0)
    cfg = Dinov2WithRegistersConfig(hidden_size=32, num_hidden_layers=3, num_attention_heads=2, image_size=56,
                                    patch_size=14, num_register_tokens=4)
    return Dinov2WithRegistersModel(cfg), BitImageProcessor(do_resize=True, size={"height": 56, "width": 56},
                                                            do_center_crop=False)


@pytest.mark.skipif(not FULLMETRICS.exists(), reason="the owner's shared evaluator is not on this machine")
def test_rehearsal_runs_every_step_on_cpu(tmp_path):
    fm = tb.load_module(FULLMETRICS, "fullmetrics")
    assert tb.sha256_of(FULLMETRICS) == tb.FULLMETRICS_SHA256  # the tested file is the one Kaggle will load
    rng = np.random.default_rng(3)
    roots, zmaps = {}, {}
    for ds, cls, normal, defect, ext in (("mvtec_ad", "bottle", "good", "broken", ".png"),
                                         ("btad", "01", "ok", "ko", ".bmp")):
        roots[ds] = tmp_path / "data" / ds
        items = _dataset(roots[ds], cls, normal, defect, ext, rng)
        zmaps[ds] = tmp_path / "zmaps" / ds
        _maps_file(zmaps[ds], cls, items, rng)
    cfg = tb.Config(out=tmp_path / "out", roots=roots, zmaps=zmaps, fm=fm, res=56, layers=(-1, -2), aug_count=3,
                    seeds=(42, 43), pixel_seed=42, device="cpu", dtype="float32", batch=2,
                    model_factory=_tiny_backbone, info={"test": True})
    summary = tb.run(cfg)
    out = tmp_path / "out"
    for name in ("STATUS.json", "summary.json", "metrics_image.csv", "metrics_pixel.csv", "gates.csv",
                 "image_scores.csv", "references.csv"):
        assert (out / name).exists(), name
    assert set(summary["kill_rule_G1"]["gains"]) == {"mvtec_ad", "btad"}
    assert set(summary["secondary_gains"]) == set(tb.SECONDARY)
    for ds in ("mvtec_ad", "btad"):
        res = summary["datasets"][ds]["I-AUROC"]
        assert set(res) == {"Z", "R_pca", "R_boot", "F3", "G1", "G2", "G3", "B_F3", "B_G1"}
        assert all(0.0 <= r["mean"] <= 100.0 for r in res.values())
    scores = pd.read_csv(out / "image_scores.csv")
    assert len(scores) == 2 * 2 * 12 and set(scores["pseudo"]) == {0, 1}  # datasets x draws x photos
    assert (scores.groupby(["dataset", "seed"])["pseudo"].sum() == 3).all()  # ceil(0.2 x 12)
    refs = pd.read_csv(out / "references.csv")
    assert (refs["pseudo_normal"] == 3).all() and "pseudo_normal_true_anomalies" in refs
    pix = pd.read_csv(out / "metrics_pixel.csv")
    assert set(pix["variant"]) == {"Z", "R_pca", "R_boot", "PG", "PB"} and pix["P-AUROC"].between(0, 100).all()
    status = json.loads((out / "STATUS.json").read_text())
    assert status["phases"][-1][0] == "done" and not status["errors"]
