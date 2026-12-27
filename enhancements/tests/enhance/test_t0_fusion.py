"""Tests for experiments/enhance/t0_fusion/main.py (T0, ENHANCE.md section 5).

Unit tests check the maths and the safety checks; the rehearsal runs the whole pipeline on CPU with synthetic photos,
a fake AnomalyVFM maps file and a tiny random DINOv2-with-registers, so every code path of the Kaggle run is
exercised before it runs unattended. Heavy dependencies are optional: the module is skipped without torch.
Run: uv run --no-project --python 3.12 --with pytest --with torch --with torchvision --with transformers
     --with opencv-python-headless --with scikit-learn --with scipy --with pandas pytest tests/enhance -q
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("transformers")
pytest.importorskip("cv2")
pytest.importorskip("sklearn")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("t0_main", ROOT / "experiments/enhance/t0_fusion/main.py")
t0 = importlib.util.module_from_spec(SPEC)
sys.modules["t0_main"] = t0  # dataclasses look the module up while the class is built
SPEC.loader.exec_module(t0)

# The owner's shared evaluator, the very file the Kaggle run loads from the code bundle (SHA-256 pinned in main.py).
FULLMETRICS = Path(__file__).resolve().parents[3] / "methods/anomalyvfm/src/anomalyvfm_repro/fullmetrics.py"


def test_mode_is_a_known_value():
    assert t0.MODE in ("smoke", "full")


def test_topk_mean_is_mean_of_top_one_percent():
    arr = np.arange(1000, dtype=np.float64)
    assert t0.topk_mean(arr, 0.01) == pytest.approx(np.mean(np.arange(990, 1000)))
    assert t0.topk_mean(np.array([3.0, 1.0]), 0.01) == 3.0  # at least one value


def test_fit_pca_keeps_smallest_k_reaching_explained_variance():
    rng = np.random.default_rng(0)
    scales = np.array([10.0, 5.0, 2.0, 0.1, 0.1, 0.1])
    X = rng.normal(size=(5000, 6)) * scales
    _mu, C = t0.fit_pca(torch.from_numpy(X))
    ev = np.sort(np.linalg.eigvalsh(np.cov(X.T)))[::-1]
    k_expected = int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.99)) + 1  # SubspaceAD's rule
    assert C.shape == (6, k_expected)
    assert torch.allclose(C.T @ C, torch.eye(k_expected, dtype=C.dtype), atol=1e-8)


def test_pca_residual_is_zero_in_the_subspace_and_large_outside():
    rng = np.random.default_rng(1)
    basis = rng.normal(size=(3, 8))
    X = torch.from_numpy(rng.normal(size=(4000, 3)) @ basis)  # exactly rank 3
    mu, C = t0.fit_pca(X)
    inside = torch.from_numpy(rng.normal(size=(5, 3)) @ basis)
    outside = inside + torch.from_numpy(np.linalg.svd(basis)[2][-1] * 10)  # orthogonal to the span
    r_in = t0.pca_residual(inside, mu, C, "cpu")
    r_out = t0.pca_residual(outside, mu, C, "cpu")
    assert float(r_in.max()) < 1e-6
    assert torch.allclose(r_out, torch.full_like(r_out, 100.0), rtol=1e-4)


def test_knn_distance_zero_for_copies_and_one_for_orthogonal():
    R = torch.eye(4)
    X = torch.tensor([[1.0, 0, 0, 0], [0, 0, 0, 0.5], [1.0, 1.0, 0, 0]])
    d = t0.knn_distance(X, R, "cpu")
    assert d[0] == pytest.approx(0.0, abs=1e-6)
    assert d[1] == pytest.approx(0.0, abs=1e-6)  # cosine ignores length
    assert d[2] == pytest.approx(1 - 1 / np.sqrt(2), abs=1e-6)


@pytest.mark.parametrize("rho, expected", [(0.9, 93.9), (0.7, 94.9), (0.5, 95.9), (0.3, 96.9), (0.0, 98.3)])
def test_model_prediction_reproduces_enhance_table(rho, expected):
    assert t0.model_prediction(93.6, 93.2, rho) == pytest.approx(expected, abs=0.06)


def test_model_prediction_never_below_a_single_score_when_independent():
    assert t0.model_prediction(80.0, 60.0, 0.0) > 80.0


@pytest.mark.parametrize("gains, verdict", [({"mpdd": 1.2, "visa": -0.3}, True), ({"mpdd": 0.9, "visa": 0.9}, False),
                                            ({"mpdd": 2.0, "visa": -0.6}, False), ({"mpdd": 1.0, "visa": -0.5}, True)])
def test_kill_rule(gains, verdict):
    assert t0.kill_rule(gains)["pass"] is verdict


def test_zero_shot_feature_uses_logit_only_for_probabilities():
    f, mode = t0.zero_shot_feature(np.array([0.5, 0.75]))
    assert mode == "logit" and f[0] == pytest.approx(0.0) and f[1] == pytest.approx(np.log(3))
    f, mode = t0.zero_shot_feature(np.array([0.5, 1.5]))
    assert mode == "raw" and f[1] == 1.5


def _png(path: Path, value: int = 128, size: int = 64) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size, size, 3), value, dtype=np.uint8)).save(path)


def test_check_ids_orders_by_maps_and_stops_on_any_difference(tmp_path):
    _png(tmp_path / "c/test/good/000.png")
    _png(tmp_path / "c/test/bad/000.png")
    paths = t0.check_ids(tmp_path, "c", ["/c/test/bad/000.png", "/c/test/good/000.png"], [1, 0])
    assert paths == [tmp_path / "c/test/bad/000.png", tmp_path / "c/test/good/000.png"]
    with pytest.raises(RuntimeError, match="ids differ"):
        t0.check_ids(tmp_path, "c", ["/c/test/bad/000.png"], [1])
    with pytest.raises(RuntimeError, match="label"):
        t0.check_ids(tmp_path, "c", ["/c/test/bad/000.png", "/c/test/good/000.png"], [0, 0])


def test_pick_references_is_reproducible_and_seed_dependent(tmp_path):
    for i in range(20):
        _png(tmp_path / f"train/good/{i:03d}.png")
    a = t0.pick_references(tmp_path / "train/good", 42)
    assert a == t0.pick_references(tmp_path / "train/good", 42) and len(a) == 1
    assert any(t0.pick_references(tmp_path / "train/good", s) != a for s in range(43, 50))


def test_make_views_count_and_determinism(tmp_path):
    _png(tmp_path / "r.png", 200)
    v1 = t0.make_views([tmp_path / "r.png"], 3, 7)
    v2 = t0.make_views([tmp_path / "r.png"], 3, 7)
    assert len(v1) == 4
    assert all(np.array_equal(np.array(a), np.array(b)) for a, b in zip(v1, v2))


# ------------------------------------------------------------------ rehearsal of the whole run on CPU
def _synthetic_dataset(root: Path, cls: str, rng) -> list[tuple[str, int, np.ndarray]]:
    """Textured photos; anomalous ones carry a bright square. Returns (id, label, 256x256 mask) per test photo."""
    from PIL import Image

    def photo(defect: bool):
        img = (rng.normal(120, 12, size=(64, 64, 3))).clip(0, 255).astype(np.uint8)
        mask = np.zeros((64, 64), dtype=bool)
        if defect:
            y, x = rng.integers(8, 40, size=2)
            img[y:y + 14, x:x + 14] = 250
            mask[y:y + 14, x:x + 14] = True
        return img, mask

    for i in range(4):
        p = root / cls / "train" / "good" / f"{i:03d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(photo(False)[0]).save(p)
    items = []
    for sub, label, n in (("good", 0, 6), ("hole", 1, 6)):
        for i in range(n):
            img, mask = photo(label == 1)
            p = root / cls / "test" / sub / f"{i:03d}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(p)
            big = np.kron(mask, np.ones((4, 4), dtype=bool))  # 64 -> 256
            items.append((f"/{cls}/test/{sub}/{i:03d}.png", label, big))
    return items


def _fake_zero_shot(folder: Path, cls: str, items, rng) -> None:
    """A maps file in fullmetrics.MapWriter's format: noisy scores and maps that know the labels a little."""
    folder.mkdir(parents=True, exist_ok=True)
    ids = np.array([i for i, _, _ in items], dtype=str)
    labels = np.array([y for _, y, _ in items], dtype=np.uint8)
    masks = np.stack([m for _, _, m in items])
    scores = np.clip(0.45 + 0.1 * labels + rng.normal(0, 0.08, size=len(items)), 0.01, 0.99).astype(np.float32)
    maps = np.clip(0.3 + 0.3 * masks + rng.normal(0, 0.1, size=masks.shape), 0, 1).astype(np.float16)
    path = folder / f"{cls}.npz"
    np.savez(path, ids=ids, scores=scores, labels=labels, maps=maps, masks=np.packbits(masks, axis=-1))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "MAPS_MANIFEST.json").write_text(json.dumps({"classes": {cls: {"file": path.name, "n": len(ids),
                                                                              "sha256": sha}}}))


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
    fm = t0.load_module(FULLMETRICS, "fullmetrics")
    assert t0.sha256_of(FULLMETRICS) == t0.FULLMETRICS_SHA256  # the tested file is the one Kaggle will load
    rng = np.random.default_rng(3)
    roots, zmaps = {}, {}
    for ds, cls in (("mpdd", "bracket"), ("visa", "candle")):
        roots[ds] = tmp_path / "data" / ds
        items = _synthetic_dataset(roots[ds], cls, rng)
        zmaps[ds] = tmp_path / "zmaps" / ds
        _fake_zero_shot(zmaps[ds], cls, items, rng)
    cfg = t0.Config(out=tmp_path / "out", roots=roots, zmaps=zmaps, fm=fm, res=56, layers=(-1, -2), aug_count=3,
                    seeds=(42, 43), pixel_seed=42, device="cpu", dtype="float32", batch=2,
                    model_factory=_tiny_backbone, info={"test": True})
    summary = t0.run(cfg)
    out = tmp_path / "out"
    for name in ("STATUS.json", "summary.json", "metrics_image.csv", "metrics_pixel.csv", "correlations.csv",
                 "image_scores.csv", "references.csv"):
        assert (out / name).exists(), name
    assert len(list((out / "patch").glob("*.npy"))) == 2 * 2 * 2  # datasets x seeds x scorers
    assert set(summary["kill_rule_F1_pca"]["gains"]) == {"mpdd", "visa"}
    for ds in ("mpdd", "visa"):
        res = summary["datasets"][ds]["I-AUROC"]
        for v in ("Z", "R_pca", "R_knn", "F1_pca", "F1_knn", "F3_pca", "F3_knn", "oracle_best_of_two_pca"):
            assert 0.0 <= res[v]["mean"] <= 100.0, (ds, v)
    assert summary["zero_shot_feature"] == "logit"
    assert all(len(w) == 2 for w in summary["weights"].values())
    status = json.loads((out / "STATUS.json").read_text())
    assert status["phases"][-1][0] == "done" and not status["errors"]
    import pandas as pd

    pix = pd.read_csv(out / "metrics_pixel.csv")
    assert set(pix["variant"]) == {"Z", "R_pca", "F1_pca"} and pix["P-AUROC"].between(0, 100).all()
