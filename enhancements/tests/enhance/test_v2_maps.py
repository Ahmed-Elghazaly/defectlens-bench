"""Tests for V2's notebook (experiments/enhance/v2_maps/main.py) and its Kaggle copies (make_flags.py).

Reused V1 code must stay byte-identical; every new piece gets an exact toy test (taps, edge branch, decoder hook-in,
tap recorder, blur, Otsu, refined masks, Dice, dataset, save/load); CPU rehearsals train every flag for 2 steps with a
tiny stand-in for AnomalyVFM's RADIO wrapper (it has the same net.model.blocks / patch_generator.num_skip layout), run
the 'layers' flag on two gloo ranks (must equal one rank), and evaluate with the owner's shared evaluator.
"""

import importlib.util
import inspect
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
Image = pytest.importorskip("PIL.Image")

ROOT = Path(__file__).resolve().parents[2]
REPRO = Path(__file__).resolve().parents[3] / "methods/anomalyvfm"  # the AnomalyVFM reproduction, same files
UPSTREAM = REPRO / "third_party/AnomalyVFM"
FULLMETRICS = REPRO / "src/anomalyvfm_repro/fullmetrics.py"
SPEC = {"image_size": 32, "feat": 64, "grid": 4, "map": 8, "mean_kernel": 3, "micro": 2, "accum": 2, "steps": 2,
        "decoder_width": 32}
needs_upstream = pytest.mark.skipif(not UPSTREAM.exists(), reason="AnomalyVFM upstream tree not on this machine")
needs_fm = pytest.mark.skipif(not FULLMETRICS.exists(), reason="the owner's shared evaluator is not on this machine")


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


v2 = _load(ROOT / "experiments/enhance/v2_maps/main.py", "v2_main")
v1 = _load(ROOT / "experiments/enhance/v1_goodphoto/train_eval/main.py", "v1_main_for_v2")
mk = _load(ROOT / "experiments/enhance/v2_maps/make_flags.py", "v2_make_flags")
REUSED = ("sha256_of", "stable_seed", "load_module", "extract_tar", "visa_counts", "prepare_visa", "prepare_mpdd",
          "image_files", "check_ids", "pick_references", "single", "rank_names", "good_photo_path", "code_config_loss",
          "allreduce_grads", "postprocess_maps", "write_rows", "parity_verdict", "check_bundle")


# ------------------------------------------------------------------ reused code, pins, copies
@pytest.mark.parametrize("name", REUSED)
def test_reused_v1_code_is_identical(name):
    assert inspect.getsource(getattr(v2, name)) == inspect.getsource(getattr(v1, name))


def test_settings_equal_v1_where_shared():
    for k in ("STEPS", "MICRO", "ACCUM", "SEED", "LR", "WD", "PEFT_RANK", "BUNDLE_KIND", "BUNDLE_PINS",
              "VISA_TAR_SHA256", "VISA_SPLIT_SHA256", "TWINS_KIND", "TWIN_COUNT", "SPOTDIFF_REL", "PARITY_CLASS",
              "PARITY_TOL", "IMAGE_EXT", "DATASETS"):
        assert getattr(v2, k) == getattr(v1, k), k
    assert v2.FLAG in v2.FLAGS and v2.MODE in ("smoke", "full")


def test_kaggle_copies_differ_only_in_one_line():
    source = (ROOT / "experiments/enhance/v2_maps/main.py").read_text()
    got = mk.copies(source, v2.FLAGS)
    assert set(got) == {*v2.FLAGS, "smoke"}
    for name, text in got.items():
        diff = [(a, b) for a, b in zip(source.splitlines(), text.splitlines()) if a != b]
        assert len(source.splitlines()) == len(text.splitlines()) and len(diff) <= 1, name
    assert 'FLAG = "edge"' in got["edge"] and 'MODE = "smoke"' in got["smoke"] and 'FLAG = "base"' in got["smoke"]
    for name in got:  # the files on disk are the generated ones
        assert (ROOT / f"experiments/enhance/v2_maps/kaggle/{name}/main.py").read_text() == got[name], name
        meta = json.loads((ROOT / f"experiments/enhance/v2_maps/kaggle/{name}/kernel-metadata.json").read_text())
        assert meta["id"] == f"nanonanite/defectlens-v2-{name}" and meta["is_private"] == "true"


# ------------------------------------------------------------------ tiny stand-ins
class FakeViT(torch.nn.Module):
    """RADIO's timm ViT layout: blocks (ModuleList) and patch_generator.num_skip prefix tokens."""

    def __init__(self, d: int, patch: int = 8, n_blocks: int = 4, skip: int = 2):
        super().__init__()
        self.embed = torch.nn.Conv2d(3, d, patch, patch)
        self.embed.requires_grad_(False)
        self.prefix = torch.nn.Parameter(torch.zeros(1, skip, d), requires_grad=False)
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(d, d) for _ in range(n_blocks))
        self.patch_generator = Namespace(num_skip=skip)

    def forward(self, x):
        t = self.embed(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.prefix.expand(t.shape[0], -1, -1), t], 1)
        for b in self.blocks:
            t = t + 0.1 * b(t)
        return t


class FakeRadio(torch.nn.Module):
    """AnomalyVFM's RADIO wrapper interface: model(x) -> (summary (B, 3D), patch tokens (B, G*G, D))."""

    def __init__(self, d: int, size: int):
        super().__init__()
        self.size = size
        self.net = torch.nn.Module()
        self.net.add_module("model", FakeViT(d))
        self.heads = torch.nn.Linear(d, 3 * d)

    def get_img_transform(self):
        import torchvision.transforms as T

        return T.Compose([T.Resize((self.size, self.size)), T.ToTensor()])

    def forward(self, x):
        t = self.net.model(x)
        skip = self.net.model.patch_generator.num_skip
        return self.heads(t[:, :skip].mean(1)), t[:, skip:]


def tiny_builder(spec):
    dec = _load(UPSTREAM / "decoder.py", "anomalyvfm_decoder_v2")
    model = FakeRadio(spec["feat"], spec["image_size"])
    return model, dec.SimpleDecoder(spec["feat"], 1, 1), dec.SimplePredictor(spec["feat"] * 3), model.get_img_transform()


@pytest.fixture
def small_taps(monkeypatch):
    monkeypatch.setattr(v2, "TAPS", (0, 1, 2))  # the stand-in has 4 blocks


# ------------------------------------------------------------------ model pieces
def test_taps_start_as_identity_and_learn():
    taps = v2.make_taps(8, 2)
    feats = torch.randn(2, 8, 3, 3)
    inters = [torch.randn(2, 9, 8, requires_grad=True) for _ in range(2)]
    out = taps(feats, inters, 3)
    assert torch.equal(out, feats)
    (out * torch.randn_like(out)).sum().backward()
    assert all(p.weight.grad.abs().sum() > 0 for p in taps.projs)


def test_edge_starts_at_zero_and_has_the_map_size():
    edge = v2.make_edge(16)
    y = edge(torch.rand(2, 3, 64, 64))
    assert y.shape == (2, 16, 8, 8) and torch.equal(y, torch.zeros_like(y))


@needs_upstream
def test_decode_equals_simple_decoder_and_adds_edge():
    dec = _load(UPSTREAM / "decoder.py", "anomalyvfm_decoder_v2b").SimpleDecoder(64, 1, 1).eval()
    x = torch.randn(2, 64, 4, 4)
    m0, c0 = dec(x)
    m1, c1 = v2.decode(dec, x)
    assert torch.equal(m0, m1) and torch.equal(c0, c1)
    e = torch.randn(2, 32, 8, 8)
    m2, _ = v2.decode(dec, x, e)
    assert not torch.equal(m2, m0)


def test_tap_recorder_strips_prefix_and_needs_a_forward():
    model = FakeRadio(16, 32)
    rec = v2.TapRecorder(model, (0, 2))
    with pytest.raises(RuntimeError):
        rec.take()
    model(torch.rand(3, 3, 32, 32))
    got = rec.take()
    assert len(got) == 2 and all(t.shape == (3, 16, 16) for t in got)  # 4 x 4 tokens, 2 prefix tokens removed
    with pytest.raises(RuntimeError):
        rec.take()  # taken values are cleared


def test_gaussian_blur_and_otsu():
    img = torch.zeros(21, 21)
    img[10, 10] = 1.0
    b = v2.gaussian_blur(img, 1.5)
    assert abs(float(b.sum()) - 1.0) < 1e-4 and torch.allclose(b, b.flip(0)) and torch.allclose(b, b.T)
    vals = torch.cat([torch.full((500,), 0.1), torch.full((500,), 0.9)]) + 0.01 * torch.randn(1000)
    assert 0.2 < v2.otsu(vals) < 0.8
    assert v2.otsu(torch.ones(10)) == 1.0


def _pair(changed: bool = True):
    """A 64 x 64 pair: the 'repaint' region (rows/cols 16-48) differs a little, the defect (24-32) a lot."""
    g = torch.Generator().manual_seed(0)
    ok = torch.rand(3, 64, 64, generator=g) * 0.2 + 0.4
    bad = ok.clone()
    bad[:, 16:48, 16:48] += 0.02 * torch.randn(3, 32, 32, generator=g)
    if changed:
        bad[:, 24:32, 24:32] = 0.95
    coarse = torch.zeros(64, 64, dtype=torch.bool)
    coarse[20:36, 20:36] = True  # blocky released mask around the defect
    return bad.clamp(0, 1), ok, coarse


def test_exact_mask_keeps_the_defect_not_the_repainted_texture():
    bad, ok, coarse = _pair()
    refined, kept = v2.exact_mask(bad, ok, coarse)
    truth = torch.zeros(64, 64, dtype=torch.bool)
    truth[24:32, 24:32] = True
    iou = float((refined & truth).sum()) / float((refined | truth).sum())
    assert not kept and iou > 0.7 and not refined[:16].any() and not refined[48:].any()


def test_exact_mask_falls_back_to_the_released_mask():
    bad, ok, coarse = _pair(changed=False)  # nothing clear to find: refined area is off scale or noisy
    empty = torch.zeros(64, 64, dtype=torch.bool)
    assert v2.exact_mask(bad, ok, empty) == (empty, True)
    refined, kept = v2.exact_mask(ok.clone(), ok, coarse)  # identical photos
    assert kept and torch.equal(refined, coarse)


def test_soft_dice():
    gt = torch.zeros(2, 1, 4, 4)
    gt[0, 0, :2, :2] = 1
    assert float(v2.soft_dice(gt, gt)) == pytest.approx(0.0, abs=1e-6)
    assert float(v2.soft_dice(1 - gt, gt)) > 0.9


def test_build_extras():
    assert v2.build_extras("base", SPEC) == {} and v2.build_extras("mask", SPEC) == {}
    assert set(v2.build_extras("layers", SPEC)) == {"taps"} and set(v2.build_extras("edge", SPEC)) == {"edge"}
    with pytest.raises(ValueError):
        v2.build_extras("nope", SPEC)


# ------------------------------------------------------------------ data and rehearsals
def _photo(rng, defect: bool, size: int = 64):
    img = np.full((size, size, 3), 120, dtype=np.uint8) + rng.integers(0, 20, (size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=bool)
    if defect:
        y, x = rng.integers(8, size - 24, 2)
        img[y:y + 12, x:x + 12] = 20
        mask[y:y + 12, x:x + 12] = True
    return img, mask


def _training_data(tmp_path):
    """8 training names in the released layout; every defect photo's clean twin is in synth/ or twins/."""
    rng = np.random.default_rng(0)
    synth, twins = tmp_path / "synth", tmp_path / "twins"
    names = []
    for i in range(8):
        kind = "bad" if i % 2 else "ok"
        idx = 1 if i == 0 else i
        name = f"train/{kind}/{idx:05d}.png"
        names.append(name)
        img, mask = _photo(rng, kind == "bad")
        (synth / name).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(synth / name)
        if kind == "bad":
            gt = synth / name.replace("train", "ground_truth")
            gt.parent.mkdir(parents=True, exist_ok=True)
            big = np.zeros_like(mask)
            ys, xs = np.nonzero(mask)
            big[max(0, ys.min() - 4):ys.max() + 5, max(0, xs.min() - 4):xs.max() + 5] = True  # blocky released mask
            Image.fromarray((big * 255).astype(np.uint8)).save(gt)
            if i != 1:
                twin = img.copy()
                twin[mask] = 125
                (twins / f"train/ok/{idx:05d}.png").parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(twin).save(twins / f"train/ok/{idx:05d}.png")
    (tmp_path / "samples.txt").write_text("\n".join(names) + "\n")
    return synth, twins, tmp_path / "samples.txt"


def _train_args(tmp_path, out, flag):
    synth, twins, samples = _training_data(tmp_path)
    return Namespace(spec=dict(SPEC), flag=flag, out=str(out), cpu=True, tree=None, synth=str(synth),
                     twins=str(twins), samples=str(samples), workers=0)


@needs_upstream
def test_dataset_mask_flag_refines_defect_masks(tmp_path):
    synth, twins, samples = _training_data(tmp_path)
    names = samples.read_text().split()
    model = FakeRadio(16, 32)
    base = v2.make_v2_dataset(names, set(names), synth, twins, model.get_img_transform(), 8, "base")
    refined = v2.make_v2_dataset(names, set(names), synth, twins, model.get_img_transform(), 8, "mask")
    for i in (1, 3):  # defect photos
        a, b = base[i], refined[i]
        assert a["mask"].shape == b["mask"].shape == (1, 8, 8) and a["is_anom"] == 1.0
        assert b["mask"].sum() <= a["mask"].sum()  # the refined mask is inside the blocky one
    assert float(base[0]["mask"].sum()) == 0.0 and base[0]["is_anom"] == 0.0


@needs_upstream
@pytest.mark.parametrize("flag", ["base", "layers", "edge", "mask", "dice"])
def test_train_rehearsal_every_flag(tmp_path, small_taps, flag):
    result = v2.train_worker(_train_args(tmp_path, tmp_path / "out", flag), builder=tiny_builder)
    assert result["flag"] == flag and result["steps"] == 2
    state = torch.load(tmp_path / "out" / "v2_trainable.pt")
    assert set(state["extras"]) == set(v2.build_extras(flag, SPEC))
    if flag == "layers":
        assert any(v.abs().sum() > 0 for k, v in state["extras"]["taps"].items() if k.startswith("projs"))
    if flag == "edge":
        assert state["extras"]["edge"]["proj.weight"].abs().sum() > 0  # left zero: gradients reached it


def _rank_entry(rank: int, world: int, port: int, args) -> None:
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    v2.TAPS = (0, 1, 2)  # spawned processes import the module afresh
    v2.train_worker(args, builder=tiny_builder)


@needs_upstream
def test_two_gloo_ranks_give_the_one_rank_weights_with_taps(tmp_path, small_taps):
    import torch.multiprocessing as mp

    v2.train_worker(_train_args(tmp_path / "a", tmp_path / "a" / "out", "layers"), builder=tiny_builder)
    two = _train_args(tmp_path / "b", tmp_path / "b" / "out", "layers")
    mp.spawn(_rank_entry, args=(2, 29700 + os.getpid() % 1000, two), nprocs=2, join=True)
    a = torch.load(tmp_path / "a" / "out" / "v2_trainable.pt")
    b = torch.load(tmp_path / "b" / "out" / "v2_trainable.pt")
    for part in ("model", "decoder", "predictor"):
        for k in a[part]:
            assert torch.allclose(a[part][k], b[part][k], atol=1e-6, rtol=0), (part, k)
    for k in a["extras"]["taps"]:
        assert torch.allclose(a["extras"]["taps"][k], b["extras"]["taps"][k], atol=1e-6, rtol=0), k


def _eval_data(tmp_path):
    import hashlib

    rng = np.random.default_rng(5)
    roots, zmaps, classes = {}, {}, {"mpdd": ["bracket"], "visa": ["candle"]}
    for ds, (cls,) in classes.items():
        root = tmp_path / ds
        roots[ds] = str(root)
        ids, labels, masks = [], [], []
        for sub, y in (("good", 0), ("hole", 1)):
            for i in range(4):
                img, mask = _photo(rng, y == 1)
                p = root / cls / "test" / sub / f"{i:03d}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(p)
                ids.append(f"/{cls}/test/{sub}/{i:03d}.png")
                labels.append(y)
                masks.append(np.kron(mask, np.ones((4, 4), dtype=bool)))
        folder = tmp_path / "p7" / ds
        folder.mkdir(parents=True)
        path = folder / f"{cls}.npz"
        masks = np.stack(masks)
        np.savez(path, ids=np.array(ids, dtype=str), labels=np.array(labels, dtype=np.uint8),
                 scores=rng.uniform(0.3, 0.7, len(ids)).astype(np.float32),
                 maps=rng.uniform(0, 1, masks.shape).astype(np.float16), masks=np.packbits(masks, axis=-1))
        (folder / "MAPS_MANIFEST.json").write_text(json.dumps({"classes": {cls: {
            "file": path.name, "n": len(ids), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}}))
        zmaps[ds] = str(folder)
    return roots, zmaps, classes


@needs_upstream
@needs_fm
@pytest.mark.parametrize("flag", ["layers", "edge"])
def test_eval_rehearsal(tmp_path, small_taps, flag):
    v2.train_worker(_train_args(tmp_path / "t", tmp_path / "t" / "out", flag), builder=tiny_builder)
    roots, zmaps, classes = _eval_data(tmp_path / "e")
    args = Namespace(spec=dict(SPEC), flag=flag, out=str(tmp_path / "eval"), cpu=True, tree=None,
                     fm=str(FULLMETRICS), weights=str(tmp_path / "t" / "out" / "v2_trainable.pt"),
                     roots=json.dumps(roots), zmaps=json.dumps(zmaps), classes=json.dumps(classes))
    res = v2.eval_worker(args, builder=tiny_builder)
    assert res["image_rows"] == 2 and res["pixel_rows"] == 2
    means = v2.dataset_means(tmp_path / "eval" / "metrics_image.csv", tmp_path / "eval" / "metrics_pixel.csv")
    assert set(means) == {"mpdd", "visa"} and {"I-AUROC", "P-AP", "AUPRO@30"} <= set(means["visa"])
    fm = v2.load_module(FULLMETRICS, "fullmetrics_v2_test")
    p7 = v2.p7_means(fm, Path(zmaps["visa"]), ["candle"])
    assert {"I-AUROC", "P-AP", "AUPRO@30"} <= set(p7)


@needs_upstream
@needs_fm
def test_eval_rehearsal_parity_path(tmp_path, small_taps):
    from safetensors.torch import save_file

    roots, zmaps, _ = _eval_data(tmp_path / "e")
    model, dec, pred, _ = tiny_builder(SPEC)
    tensors = {f"model.{k}": v for k, v in model.state_dict().items()}
    tensors.update({f"decoder.{k}": v for k, v in dec.state_dict().items()})
    tensors.update({f"predictor.{k}": v for k, v in pred.state_dict().items()})
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp_path / "released.safetensors"))
    args = Namespace(spec=dict(SPEC), flag="layers", out=str(tmp_path / "par"), cpu=True, tree=None,
                     fm=str(FULLMETRICS), weights=str(tmp_path / "released.safetensors"), roots=json.dumps(roots),
                     zmaps=json.dumps(zmaps), classes=json.dumps({"visa": ["candle"]}))
    res = v2.eval_worker(args, builder=tiny_builder)  # released weights always run without a flag
    assert res["pixel_rows"] == 0 and len(json.loads((tmp_path / "par" / "parity.json").read_text())) == 1


def test_real_spec_edge_branch_has_three_halvings():
    edge = v2.build_extras("edge", v2.SPEC)["edge"]
    convs = [m for m in edge.body if isinstance(m, torch.nn.Conv2d)]
    assert [c.out_channels for c in convs] == list(v2.EDGE_CH) and all(c.stride == (2, 2) for c in convs)
    assert edge.proj.out_channels == v2.SPEC["decoder_width"] == 512
    with pytest.raises(ValueError):
        v2.build_extras("edge", dict(v2.SPEC, map=100))
