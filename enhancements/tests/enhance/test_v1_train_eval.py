"""Tests for V1's train/eval notebook (experiments/enhance/v1_goodphoto/train_eval/main.py).

Unit tests for every piece (training pairs, augmentation, compare block, loss, gradient sum, maps), checks that the
code copied from T0 and the pins stay identical to T0's, and CPU rehearsals of the real workers with a tiny stand-in
for RADIO: training on one rank, the same training split over two gloo ranks (must give the same weights), and the
evaluation (k = 0, 1, 2, 4; parity path) with the owner's shared evaluator.
"""

import hashlib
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
MAIN = ROOT / "experiments/enhance/v1_goodphoto/train_eval/main.py"
T0_MAIN = ROOT / "experiments/enhance/t0_fusion/main.py"
REPRO = Path(__file__).resolve().parents[3] / "methods/anomalyvfm"  # the AnomalyVFM reproduction, same files
UPSTREAM = REPRO / "third_party/AnomalyVFM"
FULLMETRICS = REPRO / "src/anomalyvfm_repro/fullmetrics.py"
SPEC = {"image_size": 32, "feat": 64, "grid": 4, "map": 8, "mean_kernel": 3, "micro": 2, "accum": 2, "steps": 2,
        "hidden": 8}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


v1 = _load(MAIN, "v1_main")


# ------------------------------------------------------------------ tiny stand-ins
class TinyRadio(torch.nn.Module):
    """AnomalyVFM's RADIO wrapper interface: model(x) -> (summary (B, 3D), tokens (B, G*G, D)); a frozen patch
    embedding (like RADIO) and a trainable mixing layer (like DoRA). No dropout, so split runs can be compared."""

    def __init__(self, d: int, size: int, patch: int = 8):
        super().__init__()
        self.size = size
        self.embed = torch.nn.Conv2d(3, d, patch, patch)
        self.embed.requires_grad_(False)
        self.mix = torch.nn.Linear(d, d)
        self.heads = torch.nn.Linear(d, 3 * d)

    def get_img_transform(self):
        import torchvision.transforms as T

        return T.Compose([T.Resize((self.size, self.size)), T.ToTensor()])

    def forward(self, x):
        t = self.embed(x).flatten(2).transpose(1, 2)
        t = t + self.mix(t)
        return self.heads(t.mean(1)), t


def tiny_builder(spec):
    dec = _load(UPSTREAM / "decoder.py", "anomalyvfm_decoder")
    model = TinyRadio(spec["feat"], spec["image_size"])
    return (model, dec.SimpleDecoder(spec["feat"], 1, 1), dec.SimplePredictor(spec["feat"] * 3),
            v1.make_compare_block(spec["feat"], spec["hidden"]), model.get_img_transform())


needs_upstream = pytest.mark.skipif(not UPSTREAM.exists(), reason="AnomalyVFM upstream tree not on this machine")
needs_fm = pytest.mark.skipif(not FULLMETRICS.exists(), reason="the owner's shared evaluator is not on this machine")


# ------------------------------------------------------------------ consistency with T0 and the pins
def test_copied_t0_functions_are_identical():
    t0 = _load(T0_MAIN, "t0_main_for_v1")
    for name in ("extract_tar", "visa_counts", "prepare_visa", "prepare_mpdd", "image_files", "check_ids"):
        assert inspect.getsource(getattr(v1, name)) == inspect.getsource(getattr(t0, name)), name
    # pick_references: same body, V1 only lets k vary (T0's default K_SHOT is 1)
    assert inspect.getsource(v1.pick_references).replace("k: int = 1", "k: int = K_SHOT") == \
        inspect.getsource(t0.pick_references)
    assert t0.K_SHOT == 1 and t0.SEEDS == v1.DRAW_SEEDS


def test_pins_equal_t0_and_bundle():
    t0 = _load(T0_MAIN, "t0_main_for_v1_pins")
    assert v1.VISA_TAR_SHA256 == t0.VISA_TAR_SHA256 and v1.VISA_SPLIT_SHA256 == t0.VISA_SPLIT_SHA256
    assert v1.BUNDLE_PINS[t0.FULLMETRICS_REL] == t0.FULLMETRICS_SHA256
    assert v1.BUNDLE_PINS[t0.SPOTDIFF_REL] == t0.SPOTDIFF_SHA256 and v1.SPOTDIFF_REL == t0.SPOTDIFF_REL


@pytest.mark.skipif(not REPRO.exists(), reason="owner's AnomalyVFM reproduction not in this checkout")
def test_bundle_pins_match_owner_files():
    for rel, want in v1.BUNDLE_PINS.items():
        local = REPRO / rel.removeprefix("repo/")
        assert v1.sha256_of(local) == want, rel


# ------------------------------------------------------------------ training pairs
def test_rank_names_one_rank_is_the_replay_order():
    names = [f"n{i:02d}" for i in range(16)]
    assert v1.rank_names(names, 2, 2, 4, 0, 1) == names


def test_rank_names_two_ranks_split_each_step():
    names = [f"n{i:02d}" for i in range(16)]  # 2 steps x 4 micro-batches x 2
    r0, r1 = (v1.rank_names(names, 2, 2, 4, r, 2) for r in (0, 1))
    assert r0 == names[0:4] + names[8:12] and r1 == names[4:8] + names[12:16]
    assert sorted(r0 + r1) == names


@pytest.mark.parametrize("args", [(16, 2, 2, 4, 0, 3), (8, 2, 2, 4, 0, 1)])
def test_rank_names_rejects_bad_splits(args):
    n, *rest = args
    with pytest.raises(ValueError):
        v1.rank_names([str(i) for i in range(n)], *rest)


def test_good_photo_path(tmp_path):
    synth, twins = tmp_path / "s", tmp_path / "t"
    sample = {"train/bad/00001.png", "train/ok/00001.png", "train/bad/00002.png", "train/ok/00003.png"}
    assert v1.good_photo_path("train/bad/00001.png", sample, synth, twins) == synth / "train/ok/00001.png"
    assert v1.good_photo_path("train/bad/00002.png", sample, synth, twins) == twins / "train/ok/00002.png"
    assert v1.good_photo_path("train/ok/00003.png", sample, synth, twins) == synth / "train/ok/00003.png"


def test_ref_plan_is_deterministic_and_drops_about_30_percent():
    names = [f"train/{'bad' if i % 2 else 'ok'}/{i:05d}.png" for i in range(4000)]
    plans = [v1.ref_plan(n)[0] for n in names]
    assert plans == [v1.ref_plan(n)[0] for n in names]
    assert 0.27 < 1 - sum(plans) / len(plans) < 0.33


def test_augment_reference_is_reproducible_and_keeps_size():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (40, 56, 3), dtype=np.uint8))
    a = v1.augment_reference(img, v1.ref_plan("train/ok/00001.png")[1])
    b = v1.augment_reference(img, v1.ref_plan("train/ok/00001.png")[1])
    c = v1.augment_reference(img, v1.ref_plan("train/ok/00002.png")[1])
    assert a.size == img.size and a.mode == "RGB"
    assert np.array_equal(np.asarray(a), np.asarray(b)) and not np.array_equal(np.asarray(a), np.asarray(c))


# ------------------------------------------------------------------ compare block maths
def test_robust_z_exact():
    s = torch.tensor([[1.0, 2.0, 3.0, 4.0, 100.0]])
    z = v1.robust_z(s)  # median 3, MAD median(|-2,-1,0,1,97|) = 1
    assert torch.allclose(z, (s - 3.0) / (1.4826 + v1.MAD_EPS))


def test_nn_match_exact_and_chunk_invariant():
    g = torch.Generator().manual_seed(0)
    q = torch.nn.functional.normalize(torch.randn(50, 16, generator=g), dim=1)
    bank = torch.nn.functional.normalize(torch.randn(300, 16, generator=g), dim=1)
    s, idx = v1.nn_match(q, bank)
    sim = q @ bank.T
    assert torch.equal(idx, sim.argmax(1)) and torch.allclose(s, 1 - sim.max(1).values)
    s2, idx2 = v1.nn_match(q, bank, chunk=7)
    assert torch.equal(idx, idx2) and torch.allclose(s, s2)
    s3, _ = v1.nn_match(q, q)  # every row matches itself
    assert torch.allclose(s3, torch.zeros(50), atol=1e-6)


def test_compare_block_starts_as_identity_but_learns():
    torch.manual_seed(0)
    blk = v1.make_compare_block(8, 4)
    fq = torch.randn(2, 8, 3, 3, requires_grad=True)
    bank = torch.nn.functional.normalize(torch.randn(20, 8), dim=1)
    c, extra, z = blk(fq, [bank, None])
    assert torch.equal(c, torch.zeros_like(c)) and torch.equal(extra, torch.zeros(2))
    assert torch.equal(z[1], torch.zeros(3, 3)) and z[0].abs().sum() > 0
    ((c * torch.randn_like(c)).sum() + extra.sum()).backward()  # any loss that reads c and extra
    assert blk.w2.weight.grad.abs().sum() > 0 and blk.img.weight.grad.abs().sum() > 0


def test_code_config_loss_matches_train_py_formula():
    from torchvision.ops import sigmoid_focal_loss

    g = torch.Generator().manual_seed(1)
    m, c = torch.randn(2, 1, 6, 6, generator=g), torch.randn(2, 1, 6, 6, generator=g)
    gt = (torch.rand(2, 1, 6, 6, generator=g) > 0.7).float()
    s, y = torch.randn(2, generator=g), torch.tensor([0.0, 1.0])
    total, li, lm = v1.code_config_loss(m, c, gt, s, y)
    inner = 5 * sigmoid_focal_loss(m, gt, reduction="none") + torch.nn.L1Loss(reduction="none")(
        m.sigmoid().clip(0.1, 0.9), gt)
    big = 1 + c.exp()
    ref_mask = (big * inner - 0.1 * big.log()).mean()
    assert torch.allclose(lm, ref_mask) and torch.allclose(li, sigmoid_focal_loss(s, y, reduction="mean"))
    assert torch.allclose(total, li + lm)


def test_allreduce_grads_sums_and_fills_missing():
    class TwoRanks:  # stands for dist: the other rank holds the same gradient, so the sum doubles it
        @staticmethod
        def all_reduce(t):
            t.mul_(2)

    a, b = torch.nn.Parameter(torch.ones(3)), torch.nn.Parameter(torch.ones(2, 2))
    a.grad = torch.tensor([1.0, 2.0, 3.0])
    v1.allreduce_grads([a, b], TwoRanks)
    assert torch.equal(a.grad, torch.tensor([2.0, 4.0, 6.0])) and torch.equal(b.grad, torch.zeros(2, 2))


def test_postprocess_maps_matches_test_py():
    logits = torch.randn(3, 1, 8, 8)
    got = v1.postprocess_maps(logits, 8, 5)
    want = torch.nn.AvgPool2d((5, 5), 1, 2)(torch.nn.functional.interpolate(logits.sigmoid(), (8, 8)).squeeze(1))
    assert got.shape == (3, 8, 8) and torch.allclose(got, want)


@needs_upstream
def test_trainable_state_round_trip():
    torch.manual_seed(0)
    a = tiny_builder(SPEC)[:4]
    torch.manual_seed(1)
    b = tiny_builder(SPEC)[:4]
    state = v1.trainable_state(*a)
    assert "embed.weight" not in state["model"] and "mix.weight" in state["model"]
    v1.load_trainable(state, *b)
    for m_a, m_b in zip(a[1:], b[1:]):
        for (k, x), (_, y) in zip(m_a.state_dict().items(), m_b.state_dict().items()):
            assert torch.equal(x, y), k
    state["model"]["nope"] = torch.zeros(1)
    with pytest.raises(RuntimeError):
        v1.load_trainable(state, *b)


def test_parity_verdict():
    good = {"dataset": "visa", "class": "candle", "score_max_abs": 1e-4, "map_mean_abs": 1e-4, "map_max_abs": 1e-3}
    assert v1.parity_verdict([good]) == (True, "ok")
    assert v1.parity_verdict([dict(good, map_max_abs=0.2)])[0] is False
    assert v1.parity_verdict([])[0] is False


# ------------------------------------------------------------------ rehearsals of the workers
def _photo(rng, defect: bool, size: int = 64):
    img = np.full((size, size, 3), 120, dtype=np.uint8) + rng.integers(0, 20, (size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=bool)
    if defect:
        y, x = rng.integers(8, size - 24, 2)
        img[y:y + 12, x:x + 12] = 20
        mask[y:y + 12, x:x + 12] = True
    return img, mask


def _training_data(tmp_path):
    """8 training names (2 steps x 2 micro-batches x 2) in the released layout; twins of 2 defects in twins/."""
    rng = np.random.default_rng(0)
    synth, twins = tmp_path / "synth", tmp_path / "twins"
    names = []
    for i in range(8):
        kind = "bad" if i % 2 else "ok"
        idx = 1 if i == 0 else i  # the first normal draw is the twin of the first defect draw (drawn twice-ish)
        name = f"train/{kind}/{idx:05d}.png"
        names.append(name)
        img, mask = _photo(rng, kind == "bad")
        (synth / name).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(synth / name)
        if kind == "bad":
            gt = synth / name.replace("train", "ground_truth")
            gt.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((mask * 255).astype(np.uint8)).save(gt)
            if i != 1:  # bad/00001's twin is a draw (synth/); the other twins were fetched (twins/)
                (twins / f"train/ok/{idx:05d}.png").parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(_photo(rng, False)[0]).save(twins / f"train/ok/{idx:05d}.png")
    (tmp_path / "samples.txt").write_text("\n".join(names) + "\n")
    return synth, twins, tmp_path / "samples.txt"


def _train_args(tmp_path, out):
    synth, twins, samples = _training_data(tmp_path)
    return Namespace(spec=dict(SPEC), out=str(out), cpu=True, tree=None, synth=str(synth), twins=str(twins),
                     samples=str(samples), workers=0)


@needs_upstream
def test_train_rehearsal_one_rank(tmp_path):
    result = v1.train_worker(_train_args(tmp_path, tmp_path / "out"), builder=tiny_builder)
    assert result["steps"] == 2
    log = (tmp_path / "out" / "train_log.csv").read_text().splitlines()
    assert len(log) == 3 and "w2_norm" in log[0]
    state = torch.load(tmp_path / "out" / "v1_trainable.pt")
    assert state["compare"]["w2.weight"].abs().sum() > 0  # the compare block left zero: gradients reached it


def _rank_entry(rank: int, world: int, port: int, args) -> None:
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    v1.train_worker(args, builder=tiny_builder)


@needs_upstream
def test_two_gloo_ranks_give_the_one_rank_weights(tmp_path):
    import torch.multiprocessing as mp

    one = _train_args(tmp_path / "a", tmp_path / "a" / "out")
    v1.train_worker(one, builder=tiny_builder)
    two = _train_args(tmp_path / "b", tmp_path / "b" / "out")
    port = 29500 + os.getpid() % 1000
    mp.spawn(_rank_entry, args=(2, port, two), nprocs=2, join=True)
    a = torch.load(tmp_path / "a" / "out" / "v1_trainable.pt")
    b = torch.load(tmp_path / "b" / "out" / "v1_trainable.pt")
    for part in a:
        for k in a[part]:
            assert torch.allclose(a[part][k], b[part][k], atol=1e-6, rtol=0), (part, k)


def _eval_data(tmp_path, fm):
    """Two classes (one per dataset) with 4 train/good photos and 4 + 4 test photos; P7-format maps files."""
    rng = np.random.default_rng(5)
    roots, zmaps, classes = {}, {}, {"mpdd": ["bracket"], "visa": ["candle"]}
    for ds, (cls,) in classes.items():
        root = tmp_path / ds
        roots[ds] = str(root)
        for i in range(4):
            p = root / cls / "train" / "good" / f"{i:03d}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(_photo(rng, False)[0]).save(p)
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
def test_eval_rehearsal_v1_weights(tmp_path):
    v1.train_worker(_train_args(tmp_path / "t", tmp_path / "t" / "out"), builder=tiny_builder)
    fm = v1.load_module(FULLMETRICS, "fullmetrics_test")
    roots, zmaps, classes = _eval_data(tmp_path / "e", fm)
    args = Namespace(spec=dict(SPEC), out=str(tmp_path / "eval"), cpu=True, tree=None, fm=str(FULLMETRICS),
                     weights=str(tmp_path / "t" / "out" / "v1_trainable.pt"), roots=json.dumps(roots),
                     zmaps=json.dumps(zmaps), classes=json.dumps(classes), seeds=json.dumps([42, 43]),
                     k_list=json.dumps([0, 1, 2, 4]))
    res = v1.eval_worker(args, builder=tiny_builder)
    assert res["image_rows"] == 2 * (1 + 3 * 2)  # per class: k=0 once, k=1,2,4 for 2 seeds
    assert res["pixel_rows"] == 2 * 3  # k=0, k=1 and k=4 for seed 42
    with open(tmp_path / "eval" / "metrics_image.csv", newline="") as f:
        rows = list(__import__("csv").DictReader(f))
    assert all(0 <= float(r["I-AUROC"]) <= 100 for r in rows)
    summary = v1.summarise(tmp_path / "eval" / "metrics_image.csv", {"mpdd": 50.0, "visa": 50.0})
    assert set(summary) >= {"mpdd/k0", "mpdd/k1", "visa/k4", "zero_shot_guard_pass", "gain_k1_vs_anomalyvfm"}


@needs_upstream
@needs_fm
def test_eval_rehearsal_parity_path(tmp_path):
    from safetensors.torch import save_file

    fm = v1.load_module(FULLMETRICS, "fullmetrics_test2")
    roots, zmaps, _ = _eval_data(tmp_path / "e", fm)
    model, dec, pred, _, _ = tiny_builder(SPEC)
    tensors = {f"model.{k}": v for k, v in model.state_dict().items()}
    tensors.update({f"decoder.{k}": v for k, v in dec.state_dict().items()})
    tensors.update({f"predictor.{k}": v for k, v in pred.state_dict().items()})
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp_path / "released.safetensors"))
    args = Namespace(spec=dict(SPEC), out=str(tmp_path / "par"), cpu=True, tree=None, fm=str(FULLMETRICS),
                     weights=str(tmp_path / "released.safetensors"), roots=json.dumps(roots), zmaps=json.dumps(zmaps),
                     classes=json.dumps({"visa": ["candle"]}), seeds=json.dumps([42]), k_list=json.dumps([0]))
    res = v1.eval_worker(args, builder=tiny_builder)
    par = json.loads((tmp_path / "par" / "parity.json").read_text())
    assert len(par) == 1 and set(par[0]) >= {"score_max_abs", "map_mean_abs", "map_max_abs", "i_auroc_p7"}
    assert res["pixel_rows"] == 0 and v1.parity_verdict(par)[0] is False  # random weights cannot match P7
