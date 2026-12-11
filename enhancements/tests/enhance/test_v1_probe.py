"""Tests for the probe notebook (experiments/enhance/v1_goodphoto/probe/; registry EXP-V1p-probe).

What is checked: the code copied from the pack and from V2 stays identical and the constants agree with the pack; the
position-aware residual does what P1 needs on exact toy token grids (finds a shift and a rotation, sees a part moved
to a place where match-anywhere still finds it, tolerates a one-token displacement, falls back at the border); the
summary cosine, token preparation and image signals are exact; a CPU rehearsal with a tiny RADIO stand-in (blocks and
prefix tokens, like RADIO's timm ViT) shows that encode_taps and view_taps return V1's own tokens, that V1's
probabilities equal the pack's on the same data (the notebook's parity gate), that more good photos never raise a
residual, and that every output is complete; the parity gate and the analysis rules work on toy files; the Kaggle copy
is what make_kernel writes.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import importlib.util
import json
import re
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/enhance/v1_goodphoto/probe"
PROBE, MAKE, ANALYSE, KAGGLE = HERE / "probe.py", HERE / "make_kernel.py", HERE / "analyse.py", HERE / "kaggle"
PACK = ROOT / "experiments/enhance/v1_goodphoto/pack/pack.py"
V2_FILE = ROOT / "experiments/enhance/v2_maps/main.py"
V1_FILE = ROOT / "experiments/enhance/v1_goodphoto/train_eval/main.py"
V1_HELPERS = ROOT / "tests/enhance/test_v1_train_eval.py"
PACK_TESTS = ROOT / "tests/enhance/test_v1_pack.py"
PACK_STATUS = ROOT / "outputs/enhance/v1c/full-v2/v1c/STATUS.json"
COPIED_PACK = ("sha256_of", "single", "extract_tar", "extract_zip", "prepare_mvtec", "prepare_btad", "image_files",
               "check_ids", "normal_train_dir", "load_v1", "patched_v1", "_link", "btad_view", "logit_parts",
               "score_one", "read_rows", "merge_workers")
COPIED_V2 = ("radio_vit", "TapRecorder")
TINY_SIGNALS = ("v1", "any", "pos", "pos_max", "sum", "mid2_any", "mid2_pos", "mid3_any", "mid3_pos")
TINY_PLAN = {"draws": [42, 43], "k": [1, 4], "shift": 1, "win": 1}  # the tiny grid is 4 x 4, so shifts of +-1


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pr = _load(PROBE, "v1p_probe")
mk = _load(MAKE, "v1p_make_kernel")
an = _load(ANALYSE, "v1p_analyse")
pk = _load(PACK, "v1p_pack_for_tests")
torch_available = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None
needs_torch = pytest.mark.skipif(not torch_available, reason="torch/torchvision not installed")


def _defs(path: Path) -> dict[str, str]:
    src = path.read_text()
    return {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def _assigned(path: Path, name: str):
    """The literal value of a top-level `name = <literal>` in a file (without importing it)."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


# ------------------------------------------------------------------ copies, pins, constants
def test_copied_pack_and_v2_code_is_identical():
    ours, pack, v2 = _defs(PROBE), _defs(PACK), _defs(V2_FILE)
    for name in COPIED_PACK:
        assert ours[name] == pack[name], name
    for name in COPIED_V2:
        assert ours[name] == v2[name], name


def test_constants_agree_with_the_pack_and_v1():
    for name in ("DATASETS", "GPU_DATASETS", "DRAWS", "RIGHT", "NORMAL_DIRS", "IMAGE_EXT", "MVTEC_TAR_SHA256",
                 "BTAD_ZIP_SHA256", "V1_FILE_SHA256", "V1_RUN"):
        assert getattr(pr, name) == getattr(pk, name), name
    assert pr.V1_FILE_SHA256 == hashlib.sha256(V1_FILE.read_bytes()).hexdigest()
    assert pr.TOP_FRAC == _assigned(V1_FILE, "TOP_FRAC")
    assert pr.V1_SOURCE_B64 is None and pr.MODE == "full"
    assert pr.PLAN == {"draws": list(pr.DRAWS), "k": list(pr.K_PROBE), "shift": pr.SHIFT, "win": pr.WIN}
    assert [int(b) + 1 for b in pr.TAP_BLOCKS] == [12, 18]
    assert pr.SIGNALS == ("v1", "any", "pos", "pos_max", "sum", "mid12_any", "mid12_pos", "mid18_any", "mid18_pos")


def test_pack_run_identity_is_the_measured_pack_run():
    if not PACK_STATUS.exists():
        pytest.skip("the pack run's outputs are not on this machine")
    status = json.loads(PACK_STATUS.read_text())
    assert status["ok"] is True and status["started_utc"] == pr.PACK_RUN["started_utc"]
    assert status["v1_weights"]["run_started_utc"] == pr.V1_RUN["started_utc"]


def test_registry_entry_exists_and_matches_the_rules():
    text = (ROOT / "experiments/registry.yaml").read_text()
    assert "- id: EXP-V1p-probe" in text
    entry = text.split("- id: EXP-V1p-probe", 1)[1]
    assert "{0, 0.5, 1, 2, 5, 10, 20, 50, 100}" in entry and tuple(an.LAMBDAS) == (0, 0.5, 1, 2, 5, 10, 20, 50, 100)
    assert "more than 0.5" in entry and an.LOSS_MAX == 0.5
    assert "at least 10 points" in entry and an.HARD_GAIN == 10.0
    assert "> 1e-4" in entry and pr.PARITY_TOL == 1e-4


# ------------------------------------------------------------------ position-aware residual on toy grids
def _grid(g: int = 6, d: int = 64, seed: int = 0):
    import torch

    gen = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(g, g, d, generator=gen), dim=-1)


def _flat(grid):
    return grid.reshape(-1, grid.shape[-1])


@needs_torch
def test_alignment_finds_a_shift_and_the_aligned_residual_is_zero():
    import torch

    ref = _grid()
    q = torch.cat([_grid(seed=1)[:1], ref[:-1]])  # q(y, x) = ref(y - 1, x) for y >= 1; row 0 is new
    maps = pr.photo_maps(_flat(q), _flat(ref)[None], [], [], shift=2, win=1)
    sim4 = (_flat(q) @ _flat(ref)[None].transpose(1, 2)).reshape(-1, 6, 6, 6, 6)
    assert pr.best_alignment(sim4, 2) == (0, -1, 0)
    assert maps["pos"][1:].abs().max() < 1e-5  # every shifted row has its exact partner at the aligned place
    assert maps["pos"][0].min() > 0.3  # the new row has no partner anywhere near


@needs_torch
def test_a_part_moved_elsewhere_is_seen_by_pos_but_not_by_match_anywhere():
    ref = _grid()
    q = ref.clone()
    q[1, 1] = ref[4, 4]  # a part that exists in the good photo, but 3 tokens away from where it belongs
    maps = pr.photo_maps(_flat(q), _flat(ref)[None], [], [], shift=1, win=1)
    assert maps["any"][1, 1] < 1e-5  # match-anywhere finds the token at (4, 4): blind to the move
    assert maps["pos"][1, 1] > 0.3  # no such token within one token of (1, 1)
    others = maps["pos"].clone()
    others[1, 1] = 0
    assert others.abs().max() < 1e-5


@needs_torch
def test_window_absorbs_a_one_token_displacement():
    ref = _grid()
    q = ref.clone()
    q[2, 2] = ref[3, 3]  # one token away diagonally: inside the 3 x 3 window
    assert pr.photo_maps(_flat(q), _flat(ref)[None], [], [], shift=1, win=1)["pos"].abs().max() < 1e-5
    assert pr.photo_maps(_flat(q), _flat(ref)[None], [], [], shift=1, win=0)["pos"][2, 2] > 0.3


@needs_torch
def test_alignment_picks_the_rotated_view():
    import torch

    ref = _grid()
    views = torch.stack([_flat(torch.rot90(ref, r, dims=(0, 1))) for r in range(4)])
    q = torch.rot90(ref, 1, dims=(0, 1))
    sim4 = (_flat(q) @ views.transpose(1, 2)).reshape(-1, 6, 6, 6, 6)
    assert pr.best_alignment(sim4, 2) == (1, 0, 0)
    assert pr.photo_maps(_flat(q), views, [], [], shift=2, win=1)["pos"].abs().max() < 1e-5


@needs_torch
def test_window_residual_falls_back_to_match_anywhere_outside_the_grid():
    ref, q = _grid(), _grid(seed=2)
    sim4v = (_flat(q) @ _flat(ref).T).reshape(6, 6, 6, 6)
    res = pr.window_residual(sim4v, -3, 0, 1)  # rows 0 and 1 map to rows -4..-1: no partner in the grid
    anywhere = 1 - sim4v.flatten(2).max(dim=2).values
    assert (res[:2] == anywhere[:2]).all()
    y, x = 4, 2  # maps to rows 0..2, columns 1..3
    assert abs(float(res[y, x]) - float(1 - sim4v[y, x, 0:3, 1:4].max())) < 1e-6


@needs_torch
def test_shift_scores_refuses_no_overlap_and_ties_go_to_the_first():
    import torch

    with pytest.raises(ValueError, match="no overlap"):
        pr.shift_scores(torch.zeros(1, 3, 3, 3, 3), 3)
    assert pr.best_alignment(torch.zeros(2, 4, 4, 4, 4), 1) == (0, -1, -1)
    s = pr.shift_scores(torch.ones(1, 4, 4, 4, 4), 1)
    assert s.shape == (1, 3, 3) and bool((s == 1).all())


@needs_torch
def test_photo_maps_refuses_a_non_square_grid():
    import torch

    with pytest.raises(ValueError, match="square"):
        pr.photo_maps(torch.ones(5, 4), torch.ones(1, 5, 4), [], [], shift=1, win=1)


@needs_torch
def test_mid_layer_maps_reuse_the_final_layer_alignment():
    import torch

    ref = _grid()
    q = torch.cat([_grid(seed=1)[:1], ref[:-1]])  # final layer: shifted by one row
    mid_ref = _grid(seed=5)
    mid_q = torch.cat([_grid(seed=6)[:1], mid_ref[:-1]])  # the mid layer shifted the same way
    maps = pr.photo_maps(_flat(q), _flat(ref)[None], [_flat(mid_q).half()], [_flat(mid_ref).half()[None]], 2, 1)
    assert set(maps) == {"any", "pos", "mid0_any", "mid0_pos"}
    assert maps["mid0_pos"][1:].abs().max() < 2e-3  # fp16 tokens: exact partners up to rounding
    assert maps["mid0_any"][1:].abs().max() < 2e-3


# ------------------------------------------------------------------ small pieces
@needs_torch
def test_summary_cos_weighs_the_three_parts_equally():
    import torch

    a = torch.randn(12)
    b = a.clone()
    b[4:8] *= 100  # a part's scale does not matter
    assert abs(float(pr.summary_cos(a, b)) - 1) < 1e-6
    c = a.clone()
    c[:4] = -a[:4]  # one part opposite: (-1 + 1 + 1) / 3
    assert abs(float(pr.summary_cos(a, c)) - 1 / 3) < 1e-6
    assert pr.summary_cos(a, torch.stack([a, c])).shape == (2,)


@needs_torch
def test_prep_tap_centres_normalises_and_stores_half_on_cpu():
    import torch

    t = torch.randn(2, 5, 8) * 3 + 7  # a common offset, as mid-layer channels have
    out = pr.prep_tap(t)
    assert out.dtype == torch.float16 and out.device.type == "cpu" and out.shape == (2, 5, 8)
    assert out.float().mean(-1).abs().max() < 2e-3 and (out.float().norm(dim=-1) - 1).abs().max() < 2e-3


@needs_torch
def test_image_signals_combine_good_photos_by_the_minimum():
    import torch

    v1 = pr.load_v1(V1_FILE, "v1_for_probe_signals")
    names = ("any", "pos", "mid0_any", "mid0_pos", "mid1_any", "mid1_pos")
    a = {n: torch.zeros(10, 10) for n in names}  # 100 tokens: the top 1% is the largest value
    b = {n: torch.zeros(10, 10) for n in names}
    a["any"][0, 0], b["any"][0, 0] = 0.8, 0.3
    a["pos"][1, 1], b["pos"][2, 2] = 0.6, 0.9
    a["mid1_pos"][3, 3] = 0.4
    one = pr.image_signals(v1, [a, b], [0.9, 0.95], 1)
    two = pr.image_signals(v1, [a, b], [0.9, 0.95], 2)
    assert one["any"] == pytest.approx(0.8) and two["any"] == pytest.approx(0.3)
    assert one["pos"] == pytest.approx(0.6) and two["pos"] == pytest.approx(0.0)  # min over photos, token by token
    assert one["pos_max"] == pytest.approx(0.6) and two["pos_max"] == pytest.approx(0.0)
    assert one["sum"] == pytest.approx(0.1) and two["sum"] == pytest.approx(0.05)
    assert one["mid18_pos"] == pytest.approx(0.4) and two["mid18_pos"] == pytest.approx(0.0)
    assert set(one) == set(pr.SIGNALS) - {"v1"}


def test_setting_keys():
    assert pr.setting(4, 42) == "4|42"


# ------------------------------------------------------------------ parity gate (no torch)
def _sig_npz(path: Path, ids, settings, probs) -> Path:
    import numpy as np

    np.savez(path, ids=np.asarray(ids, dtype=str), labels=np.zeros(len(ids), dtype=np.uint8),
             settings=np.asarray(settings), signals=np.asarray(["v1"]),
             values=np.zeros((len(ids), len(settings), 1), dtype=np.float32), v1_prob=np.asarray(probs, np.float32))
    return path


def _pack_npz(path: Path, ids, settings, scores) -> Path:
    import numpy as np

    np.savez(path, ids=np.asarray(ids, dtype=str), settings=np.asarray(settings),
             scores=np.asarray(scores, np.float32))
    return path


def test_parity_with_pack_exact_tolerance_missing_and_order(tmp_path):
    pytest.importorskip("numpy")
    (tmp_path / "p").mkdir()
    (tmp_path / "s").mkdir()
    ids = ["/a/test/good/0.png", "/a/test/bad/1.png"]
    ours = _sig_npz(tmp_path / "s" / "mpdd__a.npz", ids, ["1|42", "4|42"], [[0.1, 0.2], [0.3, 0.4]])
    theirs = _pack_npz(tmp_path / "p" / "mpdd__a.npz", ids, ["base|0|", "base|1|42", "base|4|42", "zt|1|"],
                       [[0.5, 0.1, 0.2, 0.9], [0.5, 0.3, 0.4, 0.9]])
    ok = pr.parity_with_pack([ours], {ours.name: theirs})
    assert ok["ok"] and ok["n"] == 4 and ok["max_abs"] == 0.0 and ok["classes"] == 1
    off = _pack_npz(tmp_path / "p" / "off.npz", ids, ["base|1|42", "base|4|42"], [[0.1, 0.2], [0.3, 0.4003]])
    bad = pr.parity_with_pack([ours], {ours.name: off})
    assert not bad["ok"] and bad["worst"] == "mpdd__a/4|42" and bad["max_abs"] == pytest.approx(3e-4, abs=1e-6)
    missing = pr.parity_with_pack([ours], {})
    assert not missing["ok"] and missing["missing"] == ["mpdd__a.npz"]
    swapped = _pack_npz(tmp_path / "p" / "sw.npz", ids[::-1], ["base|1|42"], [[0.1], [0.3]])
    with pytest.raises(RuntimeError, match="order"):
        pr.parity_with_pack([ours], {ours.name: swapped})


# ------------------------------------------------------------------ make_kernel
def test_render_embeds_v1_and_sets_mode_only():
    text = mk.render("smoke")
    b64 = re.search(r'^V1_SOURCE_B64 = "([A-Za-z0-9+/=]+)"', text, re.MULTILINE).group(1)
    assert base64.b64decode(b64) == V1_FILE.read_bytes()
    changed = [(a, b) for a, b in zip(PROBE.read_text().splitlines(), text.splitlines()) if a != b]
    assert len(changed) == 2 and changed[0][1].startswith('MODE = "smoke"')
    with pytest.raises(ValueError):
        mk.render("tiny")


def test_committed_kaggle_copy_is_what_make_kernel_writes():
    copy = (KAGGLE / "main.py").read_text()
    mode = re.search(r'^MODE = "(\w+)"', copy, re.MULTILINE).group(1)
    assert copy == mk.render(mode)
    assert json.loads((KAGGLE / "kernel-metadata.json").read_text()) == mk.METADATA


def test_metadata_sources_cover_every_input_the_notebook_reads():
    sources = set(mk.METADATA["kernel_sources"])
    assert {"nanonanite/defectlens-v1-goodphoto", "nanonanite/defectlens-v1c-pack", "nanonanite/anomalyvfm-repro-gpu8",
            "nanonanite/anomalyvfm-repro-weights", "nanonanite/adaptclip-repro-data",
            "nanonanite/adaptclip-repro-data2"} <= sources
    assert mk.METADATA["dataset_sources"] == ["nanonanite/anomalyvfm-repro-code"]
    assert mk.METADATA["id"] == "nanonanite/defectlens-v1p-probe" and mk.METADATA["enable_gpu"] == "true"


# ------------------------------------------------------------------ CPU rehearsal (tiny RADIO stand-in with blocks)
def _tiny():
    """V1's test helpers (SPEC, decoder tree, evaluator, photos) and a builder whose model has RADIO's ViT layout
    (net.model.blocks, patch_generator.num_skip). Seeded: the frozen patch embedding is random and not saved."""
    import torch
    import torchvision.transforms as T

    h = _load(V1_HELPERS, "v1_test_helpers_for_probe")

    class ViT(torch.nn.Module):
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

    class Radio(torch.nn.Module):
        def __init__(self, d: int, size: int):
            super().__init__()
            self.size = size
            self.net = torch.nn.Module()
            self.net.add_module("model", ViT(d))
            self.heads = torch.nn.Linear(d, 3 * d)

        def get_img_transform(self):
            return T.Compose([T.Resize((self.size, self.size)), T.ToTensor()])

        def forward(self, x):
            t = self.net.model(x)
            skip = self.net.model.patch_generator.num_skip
            return self.heads(t[:, :skip].mean(1)), t[:, skip:]

    dec = _load(h.UPSTREAM / "decoder.py", "anomalyvfm_decoder_probe")

    def build(spec):
        torch.manual_seed(0)
        model = Radio(spec["feat"], spec["image_size"])
        return (model, dec.SimpleDecoder(spec["feat"], 1, 1), dec.SimplePredictor(spec["feat"] * 3),
                h.v1.make_compare_block(spec["feat"], spec["hidden"]), model.get_img_transform())

    return h, build


def _weights(h, build, path: Path) -> Path:
    """V1-format trainable weights with a compare block that is not zero, so the photo moves V1's score."""
    import torch

    model, decoder, predictor, compare, _ = build(h.SPEC)
    torch.manual_seed(1)
    with torch.no_grad():
        for p in compare.parameters():
            p.normal_(0, 0.2)
    torch.save(h.v1.trainable_state(model, decoder, predictor, compare), path)
    return path


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory):
    """The pack's two rehearsal classes (MPDD-layout bracket, BTAD-layout 01), scored by the pack (base, draws 42-43)
    and by the probe (TINY_PLAN) with the same tiny model and weights."""
    if not torch_available:
        pytest.skip("torch/torchvision not installed")
    h, build = _tiny()
    if not (h.UPSTREAM.exists() and h.FULLMETRICS.exists()):
        pytest.skip("AnomalyVFM upstream tree or the shared evaluator is not on this machine")
    tp = _load(PACK_TESTS, "v1p_pack_tests")
    tmp = tmp_path_factory.mktemp("probe")
    weights = _weights(h, build, tmp / "weights.pt")
    roots, zmaps, classes = tp._pack_data(tmp / "e", h)
    common = {"spec": dict(h.SPEC), "cpu": True, "tree": None, "fm": str(h.FULLMETRICS), "weights": str(weights),
              "roots": json.dumps(roots), "zmaps": json.dumps(zmaps), "classes": json.dumps(classes)}
    v1 = pr.patched_v1(V1_FILE, "v1_probe_rehearsal")
    pk_plan = {"draws": [42, 43], "k_base": [1, 2, 4], "k_rot": [1], "k_big": [1], "k_zt": [1]}
    pk.pack_worker(Namespace(out=str(tmp / "pack"), big={"image_size": 48, "grid": 6, "map": 12}, plan=pk_plan,
                             **common), pk.patched_v1(V1_FILE, "v1_pack_for_probe"), builder=build)
    saved = (pr.TAP_BLOCKS, pr.SIGNALS)
    pr.TAP_BLOCKS, pr.SIGNALS = (1, 2), TINY_SIGNALS  # the stand-in has 4 blocks
    try:
        result = pr.probe_worker(Namespace(out=str(tmp / "probe"), plan=dict(TINY_PLAN), **common), v1, builder=build)
    finally:
        pr.TAP_BLOCKS, pr.SIGNALS = saved
    return {"h": h, "build": build, "tmp": tmp, "v1": v1, "result": result, "roots": roots}


@needs_torch
def test_rehearsal_v1_scores_equal_the_packs_exactly(rehearsal):
    tmp = rehearsal["tmp"]
    files = sorted((tmp / "probe" / "signals").glob("*.npz"))
    parity = pr.parity_with_pack(files, {f.name: f for f in (tmp / "pack" / "scores").glob("*.npz")})
    assert parity["ok"] and parity["max_abs"] == 0.0 and parity["classes"] == 2
    assert parity["n"] == 2 * 10 * len(TINY_PLAN["draws"]) * len(TINY_PLAN["k"])


@needs_torch
def test_rehearsal_outputs_are_complete(rehearsal):
    np = pytest.importorskip("numpy")
    tmp = rehearsal["tmp"]
    assert rehearsal["result"] == {"photos": 20, "classes": 2}
    for name in ("mpdd__bracket.npz", "btad__01.npz"):
        z = np.load(tmp / "probe" / "signals" / name)
        assert list(z["settings"]) == ["1|42", "4|42", "1|43", "4|43"]
        assert tuple(z["signals"]) == TINY_SIGNALS
        assert z["values"].shape == (10, 4, len(TINY_SIGNALS)) and z["v1_prob"].shape == (10, 4)
        assert np.isfinite(z["values"]).all() and np.isfinite(z["v1_prob"]).all()
        assert np.abs(1 / (1 + np.exp(-z["values"][..., 0])) - z["v1_prob"]).max() < 1e-5  # v1 = V1's logit
        assert sorted(z["labels"].tolist()) == [0] * 5 + [1] * 5
    assert len(pr.read_rows(tmp / "probe" / "timing.csv")) == 2


@needs_torch
def test_rehearsal_more_good_photos_never_raise_a_residual(rehearsal):
    np = pytest.importorskip("numpy")
    for f in (rehearsal["tmp"] / "probe" / "signals").glob("*.npz"):
        z = np.load(f)
        keys = list(z["settings"])
        for draw in TINY_PLAN["draws"]:
            one, four = z["values"][:, keys.index(f"1|{draw}"), 1:], z["values"][:, keys.index(f"4|{draw}"), 1:]
            assert (four <= one + 1e-6).all(), f.name  # min over more photos, token by token (and summary: max cos)


@needs_torch
def test_encode_taps_returns_v1s_tokens_and_the_right_taps(rehearsal):
    import torch
    from PIL import Image

    h, build = rehearsal["h"], rehearsal["build"]
    v1 = rehearsal["v1"]
    model, _, _, _, tf = build(h.SPEC)
    model.eval()
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(3)
    photos = [Image.fromarray(h._photo(rng, i % 3 == 0)[0]) for i in range(10)]  # 10 photos: batches of 8 and 2
    rec = pr.TapRecorder(model, (1, 2))
    summ, toks, taps = pr.encode_taps(v1, model, tf, rec, photos, torch.device("cpu"))
    s2, t2 = v1.encode(model, tf, photos, torch.device("cpu"))
    assert torch.equal(summ, s2) and torch.equal(toks, t2)
    assert [t.shape for t in taps] == [(10, 16, h.SPEC["feat"])] * 2 and taps[0].dtype == torch.float16
    _, _, tail = pr.encode_taps(v1, model, tf, rec, photos[8:], torch.device("cpu"))  # the same second batch
    assert torch.equal(tail[1], taps[1][8:])
    x = torch.stack([tf(p) for p in photos[:8]])  # the first batch by hand: block 2's own output, prefix dropped
    with torch.no_grad():
        vit = model.net.model
        t = torch.cat([vit.prefix.expand(8, -1, -1), vit.embed(x).flatten(2).transpose(1, 2)], 1)
        for b in vit.blocks[:2]:
            t = t + 0.1 * b(t)
        want = pr.prep_tap(vit.blocks[2](t)[:, 2:])
    assert (taps[1][:8].float() - want.float()).abs().max() < 1e-3


@needs_torch
def test_view_taps_tokens_are_the_packs_bank_views(rehearsal):
    import torch

    h, build, v1 = rehearsal["h"], rehearsal["build"], rehearsal["v1"]
    model, _, _, _, tf = build(h.SPEC)
    model.eval()
    rec = pr.TapRecorder(model, (1, 2))
    photo = min((Path(rehearsal["roots"]["mpdd"]) / "bracket" / "train" / "good").glob("*.png"))
    for angle in pr.RIGHT:
        tokens, summary, taps = pr.view_taps(v1, model, tf, rec, photo, angle, torch.device("cpu"))
        assert torch.equal(tokens, pk.encode_view(v1, model, tf, photo, angle, torch.device("cpu")))
        assert len(taps) == 2 and taps[0].shape == (16, h.SPEC["feat"])
        assert torch.equal(summary, v1.encode(model, tf, [photo], torch.device("cpu"), rot90=angle // 90)[0][0])
        rec.take()  # drops the reference encode's taps above
    with pytest.raises(ValueError, match="right-angle"):
        pr.view_taps(v1, model, tf, rec, photo, 30, torch.device("cpu"))


# ------------------------------------------------------------------ analysis rules (toy files, no torch)
def _toy_class(folder: Path, ds: str, cls: str, types: list[str], v1, sig: dict) -> Path:
    """One class file: photos with the given folder types ('good' = normal), settings k = 1 and 4 of draw 42 with the
    same values, signals v1 + sig's names."""
    import numpy as np

    names = ["v1", *sig]
    vals = np.stack([np.asarray(v1, float)] + [np.asarray(v, float) for v in sig.values()], -1)
    path = folder / f"{ds}__{cls}.npz"
    np.savez(path, ids=np.asarray([f"/{cls}/test/{t}/{i:03d}.png" for i, t in enumerate(types)], dtype=str),
             labels=np.asarray([int(t != "good") for t in types], dtype=np.uint8),
             settings=np.asarray(["1|42", "4|42"]), signals=np.asarray(names),
             values=np.repeat(vals[:, None, :], 2, axis=1).astype(np.float32),
             v1_prob=np.zeros((len(types), 2), np.float32))
    return path


def _toy_run(folder: Path) -> list[Path]:
    """V1 ranks 3 of 4 defects above the normals in every class; 'pos' adds a clean separation in the dev classes and
    on transistor 'misplaced' (which V1 ranks last); 'flat' is constant (adds nothing)."""
    types = ["good"] * 4 + ["bad"] * 4
    v1 = [0.0, 0.1, 0.2, 0.3, 0.25, 0.4, 0.5, 0.6]  # AUROC 15/16 = 93.75
    files = [_toy_class(folder, ds, cls, types, v1, {"pos": [0, 0, 0, 0, 1, 1, 1, 1], "flat": [0.5] * 8})
             for ds, cls in (("mpdd", "bracket_brown"), ("visa", "pcb1"), ("btad", "01"))]
    t_types = ["good"] * 4 + ["misplaced"] * 2 + ["bent_lead"] * 2
    t_v1 = [0.5, 0.6, 0.7, 0.8, 0.1, 0.2, 0.9, 1.0]  # misplaced below every normal photo, bent_lead above
    files.append(_toy_class(folder, "mvtec_ad", "transistor", t_types, t_v1,
                            {"pos": [0, 0, 0, 0, 1, 1, 0, 0], "flat": [0.5] * 8}))
    return files


def test_analyse_rules_carry_a_signal_that_helps_and_not_a_flat_one(tmp_path):
    pytest.importorskip("numpy")
    out = an.judge(an.load(_toy_run(tmp_path)))
    assert out["v1"]["mpdd/1"] == pytest.approx(93.75)
    assert out["fused"]["flat"]["lambda"] == 0 and not out["fused"]["flat"]["rule_a"]  # ties -> the smallest lam
    pos = out["fused"]["pos"]
    assert pos["lambda"] > 0 and pos["dev_gain"]["1"] == pytest.approx(6.25) and pos["rule_a"]
    assert pos["hard_rule"]["mvtec_ad/transistor/misplaced"] == {"alone": 100.0, "v1": 0.0, "gain": 50.0}  # vs chance
    assert pos["hard_rule"]["mpdd/bracket_brown"]["gain"] == pytest.approx(100.0 - 93.75)
    assert pos["rule_b"] and out["carried"] == ["pos"]
    flat = out["fused"]["flat"]["hard_rule"]["mvtec_ad/transistor/misplaced"]  # random order: 50 beats V1's 0 ...
    assert flat == {"alone": 50.0, "v1": 0.0, "gain": 0.0} and not out["fused"]["flat"]["rule_b"]  # ... not chance
    assert out["alone"]["pos"]["mpdd/4"] == 100.0
    assert out["hard"]["mvtec_ad/transistor"]["v1"]["1"] == {"bent_lead": 100.0, "misplaced": 0.0}


def test_analyse_refuses_a_held_out_drop(tmp_path):
    pytest.importorskip("numpy")
    files = _toy_run(tmp_path)
    types = ["good"] * 4 + ["bad"] * 4
    files[2] = _toy_class(tmp_path, "btad", "01", types, [0.0, 0.1, 0.2, 0.3, 0.25, 0.4, 0.5, 0.6],
                          {"pos": [1, 1, 1, 1, 0, 0, 0, 0], "flat": [0.5] * 8})  # pos is inverted on BTAD
    out = an.judge(an.load(files))
    assert out["fused"]["pos"]["delta"]["btad/1"] < -an.LOSS_MAX and not out["fused"]["pos"]["rule_a"]
    assert out["fused"]["pos"]["rule_b"] and out["carried"] == ["pos"]  # still carried: it sees misplaced parts


def test_analyse_class_aurocs_refuses_unequal_draws(tmp_path):
    pytest.importorskip("numpy")
    files = _toy_run(tmp_path)
    classes = an.load(files)
    classes.append(dict(classes[0], **{"class": "02"}))  # a second class of the same dataset, one draw per k
    classes[0]["settings"] = ["1|42", "1|43"]  # the first has two k = 1 draws
    with pytest.raises(ValueError, match="draws"):
        an.class_aurocs(classes, an.column("v1"))
    classes[0]["signals"] = ["v1", "x", "y"]
    with pytest.raises(ValueError, match="signal names"):
        an.judge(classes)


def test_analyse_main_writes_json_with_parity(tmp_path):
    pytest.importorskip("numpy")
    files = _toy_run(tmp_path)
    pack_dir = tmp_path / "pack"
    pack_dir.mkdir()
    import numpy as np

    pack = []
    for f in files:
        z = np.load(f)
        pack.append(_pack_npz(pack_dir / f.name, list(z["ids"]), ["base|1|42", "base|4|42"], z["v1_prob"]))
    an.main([str(f) for f in files] + ["--pack"] + [str(p) for p in pack] + ["--out", str(tmp_path / "d.json")])
    d = json.loads((tmp_path / "d.json").read_text())
    assert d["parity_pack"]["ok"] and d["carried"] == ["pos"]
