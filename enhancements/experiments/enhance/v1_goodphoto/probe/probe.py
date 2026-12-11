"""V1p · training-free probe of the evidence P1 and P2 would add to V1 (ENHANCE.md §9); evaluation only, 2 x T4.

What: V1 (AnomalyVFM with a compare block that reads good photos; Kaggle run defectlens-v1-goodphoto v3) scores a
test photo from RADIO's summary tokens plus a small term from matching every test token to its nearest good-photo
token anywhere ("match-anywhere"). The pack run (EXP-V1c-pack) showed where that fails: photos of MVTec AD transistor
with the transistor missing or moved ("misplaced") score 29.9 AUROC with one good photo, MPDD bracket_brown (parts
mismatch) 54.5. Every patch of such a photo looks like some patch of the good photo, so match-anywhere cannot see them.
This notebook trains nothing. For every test photo of MPDD, VisA, MVTec AD and BTAD, with V1's good photos (draws
42-46, the first 1 and 4 photos of each draw, V1's 4 right-angle views), it saves these signals (registry
EXP-V1p-probe, backlog TASK-62):
- v1: V1's own logit (the pack's base setting; its probability must equal the pack run's saved scores);
- any: 1 - the best cosine of each test token to any good-photo token (final layer), top-1% mean: the raw form of
  V1's evidence, the control for pos;
- pos / pos_max: position-aware residual (P1's core). Per good photo, the view (of 4 rotations) and global shift
  (within +-SHIFT tokens) with the highest mean same-place cosine is chosen; then each test token is compared only
  with the good-photo tokens in a (2 WIN + 1)^2 window at its aligned place; min over good photos; top-1% mean / max;
- sum: 1 - the cosine between the summary tokens of the test photo and the closest good-photo view (mean over RADIO's
  3 summary parts): the whole-image comparison of P2;
- mid12_any / mid12_pos / mid18_any / mid18_pos: the same residuals on RADIO blocks 12 and 18 (P2's mid-level
  comparison), tokens centred per token and L2-normalised; pos reuses the final layer's alignment.
Why: a 3 h retrain should only get evidence that can see the missed defects; this measures each candidate first.
How: V1's notebook file is embedded byte for byte (make_kernel.py; SHA-256 checked) and its own functions encode
photos and compute its score. V2's TapRecorder (forward hooks, copied byte for byte) reads the mid-layer tokens in the
same forward passes. One worker per GPU: GPU 0 scores VisA and MPDD, GPU 1 MVTec AD and BTAD.
Gate: V1's probability for every photo and setting must equal the pack run's saved score (within PARITY_TOL);
otherwise the run is marked failed after its outputs are written (registry stop rule).
Outputs (/kaggle/working/v1p): STATUS.json, parity.json, logs/, and per worker w0/ and w1/ (signals/<dataset>__<class>.npz
with ids, labels, settings, signal names, values (N, settings, signals), v1_prob (N, settings); timing.csv).
"""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
import tarfile
import time
import traceback
import zipfile
from pathlib import Path

MODE = "full"  # "smoke": every gate, then the first class of each dataset; "full": every class
DATASETS = ("mpdd", "visa", "mvtec_ad", "btad")
GPU_DATASETS = {"0": ("visa", "mpdd"), "1": ("mvtec_ad", "btad")}  # = the pack's split (2,620 and 2,466 test photos)
DRAWS = (42, 43, 44, 45, 46)  # V1's good-photo draws (= T0/T0b/pack)
K_PROBE = (1, 4)  # V1's pick_references shuffles before cutting, so k = 1 is the first photo of k = 4
RIGHT = (0, 90, 180, 270)  # V1's test views of each good photo (rot90 of the model input)
SHIFT = 4  # global alignment: shifts of -4..4 tokens per axis (64 px at 768 px; objects in these sets move less)
WIN = 1  # local window around the aligned place: +-1 token (absorbs small misalignment and bending)
TAP_BLOCKS = (11, 17)  # 0-based RADIO-L blocks: layers 12 and 18 of 24 (V2's 'layers' flag tapped 6, 12, 18)
TOP_FRAC = 0.01  # V1's image-score statistic: mean of the top 1% of a map
SIGNALS = ("v1", "any", "pos", "pos_max", "sum", "mid12_any", "mid12_pos", "mid18_any", "mid18_pos")
PLAN = {"draws": list(DRAWS), "k": list(K_PROBE), "shift": SHIFT, "win": WIN}
PARITY_TOL = 1e-4  # largest allowed |V1 probability - the pack run's saved score| (registry stop rule)
NORMAL_DIRS = ("good", "ok")  # MVTec AD, MPDD and VisA keep normal photos in good/, BTAD in ok/ (defects in ko/)
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
MVTEC_TAR_SHA256 = "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"  # = T0b, V1b and the pack
BTAD_ZIP_SHA256 = "461c9387e515bfed41ecaae07c50cf6b10def647b36c9e31d239ab2736b10d2a"  # = T0b, V1b and the pack
V1_FILE_SHA256 = "a300bc7b1aa97ee09f7ce4e4e0067711256148b520e9dae749925b7c28a6e468"  # train_eval/main.py at fd8212d
V1_RUN = {"kernel": "defectlens-v1-goodphoto", "started_utc": "2026-12-08T17:45:01Z"}  # run v3, the measured one
PACK_RUN = {"kernel": "defectlens-v1c-pack", "started_utc": "2026-12-09T00:59:24Z"}  # pack full v2, the measured one
V1_SOURCE_B64 = None  # make_kernel.py writes V1's file here; None in the repository copy, which the tests import
WORK = Path("/kaggle/working/v1p")
TMP = Path("/kaggle/temp/v1p") if Path("/kaggle/temp").exists() else Path("/tmp/v1p")


# ------------------------------------------------------------------ copied from the pack (pack.py)
# Byte-identical copies (a test checks): data are unpacked and checked exactly as the pack (and V1b, T0b) did, V1's file
# is loaded under the same SHA-256 check, and V1's score is computed by the pack's own code.
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def single(paths: list[Path], what: str) -> Path:
    if len(paths) != 1:
        raise RuntimeError(f"expected exactly one {what}, found {paths}")
    return paths[0]


def extract_tar(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as t:
        t.extractall(dest, filter="data")


def extract_zip(archive: Path, dest: Path) -> None:
    """Unzip into dest; stops if a member would leave dest."""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        bad = [m for m in z.namelist() if m.startswith("/") or ".." in Path(m).parts]
        if bad:
            raise RuntimeError(f"{archive}: members that leave the folder: {bad[:3]}")
        z.extractall(dest)


def prepare_mvtec(tar: Path, work: Path) -> Path:
    """MVTec AD's official archive: <cls>/{train/good, test/<defect>, ground_truth} under one root."""
    extract_tar(tar, work / "mvtec_x")
    return single([p.parent for p in (work / "mvtec_x").rglob("bottle") if (p / "train" / "good").is_dir()],
                  "MVTec AD root")


def prepare_btad(zip_path: Path, work: Path) -> Path:
    """BTAD as AdaptCLIP-Repro's data2 stored it: BTech_Dataset_transformed/<cls>/{train/ok, test/ok, test/ko}."""
    extract_zip(zip_path, work / "btad_x")
    return single([p for p in (work / "btad_x").rglob("BTech_Dataset_transformed") if p.is_dir()], "BTAD root")


def image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in IMAGE_EXT)


def check_ids(root: Path, cls: str, ids, labels) -> list[Path]:
    """The test images of `cls` in the order of the AnomalyVFM maps; stops unless both id sets are identical.

    T0's check with one change: a photo is normal when its folder is any of NORMAL_DIRS (BTAD uses ok/ko)."""
    on_disk = {"/" + p.relative_to(root).as_posix() for d in sorted((root / cls / "test").glob("*")) if d.is_dir()
               for p in image_files(d)}
    ids = [str(i) for i in ids]
    if set(ids) != on_disk or len(ids) != len(on_disk):
        only_maps, only_disk = sorted(set(ids) - on_disk)[:3], sorted(on_disk - set(ids))[:3]
        raise RuntimeError(f"{cls}: ids differ (only in maps {only_maps}, only on disk {only_disk})")
    for i, y in zip(ids, labels):
        if int(y) != int(Path(i).parts[-2] not in NORMAL_DIRS):
            raise RuntimeError(f"{cls}: label {y} disagrees with the path {i}")
    return [root / i.lstrip("/") for i in ids]


def normal_train_dir(root: Path, cls: str) -> Path:
    """The folder of normal training photos (good/ for MVTec AD, ok/ for BTAD); exactly one must exist."""
    return single([root / cls / "train" / d for d in NORMAL_DIRS if (root / cls / "train" / d).is_dir()],
                  f"{cls} normal training folder")


def load_v1(path: Path, name: str = "v1_main"):
    """V1's notebook file as a module, after checking it is byte for byte the file that produced V1's result.

    Registered in sys.modules first, as V1's own load_module does (dataclasses need it)."""
    if sha256_of(path) != V1_FILE_SHA256:
        raise RuntimeError(f"{path}: not V1's notebook file at fd8212d (SHA-256 differs)")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def patched_v1(path: Path, name: str = "v1_main"):
    """V1's module with T0b's check_ids (normal = good/ or ok/) in place of its own; nothing else changes.

    eval_worker looks check_ids up in its module's globals at call time, so the swap reaches it."""
    v1 = load_v1(path, name)
    v1.check_ids = check_ids
    return v1


def _link(link: Path, target: Path) -> None:
    """Symlink link -> target; a second call with the same target is a no-op, another target is an error."""
    if link.is_symlink():
        if link.resolve() != target.resolve():
            raise RuntimeError(f"{link} already points to {link.resolve()}, not {target}")
        return
    link.symlink_to(target, target_is_directory=True)


def btad_view(root: Path, view: Path) -> Path:
    """BTAD in the layout V1 reads: <cls>/train/good -> the real train/ok and <cls>/test -> the real test.

    root: BTech_Dataset_transformed with <cls>/{train/ok, test/ok, test/ko}. No file is copied or renamed, so test
    ids keep their ok/ko folders and still match the P7 maps' ids ('/01/test/ok/0000.bmp')."""
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        dst = view / cls_dir.name
        (dst / "train").mkdir(parents=True, exist_ok=True)
        _link(dst / "train" / "good", normal_train_dir(root, cls_dir.name))
        _link(dst / "test", cls_dir / "test")
    return view


def logit_parts(v1, p, extra, z) -> list[float]:
    """FEATS of one photo: the predictor's logit p (summary tokens only), the compare block's extra logit, and the
    mean of the top 1% / the max / the mean of the top 5% of its z map (all 0 without a good photo)."""
    flat = z.flatten().float()
    return [float(p.float()), float(extra.float()), float(v1.topk_mean_t(flat)), float(flat.max()),
            float(v1.topk_mean_t(flat, 0.05))]


def score_one(v1, compare, predictor, summary, fq, bank, device) -> tuple[float, list[float]]:
    """V1's image score of one photo with one bank (None: no good photo), computed as in V1's eval_worker, and FEATS.

    summary: (1, 3D) on device; fq: (1, D, G, G) float32 tokens; bank: (M, D) L2-normalised or None. Returns a
    probability in [0, 1] and logit_parts. The decoder is skipped: V1's image score does not depend on it."""
    import torch

    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        _, extra, zmaps = compare(fq.float(), [bank])
        p = predictor(summary).squeeze(1)
        logit = p + extra  # V1's sum, the same operation in the same precision
    return float(logit.float().sigmoid()), logit_parts(v1, p, extra, zmaps[0])


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def merge_workers(work: Path, name: str, write_rows) -> list[dict]:
    """The rows of every worker folder (w0, w1, ...) in one list, also written to work/name."""
    rows = [r for w in sorted(work.glob("w[0-9]")) if (w / name).exists() for r in read_rows(w / name)]
    write_rows(work / name, rows)
    return rows


# ------------------------------------------------------------------ copied from V2 (v2_maps/main.py)
def radio_vit(model):
    """The timm ViT inside AnomalyVFM's RADIO wrapper (model.net.model) and its number of prefix tokens."""
    vit = model.net.model
    return vit, vit.patch_generator.num_skip


class TapRecorder:
    """Forward hooks on the tapped ViT blocks; take() returns their patch tokens (B, G*G, D), prefix tokens removed.

    The hooks also fire when gradient checkpointing recomputes a block in the backward pass; take() is called right
    after the forward, so those later calls only overwrite values nobody reads."""

    def __init__(self, model, taps):
        vit, self.skip = radio_vit(model)
        self.taps, self.store = tuple(taps), {}
        self.handles = [vit.blocks[i].register_forward_hook(self._hook(i)) for i in self.taps]

    def _hook(self, i):
        def hook(_module, _inp, out):
            self.store[i] = out
        return hook

    def take(self) -> list:
        missing = [i for i in self.taps if i not in self.store]
        if missing:
            raise RuntimeError(f"tapped blocks {missing} did not run")
        out = [self.store[i][:, self.skip:] for i in self.taps]
        self.store = {}
        return out


# ------------------------------------------------------------------ new for the probe: signals
def setting(k: int, draw: int) -> str:
    """Key of one setting, e.g. '1|42' (k good photos of draw 42)."""
    return f"{k}|{draw}"


def prep_tap(t):
    """Block output tokens (B, P, D), any float dtype -> float16 on the CPU, centred per token and L2-normalised.

    Centring (LayerNorm without its scale) removes a common offset across a token's channels, which would otherwise
    push every cosine between mid-layer tokens towards 1; the final layer needs no centring (V1 uses plain L2)."""
    import torch

    t = t.float()
    t = t - t.mean(dim=-1, keepdim=True)
    return torch.nn.functional.normalize(t, dim=-1).half().cpu()


def summary_cos(a, b):
    """Cosine of two summary vectors (..., 3D) per RADIO summary part, averaged over the 3 parts -> (...).

    The parts come from different teachers with different scales, so each is normalised alone (equal weight)."""
    import torch

    d = a.shape[-1] // 3
    parts = [torch.nn.functional.cosine_similarity(a[..., i * d:(i + 1) * d], b[..., i * d:(i + 1) * d], dim=-1)
             for i in range(3)]
    return torch.stack(parts).mean(0)


def shift_scores(sim4, shift: int):
    """Mean same-place cosine for every view and global shift.

    sim4: (V, G, G, G, G) cosines, sim4[v, y, x, y2, x2] between test token (y, x) and token (y2, x2) of view v.
    Shift (dy, dx) pairs test token (y, x) with view token (y + dy, x + dx); the mean is over the pairs inside both
    grids. Returns (V, 2 shift + 1, 2 shift + 1); index [v, dy + shift, dx + shift]."""
    import torch

    v, g = sim4.shape[0], sim4.shape[1]
    if shift >= g:
        raise ValueError(f"shift {shift} leaves no overlap on a {g} x {g} grid")
    out = sim4.new_empty(v, 2 * shift + 1, 2 * shift + 1)
    for dy in range(-shift, shift + 1):
        ys = torch.arange(max(0, -dy), min(g, g - dy), device=sim4.device)
        for dx in range(-shift, shift + 1):
            xs = torch.arange(max(0, -dx), min(g, g - dx), device=sim4.device)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            out[:, dy + shift, dx + shift] = sim4[:, yy, xx, yy + dy, xx + dx].mean(dim=(1, 2))
    return out


def best_alignment(sim4, shift: int) -> tuple[int, int, int]:
    """(view, dy, dx) with the highest mean same-place cosine (shift_scores); ties go to the first in (view, dy, dx)
    order, so the result does not depend on the GPU."""
    s = shift_scores(sim4, shift)
    flat = int(s.flatten().argmax())
    n = 2 * shift + 1
    return flat // (n * n), (flat // n) % n - shift, flat % n - shift


def window_residual(sim4v, dy: int, dx: int, win: int):
    """(G, G) position-aware residual of one aligned view: 1 - the best cosine of test token (y, x) to the view tokens
    within +-win of (y + dy, x + dx). A test token whose whole window falls outside the view's grid gets its
    match-anywhere residual for this view instead (it has no partner at its place).

    sim4v: (G, G, G, G) cosines of one view (sim4[v])."""
    import torch

    g = sim4v.shape[0]
    yy, xx = torch.meshgrid(torch.arange(g, device=sim4v.device), torch.arange(g, device=sim4v.device), indexing="ij")
    best = torch.full((g, g), float("-inf"), device=sim4v.device, dtype=sim4v.dtype)
    for a in range(-win, win + 1):
        for b in range(-win, win + 1):
            y2, x2 = yy + dy + a, xx + dx + b
            inside = (y2 >= 0) & (y2 < g) & (x2 >= 0) & (x2 < g)
            vals = sim4v[yy, xx, y2.clamp(0, g - 1), x2.clamp(0, g - 1)]
            best = torch.where(inside, torch.maximum(best, vals), best)
    anywhere = sim4v.flatten(2).max(dim=2).values
    return 1.0 - torch.where(torch.isinf(best), anywhere, best)


def photo_maps(q, views, q_mid, views_mid, shift: int, win: int):
    """Residual maps of one test photo against one good photo (its 4 views).

    q: (P, D) final tokens, L2-normalised; views: (V, P, D) the good photo's views, L2-normalised; q_mid: list of
    (P, D) mid-layer tokens (prep_tap); views_mid: list of (V, P, D). Returns {'any', 'pos', 'mid<i>_any',
    'mid<i>_pos'}: (G, G) residuals in [0, 2] (1 - cosine), where 'any' is the best match over all views and tokens and
    'pos' uses the alignment chosen on the final layer (also for the mid layers)."""
    p = q.shape[0]
    g = math.isqrt(p)
    if g * g != p:
        raise ValueError(f"{p} tokens are not a square grid")
    sim = q @ views.transpose(1, 2)  # (V, P_test, P_view): cosine of every test token with every view token
    sim4 = sim.reshape(-1, g, g, g, g)
    v, dy, dx = best_alignment(sim4, shift)
    out = {"any": 1.0 - sim.amax(dim=(0, 2)).reshape(g, g), "pos": window_residual(sim4[v], dy, dx, win)}
    for i, (qm, vm) in enumerate(zip(q_mid, views_mid)):
        sm = qm.float() @ vm.float().transpose(1, 2)
        out[f"mid{i}_any"] = 1.0 - sm.amax(dim=(0, 2)).reshape(g, g)
        out[f"mid{i}_pos"] = window_residual(sm.reshape(-1, g, g, g, g)[v], dy, dx, win)
    return out


def image_signals(v1, per_ref: list[dict], sum_cos: list[float], k: int) -> dict:
    """The probe's image-level signals for k good photos from their per-photo maps (photo_maps) and summary cosines.

    Residual maps of several good photos are combined by the minimum (a test token is explained by any good photo, as
    V1's bank of several photos does); the summary distance uses the closest good photo. Returns {signal: float} for
    every signal but 'v1' (mid-layer names use TAP_BLOCKS' 1-based numbers, e.g. 'mid12_any')."""
    import torch

    maps = {name: torch.stack([r[name] for r in per_ref[:k]]).amin(0).flatten() for name in per_ref[0]}
    out = {"any": float(v1.topk_mean_t(maps["any"], TOP_FRAC)), "pos": float(v1.topk_mean_t(maps["pos"], TOP_FRAC)),
           "pos_max": float(maps["pos"].max()), "sum": 1.0 - max(sum_cos[:k])}
    for i, block in enumerate(TAP_BLOCKS):
        for kind in ("any", "pos"):
            out[f"mid{block + 1}_{kind}"] = float(v1.topk_mean_t(maps[f"mid{i}_{kind}"], TOP_FRAC))
    return out


def encode_taps(v1, model, tf, recorder, photos, device):
    """V1's encoding of test photos plus the tapped blocks' tokens, batch by batch as v1.encode batches them.

    v1.encode(paths) runs one forward per 8 photos; calling it on each slice of 8 runs the same forwards, so the
    summaries and tokens are V1's exactly, and the recorder holds the taps of that one forward. Returns (summary
    (N, 3D) float32, tokens (N, P, D) float32, taps: one (N, P, D) float16 tensor per tapped block (prep_tap))."""
    import torch

    summ, toks, taps = [], [], [[] for _ in recorder.taps]
    for start in range(0, len(photos), 8):
        s, t = v1.encode(model, tf, photos[start:start + 8], device)
        summ.append(s)
        toks.append(t)
        for lst, tap in zip(taps, recorder.take()):
            lst.append(prep_tap(tap))
    return torch.cat(summ), torch.cat(toks), [torch.cat(lst) for lst in taps]


def view_taps(v1, model, tf, recorder, photo: Path, angle: int, device):
    """One good-photo view, encoded once: its tokens exactly as the pack's encode_view builds V1's bank (v1.encode of
    the one photo with rot90, then L2 normalisation on the CPU), its summary and its tapped tokens.

    Right angles only (V1's views). Returns (tokens (P, D) float32, summary (3D,) float32, taps: list of (P, D)
    float16 (prep_tap))."""
    import torch

    if angle % 90:
        raise ValueError(f"the probe uses V1's right-angle views only, not {angle} degrees")
    summary, tokens = v1.encode(model, tf, [photo], device, rot90=angle // 90)
    taps = [prep_tap(t)[0] for t in recorder.take()]
    return torch.nn.functional.normalize(tokens[0], dim=-1), summary[0], taps


def class_signals(v1, parts, recorder, paths: list[Path], train_dir: Path, spec: dict, device, plan: dict):
    """Every signal for each test photo of one class under every setting (k in plan['k'] x plan['draws']).

    parts: (model, predictor, compare, tf); paths: the class's test photos in the maps' order. Returns (keys, values
    (N, settings, SIGNALS) float32, v1_prob (N, settings) float32)."""
    import numpy as np
    import torch

    model, predictor, compare, tf = parts
    n, d, g = len(paths), spec["feat"], spec["grid"]
    kmax = max(plan["k"])
    summ, toks, taps = encode_taps(v1, model, tf, recorder, paths, device)
    keys = [setting(k, draw) for draw in plan["draws"] for k in plan["k"]]
    values = np.full((n, len(keys), len(SIGNALS)), np.nan, dtype=np.float32)
    v1_prob = np.full((n, len(keys)), np.nan, dtype=np.float32)
    for draw in plan["draws"]:
        refs = v1.pick_references(train_dir, draw, kmax)
        views = [[view_taps(v1, model, tf, recorder, p, a, device) for a in RIGHT] for p in refs]
        bank = torch.cat([vw[0] for photo in views for vw in photo]).to(device)  # V1's order: photo, then view
        ref_tok = [torch.stack([vw[0] for vw in photo]).to(device) for photo in views]  # per photo (V, P, D)
        ref_sum = [torch.stack([vw[1] for vw in photo]).to(device) for photo in views]  # per photo (V, 3D)
        ref_mid = [[torch.stack([vw[2][i] for vw in photo]).to(device) for i in range(len(TAP_BLOCKS))]
                   for photo in views]
        per_right = len(RIGHT) * g * g
        for i in range(n):
            summary, fq = summ[i:i + 1].to(device), toks[i].to(device).T.reshape(1, d, g, g)
            q = torch.nn.functional.normalize(toks[i].to(device), dim=-1)
            q_mid = [t[i].to(device) for t in taps]
            with torch.no_grad():
                per_ref = [photo_maps(q, ref_tok[r], q_mid, ref_mid[r], plan["shift"], plan["win"])
                           for r in range(len(refs))]
                sum_cos = [float(summary_cos(summary[0].float(), ref_sum[r]).max()) for r in range(len(refs))]
            for k in plan["k"]:
                col = keys.index(setting(k, draw))
                prob, f = score_one(v1, compare, predictor, summary, fq, bank[:k * per_right], device)
                sig = image_signals(v1, per_ref, sum_cos, k)
                sig["v1"] = f[0] + f[1]  # V1's logit: predictor + compare block's extra (logit_parts' first two)
                values[i, col] = [sig[s] for s in SIGNALS]
                v1_prob[i, col] = prob
        del bank, ref_tok, ref_sum, ref_mid, views
    return keys, values, v1_prob


def probe_worker(args, v1, builder=None) -> dict:
    """One GPU's share: every class of args.classes; signals and timing written after each class.

    v1: V1's module with T0b's check_ids; builder(spec) -> (model, decoder, predictor, compare, transform) replaces
    V1's build_anomalyvfm (the tests pass a tiny stand-in). Returns photo and class counts."""
    import numpy as np
    import torch

    def arg(value):
        return json.loads(value) if isinstance(value, str) else value

    spec, plan = arg(args.spec), arg(args.plan)
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    out = Path(args.out)
    (out / "signals").mkdir(parents=True, exist_ok=True)
    fm = v1.load_module(Path(args.fm), "fullmetrics_v1p")
    model, decoder, predictor, compare, tf = (builder or (lambda s: v1.build_anomalyvfm(Path(args.tree), s)))(spec)
    v1.load_trainable(torch.load(args.weights, map_location="cpu"), model, decoder, predictor, compare)
    for m in (model, predictor, compare):
        m.to(device).eval()
    recorder = TapRecorder(model, TAP_BLOCKS)
    roots, zmaps, classes = json.loads(args.roots), json.loads(args.zmaps), json.loads(args.classes)
    timing, photos = [], 0
    for ds, cls_list in classes.items():
        manifest = json.loads((Path(zmaps[ds]) / "MAPS_MANIFEST.json").read_text())
        for cls in cls_list:
            t0 = time.time()
            entry = manifest["classes"][cls]
            zpath = Path(zmaps[ds]) / entry["file"]
            if fm.sha256_of(zpath) != entry["sha256"]:
                raise RuntimeError(f"{zpath}: SHA-256 differs from MAPS_MANIFEST.json")
            z = fm.load_maps(zpath)
            paths = v1.check_ids(Path(roots[ds]), cls, z["ids"], z["labels"])
            labels = np.asarray(z["labels"]).astype(int)
            train_dir = Path(roots[ds]) / cls / "train" / "good"
            keys, values, v1_prob = class_signals(v1, (model, predictor, compare, tf), recorder, paths, train_dir,
                                                  spec, device, plan)
            np.savez(out / "signals" / f"{ds}__{cls}.npz", ids=np.asarray(z["ids"], dtype=str),
                     labels=labels.astype(np.uint8), settings=np.asarray(keys), signals=np.asarray(SIGNALS),
                     values=values, v1_prob=v1_prob)
            photos += len(paths)
            timing.append({"dataset": ds, "class": cls, "n_test": len(paths), "seconds": round(time.time() - t0, 1)})
            v1.write_rows(out / "timing.csv", timing)
            print(json.dumps({"done": f"{ds}/{cls}", "photos": len(paths), "seconds": round(time.time() - t0)}),
                  flush=True)
    return {"photos": photos, "classes": len(timing)}


def worker(argv: list[str]) -> None:
    """A worker process: V1's module with T0b's check_ids (V1P_V1_MAIN names V1's file), then probe_worker."""
    import argparse

    v1 = patched_v1(Path(os.environ["V1P_V1_MAIN"]))
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=["probe"], required=True)
    p.add_argument("--tree")
    p.add_argument("--spec", default=json.dumps(v1.SPEC))
    p.add_argument("--plan", default=json.dumps(PLAN))
    p.add_argument("--out", required=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--fm", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--roots", required=True)
    p.add_argument("--zmaps", required=True)
    p.add_argument("--classes", required=True)
    print(json.dumps({"result": probe_worker(p.parse_args(argv), v1)}, default=str), flush=True)


# ------------------------------------------------------------------ gate (orchestrator, also the Mac)
def parity_with_pack(signal_files: list[Path], pack_files: dict[str, Path]) -> dict:
    """V1's probabilities in the probe vs the pack run's saved scores, photo by photo, for every setting both have.

    signal_files: the probe's <dataset>__<class>.npz; pack_files: {file name: the pack's npz of that class}, whose
    'base|k|draw' columns are V1's score with the same photos. Returns {n (photo-settings compared), classes,
    max_abs, worst, ok}; ok when every class was found, at least one value matched and all are within PARITY_TOL."""
    import numpy as np

    n, worst, missing = 0, (0.0, ""), []
    for f in signal_files:
        if f.name not in pack_files:
            missing.append(f.name)
            continue
        ours, theirs = np.load(f), np.load(pack_files[f.name])
        if list(ours["ids"]) != list(theirs["ids"]):
            raise RuntimeError(f"{f.name}: photo order differs from the pack's")
        cols = {str(s): j for j, s in enumerate(theirs["settings"])}
        for j, key in enumerate(ours["settings"]):
            c = cols.get(f"base|{key}")
            if c is None:
                continue
            diff = np.abs(ours["v1_prob"][:, j].astype(np.float64) - theirs["scores"][:, c].astype(np.float64))
            n += diff.size
            if diff.size and float(diff.max()) > worst[0]:
                worst = (float(diff.max()), f"{f.stem}/{key}")
    return {"n": n, "classes": len(signal_files) - len(missing), "missing": missing, "max_abs": worst[0],
            "worst": worst[1], "ok": n > 0 and not missing and worst[0] <= PARITY_TOL}


def orchestrate() -> None:  # pragma: no cover  (Kaggle only; its pieces are tested one by one)
    WORK.mkdir(parents=True, exist_ok=True)
    logs = WORK / "logs"
    inp = Path("/kaggle/input")
    status = {"ok": False, "phase": "start", "mode": MODE, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ")}
    t_start = time.time()

    def save(phase: str) -> None:
        status["phase"], status["elapsed_s"] = phase, round(time.time() - t_start)
        (WORK / "STATUS.json").write_text(json.dumps(status, indent=1, default=str))
        print(f"===== [{status['elapsed_s']:6d} s] {phase}", flush=True)

    try:
        save("V1 file")
        TMP.mkdir(parents=True, exist_ok=True)
        v1_path = TMP / "v1_main.py"
        v1_path.write_bytes(base64.b64decode(V1_SOURCE_B64))
        v1 = load_v1(v1_path, "v1_orch")
        save("bundle")
        bundle_in = single([p.parent for p in inp.rglob("MANIFEST.json")
                            if json.loads(p.read_text()).get("kind") == v1.BUNDLE_KIND], "code bundle")
        status["bundle_commit"] = v1.check_bundle(bundle_in)
        sys.path.insert(0, str(bundle_in / "repo" / "src"))
        from anomalyvfm_repro import assets, notebook

        B, _ = notebook.materialize_bundle(TMP, inp)
        save("venv")
        py, env = notebook.venv(B, TMP, logs)
        tree = notebook.patched_tree(py, env, B, TMP, logs)
        save("inputs")
        W = notebook.find_output("anomalyvfm-repro-weights", "WEIGHTS_MANIFEST.json", inp, exclude=(bundle_in,))
        radio = W / assets.BY_KEY["radio_base"].dest
        if assets.sha256_file(radio) != assets.BY_KEY["radio_base"].sha256:
            raise RuntimeError(f"{radio}: RADIO base weights differ from the published SHA-256")
        data = notebook.find_output("adaptclip-repro-data", "DATA_MANIFEST.json", inp, exclude=(bundle_in,))
        data2 = notebook.find_output("adaptclip-repro-data2", "DATA2_MANIFEST.json", inp, exclude=(bundle_in,))
        visa_tar, visa_split = data / "visa" / "VisA_20220922.tar", data / "visa" / "split_csv" / "1cls.csv"
        mpdd_tar = data2 / "mpdd" / "mpdd.tar"
        mvtec_tar, btad_zip = data / "mvtec" / "mvtec_anomaly_detection.tar.xz", data2 / "btad" / "btad.zip"
        pins = {visa_tar: v1.VISA_TAR_SHA256, visa_split: v1.VISA_SPLIT_SHA256,
                mpdd_tar: json.loads((data2 / "DATA2_MANIFEST.json").read_text())["files"]["mpdd"]["sha256"],
                mvtec_tar: MVTEC_TAR_SHA256, btad_zip: BTAD_ZIP_SHA256}
        for path, want in pins.items():
            if sha256_of(path) != want:
                raise RuntimeError(f"{path}: SHA-256 differs from {want}")
        weights = single([p for p in inp.rglob("v1_trainable.pt") if V1_RUN["kernel"] in p.as_posix()], "V1 weights")
        run = json.loads((weights.parent / "STATUS.json").read_text())
        if not (run.get("ok") is True and run.get("started_utc") == V1_RUN["started_utc"]):
            raise RuntimeError(f"{weights}: not from V1 run v3 (started {run.get('started_utc')}, ok {run.get('ok')})")
        status["v1_weights"] = {"path": str(weights), "sha256": sha256_of(weights), "run_started_utc": run["started_utc"]}
        pack_status = single([p for p in inp.rglob("STATUS.json") if PACK_RUN["kernel"] in p.as_posix()
                              and p.parent.name == "v1c"], "pack run STATUS.json")
        pack_run = json.loads(pack_status.read_text())
        if not (pack_run.get("ok") is True and pack_run.get("started_utc") == PACK_RUN["started_utc"]):
            raise RuntimeError(f"{pack_status}: not the measured pack run (started {pack_run.get('started_utc')})")
        pack_files = {p.name: p for p in pack_status.parent.glob("w[0-9]/scores/*.npz")}
        zmaps = {ds: str(single([p.parent for p in inp.rglob("MAPS_MANIFEST.json")
                                 if not p.is_relative_to(bundle_in)
                                 and p.parent.as_posix().endswith(f"maps/released/{ds}")], f"P7 maps {ds}"))
                 for ds in DATASETS}
        renv = dict(env, ANOMALYVFM_RADIO_DIR=str(B / "upstream" / "RADIO"), TORCH_HOME=str(W / "torch_home"),
                    PYTHONPATH=os.pathsep.join([str(tree), env.get("PYTHONPATH", "")]), V1P_V1_MAIN=str(v1_path))
        save("data")
        roots = {"visa": str(v1.prepare_visa(visa_tar, visa_split, B / v1.SPOTDIFF_REL, TMP)),
                 "mpdd": str(v1.prepare_mpdd(mpdd_tar, TMP)),
                 "mvtec_ad": str(prepare_mvtec(mvtec_tar, TMP)),
                 "btad": str(btad_view(prepare_btad(btad_zip, TMP), TMP / "btad_view"))}
        me = TMP / "v1p_main.py"
        me.write_bytes(Path(__file__).read_bytes())
        fm_path = B / "repo" / "src" / "anomalyvfm_repro" / "fullmetrics.py"
        classes = {ds: sorted(json.loads((Path(zmaps[ds]) / "MAPS_MANIFEST.json").read_text())["classes"])
                   for ds in DATASETS}
        if MODE == "smoke":
            classes = {ds: [c[0]] for ds, c in classes.items()}
        status["classes"] = classes

        save("probe (GPU 0: VisA + MPDD, GPU 1: MVTec AD + BTAD)")

        def job(gpu: str) -> None:
            share = {ds: classes[ds] for ds in GPU_DATASETS[gpu]}
            notebook.run([py, me, "--role", "probe", "--tree", tree, "--out", WORK / f"w{gpu}", "--fm", fm_path,
                          "--weights", weights, "--roots", json.dumps(roots), "--zmaps", json.dumps(zmaps),
                          "--classes", json.dumps(share)],
                         logs / f"w{gpu}.log", dict(renv, CUDA_VISIBLE_DEVICES=gpu), cwd=tree)

        errors = notebook.parallel({gpu: job for gpu in GPU_DATASETS})
        save("parity")
        merge_workers(WORK, "timing.csv", v1.write_rows)
        parity = parity_with_pack(sorted(WORK.glob("w[0-9]/signals/*.npz")), pack_files)
        (WORK / "parity.json").write_text(json.dumps(parity, indent=1))
        status["parity_pack"] = parity
        if errors:
            raise RuntimeError(f"worker errors: {errors}")
        if not parity["ok"]:
            raise RuntimeError(f"V1's scores differ from the pack run's (registry stop rule): {parity}")
        status["ok"] = True
        save("done")
    except Exception as e:  # recorded in STATUS.json, then re-raised so Kaggle marks the run failed
        status["error"] = f"{type(e).__name__}: {e}"
        status["traceback"] = traceback.format_exc()
        save(status["phase"])
        raise


if __name__ == "__main__":
    if "--role" in sys.argv:
        worker(sys.argv[1:])
    else:
        orchestrate()
