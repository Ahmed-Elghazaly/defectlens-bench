"""V1d · V1 retrained with an image head that reads the raw good-photo residuals (ENHANCE.md §10 W1); 2 x T4.

What: V1 is AnomalyVFM (RADIO ViT-L with DoRA adapters, decoder and image predictor, trained on synthetic FLUX pairs) plus
a compare block that reads good photos. Its image score is predictor(summary) + w . [top-1% mean z, max z], where z is a
per-photo robust z of the nearest-token distance to the good photo. The training-free probe (EXP-V1p-probe) showed that z
throws the useful part away (the residual's level) and that w cannot grow: a zero-started weight moves at most ~0.02 in
200 Adam steps at lr 1e-4, while the useful weight on the raw residual is 1-5 logits. This notebook trains V1 again
exactly as run v3 (same seed, data, order, recipe) with one addition (registry EXP-V1d-rawhead, backlog TASK-63):
- a bias-free linear head on per-photo statistics of three residual maps, 1 - the best cosine of each query token to any
  token of the good photo's 4 right-angle views, on the final layer and RADIO blocks 12 and 18 (tokens centred per token,
  then L2-normalised); flag rawhead: top-1% mean and max of each map; flag rawrel: also median and MAD (how different the
  whole photo is from the good photo, so a lighting or pose change is not read as a defect);
- the head standardises its features with running training statistics (added after the smoke run: raw positive
  features let it act as a bias term) and starts at zero (V1's score unchanged at step 0; a photo without a good photo
  gets no head term); it has its own learning rate HEAD_LR, so its weights can grow in 200 steps.
In training the head's good photo is V1's own augmented good photo, in its 4 right-angle views; the compare block still
sees the single view V1 used. Gradients of the head reach the encoder through the query tokens, as V1's compare block's do.
Evaluation: MPDD, VisA, MVTec AD, BTAD (P7 ids), k = 0, 1, 2, 4 good photos, V1's draws 42-46; pixel metrics at draw 42.
Gate: the k = 0 rows are compared with V1's on the Mac (the encoder is retrained, so they are not expected to be equal).
Outputs (/kaggle/working/v1d): STATUS.json, w1_trainable.pt, train_log.csv, metrics_image.csv, metrics_pixel.csv,
summary.json, logs/, w0/ w1/ (per-photo scores/<dataset>__<class>.npz, timing.csv).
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

MODE = "full"  # "smoke": 2 training steps, the first class of each dataset, draw 42; "full": the run
FLAG = "rawhead"  # one of FLAGS; the Kaggle copies change only this line and MODE
FLAGS = ("rawhead", "rawrel")
HEAD_LR = 2e-2  # Adam moves a weight at most ~lr per step: 200 steps x 2e-2 = 4.0, room for the 1-5 the probe found
TRAIN = "joint"  # "joint": W1 (EXP-V1d-rawhead), V1 + head trained; "frozen_v1": W1b (EXP-V1e-w1b); "calib": EXP-V1f-cal
V1_WEIGHTS_SHA256 = "e2a1817622a695fc95d747f6da0153e7d3ffcd593a5a53f5db450685c8244fea"  # V1 run v3 = the pack run's
TAP_BLOCKS = (11, 17)  # 0-based RADIO-L blocks: layers 12 and 18 of 24 (the probe's mid12 / mid18)
TOP_FRAC = 0.01  # V1's image-score statistic: mean of the top 1% of a map
DATASETS = ("mpdd", "visa", "mvtec_ad", "btad")
GPU_DATASETS = {"0": ("visa", "mpdd"), "1": ("mvtec_ad", "btad")}  # = the pack's split (about equal test photos)
DRAWS = (42, 43, 44, 45, 46)  # V1's good-photo draws (= T0/T0b/pack/probe)
K_EVAL = (1, 2, 4)  # good photos per test photo; k = 0 (V1's zero-shot path, head silent) is always added
RIGHT = (0, 90, 180, 270)  # V1's test views of each good photo (rot90 of the model input)
PIXEL_DRAW, PIXEL_K = 42, (0, 1, 4)  # pixel metrics where V1 computed them
PLAN = {"draws": list(DRAWS), "k": list(K_EVAL)}
SMOKE_PLAN = {"draws": [42], "k": [1, 2, 4]}
IMAGE_METRICS = ("I-AUROC", "I-AP", "I-F1max")  # V1's image columns
PIXEL_METRICS = ("P-AUROC", "P-AP", "P-F1max", "AUPRO@30", "AUPRO@5")  # V1's pixel columns
NORMAL_DIRS = ("good", "ok")  # MVTec AD, MPDD and VisA keep normal photos in good/, BTAD in ok/ (defects in ko/)
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
MVTEC_TAR_SHA256 = "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"  # = T0b, V1b, pack, probe
BTAD_ZIP_SHA256 = "461c9387e515bfed41ecaae07c50cf6b10def647b36c9e31d239ab2736b10d2a"  # = T0b, V1b, pack, probe
V1_FILE_SHA256 = "a300bc7b1aa97ee09f7ce4e4e0067711256148b520e9dae749925b7c28a6e468"  # train_eval/main.py at fd8212d
V1_SOURCE_B64 = None  # make_kernel.py writes V1's file here; None in the repository copy, which the tests import
WORK = Path("/kaggle/working/v1d")
TMP = Path("/kaggle/temp/v1d") if Path("/kaggle/temp").exists() else Path("/tmp/v1d")


# ------------------------------------------------------------------ copied from the pack (pack.py)
# Byte-identical copies (a test checks): data are unpacked and checked as the pack did, V1's file is loaded under the
# same SHA-256 check, and V1's image score and map are computed by the pack's own code.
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


def pinned_one(paths: list[Path], sha: str, what: str) -> Path:
    """The file among paths whose SHA-256 is sha (the first by path if identical copies exist).
    Why not single(): a run's output can hold the merged file next to its per-GPU partial copies (the pack run v2 has
    v1c/zt_refs.csv plus v1c/w0/ and v1c/w1/zt_refs.csv), so the pinned hash, not the count, picks the file."""
    hits = sorted(p for p in paths if sha256_of(p) == sha)
    if not hits:
        raise RuntimeError(f"no {what} with the pinned SHA-256 among {sorted(paths)}")
    return hits[0]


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


def score_and_map(v1, compare, decoder, predictor, summary, fq, bank, spec: dict, device):
    """score_one plus V1's anomaly map: (1, spec['map'], spec['map']) float32 on the CPU (V1's post-processing)."""
    import torch

    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        c, extra, zmaps = compare(fq.float(), [bank])
        mask_logit, _ = decoder(fq + c)
        p = predictor(summary).squeeze(1)
        logit = p + extra
    m = v1.postprocess_maps(mask_logit, spec["map"], spec["mean_kernel"]).cpu()
    return float(logit.float().sigmoid()), logit_parts(v1, p, extra, zmaps[0]), m


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def merge_workers(work: Path, name: str, write_rows) -> list[dict]:
    """The rows of every worker folder (w0, w1, ...) in one list, also written to work/name."""
    rows = [r for w in sorted(work.glob("w[0-9]")) if (w / name).exists() for r in read_rows(w / name)]
    write_rows(work / name, rows)
    return rows


def dataset_means(rows: list[dict]) -> dict:
    """{(dataset, variant, k): I-AUROC}: the class mean per draw, then the mean over draws (V1's summarise, per
    variant)."""
    by: dict = {}
    for r in rows:
        by.setdefault((r["dataset"], r["variant"], int(r["k"]), str(r["seed"])), []).append(float(r["I-AUROC"]))
    per_draw: dict = {}
    for (ds, variant, k, _), vals in by.items():
        per_draw.setdefault((ds, variant, k), []).append(sum(vals) / len(vals))
    return {key: sum(v) / len(v) for key, v in per_draw.items()}


# ------------------------------------------------------------------ copied from the probe (probe.py; radio_vit and TapRecorder are V2's)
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


def prep_tap(t):
    """Block output tokens (B, P, D), any float dtype -> float16 on the CPU, centred per token and L2-normalised.

    Centring (LayerNorm without its scale) removes a common offset across a token's channels, which would otherwise
    push every cosine between mid-layer tokens towards 1; the final layer needs no centring (V1 uses plain L2)."""
    import torch

    t = t.float()
    t = t - t.mean(dim=-1, keepdim=True)
    return torch.nn.functional.normalize(t, dim=-1).half().cpu()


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


# ------------------------------------------------------------------ new for W1: the head and its inputs
def centre_norm(t):
    """prep_tap without the float16 CPU copy: (..., D) -> float32, centred per token, L2-normalised; keeps gradients."""
    import torch

    t = t.float()
    return torch.nn.functional.normalize(t - t.mean(dim=-1, keepdim=True), dim=-1)


def residual_maps(q, q_mids, bank, bank_mids):
    """Residuals of one photo: 1 - the best cosine of each query token to any bank token; final layer first, then each
    tapped block. q (P, D) and bank (M, D) L2-normalised; q_mids / bank_mids: per block (P, D) / (M, D), centred and
    L2-normalised. Returns a list of (P,) float32 tensors in [0, 2], differentiable in the query.

    .max(...).values, not .amax: its backward keeps only the winning indices, not the (P, M) similarity matrix."""
    out = [1.0 - (q.float() @ bank.float().T).max(dim=1).values]
    for qm, bm in zip(q_mids, bank_mids):
        out.append(1.0 - (qm.float() @ bm.float().T).max(dim=1).values)
    return out


def n_features(flag: str) -> int:
    """Head inputs: per map (final layer + each tapped block) 2 statistics (rawhead) or 4 (rawrel)."""
    if flag not in FLAGS:
        raise ValueError(f"flag must be one of {FLAGS}, not {flag!r}")
    return (len(TAP_BLOCKS) + 1) * (4 if flag == "rawrel" else 2)


def head_stats(v1, maps, flag: str):
    """The head's input for one photo, (n_features,) float32: per residual map its top-1% mean and max (rawhead), and
    for rawrel also its median and median absolute deviation (a photo that differs from the good photo everywhere has a
    high median; a local defect raises only the top)."""
    import torch

    feats = []
    for m in maps:
        feats += [v1.topk_mean_t(m, TOP_FRAC), m.max()]
        if flag == "rawrel":
            med = m.median()
            feats += [med, (m - med).abs().median()]
    return torch.stack(feats).float()


def make_head(n: int):
    """The head: Standardize (running mean and variance of the features) then a bias-free linear layer, n -> 1 logit,
    zero start, so V1's score is unchanged before training. A photo without a good photo never goes through the head
    (its head logit is 0 by construction, not through zero features).

    Why standardise (found in the smoke run, 2026-12-09): the features are all positive, so with a learning rate 200x
    V1's the raw linear head became a bias term in the first steps (all 12 weights -0.037 after 2 steps) and inverted
    the ranking; zero-mean features cannot shift every score, and unit variance lets one learning rate fit features of
    very different scales (a top-1% residual ~0.3, a MAD ~0.02)."""
    import torch
    from torch import nn

    class Standardize(nn.Module):
        """Cumulative (Welford) mean and variance of the features of training photos that have a good photo; used in
        training and at test alike (no batch statistics, so a micro-batch with one such photo works)."""

        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros((), dtype=torch.float64))
            self.register_buffer("mean", torch.zeros(n, dtype=torch.float64))
            self.register_buffer("m2", torch.zeros(n, dtype=torch.float64))

        def update(self, x) -> None:
            """Add the rows of x ((B, n), detached) to the running statistics (Welford's algorithm)."""
            for row in x.detach().double():
                self.count += 1
                d = row - self.mean
                self.mean += d / self.count
                self.m2 += d * (row - self.mean)

        def forward(self, x):
            std = (self.m2 / (self.count - 1).clamp(min=1.0)).sqrt().clamp(min=1e-6)
            return ((x.double() - self.mean) / std if self.count > 1 else x.double() - self.mean).float()

    linear = nn.Linear(n, 1, bias=False)
    nn.init.zeros_(linear.weight)
    return nn.Sequential(Standardize(), linear)


def head_weight(head):
    """The linear layer's weights (n,), for logs and checks."""
    return head[1].weight


def w1_state(v1, model, decoder, predictor, compare, head) -> dict:
    """V1's trainable state (its own function) plus the head."""
    state = v1.trainable_state(model, decoder, predictor, compare)
    state["head"] = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    return state


def load_w1(v1, state: dict, model, decoder, predictor, compare, head) -> None:
    v1.load_trainable(state, model, decoder, predictor, compare)
    head.load_state_dict(state["head"])


def head_banks(model, recorder, ref, device):
    """The head's good photo in training: V1's augmented good photo (ref, (B, 3, S, S)) in its 4 right-angle views,
    encoded without gradient in eval mode as V1 encodes it. Returns (view-0 tokens (B, P, D) = exactly V1's compare bank,
    per photo: (final (4P, D), [block (4P, D) per tap]))."""
    import torch

    views = []
    with torch.no_grad():
        for r in range(len(RIGHT)):
            _, rf = model(torch.rot90(ref, r, dims=(2, 3)) if r else ref.to(device))
            views.append((torch.nn.functional.normalize(rf.float(), dim=-1), [centre_norm(t) for t in recorder.take()]))
    per = [(torch.cat([v[0][j] for v in views]), [torch.cat([v[1][b][j] for v in views]) for b in range(len(TAP_BLOCKS))])
           for j in range(ref.shape[0])]
    return views[0][0], per


def train_w1(args, v1, builder=None) -> dict:
    """One rank of W1's training: V1's train_worker (run v3) plus the head. builder (tests only) replaces
    build_anomalyvfm. Differences from V1, line by line: the recorder taps two blocks; the good photo is also encoded
    in 3 more right-angle views (no gradient, eval mode); the head's features join the image score; the head has its own
    AdamW group (HEAD_LR); the log holds the head's weights; the head is saved with V1's state."""
    import torch
    import torch.distributed as dist

    flag = args.flag
    spec = json.loads(args.spec) if isinstance(args.spec, str) else args.spec
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if builder is None:
        sys.path.insert(0, str(args.tree))
        from utils import (
            torch_seed,  # AnomalyVFM's seeding (random, numpy, torch, CUDA)
        )

        torch_seed(v1.SEED)
        model, decoder, predictor, compare, img_transform = v1.build_anomalyvfm(Path(args.tree), spec)
        from repro_train import (
            enable_grad_checkpointing,  # AnomalyVFM-Repro patch 0005 (timm, non-reentrant)
        )

        enable_grad_checkpointing(model)
    else:
        torch.manual_seed(v1.SEED)
        model, decoder, predictor, compare, img_transform = builder(spec)
    head = make_head(n_features(flag))  # created last, so every V1 part starts exactly as in run v3
    for m in (model, decoder, predictor, compare, head):
        m.to(device).train()
    recorder = TapRecorder(model, TAP_BLOCKS)
    groups = [{"params": m.parameters()} for m in (model, decoder, predictor, compare)]
    groups.append({"params": head.parameters(), "lr": HEAD_LR})
    optimizer = torch.optim.AdamW(groups, lr=v1.LR, weight_decay=v1.WD)
    params = [p for g in optimizer.param_groups for p in g["params"] if p.requires_grad]

    names = Path(args.samples).read_text().split()
    sample = set(names)
    mine = v1.rank_names(names, spec["steps"], spec["micro"], spec["accum"], rank, world)
    ds = v1.make_pair_dataset(mine, sample, Path(args.synth), Path(args.twins), img_transform, spec["map"])
    loader = torch.utils.data.DataLoader(ds, batch_size=spec["micro"], shuffle=False, num_workers=args.workers,
                                         drop_last=False)
    it = iter(loader)
    per = spec["accum"] // world
    log, t_start = [], time.time()
    for step in range(spec["steps"]):
        t0 = time.time()
        for _ in range(per):
            batch = next(it)
            has = batch["has_ref"].bool()
            banks, hbanks = [None] * len(has), [None] * len(has)
            if has.any():  # good photos first, with no gradient and the encoder in eval mode (no random draws)
                model.eval()
                rf, per_photo = head_banks(model, recorder, batch["ref"][has].to(device), device)
                model.train()
                for j, i in enumerate(torch.nonzero(has).flatten().tolist()):
                    banks[i], hbanks[i] = rf[j], per_photo[j]
            x = batch["image"].to(device)
            summary, ftrs = model(x)
            q_taps = [centre_norm(t) for t in recorder.take()]
            g = spec["grid"]
            fq = ftrs.permute(0, 2, 1).reshape(x.shape[0], spec["feat"], g, g)
            c, extra, _ = compare(fq, banks)
            mask_logit, conf = decoder(fq + c)
            q = torch.nn.functional.normalize(ftrs.float(), dim=-1)
            with_ref = [i for i, hb in enumerate(hbanks) if hb is not None]
            extra2 = q.new_zeros(x.shape[0])
            if with_ref:  # photos without a good photo get no head term, exactly as at test time with k = 0
                feats = torch.stack([head_stats(v1, residual_maps(q[i], [t[i] for t in q_taps], *hbanks[i]), flag)
                                     for i in with_ref])
                head[0].update(feats)
                extra2 = extra2.index_put((torch.tensor(with_ref, device=device),), head(feats).squeeze(1))
            score = predictor(summary).squeeze(1) + extra + extra2
            loss, l_img, l_mask = v1.code_config_loss(mask_logit, conf, batch["mask"].to(device), score,
                                                      batch["is_anom"].float().to(device))
            (loss / spec["accum"]).backward()  # the official loop divides by the 4 accumulation steps
        if world > 1:
            v1.allreduce_grads(params, dist)
        optimizer.step()
        optimizer.zero_grad()
        loss_v, img_v, mask_v = loss.detach().item(), l_img.detach().item(), l_mask.detach().item()
        if not math.isfinite(loss_v):
            raise RuntimeError(f"step {step}: loss {loss_v} is not finite (registry stop rule)")
        hw = head_weight(head).detach().cpu().flatten().tolist()
        if step == 100 and max(abs(w) for w in hw) < 0.05:
            raise RuntimeError(f"step 100: head weights {hw} did not move (registry stop rule)")
        row = {"step": step, "loss": loss_v, "l_img": img_v, "l_mask": mask_v, "seconds": round(time.time() - t0, 2),
               "w2_norm": float(compare.w2.weight.norm()), "img_w": compare.img.weight.detach().cpu().tolist()[0],
               "head_w": [round(w, 5) for w in hw]}
        if cuda:
            row["peak_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
        log.append(row)
        if rank == 0 and (step % 10 == 0 or step == spec["steps"] - 1):
            print(json.dumps(row), flush=True)
            v1.write_rows(out / "train_log.csv", log)
        if world > 1 and step % 25 == 0:  # every rank must hold the same parameters (identical steps)
            fp = torch.stack([p.detach().double().sum() for p in params]).sum().reshape(1)
            fps = [torch.zeros_like(fp) for _ in range(world)]
            dist.all_gather(fps, fp)
            if len({float(f) for f in fps}) != 1:
                raise RuntimeError(f"step {step}: ranks diverged ({[float(f) for f in fps]})")
    if rank == 0:
        torch.save(w1_state(v1, model, decoder, predictor, compare, head), out / "w1_trainable.pt")
        v1.write_rows(out / "train_log.csv", log)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return {"steps": spec["steps"], "seconds": round(time.time() - t_start, 1), "last": log[-1] if log else None}


# ------------------------------------------------------------------ evaluation
def train_w1b(args, v1, builder=None) -> dict:
    """W1b (EXP-V1e-w1b): V1 run v3's trained weights are loaded and frozen; only the head learns, on V1's training pairs
    in V1's order, with V1's image loss (sigmoid focal) on V1's DETACHED logit plus the head, for the photos that have a
    good photo. Why: in W1 (joint training) the fast head took over the image decision and V1's predictor stopped learning
    (alone at k = 0: 85.51 vs V1's 92.31); with V1 frozen, k = 0 is V1 by construction and the head can only add what
    V1's logit misses. V1 runs in eval mode, as at test time, and with no gradient (no backward through the encoder)."""
    import torch
    import torch.distributed as dist
    from torchvision.ops import sigmoid_focal_loss

    flag = args.flag
    spec = json.loads(args.spec) if isinstance(args.spec, str) else args.spec
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if builder is None:
        sys.path.insert(0, str(args.tree))
        from utils import torch_seed

        torch_seed(v1.SEED)
        model, decoder, predictor, compare, img_transform = v1.build_anomalyvfm(Path(args.tree), spec)
    else:
        torch.manual_seed(v1.SEED)
        model, decoder, predictor, compare, img_transform = builder(spec)
    v1_state = torch.load(args.v1_weights, map_location="cpu")
    v1.load_trainable(v1_state, model, decoder, predictor, compare)
    for m in (model, decoder, predictor, compare):
        m.to(device).eval()
        m.requires_grad_(False)
    head = make_head(n_features(flag)).to(device).train()
    recorder = TapRecorder(model, TAP_BLOCKS)
    optimizer = torch.optim.AdamW(head.parameters(), lr=HEAD_LR, weight_decay=v1.WD)
    params = list(head.parameters())
    names = Path(args.samples).read_text().split()
    mine = v1.rank_names(names, spec["steps"], spec["micro"], spec["accum"], rank, world)
    ds = v1.make_pair_dataset(mine, set(names), Path(args.synth), Path(args.twins), img_transform, spec["map"])
    loader = torch.utils.data.DataLoader(ds, batch_size=spec["micro"], shuffle=False, num_workers=args.workers,
                                         drop_last=False)
    it = iter(loader)
    per = spec["accum"] // world
    log, t_start = [], time.time()
    for step in range(spec["steps"]):
        t0, losses = time.time(), []
        for _ in range(per):
            batch = next(it)
            has = batch["has_ref"].bool()
            if not has.any():  # no good photo in this micro-batch: the head has nothing to learn from it
                continue
            with torch.no_grad():
                rf, per_photo = head_banks(model, recorder, batch["ref"][has].to(device), device)
                banks, hbanks = [None] * len(has), [None] * len(has)
                for j, i in enumerate(torch.nonzero(has).flatten().tolist()):
                    banks[i], hbanks[i] = rf[j], per_photo[j]
                x = batch["image"].to(device)
                summary, ftrs = model(x)
                q_taps = [centre_norm(t) for t in recorder.take()]
                g = spec["grid"]
                fq = ftrs.permute(0, 2, 1).reshape(x.shape[0], spec["feat"], g, g)
                _, extra, _ = compare(fq, banks)
                base = predictor(summary).squeeze(1) + extra  # V1's own image logit, fixed
                q = torch.nn.functional.normalize(ftrs.float(), dim=-1)
                with_ref = [i for i, hb in enumerate(hbanks) if hb is not None]
                feats = torch.stack([head_stats(v1, residual_maps(q[i], [t[i] for t in q_taps], *hbanks[i]), flag)
                                     for i in with_ref])
            head[0].update(feats)
            idx = torch.tensor(with_ref, device=device)
            logit = base[idx].float() + head(feats).squeeze(1)
            loss = sigmoid_focal_loss(logit, batch["is_anom"].float().to(device)[idx], reduction="mean")
            (loss / spec["accum"]).backward()
            losses.append(loss.detach().item())
        if world > 1:
            v1.allreduce_grads(params, dist)
        if losses:
            optimizer.step()
        optimizer.zero_grad()
        loss_v = sum(losses) / len(losses) if losses else 0.0
        if not math.isfinite(loss_v):
            raise RuntimeError(f"step {step}: loss {loss_v} is not finite (registry stop rule)")
        hw = head_weight(head).detach().cpu().flatten().tolist()
        if step == 100 and max(abs(w) for w in hw) < 0.05:
            raise RuntimeError(f"step 100: head weights {hw} did not move (registry stop rule)")
        row = {"step": step, "loss": loss_v, "l_img": loss_v, "l_mask": 0.0, "seconds": round(time.time() - t0, 2),
               "w2_norm": float(compare.w2.weight.norm()), "img_w": compare.img.weight.detach().cpu().tolist()[0],
               "head_w": [round(w, 5) for w in hw]}
        if cuda:
            row["peak_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
        log.append(row)
        if rank == 0 and (step % 10 == 0 or step == spec["steps"] - 1):
            print(json.dumps(row), flush=True)
            v1.write_rows(out / "train_log.csv", log)
        if world > 1 and step % 25 == 0:  # every rank must hold the same head
            fp = torch.stack([p.detach().double().sum() for p in params]).sum().reshape(1)
            fps = [torch.zeros_like(fp) for _ in range(world)]
            dist.all_gather(fps, fp)
            if len({float(f) for f in fps}) != 1:
                raise RuntimeError(f"step {step}: ranks diverged ({[float(f) for f in fps]})")
    if rank == 0:  # V1's own state, unchanged, plus the head (trainable_state would save no backbone tensor now that
        # they are frozen, and eval_w1 must load exactly V1 run v3)
        torch.save({**v1_state, "head": {k: v.detach().cpu() for k, v in head.state_dict().items()}},
                   out / "w1_trainable.pt")
        v1.write_rows(out / "train_log.csv", log)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return {"steps": spec["steps"], "seconds": round(time.time() - t_start, 1), "last": log[-1] if log else None}


def setting(k: int, draw) -> str:
    """Key of one setting: '0|' (no good photo) or e.g. '4|42'."""
    return f"{k}|{'' if draw is None else draw}"


def class_eval(v1, parts, recorder, paths: list[Path], train_dir: Path, spec: dict, device, plan: dict, flag: str):
    """W1's score for each test photo of one class at k = 0 and every (k, draw) of plan, and maps where pixel metrics
    are computed. parts: (model, decoder, predictor, compare, head, tf). Returns (keys, prob (N, S), parts (N, S, 3) =
    [V1's predictor logit, V1's extra logit, head logit], feats (N, S, F), maps {key: N x (1, m, m)})."""
    import numpy as np
    import torch

    model, decoder, predictor, compare, head, tf = parts
    n, d, g = len(paths), spec["feat"], spec["grid"]
    nf, kmax = n_features(flag), max(plan["k"])
    keys = [setting(0, None)] + [setting(k, draw) for draw in plan["draws"] for k in plan["k"]]
    prob = np.full((n, len(keys)), np.nan, dtype=np.float64)
    logit_parts = np.full((n, len(keys), 3), np.nan, dtype=np.float32)
    feats = np.zeros((n, len(keys), nf), dtype=np.float32)
    maps: dict = {}
    summ, toks, taps = encode_taps(v1, model, tf, recorder, paths, device)

    def at(i: int):
        return summ[i:i + 1].to(device), toks[i].to(device).T.reshape(1, d, g, g)

    def score(i: int, key: str, k: int, draw, bank, f):
        summary, fq = at(i)
        if k in PIXEL_K and draw in (None, PIXEL_DRAW):
            _, lp, m = score_and_map(v1, compare, decoder, predictor, summary, fq, bank, spec, device)
            maps.setdefault(key, [None] * n)[i] = m
        else:
            _, lp = score_one(v1, compare, predictor, summary, fq, bank, device)
        with torch.no_grad():
            h = float(head(f.to(device)[None]).squeeze()) if f is not None else 0.0
        col = keys.index(key)
        logit = lp[0] + lp[1] + h
        prob[i, col] = 1.0 / (1.0 + math.exp(-logit))
        logit_parts[i, col] = [lp[0], lp[1], h]
        if f is not None:
            feats[i, col] = f.cpu().numpy()

    for i in range(n):
        score(i, setting(0, None), 0, None, None, None)
    per_right = len(RIGHT) * g * g
    for draw in plan["draws"]:
        refs = v1.pick_references(train_dir, draw, kmax)
        views = [[view_taps(v1, model, tf, recorder, p, a, device) for a in RIGHT] for p in refs]
        bank = torch.cat([vw[0] for photo in views for vw in photo]).to(device)  # V1's order: photo, then view
        ref_tok = [torch.cat([vw[0] for vw in photo]).to(device) for photo in views]
        ref_mid = [[torch.cat([vw[2][b] for vw in photo]).to(device) for b in range(len(TAP_BLOCKS))]
                   for photo in views]
        for i in range(n):
            q = torch.nn.functional.normalize(toks[i].to(device), dim=-1)
            q_mid = [t[i].to(device) for t in taps]
            with torch.no_grad():
                per_ref = [residual_maps(q, q_mid, ref_tok[r], ref_mid[r]) for r in range(len(refs))]
            for k in plan["k"]:
                maps_k = [torch.stack([per_ref[r][m] for r in range(k)]).amin(0) for m in range(len(TAP_BLOCKS) + 1)]
                score(i, setting(k, draw), k, draw, bank[:k * per_right], head_stats(v1, maps_k, flag))
        del bank, ref_tok, ref_mid, views
    return keys, prob, logit_parts, feats, maps


def w1_builder(v1, tree: Path, flag: str):
    """builder(spec) for evaluation: V1's model as V1 builds it, plus the head (loaded with the weights later)."""
    def build(spec):
        model, decoder, predictor, compare, tf = v1.build_anomalyvfm(tree, spec)
        return model, decoder, predictor, compare, make_head(n_features(flag)), tf
    return build


def eval_w1(args, v1, builder=None) -> dict:
    """One GPU's share: every class of args.classes; rows and per-photo scores written after each class. builder(spec)
    -> (model, decoder, predictor, compare, head, transform) (the tests pass a tiny stand-in)."""
    import numpy as np
    import torch

    def arg(value):
        return json.loads(value) if isinstance(value, str) else value

    spec, plan, flag = arg(args.spec), arg(args.plan), args.flag
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    out = Path(args.out)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    fm = v1.load_module(Path(args.fm), "fullmetrics_v1d")
    model, decoder, predictor, compare, head, tf = (builder or w1_builder(v1, Path(args.tree), flag))(spec)
    load_w1(v1, torch.load(args.weights, map_location="cpu"), model, decoder, predictor, compare, head)
    for m in (model, decoder, predictor, compare, head):
        m.to(device).eval()
    recorder = TapRecorder(model, TAP_BLOCKS)
    roots, zmaps, classes = json.loads(args.roots), json.loads(args.zmaps), json.loads(args.classes)
    img_rows, pix_rows, timing = [], [], []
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
            keys, prob, lparts, feats, maps = class_eval(v1, (model, decoder, predictor, compare, head, tf), recorder,
                                                         paths, Path(roots[ds]) / cls / "train" / "good", spec,
                                                         device, plan, flag)
            for j, key in enumerate(keys):
                k, draw = key.split("|")
                im = fm.image_metrics(prob[:, j], labels)
                img_rows.append({"dataset": ds, "class": cls, "variant": flag, "k": int(k), "seed": draw,
                                 **{m: 100 * im[m] for m in IMAGE_METRICS}})
            masks = torch.from_numpy(np.asarray(z["masks"]))
            for key in sorted(maps):
                k, draw = key.split("|")
                pm = fm.evaluate_class(pairs=[(fm.to_map_size(torch.cat(maps[key])).float(), masks)],
                                       device=str(device), aupro=True)
                pix_rows.append({"dataset": ds, "class": cls, "variant": flag, "k": int(k), "seed": draw,
                                 **{m: 100 * pm[m] for m in PIXEL_METRICS}})
            np.savez(out / "scores" / f"{ds}__{cls}.npz", ids=np.asarray(z["ids"], dtype=str),
                     labels=labels.astype(np.uint8), settings=np.asarray(keys), prob=prob.astype(np.float32),
                     parts=lparts, feats=feats)
            timing.append({"dataset": ds, "class": cls, "n_test": len(paths), "seconds": round(time.time() - t0, 1)})
            for name, rows in (("metrics_image.csv", img_rows), ("metrics_pixel.csv", pix_rows),
                               ("timing.csv", timing)):
                v1.write_rows(out / name, rows)
            print(json.dumps({"done": f"{ds}/{cls}", "seconds": round(time.time() - t0)}), flush=True)
    return {"image_rows": len(img_rows), "pixel_rows": len(pix_rows), "classes": len(timing)}


# ------------------------------------------------------------------ new for EXP-V1f-cal: good-photo calibration
CAL_AUGS = 4  # nuisance copies of each good photo
CAL_ROT = 10.0  # degrees: rotation drawn uniformly in [-CAL_ROT, CAL_ROT]
CAL_CROP = 0.86  # centre crop after the rotation: a square turned by 10 degrees keeps a black-free centre of 1 / (cos 10 + sin 10) = 0.863
CAL_BC = (0.8, 1.2)  # brightness and contrast factors, each drawn uniformly
CAL_KINDS = ("self", "loo", "aug")


def feature_names(flag: str) -> list[str]:
    """Names of head_stats' outputs in order: per map (final layer, then each tapped block, 1-based) its top-1% mean and
    max (and median, MAD for rawrel); = analyse.py's feature_names."""
    maps = ["final"] + [f"block{b + 1}" for b in TAP_BLOCKS]
    stats = ("top1", "max", "median", "mad") if flag == "rawrel" else ("top1", "max")
    return [f"{m}_{s}" for m in maps for s in stats]


def calib_augment(img, rng, rot=None, crop=CAL_CROP, bright=None, contrast=None):
    """A nuisance copy of a good photo: PIL RGB in, PIL RGB of the same size out. Rotation by a small angle, centre crop
    that removes the rotation's black corners, resize back, then brightness and contrast. Values left None are drawn
    from rng (a random.Random). Why: how far a product's tokens move under small pose and lighting changes says how
    much a raw residual can be trusted for it, and this needs only the one good photo, so it exists at k = 1."""
    import torchvision.transforms.functional as TF
    from torchvision.transforms import InterpolationMode

    rot = rng.uniform(-CAL_ROT, CAL_ROT) if rot is None else rot
    bright = rng.uniform(*CAL_BC) if bright is None else bright
    contrast = rng.uniform(*CAL_BC) if contrast is None else contrast
    w, h = img.size
    out = TF.rotate(img, rot, interpolation=InterpolationMode.BILINEAR, fill=0) if rot else img
    if crop < 1.0:
        out = TF.resize(TF.center_crop(out, [round(h * crop), round(w * crop)]), [h, w],
                        interpolation=InterpolationMode.BILINEAR)
    if bright != 1.0:
        out = TF.adjust_brightness(out, bright)
    if contrast != 1.0:
        out = TF.adjust_contrast(out, contrast)
    return out


def calib_class(v1, model, tf, recorder, train_dir: Path, plan: dict, device, flag: str, tag: str) -> list[dict]:
    """EXP-V1f-cal's statistics for one class: for every draw and k of plan and each good photo j < k, head_stats of j
    scored like a test photo against
      self  the k good photos' banks (they hold j itself: a reading check, every residual ~0),
      loo   the other k - 1 good photos' banks (k >= 2: how far real normal instances differ),
      aug   the k good photos' banks, for CAL_AUGS nuisance copies of j (calib_augment, seed from tag, draw, j, copy).
    Banks and nesting are class_eval's: k photos = the first k of pick_references(train_dir, draw, max k), each in V1's
    4 right-angle views; a query is a photo's view-0 encoding (v1.encode, as test photos are encoded); maps are the
    minimum over the chosen photos' residual maps. Returns rows {draw, k, j, kind, aug, <feature_names>: float}."""
    import random

    import torch
    from PIL import Image

    names, kmax, n_maps = feature_names(flag), max(plan["k"]), len(TAP_BLOCKS) + 1
    rows: list[dict] = []

    def per_ref(q, q_mid, ref_tok, ref_mid):  # residual maps of one query against each good photo separately
        with torch.no_grad():
            return [residual_maps(q.to(device), [t.to(device) for t in q_mid], tok, mid)
                    for tok, mid in zip(ref_tok, ref_mid)]

    for draw in plan["draws"]:
        refs = v1.pick_references(train_dir, draw, kmax)
        if len(refs) < kmax:
            raise RuntimeError(f"{tag}: {len(refs)} normal training photos, {kmax} needed (registry stop rule)")
        views = [[view_taps(v1, model, tf, recorder, p, a, device) for a in RIGHT] for p in refs]
        ref_tok = [torch.cat([vw[0] for vw in photo]).to(device) for photo in views]
        ref_mid = [[torch.cat([vw[2][b] for vw in photo]).to(device) for b in range(len(TAP_BLOCKS))]
                   for photo in views]
        # view 0 of each good photo = how a test photo is encoded
        own = [per_ref(views[j][0][0], views[j][0][2], ref_tok, ref_mid) for j in range(kmax)]
        augs = {}
        for j, path in enumerate(refs):
            img = Image.open(path).convert("RGB")
            for a in range(CAL_AUGS):
                copy = calib_augment(img, random.Random(v1.stable_seed("cal-aug", tag, draw, j, a)))
                _, tokens = v1.encode(model, tf, [copy], device)
                augs[(j, a)] = per_ref(torch.nn.functional.normalize(tokens[0], dim=-1),
                                       [prep_tap(t)[0] for t in recorder.take()], ref_tok, ref_mid)

        def stats(maps_per_ref, chosen) -> list[float]:
            maps = [torch.stack([maps_per_ref[r][m] for r in chosen]).amin(0) for m in range(n_maps)]
            return head_stats(v1, maps, flag).tolist()

        for k in plan["k"]:
            for j in range(k):
                base = {"draw": draw, "k": k, "j": j}
                rows.append({**base, "kind": "self", "aug": "", **dict(zip(names, stats(own[j], range(k))))})
                if k >= 2:
                    others = [r for r in range(k) if r != j]
                    rows.append({**base, "kind": "loo", "aug": "", **dict(zip(names, stats(own[j], others)))})
                for a in range(CAL_AUGS):
                    rows.append({**base, "kind": "aug", "aug": a, **dict(zip(names, stats(augs[(j, a)], range(k))))})
        del views, ref_tok, ref_mid, own, augs
    return rows


def calib_w1(args, v1, builder=None) -> dict:
    """One GPU's share of EXP-V1f-cal: V1 run v3's weights (args.v1_weights; frozen, eval mode) and calib_class for every
    class of args.classes; rows are written after each class to <out>/calib.csv (and timing.csv). builder(spec) ->
    (model, decoder, predictor, compare, transform) (the tests pass a tiny stand-in). No test photo is read."""
    import torch

    def arg(value):
        return json.loads(value) if isinstance(value, str) else value

    spec, plan, flag = arg(args.spec), arg(args.plan), args.flag
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, decoder, predictor, compare, tf = (builder(spec) if builder is not None
                                              else v1.build_anomalyvfm(Path(args.tree), spec))
    v1.load_trainable(torch.load(args.v1_weights, map_location="cpu"), model, decoder, predictor, compare)
    for m in (model, decoder, predictor, compare):
        m.to(device).eval()
    recorder = TapRecorder(model, TAP_BLOCKS)
    roots, classes = json.loads(args.roots), json.loads(args.classes)
    rows, timing = [], []
    for ds, cls_list in classes.items():
        for cls in cls_list:
            t0 = time.time()
            for r in calib_class(v1, model, tf, recorder, Path(roots[ds]) / cls / "train" / "good", plan, device, flag,
                                 f"{ds}/{cls}"):
                rows.append({"dataset": ds, "class": cls, **r})
            timing.append({"dataset": ds, "class": cls, "seconds": round(time.time() - t0, 1)})
            v1.write_rows(out / "calib.csv", rows)
            v1.write_rows(out / "timing.csv", timing)
            print(json.dumps({"done": f"{ds}/{cls}", "seconds": round(time.time() - t0)}), flush=True)
    return {"rows": len(rows), "classes": len(timing)}


# ------------------------------------------------------------------ new for EXP-V1g-scorers: training-free scorer bake-off
SC_MID = tuple(range(8, 15))  # 0-based blocks 8-14 = layers 9-15 of 24: SubspaceAD's middle-layer average, adapted
SC_B18 = 17  # 0-based block 17 = layer 18 (W1's second tap)
SC_B12 = 11  # 0-based block 11 = layer 12 (W1's first tap; recorded for EXP-V1j-zt-addon)
SC_LAYERS = ("final", "b18", "mid")
SC_BANKS = ("v4", "r30")  # V1's 4 right-angle views; SubspaceAD's original + 30 random rotations
SC_SCORERS = ("knn", "anoco", "pca", "lpca")
SC_ROT, SC_ROT_MAX = 30, 345.0  # SubspaceAD (arXiv 2602.23013 §3.1): 30 rotations drawn in [0, 345] degrees
SC_TAU = 0.99  # explained variance kept (SubspaceAD §3.2; LocalSubspaceAD)
SC_K = 128  # LocalSubspaceAD's clusters (arXiv 2611.32424 §3), capped at N // 20
SC_KMEANS_ITERS = 20
SC_TOPM = 64  # ANoCo candidates per query, sorted by cosine; its prefix rule keeps fewer
SC_LAMQ = 1.0  # ANoCo's query stabilisation weight lambda_q (its S2: flat, best near 1)
SC_PLAN = {"draws": [42], "k": [1, 2, 4]}  # stage 1 screen (registry amended_2: 3 draws forecast ~8.6 h > 4 h)
SC_SMOKE_PLAN = {"draws": [42], "k": [1, 2, 4]}
SC_CHUNK = 32768  # bank rows per similarity block (a (2304, 32768) float block is 0.3 GB)
SC_ROWS = 576  # query rows per ANoCo block: (576, 64, 1024) float32 gathers are 0.15 GB each


def sc_taps() -> tuple[int, ...]:
    """The blocks the bake-off records: the middle seven and block 18."""
    return tuple(sorted(set(SC_MID) | {SC_B18, SC_B12}))


def sc_combos() -> list[str]:
    """Names of the scored combinations, 'scorer/layer/bank', in output order."""
    return [f"{s}/{lay}/{b}" for s in SC_SCORERS for lay in SC_LAYERS for b in SC_BANKS]


def sc_encode(v1, model, tf, recorder, items, device, rot90: int = 0) -> dict:
    """V1's encoding of photos (paths or PIL images), 8 per forward as v1.encode batches them. Returns per layer the
    features WITHOUT normalisation: final (N, P, D) float32 = V1's tokens; b18 (N, P, D) = block 18's raw output in the
    dtype the forward produced (float16 under the GPU's autocast), unrounded, so sc_unit equals prep_tap exactly;
    mid (N, P, D) float16 = the mean of the middle blocks' raw outputs."""
    import torch

    out: dict = {lay: [] for lay in SC_LAYERS}
    for start in range(0, len(items), 8):
        _, tokens = v1.encode(model, tf, items[start:start + 8], device, rot90=rot90)
        taps = dict(zip(recorder.taps, recorder.take()))
        out["final"].append(tokens.float().cpu())
        out["b18"].append(taps[SC_B18].cpu())
        out.setdefault("b12", []).append(taps[SC_B12].cpu())
        out["mid"].append(torch.stack([taps[b].float() for b in SC_MID]).mean(0).half().cpu())
    return {lay: torch.cat(v) for lay, v in out.items()}


def sc_raw(x, layer: str):
    """Features the statistical scorers read: float32; mid-layer features centred per token (as W1 centres them before
    matching: a common offset across channels would dominate distances), the final layer as V1 gives it."""
    x = x.float()
    return x if layer == "final" else x - x.mean(dim=-1, keepdim=True)


def sc_unit(x, layer: str):
    """Unit features for cosine matching, exactly as W1 builds them: final = L2-normalised float32 (V1's bank);
    mid layers = prep_tap's centre + L2 normalisation, rounded to float16."""
    import torch

    if layer == "final":
        return torch.nn.functional.normalize(x.float(), dim=-1)
    return torch.nn.functional.normalize(sc_raw(x, layer), dim=-1).half()


def sc_topm(q, bank, m: int = SC_TOPM, chunk: int = SC_CHUNK):
    """Top-m cosine similarities of each query row in the bank, block by block. q (P, D), bank (M, D): unit rows of one
    dtype (float32 for exact residuals, float16 for the large rotation banks). Returns (values (P, m') float32
    descending, indices (P, m') long), m' = min(m, M)."""
    import torch

    m = min(m, bank.shape[0])
    best_v = best_i = None
    for start in range(0, bank.shape[0], chunk):
        sims = (q @ bank[start:start + chunk].T).float()
        v, i = sims.topk(min(m, sims.shape[1]), dim=1)
        i = i + start
        if best_v is not None:
            v, i = torch.cat([best_v, v], 1), torch.cat([best_i, i], 1)
            v, sel = v.topk(m, dim=1)
            i = i.gather(1, sel)
        best_v, best_i = v, i
    return best_v, best_i


def anoco_scores(q_raw, bank_raw, bank_unit, top_v, top_i, lam: float = SC_LAMQ, rows: int = SC_ROWS):
    """ANoCo's non-conformity per query token (arXiv 2605.28428 §3.2-3.6).
    q_raw (P, D) float32 query features; bank_raw (M, D) the bank's features (same space); bank_unit (M, D) their unit
    rows; top_v / top_i (P, m) the cosine candidates of each query, best first (sc_topm). Steps:
      anchor j* = the best candidate, s* its cosine; a_j = cos(anchor, candidate j); neighbours N(i) = the longest
      prefix of the sorted candidates with a_j > s* (Eq. 1; the anchor itself always kept: a = 1);
      w_ij = s_ij x alpha_ij, alpha = 2 |q| |r| / (|q| + |r|) (Eq. 2);
      f~ = (lam f + sum_j w_ij r_j) / (lam + sum_j w_ij) (the closed form of Eq. 9 for a bipartite graph);
      E = |f~ - f|^2 (1 - cos(f~, f)) (Eq. 10).
    Returns (P,) float32. Limit: the 64 candidates cap the prefix (the paper sorts the whole bank)."""
    import torch

    out = []
    for s in range(0, q_raw.shape[0], rows):
        f, v, idx = q_raw[s:s + rows].float(), top_v[s:s + rows].float(), top_i[s:s + rows]
        anchor = bank_unit[idx[:, 0]].float()
        a = torch.einsum("pd,pmd->pm", anchor, bank_unit[idx].float())
        keep = a > v[:, :1]
        keep[:, 0] = True
        keep = keep.int().cumprod(dim=1).bool()  # longest prefix where the rule holds
        r = bank_raw[idx].float()
        fn, rn = f.norm(dim=1, keepdim=True), r.norm(dim=2)
        w = v * (2 * fn * rn / (fn + rn).clamp_min(1e-12)) * keep
        new = (lam * f + torch.einsum("pm,pmd->pd", w, r)) / (lam + w.sum(1, keepdim=True))
        cos = torch.nn.functional.cosine_similarity(new, f, dim=1)
        out.append((new - f).pow(2).sum(1) * (1 - cos))
    return torch.cat(out)


def pca_fit(x, tau: float = SC_TAU):
    """SubspaceAD's normal subspace (arXiv 2602.23013 §3.2): x (N, D) float32 -> (mean (D,), basis (D, r)), r = the
    fewest leading principal directions whose variance reaches tau of the total. With N <= D the SVD of the centred
    rows gives the same directions more cheaply. A single row (or no variance) gives an empty basis: the residual is
    then the distance to the mean."""
    import torch

    mu = x.mean(0)
    xc = x - mu
    if x.shape[0] <= x.shape[1]:
        _, sv, vt = torch.linalg.svd(xc, full_matrices=False)
        ev, vecs = sv.pow(2), vt.T
    else:
        ev, vecs = torch.linalg.eigh(xc.T @ xc)
        ev, vecs = ev.flip(0), vecs.flip(1)  # descending
    ev = ev.clamp_min(0)
    total = float(ev.sum())
    if total <= 0:
        return mu, vecs[:, :0]
    r = int(torch.searchsorted(ev.cumsum(0) / total, torch.tensor(tau, device=ev.device, dtype=ev.dtype))) + 1
    return mu, vecs[:, :min(r, vecs.shape[1])]


def pca_score(q, mu, basis):
    """Squared distance of each row of q (P, D) to the affine subspace mu + span(basis): |q - mu|^2 - |basis^T (q - mu)|^2
    (clamped at 0 against rounding). (P,) float32."""
    qc = q - mu
    return (qc.pow(2).sum(1) - (qc @ basis).pow(2).sum(1)).clamp_min(0)


def sq_dists(x, c, chunk: int = SC_CHUNK):
    """Squared Euclidean distances (N, K) between rows of x and centres c, block by block."""
    import torch

    cn = c.pow(2).sum(1)
    return torch.cat([(x[s:s + chunk].pow(2).sum(1, keepdim=True) - 2 * x[s:s + chunk] @ c.T + cn).clamp_min(0)
                      for s in range(0, x.shape[0], chunk)])


def kmeans(x, k: int, seed: int, iters: int = SC_KMEANS_ITERS):
    """k-means++ seeding then Lloyd iterations (LocalSubspaceAD clusters with plain k-means). x (N, D) float32;
    returns labels (N,) long. Deterministic for a seed; an empty cluster keeps its centre."""
    import torch

    g = torch.Generator().manual_seed(seed)
    n = x.shape[0]
    idx = [int(torch.randint(n, (1,), generator=g))]
    d2 = (x - x[idx[0]]).pow(2).sum(1)
    for _ in range(1, k):
        p = d2.double().cpu()
        nxt = int(torch.multinomial(p / p.sum(), 1, generator=g)) if float(p.sum()) > 0 else int(
            torch.randint(n, (1,), generator=g))
        idx.append(nxt)
        d2 = torch.minimum(d2, (x - x[nxt]).pow(2).sum(1))
    c = x[idx].clone()
    for _ in range(iters):
        labels = sq_dists(x, c).argmin(1)
        count = torch.bincount(labels, minlength=k)
        sums = torch.zeros_like(c).index_add_(0, labels, x)
        c = torch.where((count > 0)[:, None], sums / count.clamp_min(1)[:, None].to(x.dtype), c)
    return sq_dists(x, c).argmin(1)


def lpca_fit(x, seed: int, tau: float = SC_TAU, k_max: int = SC_K) -> list:
    """LocalSubspaceAD (arXiv 2611.32424 §3): K = min(k_max, N // 20) k-means clusters, one pca_fit per non-empty
    cluster. Returns [(mean, basis)]."""
    labels = kmeans(x, max(1, min(k_max, x.shape[0] // 20)), seed)
    return [pca_fit(x[labels == c], tau) for c in labels.unique().tolist()]


def lpca_score(q, comps: list):
    """The smallest pca_score over the local subspaces. (P,) float32."""
    import torch

    return torch.stack([pca_score(q, mu, b) for mu, b in comps]).amin(0)


def sc_rotations(v1, path: Path, tag: str, draw: int, j: int) -> list:
    """The good photo and SC_ROT rotated copies (SubspaceAD's recipe: angle uniform in [0, SC_ROT_MAX], black corners),
    angles seeded by (tag, draw, j, copy). PIL images."""
    import random

    import torchvision.transforms.functional as TF
    from PIL import Image
    from torchvision.transforms import InterpolationMode

    img = Image.open(path).convert("RGB")
    angles = [random.Random(v1.stable_seed("sc-rot", tag, draw, j, a)).uniform(0.0, SC_ROT_MAX) for a in range(SC_ROT)]
    return [img] + [TF.rotate(img, ang, interpolation=InterpolationMode.BILINEAR, fill=0) for ang in angles]


def sc_class(v1, model, tf, recorder, paths: list[Path], train_dir: Path, plan: dict, device, tag: str):
    """Every combination's image scores for the test photos of one class. Returns (keys ['k|draw'], combos, scores
    (N, S, C, 2) float32 = [top-1% mean, max] of each combination's token scores).
    Banks per (draw, k): v4 = the first k good photos (pick_references, as V1) in V1's 4 right-angle views; r30 = the
    same k photos, each original + SC_ROT rotations. Banks are fitted once per (draw, k, layer, bank) and every test photo
    is scored against them. v4 similarities in float32 (knn equals W1's residuals), r30 in float16 (speed)."""
    import numpy as np
    import torch

    test = sc_encode(v1, model, tf, recorder, paths, device)
    combos, kmax = sc_combos(), max(plan["k"])
    keys = [setting(k, d) for d in plan["draws"] for k in plan["k"]]
    scores = np.full((len(paths), len(keys), len(combos), 2), np.nan, dtype=np.float32)
    for draw in plan["draws"]:
        refs = v1.pick_references(train_dir, draw, kmax)
        views = [[sc_encode(v1, model, tf, recorder, [p], device, rot90=a // 90) for a in RIGHT] for p in refs]
        rots = [sc_encode(v1, model, tf, recorder, sc_rotations(v1, p, tag, draw, j), device)
                for j, p in enumerate(refs)]
        for k in plan["k"]:
            col = keys.index(setting(k, draw))
            for layer in SC_LAYERS:
                banks = {"v4": torch.cat([vw[layer][0] for photo in views[:k] for vw in photo]),
                         "r30": torch.cat([r[layer].flatten(0, 1) for r in rots[:k]])}
                for bank_name, feats in banks.items():
                    raw = sc_raw(feats.to(device), layer)
                    unit = sc_unit(feats.to(device), layer)
                    dtype = torch.float32 if bank_name == "v4" else torch.float16
                    unit_m = unit.to(dtype)
                    pca = pca_fit(raw)
                    lpca = lpca_fit(raw, v1.stable_seed("sc-km", tag, draw, k, layer, bank_name))
                    for i in range(len(paths)):
                        qx = test[layer][i].to(device)
                        q_raw, q_unit = sc_raw(qx, layer), sc_unit(qx, layer).to(dtype)
                        with torch.no_grad():
                            top_v, top_i = sc_topm(q_unit, unit_m)
                            maps = {"knn": 1.0 - top_v[:, 0], "anoco": anoco_scores(q_raw, raw, unit, top_v, top_i),
                                    "pca": pca_score(q_raw, *pca), "lpca": lpca_score(q_raw, lpca)}
                        for scorer, m in maps.items():
                            c = combos.index(f"{scorer}/{layer}/{bank_name}")
                            scores[i, col, c] = [float(v1.topk_mean_t(m, TOP_FRAC)), float(m.max())]
                    del raw, unit, unit_m, pca, lpca
        del views, rots
    return keys, combos, scores


def scorers_w1(args, v1, builder=None) -> dict:
    """One GPU's share of EXP-V1g-scorers: V1 run v3's weights (frozen, eval mode), sc_class for every class of
    args.classes (test ids and labels from the P7 maps manifest, as eval_w1); per class <out>/scores/<ds>__<cls>.npz
    with ids, labels, settings, combos, scores, written after each class. builder(spec) -> (model, decoder,
    predictor, compare, transform) for the tests."""
    import numpy as np
    import torch

    def arg(value):
        return json.loads(value) if isinstance(value, str) else value

    spec, plan = arg(args.spec), arg(args.plan)
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    out = Path(args.out)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    fm = v1.load_module(Path(args.fm), "fullmetrics_v1g")
    model, decoder, predictor, compare, tf = (builder(spec) if builder is not None
                                              else v1.build_anomalyvfm(Path(args.tree), spec))
    v1.load_trainable(torch.load(args.v1_weights, map_location="cpu"), model, decoder, predictor, compare)
    for m in (model, decoder, predictor, compare):
        m.to(device).eval()
    recorder = TapRecorder(model, sc_taps())
    roots, zmaps, classes = json.loads(args.roots), json.loads(args.zmaps), json.loads(args.classes)
    timing = []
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
            keys, combos, scores = sc_class(v1, model, tf, recorder, paths, Path(roots[ds]) / cls / "train" / "good",
                                            plan, device, f"{ds}/{cls}")
            if not np.isfinite(scores).all():  # registry stop rule
                raise RuntimeError(f"{ds}/{cls}: a score is not finite")
            np.savez(out / "scores" / f"{ds}__{cls}.npz", ids=np.asarray(z["ids"], dtype=str),
                     labels=np.asarray(z["labels"]).astype(np.uint8), settings=np.asarray(keys),
                     combos=np.asarray(combos), scores=scores)
            timing.append({"dataset": ds, "class": cls, "n_test": len(paths), "seconds": round(time.time() - t0, 1)})
            v1.write_rows(out / "timing.csv", timing)
            print(json.dumps({"done": f"{ds}/{cls}", "seconds": round(time.time() - t0)}), flush=True)
    return {"classes": len(timing)}


# ------------------------------------------------------------------ new for EXP-V1j-zt-addon: the transductive track
ZT_K = (1, 2, 4, 8)  # = the pack run's K_ZT
ZT_LAYERS = ("final", "b12", "b18", "mid")
ZT_CHUNK = 64  # test photos encoded at a time. Why: full run v1 encoded BTAD 03 (~440 photos, ~24 MB of tokens each)
# at once and the host ran out of RAM (exit -9). A multiple of sc_encode's batch of 8, so every forward batch and
# therefore every number equals the all-at-once encoding (test_zt_chunks_change_nothing).
ZT_REFS_SHA256 = "1ca9910e845c90f278b2c7f312a6ba3821717f8a57adcb8ce88ccfa93fdd5b7f"  # the pack run's zt_refs.csv (Kaggle nanonanite/defectlens-v1c-pack v2)


def zt_names() -> list[str]:
    """Feature names of the zt run, in output order: each layer's top-1% mean and max."""
    return [f"{lay}_{s}" for lay in ZT_LAYERS for s in ("top1", "max")]


def zt_class(v1, model, tf, recorder, paths: list[Path], ranked: list[int], device, ks=None):
    """Knn residual statistics of every test photo of one class against the class's most normal-looking test photos
    (zero-shot, transductive). ranked: indices into paths, most normal first (at least max(ks) + 1 of them, from the
    pack run's zt_refs.csv). References of photo i at k = the first k of ranked without i (pack.zt_refs), each in V1's
    4 right-angle views; residual = 1 - best cosine (W1's residual_maps), minimum over the references. Returns
    (keys ['zt|k|'], feats (N, len(ks), 8) float32 in zt_names() order)."""
    import numpy as np
    import torch

    ks = tuple(ks or ZT_K)  # read at call time, so a patched ZT_K (tests) applies
    if ZT_CHUNK % 8:
        raise ValueError(f"ZT_CHUNK = {ZT_CHUNK} is not a multiple of sc_encode's batch of 8")
    need = max(ks) + 1
    if len(ranked) < need:
        raise ValueError(f"{len(ranked)} ranked photos, {need} needed")
    top = ranked[:need]
    views = {j: [sc_encode(v1, model, tf, recorder, [paths[j]], device, rot90=a // 90) for a in RIGHT] for j in top}
    names = zt_names()
    feats = np.full((len(paths), len(ks), len(names)), np.nan, dtype=np.float32)
    for start in range(0, len(paths), ZT_CHUNK):  # only ZT_CHUNK photos' tokens in host memory at a time
        rows = range(start, min(start + ZT_CHUNK, len(paths)))
        test = sc_encode(v1, model, tf, recorder, [paths[i] for i in rows], device)
        for layer in ZT_LAYERS:
            bank = {j: sc_unit(torch.cat([vw[layer][0] for vw in views[j]]).to(device), layer).float() for j in top}
            for t, i in enumerate(rows):
                q = sc_unit(test[layer][t].to(device), layer).float()
                with torch.no_grad():
                    per = {j: 1.0 - (q @ bank[j].T).max(dim=1).values for j in top}
                for c, k in enumerate(ks):
                    m = torch.stack([per[j] for j in [j for j in ranked if j != i][:k]]).amin(0)
                    feats[i, c, names.index(f"{layer}_top1")] = float(v1.topk_mean_t(m, TOP_FRAC))
                    feats[i, c, names.index(f"{layer}_max")] = float(m.max())
        del test
    return [f"zt|{k}|" for k in ks], feats


def read_zt_refs(path: Path) -> dict[tuple[str, str], list[str]]:
    """{(dataset, class): photo ids, most normal first} from the pack run's zt_refs.csv (rank order)."""
    rows: dict = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.setdefault((r["dataset"], r["class"]), []).append((int(r["rank"]), r["id"]))
    return {key: [i for _, i in sorted(v)] for key, v in rows.items()}


def zt_w1(args, v1, builder=None) -> dict:
    """One GPU's share of EXP-V1j-zt-addon: V1 run v3's weights (frozen), zt_class for every class of args.classes;
    per class <out>/scores/<ds>__<cls>.npz with ids, labels, settings, feats, feat_names."""
    import numpy as np
    import torch

    spec = json.loads(args.spec) if isinstance(args.spec, str) else args.spec
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    out = Path(args.out)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    fm = v1.load_module(Path(args.fm), "fullmetrics_v1j")
    model, decoder, predictor, compare, tf = (builder(spec) if builder is not None
                                              else v1.build_anomalyvfm(Path(args.tree), spec))
    v1.load_trainable(torch.load(args.v1_weights, map_location="cpu"), model, decoder, predictor, compare)
    for m in (model, decoder, predictor, compare):
        m.to(device).eval()
    recorder = TapRecorder(model, sc_taps())
    refs = read_zt_refs(Path(args.zt_refs))
    roots, zmaps, classes = json.loads(args.roots), json.loads(args.zmaps), json.loads(args.classes)
    timing = []
    for ds, cls_list in classes.items():
        manifest = json.loads((Path(zmaps[ds]) / "MAPS_MANIFEST.json").read_text())
        for cls in cls_list:
            t0 = time.time()
            entry = manifest["classes"][cls]
            zpath = Path(zmaps[ds]) / entry["file"]
            if fm.sha256_of(zpath) != entry["sha256"]:
                raise RuntimeError(f"{zpath}: SHA-256 differs from MAPS_MANIFEST.json")
            z = fm.load_maps(zpath)
            ids = [str(i) for i in z["ids"]]
            paths = v1.check_ids(Path(roots[ds]), cls, z["ids"], z["labels"])
            missing = [i for i in refs[(ds, cls)] if i not in ids]
            if missing:  # registry stop rule
                raise RuntimeError(f"{ds}/{cls}: zt_refs ids not among the test photos: {missing}")
            keys, feats = zt_class(v1, model, tf, recorder, paths, [ids.index(i) for i in refs[(ds, cls)]], device)
            if not np.isfinite(feats).all():
                raise RuntimeError(f"{ds}/{cls}: a feature is not finite")
            np.savez(out / "scores" / f"{ds}__{cls}.npz", ids=np.asarray(ids, dtype=str),
                     labels=np.asarray(z["labels"]).astype(np.uint8), settings=np.asarray(keys), feats=feats,
                     feat_names=np.asarray(zt_names()))
            timing.append({"dataset": ds, "class": cls, "n_test": len(paths), "seconds": round(time.time() - t0, 1)})
            v1.write_rows(out / "timing.csv", timing)
            print(json.dumps({"done": f"{ds}/{cls}", "seconds": round(time.time() - t0)}), flush=True)
    return {"classes": len(timing)}


def worker(argv: list[str]) -> None:
    """A worker process: V1's module with T0b's check_ids (V1D_V1_MAIN names V1's file), then train, eval or calib."""
    import argparse

    v1 = patched_v1(Path(os.environ["V1D_V1_MAIN"]))
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=["train", "eval", "calib", "scorers", "zt"], required=True)
    p.add_argument("--zt-refs", dest="zt_refs")
    p.add_argument("--flag", choices=list(FLAGS), default=FLAG)
    p.add_argument("--tree")
    p.add_argument("--spec", default=json.dumps(v1.SPEC))
    p.add_argument("--plan", default=json.dumps(PLAN))
    p.add_argument("--out", required=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--synth")
    p.add_argument("--twins")
    p.add_argument("--samples")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--fm")
    p.add_argument("--weights")
    p.add_argument("--roots")
    p.add_argument("--zmaps")
    p.add_argument("--classes")
    p.add_argument("--v1-weights", dest="v1_weights")
    args = p.parse_args(argv)
    trainer = train_w1b if TRAIN == "frozen_v1" else train_w1
    if args.role == "calib":
        result = calib_w1(args, v1)
    elif args.role == "scorers":
        result = scorers_w1(args, v1)
    elif args.role == "zt":
        result = zt_w1(args, v1)
    else:
        result = trainer(args, v1) if args.role == "train" else eval_w1(args, v1)
    print(json.dumps({"result": result}, default=str), flush=True)


def summarise(rows: list[dict]) -> dict:
    """summary.json: the mean I-AUROC per dataset and k (class mean per draw, then mean over draws), and the mean over
    the four datasets per k (the registry's primary comparison)."""
    means = dataset_means(rows)
    table: dict = {}
    for (ds, _, k), v in sorted(means.items()):
        table.setdefault(ds, {})[str(k)] = v
    ks = sorted({k for (_, _, k) in means})
    four = {str(k): sum(means[(ds, FLAG, k)] for ds in DATASETS) / len(DATASETS) for k in ks
            if all((ds, FLAG, k) in means for ds in DATASETS)}
    return {"flag": FLAG, "means": table, "four_datasets": four}


def orchestrate() -> None:  # pragma: no cover  (Kaggle only; its pieces are tested one by one)
    WORK.mkdir(parents=True, exist_ok=True)
    logs = WORK / "logs"
    inp = Path("/kaggle/input")
    status = {"ok": False, "phase": "start", "mode": MODE, "flag": FLAG,
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ")}
    t_start = time.time()

    def save(phase: str) -> None:
        status["phase"], status["elapsed_s"] = phase, round(time.time() - t_start)
        (WORK / "STATUS.json").write_text(json.dumps(status, indent=1, default=str))
        print(f"===== [{status['elapsed_s']:6d} s] {phase}", flush=True)

    try:
        save("V1 file")
        TMP.mkdir(parents=True, exist_ok=True)
        if V1_SOURCE_B64 is None:
            raise RuntimeError("V1_SOURCE_B64 is empty: run make_kernel.py")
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
        S = notebook.find_output("anomalyvfm-repro-sample", "SAMPLE_MANIFEST.json", inp, exclude=(bundle_in,))
        Tw = notebook.find_output(v1.TWINS_KIND, "TWINS_MANIFEST.json", inp, exclude=(bundle_in,))
        if json.loads((Tw / "TWINS_MANIFEST.json").read_text())["count"] != v1.TWIN_COUNT:
            raise RuntimeError("the twins output does not hold the 2,846 twins")
        samples = B / "repo" / "outputs" / "S5-replay-mac" / "code_config_samples.txt"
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
        zmaps = {ds: str(single([p.parent for p in inp.rglob("MAPS_MANIFEST.json")
                                 if not p.is_relative_to(bundle_in)
                                 and p.parent.as_posix().endswith(f"maps/released/{ds}")], f"P7 maps {ds}"))
                 for ds in DATASETS}
        renv = dict(env, ANOMALYVFM_RADIO_DIR=str(B / "upstream" / "RADIO"), TORCH_HOME=str(W / "torch_home"),
                    PYTHONPATH=os.pathsep.join([str(tree), env.get("PYTHONPATH", "")]), V1D_V1_MAIN=str(v1_path))
        save("data")
        roots = {"visa": str(v1.prepare_visa(visa_tar, visa_split, B / v1.SPOTDIFF_REL, TMP)),
                 "mpdd": str(v1.prepare_mpdd(mpdd_tar, TMP)),
                 "mvtec_ad": str(prepare_mvtec(mvtec_tar, TMP)),
                 "btad": str(btad_view(prepare_btad(btad_zip, TMP), TMP / "btad_view"))}
        me = TMP / "v1d_main.py"
        me.write_bytes(Path(__file__).read_bytes())
        fm_path = B / "repo" / "src" / "anomalyvfm_repro" / "fullmetrics.py"
        smoke = MODE == "smoke"
        classes = {ds: sorted(json.loads((Path(zmaps[ds]) / "MAPS_MANIFEST.json").read_text())["classes"])
                   for ds in DATASETS}
        if smoke:
            classes = {ds: [c[0]] for ds, c in classes.items()}
        status["classes"] = classes

        if TRAIN == "zt":  # EXP-V1j-zt-addon: no training; V1 run v3's weights and the pack's zt_refs.csv, pinned
            v1w = single([p for p in inp.rglob("v1_trainable.pt")], "V1 run v3 weights (v1_trainable.pt)")
            if sha256_of(v1w) != V1_WEIGHTS_SHA256:
                raise RuntimeError(f"{v1w}: SHA-256 differs from V1 run v3's")
            ztr = pinned_one(list(inp.rglob("zt_refs.csv")), ZT_REFS_SHA256, "the pack run's zt_refs.csv")
            status["v1_weights"], status["zt_refs"] = str(v1w), str(ztr)
            save("zt residuals (GPU 0: VisA + MPDD, GPU 1: MVTec AD + BTAD)")

            def zt_job(gpu: str) -> None:
                share = {ds: classes[ds] for ds in GPU_DATASETS[gpu]}
                notebook.run([py, me, "--role", "zt", "--tree", tree, "--out", WORK / f"w{gpu}", "--fm", fm_path,
                              "--v1-weights", v1w, "--zt-refs", ztr, "--roots", json.dumps(roots), "--zmaps",
                              json.dumps(zmaps), "--classes", json.dumps(share)],
                             logs / f"zt{gpu}.log", dict(renv, CUDA_VISIBLE_DEVICES=gpu), cwd=tree)

            errors = notebook.parallel({gpu: zt_job for gpu in GPU_DATASETS})
            save("summary")
            zt_time = merge_workers(WORK, "timing.csv", v1.write_rows)
            status["zt"] = {"classes": len(zt_time)}
            if errors:
                raise RuntimeError(f"worker errors: {errors}")
            status["ok"] = True
            save("done")
            return

        if TRAIN == "scorers":  # EXP-V1g-scorers: no training; V1 run v3's weights, pinned
            v1w = single([p for p in inp.rglob("v1_trainable.pt")], "V1 run v3 weights (v1_trainable.pt)")
            if sha256_of(v1w) != V1_WEIGHTS_SHA256:
                raise RuntimeError(f"{v1w}: SHA-256 differs from V1 run v3's")
            status["v1_weights"] = str(v1w)
            save("score (GPU 0: VisA + MPDD, GPU 1: MVTec AD + BTAD)")
            sc_plan = SC_SMOKE_PLAN if smoke else SC_PLAN

            def sc_job(gpu: str) -> None:
                share = {ds: classes[ds] for ds in GPU_DATASETS[gpu]}
                notebook.run([py, me, "--role", "scorers", "--tree", tree, "--out", WORK / f"w{gpu}", "--fm", fm_path,
                              "--v1-weights", v1w, "--roots", json.dumps(roots), "--zmaps", json.dumps(zmaps),
                              "--classes", json.dumps(share), "--plan", json.dumps(sc_plan)],
                             logs / f"scorers{gpu}.log", dict(renv, CUDA_VISIBLE_DEVICES=gpu), cwd=tree)

            errors = notebook.parallel({gpu: sc_job for gpu in GPU_DATASETS})
            save("summary")
            sc_time = merge_workers(WORK, "timing.csv", v1.write_rows)
            status["scorers"] = {"classes": len(sc_time), "seconds": sum(float(r["seconds"]) for r in sc_time)}
            if errors:
                raise RuntimeError(f"worker errors: {errors}")
            status["ok"] = True
            save("done")
            return

        if TRAIN == "calib":  # EXP-V1f-cal: no training and no test photo; V1 run v3's weights, pinned
            v1w = single([p for p in inp.rglob("v1_trainable.pt")], "V1 run v3 weights (v1_trainable.pt)")
            if sha256_of(v1w) != V1_WEIGHTS_SHA256:
                raise RuntimeError(f"{v1w}: SHA-256 differs from V1 run v3's")
            status["v1_weights"] = str(v1w)
            save("calibrate (GPU 0: VisA + MPDD, GPU 1: MVTec AD + BTAD)")
            cal_plan = SMOKE_PLAN if smoke else PLAN

            def cal_job(gpu: str) -> None:
                share = {ds: classes[ds] for ds in GPU_DATASETS[gpu]}
                notebook.run([py, me, "--role", "calib", "--flag", FLAG, "--tree", tree, "--out", WORK / f"w{gpu}",
                              "--v1-weights", v1w, "--roots", json.dumps(roots), "--classes", json.dumps(share),
                              "--plan", json.dumps(cal_plan)],
                             logs / f"calib{gpu}.log", dict(renv, CUDA_VISIBLE_DEVICES=gpu), cwd=tree)

            errors = notebook.parallel({gpu: cal_job for gpu in GPU_DATASETS})
            save("summary")
            cal_rows = merge_workers(WORK, "calib.csv", v1.write_rows)
            merge_workers(WORK, "timing.csv", v1.write_rows)
            selfmax = max((float(r[n]) for r in cal_rows if r["kind"] == "self" for n in feature_names(FLAG)),
                          default=float("nan"))
            status["calib"] = {"rows": len(cal_rows), "self_max": selfmax}
            if errors:
                raise RuntimeError(f"worker errors: {errors}")
            if not selfmax <= 0.01:  # registry stop rule: a bank must hold the photo it was built from
                raise RuntimeError(f"self rows reach {selfmax}: the bank does not reproduce its own photo")
            status["ok"] = True
            save("done")
            return

        save(f"train ({FLAG})")
        spec = dict(v1.SPEC, steps=v1.SMOKE_STEPS if smoke else v1.STEPS)
        train_cmd = [py, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2", me, "--role", "train",
                     "--flag", FLAG, "--tree", tree, "--out", WORK, "--synth", S / "synth", "--twins", Tw / "twins",
                     "--samples", samples, "--spec", json.dumps(spec)]
        if TRAIN == "frozen_v1":  # W1b: V1 run v3's weights, pinned
            v1w = single([p for p in inp.rglob("v1_trainable.pt")], "V1 run v3 weights (v1_trainable.pt)")
            if sha256_of(v1w) != V1_WEIGHTS_SHA256:
                raise RuntimeError(f"{v1w}: SHA-256 differs from V1 run v3's")
            status["v1_weights"] = str(v1w)
            train_cmd += ["--v1-weights", v1w]
        text = notebook.run(train_cmd, logs / "train.log", renv, cwd=tree, timeout=9.0 * 3600)
        results = [json.loads(line) for line in text.splitlines() if line.startswith('{"result"')]
        status["train"] = results[-1] if results else None
        weights = WORK / "w1_trainable.pt"
        status["weights_sha256"] = sha256_of(weights)

        save("evaluate (GPU 0: VisA + MPDD, GPU 1: MVTec AD + BTAD)")
        plan = SMOKE_PLAN if smoke else PLAN

        def job(gpu: str) -> None:
            share = {ds: classes[ds] for ds in GPU_DATASETS[gpu]}
            notebook.run([py, me, "--role", "eval", "--flag", FLAG, "--tree", tree, "--out", WORK / f"w{gpu}",
                          "--fm", fm_path, "--weights", weights, "--roots", json.dumps(roots), "--zmaps",
                          json.dumps(zmaps), "--classes", json.dumps(share), "--plan", json.dumps(plan)],
                         logs / f"eval{gpu}.log", dict(renv, CUDA_VISIBLE_DEVICES=gpu), cwd=tree)

        errors = notebook.parallel({gpu: job for gpu in GPU_DATASETS})
        save("summary")
        rows = merge_workers(WORK, "metrics_image.csv", v1.write_rows)
        for name in ("metrics_pixel.csv", "timing.csv"):
            merge_workers(WORK, name, v1.write_rows)
        summary = summarise(rows)
        (WORK / "summary.json").write_text(json.dumps(summary, indent=1))
        status["four_datasets"] = summary["four_datasets"]
        if errors:
            raise RuntimeError(f"worker errors: {errors}")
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
