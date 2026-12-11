"""V1c · V1's test-time pack (ENHANCE.md §9 P3) and test photos as good photos (P7); evaluation only, 2 x T4.

What: V1 is AnomalyVFM with a compare block that reads good photos of the product, trained once (Kaggle run
defectlens-v1-goodphoto v3, commit fd8212d). This notebook trains nothing. It scores V1 on MPDD, VisA, MVTec AD and
BTAD with test-time changes that need no training (registry EXP-V1c-pack, backlog TASK-61):
- base: V1 exactly as measured (4 right-angle views of each good photo, 768 px input), now also with 8 and 16 photos;
- rot12: 12 views of each good photo (every 30 degrees) instead of 4. V1 was trained with good photos rotated by any
  angle (black corners), so the extra views are of the kind it learned from;
- s1024: test photo and good photos at 1024 px instead of 768 (64 x 64 tokens instead of 48 x 48, so a small defect
  covers more tokens). RADIO v2.5-L accepts up to 2048 px; AnomalyVFM was tuned at 768, so this is an open question;
- size2 = mean of base and s1024, pack = mean of rot12 and s1024 (scores and maps; no extra model pass);
- zt (zero-shot, transductive): no real good photo. The k test photos of the class that V1 finds most normal (lowest
  k = 0 score) serve as good photos, the photo itself excluded.
Why: V1's score keeps rising with more good photos (MPDD 88.2 -> 89.8 from 1 to 4), SubspaceAD gains from 30
rotations of its good photo, and V1's good-photo effect (+1.3 to +2.0) might be had without any real good photo.
How: V1's notebook file is embedded byte for byte (make_kernel.py writes it in base64; SHA-256 checked) and its own
functions do the work (encode, compare block, decoder, predictor, map post-processing, metrics). check_ids is T0b's
(normal = good/ or ok/, for BTAD). New here: the bank builders and the scoring loop. V1's image score is
sigmoid(predictor(summary) + the compare block's extra logit); it never uses the decoder, so the decoder runs only
where a pixel metric is computed (k = 0, 1, 4 at draw 42, as V1 did). One worker per GPU: GPU 0 scores VisA and MPDD,
GPU 1 MVTec AD and BTAD (2,620 and 2,466 test photos).
Gate: the base rows must reproduce V1 run v3's rows (MPDD, VisA: same weights, photos and code) within PARITY_TOL;
otherwise the run is marked failed after its outputs are written (registry stop rule).
Outputs (/kaggle/working/v1c): STATUS.json, metrics_image.csv, metrics_pixel.csv, summary.json, logs/, and per worker
w0/ and w1/ (their rows, scores/<dataset>__<class>.npz with every photo's score under every setting and the parts of
V1's image logit (FEATS), zt_refs.csv, timing.csv). Kaggle: GPU T4 x2 (as V1), internet on (the locked venv is
installed from PyPI).
"""

from __future__ import annotations

import base64
import copy
import csv
import hashlib
import importlib.util
import json
import os
import sys
import tarfile
import time
import traceback
import zipfile
from pathlib import Path

MODE = "full"  # "smoke": every gate, then the first class of each dataset; "full": every class
DATASETS = ("mpdd", "visa", "mvtec_ad", "btad")
GPU_DATASETS = {"0": ("visa", "mpdd"), "1": ("mvtec_ad", "btad")}  # one worker per T4, about equal test photos
DRAWS = (42, 43, 44, 45, 46)  # V1's good-photo draws (its DRAW_SEEDS, = T0/T0b's seeds)
K_BASE = (1, 2, 4, 8, 16)  # V1's pick_references shuffles before cutting, so its first 4 photos are V1's k <= 4 photos
K_ROT = (1, 2, 4)
K_BIG = (1, 2, 4)
K_ZT = (1, 2, 4, 8)
RIGHT = (0, 90, 180, 270)  # V1's test views (TEST_ROT90) in degrees: torch.rot90 of the model input
ROT_ANGLES = tuple(range(0, 360, 30))  # rot12's views; the right angles among them are V1's own views
BIG = {"image_size": 1024, "grid": 64, "map": 128}  # s1024; map = 2 x grid, as V1's 96 for a 48 grid
PIXEL_DRAW, PIXEL_K, PIXEL_K_ZT = 42, (0, 1, 4), (1, 4)  # pixel metrics where V1 computed them (V1's PIXEL_*)
COMBOS = {"size2": ("base", "s1024"), "pack": ("rot12", "s1024")}  # averages of two variants' scores and maps
# Per photo and setting, the parts of V1's image logit (saved for the Mac): V1's head adds extra = w . [top 1% mean z,
# max z] to the predictor's logit, but w ended training at only ~0.009 (zero start, 200 Adam steps of lr 1e-4), so the
# good-photo evidence z barely reaches the image score. These numbers let a re-weighting be chosen on MPDD + VisA.
FEATS = ("p_logit", "extra", "z_top1", "z_max", "z_top5")
BIG_BATCH = 4  # test photos per 1024 px forward pass (V1 uses 8 at 768 px)
CHUNK = 64  # test photos encoded at 1024 px at a time, so a class's 1024 px tokens are never all in memory
PARITY_TOL = 0.05  # base rows vs V1 run v3's rows: largest allowed |I-AUROC difference|, in points
IMAGE_METRICS = ("I-AUROC", "I-AP", "I-F1max")  # V1's image columns
PIXEL_METRICS = ("P-AUROC", "P-AP", "P-F1max", "AUPRO@30", "AUPRO@5")  # V1's pixel columns
NORMAL_DIRS = ("good", "ok")  # MVTec AD, MPDD and VisA keep normal photos in good/, BTAD in ok/ (defects in ko/)
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
MVTEC_TAR_SHA256 = "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"  # = T0b and V1b (test checks)
BTAD_ZIP_SHA256 = "461c9387e515bfed41ecaae07c50cf6b10def647b36c9e31d239ab2736b10d2a"  # = T0b and V1b (test checks)
V1_FILE_SHA256 = "a300bc7b1aa97ee09f7ce4e4e0067711256148b520e9dae749925b7c28a6e468"  # train_eval/main.py at fd8212d
V1_RUN = {"kernel": "defectlens-v1-goodphoto", "started_utc": "2026-12-08T17:45:01Z"}  # run v3, the measured one
V1_ROWS_SHA256 = "dc185870aec19f16916a676f98ef1679745a434e60d4f2f69fa632a10112ffc7"  # run v3's v1/metrics_image.csv
V1_SOURCE_B64 = None  # make_kernel.py writes V1's file here; None in the repository copy, which the tests import
WORK = Path("/kaggle/working/v1c")
TMP = Path("/kaggle/temp/v1c") if Path("/kaggle/temp").exists() else Path("/tmp/v1c")


# ------------------------------------------------------------------ copied from the V1b confirmation (confirm.py)
# Byte-identical copies (a test checks): MVTec AD and BTAD are unpacked and checked exactly as V1b (and T0b) did, V1's
# file is loaded under the same SHA-256 check, and T0b's check_ids replaces V1's (BTAD's normal photos are in ok/).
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


# ------------------------------------------------------------------ new for the pack
VARIANTS = ("base", "rot12", "s1024", "size2", "pack", "zt")  # row order in the outputs
PLAN = {"draws": list(DRAWS), "k_base": list(K_BASE), "k_rot": list(K_ROT), "k_big": list(K_BIG), "k_zt": list(K_ZT)}


def resized_transform(img_transform, size: int):
    """A copy of the model's image transform that resizes to size x size; the original is not changed.

    AnomalyVFM's RADIO transform is Compose([Resize((768, 768)), ToTensor()]) (torchvision v2). Exactly one Resize must
    be present, so a transform of another shape stops the run instead of being half-changed."""
    tf = copy.deepcopy(img_transform)
    resizes = [t for t in tf.transforms if type(t).__name__ == "Resize"]
    if len(resizes) != 1:
        raise RuntimeError(f"expected one Resize in the model's image transform, found {len(resizes)}")
    resizes[0].size = [size, size]
    return tf


def rotate_photo(img, angle: float):
    """A PIL photo rotated by angle degrees (counter-clockwise) about its centre: same size, bilinear, black corners.

    The rotation V1's training applied to its good photos (augment_reference), done before the model's transform."""
    import torchvision.transforms.functional as TF
    from torchvision.transforms import InterpolationMode

    return TF.rotate(img, angle, interpolation=InterpolationMode.BILINEAR, fill=0)


def encode_view(v1, model, tf, photo: Path, angle: int, device):
    """(G*G, D) L2-normalised float32 tokens (on the CPU) of one view of a photo, built as V1 builds its bank.

    One photo per forward pass and normalisation on the CPU, as V1's eval_worker does, so the right-angle views are
    V1's numbers exactly. Right angles rotate the model input (V1's rot90); other angles rotate the photo first."""
    import torch
    from PIL import Image

    if angle % 90 == 0:
        tokens = v1.encode(model, tf, [photo], device, rot90=angle // 90)[1][0]
    else:
        tokens = v1.encode(model, tf, [rotate_photo(Image.open(photo).convert("RGB"), angle)], device)[1][0]
    return torch.nn.functional.normalize(tokens, dim=-1)


def zt_refs(order: list[int], i: int, k: int) -> list[int]:
    """The k test photos used as good photos for test photo i: the first k of order (most normal first), i excluded."""
    return [j for j in order if j != i][:k]


def setting(variant: str, k: int, draw) -> str:
    """Key of one setting, e.g. 'base|1|42'; the draw is '' where there is none (k = 0 and zt)."""
    return f"{variant}|{k}|{'' if draw is None else draw}"


def order_key(key: str) -> tuple:
    variant, k, draw = key.split("|")
    return VARIANTS.index(variant), int(k), draw


def row_head(ds: str, cls: str, key: str) -> dict:
    """The identifying columns of a row; seed is '' for k = 0 and zt, as in V1's rows."""
    variant, k, draw = key.split("|")
    return {"dataset": ds, "class": cls, "variant": variant, "k": int(k), "seed": draw}


def combo_keys(keys) -> list[str]:
    """The size2 / pack settings whose two parts are both present, e.g. 'size2|1|42' for 'base|1|42' + 's1024|1|42'."""
    keys = set(keys)
    out = []
    for name, (a, b) in COMBOS.items():
        for key in sorted(keys):
            variant, rest = key.split("|", 1)
            if variant == a and f"{b}|{rest}" in keys:
                out.append(f"{name}|{rest}")
    return out


def add_combo_scores(scores: dict) -> None:
    """Adds every size2 / pack setting: the mean of its two parts' probabilities, photo by photo (in place)."""
    for key in combo_keys(scores):
        name, rest = key.split("|", 1)
        a, b = COMBOS[name]
        scores[key] = (scores[f"{a}|{rest}"] + scores[f"{b}|{rest}"]) / 2


def map_256(fm, maps: dict, key: str):
    """(N, 256, 256) float32 maps of a setting for the shared evaluator (V1's to_map_size, then float).

    size2 / pack: the mean of their two parts' 256 x 256 maps (the parts come from 96 and 128 px maps)."""
    import torch

    if key in maps:
        return fm.to_map_size(torch.cat(maps[key])).float()
    name, rest = key.split("|", 1)
    a, b = COMBOS[name]
    return (map_256(fm, maps, f"{a}|{rest}") + map_256(fm, maps, f"{b}|{rest}")) / 2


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


def class_settings(v1, parts, paths: list[Path], train_dir: Path, spec: dict, big: dict, device, plan: dict):
    """Every setting's score for each test photo of one class, and the maps where pixel metrics are computed.

    parts: (model, decoder, predictor, compare, tf, tf_big); paths: the class's test photos in the maps' order;
    spec / big: V1's SPEC and its 1024 px version; plan: draws and k lists (PLAN on Kaggle; the tests shrink it).
    Returns (scores {setting: (N,) float64}, feats {setting: (N, len(FEATS)) float32}, maps {setting: N tensors of
    (1, m, m)}, top: indices of the test photos zt used as good photos, most normal first)."""
    import numpy as np
    import torch

    model, decoder, predictor, compare, tf, tf_big = parts
    n, d, g = len(paths), spec["feat"], spec["grid"]
    if max(plan["k_rot"]) > max(plan["k_base"]):
        raise ValueError("rot12 reuses base's photos, so its largest k cannot exceed base's")
    scores: dict = {}
    feats: dict = {}
    maps: dict = {}

    def run(key: str, i: int, summary, fq, bank, sp: dict, pixel: bool) -> None:
        if pixel:
            s, f, m = score_and_map(v1, compare, decoder, predictor, summary, fq, bank, sp, device)
            maps.setdefault(key, [None] * n)[i] = m
        else:
            s, f = score_one(v1, compare, predictor, summary, fq, bank, device)
        scores.setdefault(key, np.full(n, np.nan))[i] = s
        feats.setdefault(key, np.full((n, len(FEATS)), np.nan, dtype=np.float32))[i] = f

    def pixel(k: int, draw) -> bool:
        return k in PIXEL_K and draw in (None, PIXEL_DRAW)

    # 768 px: the test photos exactly as V1 encodes them (all at once, batches of 8, float32 on the CPU)
    summ, toks = v1.encode(model, tf, paths, device)

    def at(i: int):
        return summ[i:i + 1].to(device), toks[i].to(device).T.reshape(1, d, g, g)

    k0 = setting("base", 0, None)
    for i in range(n):  # k = 0: V1's zero-shot score and map; these scores also rank the test photos for zt
        run(k0, i, *at(i), None, spec, True)
    order = [int(j) for j in np.argsort(scores[k0], kind="stable")]

    # base and rot12, one draw at a time (16 photos x 4 views and 4 photos x 12 views on the GPU)
    per_right, per_rot = len(RIGHT) * g * g, len(ROT_ANGLES) * g * g
    n_rot = max(plan["k_rot"])
    for draw in plan["draws"]:
        refs = v1.pick_references(train_dir, draw, max(plan["k_base"]))
        views = {(p, a): encode_view(v1, model, tf, p, a, device) for p in refs for a in RIGHT}
        views.update({(p, a): encode_view(v1, model, tf, p, a, device)
                      for p in refs[:n_rot] for a in ROT_ANGLES if a not in RIGHT})
        base_bank = torch.cat([views[(p, a)] for p in refs for a in RIGHT]).to(device)  # V1's order: photo, then view
        rot_bank = torch.cat([views[(p, a)] for p in refs[:n_rot] for a in ROT_ANGLES]).to(device)
        del views
        for i in range(n):
            summary, fq = at(i)
            for k in plan["k_base"]:  # a prefix of the bank is V1's bank of the first k photos
                run(setting("base", k, draw), i, summary, fq, base_bank[:k * per_right], spec, pixel(k, draw))
            for k in plan["k_rot"]:
                run(setting("rot12", k, draw), i, summary, fq, rot_bank[:k * per_rot], spec, pixel(k, draw))
        del base_bank, rot_bank

    # zt: the most normal-looking test photos of the class as good photos (4 views each, like V1's good photos)
    k_zt = [k for k in plan["k_zt"] if k <= n - 1]
    top = order[:max(k_zt) + 1] if k_zt else []
    if k_zt:
        zt_bank = torch.cat([encode_view(v1, model, tf, paths[j], a, device) for j in top for a in RIGHT]).to(device)
        slot = {j: zt_bank[r * per_right:(r + 1) * per_right] for r, j in enumerate(top)}
        for i in range(n):
            summary, fq = at(i)
            for k in k_zt:
                chosen = zt_refs(order, i, k)
                bank = zt_bank[:k * per_right] if chosen == top[:k] else torch.cat([slot[j] for j in chosen])
                run(setting("zt", k, None), i, summary, fq, bank, spec, k in PIXEL_K_ZT)
        del zt_bank, slot
    summ = toks = None  # frees the 768 px tokens before the 1024 px pass (at() is not used after this)

    # s1024: the same photos and good photos at 1024 px; test photos CHUNK at a time
    gb = big["grid"]
    per_big = len(RIGHT) * gb * gb
    big_banks = {draw: torch.cat([encode_view(v1, model, tf_big, p, a, device)
                                  for p in v1.pick_references(train_dir, draw, max(plan["k_big"]))
                                  for a in RIGHT]).to(device)
                 for draw in plan["draws"]}
    for start in range(0, n, CHUNK):
        summ_b, toks_b = v1.encode(model, tf_big, paths[start:start + CHUNK], device, batch=BIG_BATCH)
        for j in range(summ_b.shape[0]):
            i = start + j
            summary, fq = summ_b[j:j + 1].to(device), toks_b[j].to(device).T.reshape(1, d, gb, gb)
            run(setting("s1024", 0, None), i, summary, fq, None, big, True)
            for draw in plan["draws"]:
                for k in plan["k_big"]:
                    run(setting("s1024", k, draw), i, summary, fq, big_banks[draw][:k * per_big], big, pixel(k, draw))
    del big_banks
    return scores, feats, maps, top


def pack_worker(args, v1, builder=None) -> dict:
    """One GPU's share: every class of args.classes under every setting; rows and scores written after each class.

    v1: V1's module with T0b's check_ids; builder(spec) -> (model, decoder, predictor, compare, transform) replaces
    V1's build_anomalyvfm (the tests pass a tiny stand-in). Returns row and class counts."""
    import numpy as np
    import torch

    def arg(value):
        return json.loads(value) if isinstance(value, str) else value

    spec, plan = arg(args.spec), arg(args.plan)
    big = dict(spec, **arg(args.big))
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    out = Path(args.out)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    fm = v1.load_module(Path(args.fm), "fullmetrics_v1c")
    model, decoder, predictor, compare, tf = (builder or (lambda s: v1.build_anomalyvfm(Path(args.tree), s)))(spec)
    v1.load_trainable(torch.load(args.weights, map_location="cpu"), model, decoder, predictor, compare)
    for m in (model, decoder, predictor, compare):
        m.to(device).eval()
    parts = (model, decoder, predictor, compare, tf, resized_transform(tf, big["image_size"]))
    roots, zmaps, classes = json.loads(args.roots), json.loads(args.zmaps), json.loads(args.classes)
    img_rows, pix_rows, zt_rows, timing = [], [], [], []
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
            scores, feats, maps, top = class_settings(v1, parts, paths, train_dir, spec, big, device, plan)
            add_combo_scores(scores)
            t1 = time.time()
            keys = sorted(scores, key=order_key)
            for key in keys:
                im = fm.image_metrics(scores[key], labels)
                img_rows.append({**row_head(ds, cls, key), **{m: 100 * im[m] for m in IMAGE_METRICS}})
            masks = torch.from_numpy(np.asarray(z["masks"]))
            for key in sorted(list(maps) + combo_keys(maps), key=order_key):
                pm = fm.evaluate_class(pairs=[(map_256(fm, maps, key), masks)], device=str(device), aupro=True)
                pix_rows.append({**row_head(ds, cls, key), **{m: 100 * pm[m] for m in PIXEL_METRICS}})
            np.savez(out / "scores" / f"{ds}__{cls}.npz", ids=np.asarray(z["ids"], dtype=str),
                     labels=labels.astype(np.uint8), settings=np.asarray(keys),
                     scores=np.stack([scores[k] for k in keys], 1).astype(np.float32),
                     feat_settings=np.asarray(sorted(feats, key=order_key)), feat_names=np.asarray(FEATS),
                     feats=np.stack([feats[k] for k in sorted(feats, key=order_key)], 1))
            zt_rows += [{"dataset": ds, "class": cls, "rank": r, "id": str(z["ids"][j]), "label": int(labels[j]),
                         "score_k0": float(scores[setting("base", 0, None)][j])} for r, j in enumerate(top)]
            timing.append({"dataset": ds, "class": cls, "n_test": len(paths), "score_s": round(t1 - t0, 1),
                           "metrics_s": round(time.time() - t1, 1)})
            for name, rows in (("metrics_image.csv", img_rows), ("metrics_pixel.csv", pix_rows),
                               ("zt_refs.csv", zt_rows), ("timing.csv", timing)):
                v1.write_rows(out / name, rows)
            print(json.dumps({"done": f"{ds}/{cls}", "settings": len(keys), "seconds": round(time.time() - t0)}),
                  flush=True)
    return {"image_rows": len(img_rows), "pixel_rows": len(pix_rows), "classes": len(timing)}


def worker(argv: list[str]) -> None:
    """A worker process: V1's module with T0b's check_ids (V1C_V1_MAIN names V1's file), then pack_worker."""
    import argparse

    v1 = patched_v1(Path(os.environ["V1C_V1_MAIN"]))
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=["pack"], required=True)
    p.add_argument("--tree")
    p.add_argument("--spec", default=json.dumps(v1.SPEC))
    p.add_argument("--big", default=json.dumps(BIG))
    p.add_argument("--plan", default=json.dumps(PLAN))
    p.add_argument("--out", required=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--fm", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--roots", required=True)
    p.add_argument("--zmaps", required=True)
    p.add_argument("--classes", required=True)
    print(json.dumps({"result": pack_worker(p.parse_args(argv), v1)}, default=str), flush=True)


# ------------------------------------------------------------------ summary and gate (orchestrator, also the Mac)
def read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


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


def summarise_pack(rows: list[dict]) -> dict:
    """summary.json: the mean I-AUROC per dataset, variant and k; their mean over MPDD + VisA (where the pack is
    chosen) and over all four datasets, for the settings every dataset of the group has."""
    means = dataset_means(rows)
    table: dict = {}
    for (ds, variant, k), v in sorted(means.items()):
        table.setdefault(ds, {}).setdefault(variant, {})[str(k)] = v
    out: dict = {"means": table}
    settings = sorted({(variant, k) for (_, variant, k) in means}, key=lambda s: (VARIANTS.index(s[0]), s[1]))
    for name, group in (("dev_mpdd_visa", ("mpdd", "visa")), ("all_four", DATASETS)):
        out[name] = {f"{variant}|{k}": sum(means[(ds, variant, k)] for ds in group) / len(group)
                     for variant, k in settings if all((ds, variant, k) in means for ds in group)}
    return out


def parity_with_v1(rows: list[dict], v1_rows: list[dict]) -> dict:
    """Base rows vs V1 run v3's rows on every (dataset, class, k, seed) both have: how many, the largest
    |I-AUROC difference| (points) and where; ok when at least one row matched and all are within PARITY_TOL."""
    ours = {(r["dataset"], r["class"], str(r["k"]), str(r["seed"])): float(r["I-AUROC"])
            for r in rows if r["variant"] == "base"}
    diffs = []
    for r in v1_rows:
        key = (r["dataset"], r["class"], str(r["k"]), str(r["seed"]))
        if key in ours:
            diffs.append((abs(ours[key] - float(r["I-AUROC"])), "/".join(key)))
    worst = max(diffs) if diffs else (float("nan"), "")
    return {"n": len(diffs), "max_abs": worst[0], "worst": worst[1], "ok": bool(diffs) and worst[0] <= PARITY_TOL}


def merge_workers(work: Path, name: str, write_rows) -> list[dict]:
    """The rows of every worker folder (w0, w1, ...) in one list, also written to work/name."""
    rows = [r for w in sorted(work.glob("w[0-9]")) if (w / name).exists() for r in read_rows(w / name)]
    write_rows(work / name, rows)
    return rows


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
        v1_rows_csv = weights.parent / "metrics_image.csv"
        if sha256_of(v1_rows_csv) != V1_ROWS_SHA256:
            raise RuntimeError(f"{v1_rows_csv}: SHA-256 differs from V1 run v3's metrics_image.csv")
        status["v1_weights"] = {"path": str(weights), "sha256": sha256_of(weights), "run_started_utc": run["started_utc"]}
        zmaps = {ds: str(single([p.parent for p in inp.rglob("MAPS_MANIFEST.json")
                                 if not p.is_relative_to(bundle_in)
                                 and p.parent.as_posix().endswith(f"maps/released/{ds}")], f"P7 maps {ds}"))
                 for ds in DATASETS}
        renv = dict(env, ANOMALYVFM_RADIO_DIR=str(B / "upstream" / "RADIO"), TORCH_HOME=str(W / "torch_home"),
                    PYTHONPATH=os.pathsep.join([str(tree), env.get("PYTHONPATH", "")]), V1C_V1_MAIN=str(v1_path))
        save("data")
        roots = {"visa": str(v1.prepare_visa(visa_tar, visa_split, B / v1.SPOTDIFF_REL, TMP)),
                 "mpdd": str(v1.prepare_mpdd(mpdd_tar, TMP)),
                 "mvtec_ad": str(prepare_mvtec(mvtec_tar, TMP)),
                 "btad": str(btad_view(prepare_btad(btad_zip, TMP), TMP / "btad_view"))}
        me = TMP / "v1c_main.py"
        me.write_bytes(Path(__file__).read_bytes())
        fm_path = B / "repo" / "src" / "anomalyvfm_repro" / "fullmetrics.py"
        classes = {ds: sorted(json.loads((Path(zmaps[ds]) / "MAPS_MANIFEST.json").read_text())["classes"])
                   for ds in DATASETS}
        if MODE == "smoke":
            classes = {ds: [c[0]] for ds, c in classes.items()}
        status["classes"] = classes

        save("evaluate (GPU 0: VisA + MPDD, GPU 1: MVTec AD + BTAD)")

        def job(gpu: str) -> None:
            share = {ds: classes[ds] for ds in GPU_DATASETS[gpu]}
            notebook.run([py, me, "--role", "pack", "--tree", tree, "--out", WORK / f"w{gpu}", "--fm", fm_path,
                          "--weights", weights, "--roots", json.dumps(roots), "--zmaps", json.dumps(zmaps),
                          "--classes", json.dumps(share)],
                         logs / f"w{gpu}.log", dict(renv, CUDA_VISIBLE_DEVICES=gpu), cwd=tree)

        errors = notebook.parallel({gpu: job for gpu in GPU_DATASETS})
        save("summary")
        rows = merge_workers(WORK, "metrics_image.csv", v1.write_rows)
        for name in ("metrics_pixel.csv", "zt_refs.csv", "timing.csv"):
            merge_workers(WORK, name, v1.write_rows)
        parity = parity_with_v1(rows, read_rows(v1_rows_csv))
        summary = summarise_pack(rows)
        summary["parity_v1"] = parity
        (WORK / "summary.json").write_text(json.dumps(summary, indent=1))
        status["parity_v1"], status["dev_mpdd_visa"] = parity, summary["dev_mpdd_visa"]
        if errors:
            raise RuntimeError(f"worker errors: {errors}")
        if not parity["ok"]:
            raise RuntimeError(f"base rows differ from V1 run v3's (registry stop rule): {parity}")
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
