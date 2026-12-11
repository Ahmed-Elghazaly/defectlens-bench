"""T0: does joining a zero-shot detector with a few-shot one beat both? (DefectLens, research/synthesis/ENHANCE.md E1, T0)

Exploratory test on development data only (MPDD, VisA). Runs as one private Kaggle script on a T4 GPU.

Plain words. A zero-shot detector (AnomalyVFM) has learned what defects look like in general but has never seen this
product. A few-shot detector (SubspaceAD) has seen one good photo of the product but knows nothing about defects.
If they make different mistakes, adding their evidence should beat both. This script measures that.

What happens, in order:
1. Inputs are found among the attached private Kaggle outputs by their manifests, and every file is checked by
   SHA-256: AnomalyVFM's released-checkpoint image scores and 256x256 maps for MPDD and VisA (AnomalyVFM-Repro run
   P7-gpu8-v1), the VisA archive and split file (AdaptCLIP-Repro data run), the MPDD archive (AdaptCLIP-Repro data2
   run), and the owner's shared evaluator `fullmetrics.py` plus spot-diff's VisA script (AnomalyVFM-Repro bundle).
2. The test sets are rebuilt with the very file names of the AnomalyVFM maps (the run stops if one id differs), plus
   the normal training photos that serve as references.
3. Few-shot half = SubspaceAD's official 1-shot recipe (github.com/CLendering/SubspaceAD @ ef56d5c,
   scripts/benchmark_few_shot.sh): frozen DINOv2-G with registers at 672 px, hidden states -12..-18 averaged, one
   random normal photo plus 30 random rotations, PCA keeping 99% of the variance, squared reconstruction residual per
   patch, map resized to 672 and blurred (3x3 Gaussian, sigma 4), image score = mean of the top 1% of the map.
   A kNN scorer on the same features (cosine distance to the nearest reference patch) is the second few-shot score.
   Five reference draws (seeds 42-46).
4. Fusion, fixed before running (ENHANCE.md section 5):
   F1 (primary) = logistic regression on [logit(zero-shot score), reference-null z-score of the few-shot score],
       fitted on the OTHER dataset, so no label of the evaluated dataset is used;
   F3 (secondary) = per-class rank average over the unlabelled test set (label-free but transductive).
   The reference-null z-score uses only the reference photo: PCA (or the kNN bank) is fitted on half of the 31
   reference views and scores the other half, giving the spread of normal scores for that class and draw.
5. Metrics with the shared evaluator (macro mean over classes), within-class correlations, the Gaussian-model
   prediction of ENHANCE.md E1, and the kill-rule verdict. Everything is written to /kaggle/working/t0/.

Deviations from SubspaceAD's code, all recorded in the outputs: fp16 weights with SDPA attention instead of fp32 with
eager attention (the attention maps are not needed: background masking is off by default); references drawn by
random.Random(seed) on the sorted file list and rotations seeded per class, instead of one global random stream.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import subprocess
import sys
import tarfile
import time
import traceback
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ pre-registered settings (ENHANCE.md section 5, T0)
MODE = "full"  # "smoke": first class of each dataset, seed 42 only (path check); "full": the T0 run
MODEL_ID = "facebook/dinov2-with-registers-giant"
MODEL_REVISION = "8d0d49f77fb8b5dd78842496ff14afe7dd4d85cb"  # Hugging Face commit, checked 2026-12-08
RES = 672
LAYERS = (-12, -13, -14, -15, -16, -17, -18)  # SubspaceAD's hidden-state indices for DINOv2-G (40 layers)
AUG_COUNT = 30
NO_AUG_CLASSES = ("transistor",)  # SubspaceAD default (MVTec AD only; no MPDD or VisA class matches)
PCA_EV = 0.99
TOP_FRAC = 0.01
K_SHOT = 1
SEEDS = (42, 43, 44, 45, 46)
PIXEL_SEED = 42  # pixel metrics (secondary) for this draw only
DATASETS = ("mpdd", "visa")
KILL_GAIN = 1.0  # F1 must beat the better single model by >= 1.0 image AUROC on at least one dataset...
KILL_LOSS = 0.5  # ...and lose by no more than 0.5 on any dataset
PIXEL_FIT_SAMPLES = 400_000  # pixels drawn from the other dataset to fit the pixel-level F1
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}

# Pinned files (SHA-256): evaluator as used by P7, spot-diff's VisA script, VisA archive and split file
FULLMETRICS_SHA256 = "218e6b7c34bbf88f750e36fb3bdbdb9573638dbb8146eba8e48bcd535ca54c80"
SPOTDIFF_SHA256 = "bb87854a2cb4713bb47970dec28ebd2e002b2e9e7c2e5b6ff91db700cac89e6f"
VISA_TAR_SHA256 = "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362"
VISA_SPLIT_SHA256 = "a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995"
BUNDLE_KIND = "anomalyvfm-repro-code-bundle"
FULLMETRICS_REL = "repo/src/anomalyvfm_repro/fullmetrics.py"
SPOTDIFF_REL = "repo/reference/spot-diff/prepare_data.py"


# ------------------------------------------------------------------ small helpers
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def stable_seed(*parts) -> int:
    """A 31-bit seed from strings and ints that does not depend on Python's per-process hash salt."""
    return zlib.crc32("/".join(map(str, parts)).encode()) & 0x7FFFFFFF


def load_module(path: Path, name: str):
    """Import one Python file as a module without importing its package (the bundle's package imports far more)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses and pickling look the module up by name
    spec.loader.exec_module(module)
    return module


def topk_mean(arr: np.ndarray, frac: float = TOP_FRAC) -> float:
    """Mean of the top `frac` of the values (SubspaceAD utils/common.py topk_mean, same rounding)."""
    flat = arr.ravel()
    k = max(1, int(len(flat) * frac))
    return float(np.mean(flat[np.argpartition(flat, -k)[-k:]]))


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """log(p / (1 - p)) with p clipped to [eps, 1 - eps]; input probabilities in [0, 1]."""
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))


def zero_shot_feature(values: np.ndarray) -> tuple[np.ndarray, str]:
    """AnomalyVFM evidence on the log-odds scale when its outputs are probabilities, else unchanged."""
    v = np.asarray(values, dtype=np.float64)
    if v.size and np.nanmin(v) >= 0.0 and np.nanmax(v) <= 1.0:
        return logit(v), "logit"
    return v, "raw"


def model_prediction(auroc_1: float, auroc_2: float, rho: float) -> float:
    """Best linear fusion of two equal-variance Gaussian scores (ENHANCE.md E1), AUROCs in percent.

    d' = sqrt(2) * Phi^-1(A); d'^2 = (d1^2 + d2^2 - 2 rho d1 d2) / (1 - rho^2); A = Phi(d' / sqrt(2))."""
    from scipy.stats import norm

    a1, a2 = (min(max(a / 100, 1e-4), 1 - 1e-4) for a in (auroc_1, auroc_2))  # 100.0 would give d' = inf
    d1 = math.sqrt(2) * norm.ppf(a1)
    d2 = math.sqrt(2) * norm.ppf(a2)
    rho = min(max(rho, -0.999), 0.999)
    d2_sum = (d1 * d1 + d2 * d2 - 2 * rho * d1 * d2) / (1 - rho * rho)
    return float(100 * norm.cdf(math.sqrt(max(d2_sum, 0.0)) / math.sqrt(2)))


def kill_rule(gains: dict[str, float]) -> dict:
    """Pre-registered rule: pass if some dataset gains >= KILL_GAIN and no dataset loses more than KILL_LOSS."""
    passed = any(g >= KILL_GAIN for g in gains.values()) and all(g >= -KILL_LOSS for g in gains.values())
    return {"gains": gains, "rule": f"gain >= {KILL_GAIN} on one dataset and >= -{KILL_LOSS} on all", "pass": passed}


# ------------------------------------------------------------------ status file (resume-proof record of the run)
class Status:
    """STATUS.json in the output folder, rewritten after every step, so a crashed run still says how far it got."""

    def __init__(self, out: Path):
        self.path = out / "STATUS.json"
        self.data: dict = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mode": MODE,
                           "phases": [], "done": [], "errors": []}
        self.t0 = time.time()
        self.save()

    def save(self) -> None:
        self.data["elapsed_s"] = round(time.time() - self.t0, 1)
        self.path.write_text(json.dumps(self.data, indent=1, default=str))

    def phase(self, name: str) -> None:
        self.data["phases"].append([name, round(time.time() - self.t0, 1)])
        print(f"[{time.time() - self.t0:8.1f}s] {name}", flush=True)
        self.save()

    def set(self, key: str, value) -> None:
        self.data[key] = value
        self.save()


# ------------------------------------------------------------------ inputs on Kaggle
def single(paths: list[Path], what: str) -> Path:
    if len(paths) != 1:
        raise RuntimeError(f"expected exactly one {what}, found {paths}")
    return paths[0]


def discover(input_root: Path) -> dict:
    """Find and hash-check every input under /kaggle/input (mount paths are not fixed, manifests are)."""
    bundle = single([p.parent for p in input_root.rglob("MANIFEST.json")
                     if json.loads(p.read_text()).get("kind") == BUNDLE_KIND], "code bundle")
    bman = json.loads((bundle / "MANIFEST.json").read_text())
    for rel, pinned in ((FULLMETRICS_REL, FULLMETRICS_SHA256), (SPOTDIFF_REL, SPOTDIFF_SHA256)):
        got = sha256_of(bundle / rel)
        if got != pinned or bman["files"].get(rel) != pinned:
            raise RuntimeError(f"{rel}: SHA-256 {got} (bundle manifest {bman['files'].get(rel)}) != pinned {pinned}")

    def outside_bundle(p: Path) -> bool:
        return not p.is_relative_to(bundle)

    data = single([p.parent for p in input_root.rglob("DATA_MANIFEST.json") if outside_bundle(p)
                   and json.loads(p.read_text()).get("kind") == "adaptclip-repro-data"], "VisA data output")
    data2 = single([p.parent for p in input_root.rglob("DATA2_MANIFEST.json") if outside_bundle(p)
                    and json.loads(p.read_text()).get("kind") == "adaptclip-repro-data2"], "MPDD data output")
    visa_tar, visa_split = data / "visa" / "VisA_20220922.tar", data / "visa" / "split_csv" / "1cls.csv"
    mpdd_tar = data2 / "mpdd" / "mpdd.tar"
    d2man = json.loads((data2 / "DATA2_MANIFEST.json").read_text())
    checks = {str(visa_tar): VISA_TAR_SHA256, str(visa_split): VISA_SPLIT_SHA256,
              str(mpdd_tar): d2man["files"]["mpdd"]["sha256"]}
    for path, pinned in checks.items():
        got = sha256_of(Path(path))
        if got != pinned:
            raise RuntimeError(f"{path}: SHA-256 {got} != {pinned}")

    zmaps = {}
    for ds in DATASETS:
        folder = single([p.parent for p in input_root.rglob("MAPS_MANIFEST.json") if outside_bundle(p)
                         and p.parent.as_posix().endswith(f"maps/released/{ds}")], f"AnomalyVFM maps for {ds}")
        zmaps[ds] = folder
    return {"bundle": bundle, "bundle_commit": bman.get("repo_commit"), "visa_tar": visa_tar,
            "visa_split": visa_split, "mpdd_tar": mpdd_tar, "zmaps": zmaps, "hash_checks": checks}


def extract_tar(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as t:
        t.extractall(dest, filter="data")  # no member may leave dest


def visa_counts(split_csv: Path) -> dict[str, dict[str, int]]:
    """class -> counts of train_good, test_good, test_bad from spot-diff's 1cls split file."""
    import csv

    out: dict[str, dict[str, int]] = {}
    with open(split_csv, newline="") as f:
        for row in csv.DictReader(f):
            key = f"{row['split']}_{'good' if row['label'] == 'normal' else 'bad'}"
            out.setdefault(row["object"], {}).setdefault(key, 0)
            out[row["object"]][key] += 1
    return out


def prepare_visa(tar: Path, split_csv: Path, spotdiff: Path, work: Path) -> Path:
    """VisA in spot-diff's 1cls layout (<cls>/{train/good, test/good, test/bad}), the layout AnomalyVFM was scored on."""
    raw, save = work / "visa_raw", work / "visa_prep"
    extract_tar(tar, raw)
    subprocess.run([sys.executable, "-I", str(spotdiff), "--split-type", "1cls", "--data-folder", str(raw),
                    "--save-folder", str(save), "--split-file", str(split_csv)], check=True, capture_output=True,
                   text=True)
    root = save / "1cls"
    for cls, want in visa_counts(split_csv).items():
        found = {"train_good": len(list((root / cls / "train" / "good").glob("*"))),
                 "test_good": len(list((root / cls / "test" / "good").glob("*"))),
                 "test_bad": len(list((root / cls / "test" / "bad").glob("*")))}
        if {k: want.get(k, 0) for k in found} != found:
            raise RuntimeError(f"VisA {cls}: found {found}, split file says {want}")
    return root


def prepare_mpdd(tar: Path, work: Path) -> Path:
    extract_tar(tar, work / "mpdd_x")
    return single([p for p in (work / "mpdd_x").rglob("MPDD") if p.is_dir()], "MPDD root")


# ------------------------------------------------------------------ data
def image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in IMAGE_EXT)


def check_ids(root: Path, cls: str, ids, labels) -> list[Path]:
    """The test images of `cls` in the order of the AnomalyVFM maps; stops unless both id sets are identical.

    ids: '/<cls>/test/<defect>/<file>' strings (AnomalyVFM-Repro's convention); labels: 0/1 per id."""
    on_disk = {"/" + p.relative_to(root).as_posix() for d in sorted((root / cls / "test").glob("*")) if d.is_dir()
               for p in image_files(d)}
    ids = [str(i) for i in ids]
    if set(ids) != on_disk or len(ids) != len(on_disk):
        only_maps, only_disk = sorted(set(ids) - on_disk)[:3], sorted(on_disk - set(ids))[:3]
        raise RuntimeError(f"{cls}: ids differ (only in maps {only_maps}, only on disk {only_disk})")
    for i, y in zip(ids, labels):
        if int(y) != int(Path(i).parts[-2] != "good"):
            raise RuntimeError(f"{cls}: label {y} disagrees with the path {i}")
    return [root / i.lstrip("/") for i in ids]


def pick_references(train_dir: Path, seed: int, k: int = K_SHOT) -> list[Path]:
    paths = image_files(train_dir)
    random.Random(seed).shuffle(paths)
    return paths[:k]


def make_views(refs: list[Path], aug_count: int, rot_seed: int):
    """Each reference photo plus aug_count random rotations in [0, 345] degrees (SubspaceAD data/transforms.py:
    torchvision RandomRotation((0, 345)), nearest-neighbour, black corners)."""
    import torch
    from PIL import Image
    from torchvision import transforms as T

    rotate = T.RandomRotation(degrees=(0, 345))
    torch.manual_seed(rot_seed)
    views = []
    for path in refs:
        img = Image.open(path).convert("RGB")
        views.append(img)
        views.extend(rotate(img) for _ in range(aug_count))
    return views


# ------------------------------------------------------------------ backbone
def load_backbone(model_id: str, revision: str | None, device: str, dtype_name: str):
    import torch
    from transformers import AutoImageProcessor, AutoModel

    dtype = getattr(torch, dtype_name)
    processor = AutoImageProcessor.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision, torch_dtype=dtype, attn_implementation="sdpa")
    return model.eval().to(device), processor


def extract(model, processor, pil_imgs, res: int, layers, device: str, batch: int):
    """Photos -> (N, res/14, res/14, D) float16 patch features on the CPU: the chosen hidden states averaged
    (SubspaceAD core/extractor.py, agg 'mean'); CLS and register tokens dropped."""
    import torch

    cfg = model.config
    side = res // cfg.patch_size
    drop = 1 + getattr(cfg, "num_register_tokens", 0)
    out = []
    with torch.no_grad():
        for i in range(0, len(pil_imgs), batch):
            inputs = processor(images=list(pil_imgs[i:i + batch]), return_tensors="pt", do_resize=True,
                               size={"height": res, "width": res}, do_center_crop=False)
            pv = inputs["pixel_values"].to(device, dtype=next(model.parameters()).dtype)
            hs = model(pixel_values=pv, output_hidden_states=True).hidden_states
            feats = torch.stack([hs[j][:, drop:drop + side * side, :].float() for j in layers]).mean(0)
            out.append(feats.reshape(pv.shape[0], side, side, -1).half().cpu())
    return torch.cat(out)


def extract_paths(model, processor, paths, res, layers, device, batch):
    import torch
    from PIL import Image

    chunks = []
    for i in range(0, len(paths), 64):  # bounded number of open photos
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + 64]]
        chunks.append(extract(model, processor, imgs, res, layers, device, batch))
    return torch.cat(chunks)


# ------------------------------------------------------------------ few-shot scorers
def fit_pca(X, ev: float = PCA_EV):
    """SubspaceAD core/pca.py in one pass: float64 mean and covariance (n - 1), eigh, keep the smallest k whose
    cumulative explained variance reaches ev (searchsorted + 1). X: (n, D). Returns mu (D,), C (D, k)."""
    import torch

    X = X.double()
    mu = X.mean(0)
    Xc = X - mu
    cov = (Xc.T @ Xc) / (X.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals, evecs = evals[order], evecs[:, order]
    cum = torch.cumsum(evals, 0) / evals.sum()
    k = int(torch.searchsorted(cum, torch.tensor([ev], dtype=cum.dtype, device=cum.device)).item()) + 1
    return mu, evecs[:, :min(k, evecs.shape[1])].contiguous()


def pca_residual(X, mu, C, device: str, chunk: int = 16384):
    """Squared reconstruction residual ||x - mu - C C^T (x - mu)||^2 per row (SubspaceAD 'reconstruction')."""
    import torch

    out = []
    for i in range(0, X.shape[0], chunk):
        x = X[i:i + chunk].to(device).double() - mu
        r = x - (x @ C) @ C.T
        out.append((r * r).sum(1).float().cpu())
    return torch.cat(out)


def knn_distance(X, R, device: str, chunk: int = 4096):
    """Cosine distance from each row of X to its nearest row of R (an AnomalyDINO-style scorer on the same features)."""
    import torch
    import torch.nn.functional as F

    work = torch.float16 if str(device).startswith("cuda") else torch.float32
    Rn = F.normalize(R.to(device).float(), dim=1).to(work)
    out = []
    for i in range(0, X.shape[0], chunk):
        xn = F.normalize(X[i:i + chunk].to(device).float(), dim=1).to(work)
        out.append((1.0 - (xn @ Rn.T).float().max(1).values).cpu())
    return torch.cat(out)


def patch_scores(scorer: str, ref_feats, test_feats, device: str):
    """(V, h, w, D) reference features and (N, h, w, D) test features -> (N, h, w) float32 patch scores."""
    n, h, w, d = test_feats.shape
    R, X = ref_feats.reshape(-1, d), test_feats.reshape(-1, d)
    if scorer == "pca":
        mu, C = fit_pca(R.to(device))
        s = pca_residual(X, mu, C, device)
    elif scorer == "knn":
        s = knn_distance(X, R, device)
    else:
        raise ValueError(scorer)
    return s.reshape(n, h, w).numpy().astype(np.float32)


def postprocess(patch: np.ndarray, res: int, fm):
    """(N, h, w) patch scores -> image scores (N,) and (N, 256, 256) float16 maps.

    SubspaceAD post_process/scoring.py: bilinear resize to res x res, 3x3 Gaussian with sigma 4, image score = mean
    of the top 1% of that map. The 256x256 copy (evaluator's bilinear antialiased shrink) is for pixel metrics."""
    import cv2
    import torch

    img = np.empty(len(patch), dtype=np.float64)
    maps = []
    for i, m in enumerate(patch):
        big = cv2.GaussianBlur(cv2.resize(m.astype(np.float32), (res, res), interpolation=cv2.INTER_LINEAR),
                               (3, 3), 4.0)
        img[i] = topk_mean(big)
        maps.append(fm.to_map_size(torch.from_numpy(big)[None])[0])
    return img, torch.stack(maps)


def reference_null(scorer: str, ref_feats, res: int, device: str, fm) -> dict:
    """Spread of normal scores from the reference views alone: fit on the even views, score the odd ones, and the
    reverse. Returns mean and SD of the held-out image scores and of their 256x256 map pixels."""
    v = ref_feats.shape[0]
    if v < 2:
        raise RuntimeError("the reference null needs at least two views")
    even, odd = list(range(0, v, 2)), list(range(1, v, 2))
    imgs, pix = [], []
    for fit_idx, held in ((even, odd), (odd, even)):
        s = patch_scores(scorer, ref_feats[fit_idx], ref_feats[held], device)
        img, maps = postprocess(s, res, fm)
        imgs.append(img)
        pix.append(maps.float().numpy().ravel())
    imgs, pix = np.concatenate(imgs), np.concatenate(pix)
    return {"img_mu": float(imgs.mean()), "img_sd": float(imgs.std(ddof=1)), "pix_mu": float(pix.mean()),
            "pix_sd": float(pix.std(ddof=1))}


# ------------------------------------------------------------------ the run
@dataclass
class Config:
    out: Path
    roots: dict  # dataset -> folder with <cls>/{train/good, test/<defect>}
    zmaps: dict  # dataset -> folder with AnomalyVFM <cls>.npz + MAPS_MANIFEST.json
    fm: object  # the shared evaluator module (fullmetrics.py)
    model_id: str = MODEL_ID
    revision: str | None = MODEL_REVISION
    res: int = RES
    layers: tuple = LAYERS
    aug_count: int = AUG_COUNT
    seeds: tuple = SEEDS
    pixel_seed: int = PIXEL_SEED
    classes: dict | None = None  # dataset -> classes to run; None = every class in the maps manifest
    device: str = "cuda"
    dtype: str = "float16"
    batch: int = 4
    model_factory: object = None  # tests: () -> (model, processor)
    info: dict = field(default_factory=dict)


def run(cfg: Config) -> dict:
    import torch

    fm = cfg.fm
    out = Path(cfg.out)
    (out / "patch").mkdir(parents=True, exist_ok=True)
    status = Status(out)
    status.set("info", cfg.info)
    status.phase("load backbone")
    model, processor = (cfg.model_factory() if cfg.model_factory else
                        load_backbone(cfg.model_id, cfg.revision, cfg.device, cfg.dtype))
    if cfg.model_factory:
        model = model.eval().to(cfg.device)
    rows, refs, pixel = [], [], {}
    for ds in DATASETS:
        if ds not in cfg.roots:
            continue
        manifest = json.loads((Path(cfg.zmaps[ds]) / "MAPS_MANIFEST.json").read_text())
        classes = (cfg.classes or {}).get(ds) or sorted(manifest["classes"])
        for cls in classes:
            entry = manifest["classes"][cls]
            zpath = Path(cfg.zmaps[ds]) / entry["file"]
            if fm.sha256_of(zpath) != entry["sha256"]:
                raise RuntimeError(f"{zpath}: SHA-256 differs from MAPS_MANIFEST.json")
            z = fm.load_maps(zpath)
            status.phase(f"{ds}/{cls}: {len(z['ids'])} test images")
            test_paths = check_ids(Path(cfg.roots[ds]), cls, z["ids"], z["labels"])
            test_feats = extract_paths(model, processor, test_paths, cfg.res, cfg.layers, cfg.device, cfg.batch)
            train_dir = Path(cfg.roots[ds]) / cls / "train" / "good"
            for seed in cfg.seeds:
                ref_paths = pick_references(train_dir, seed)
                aug = 0 if cls in NO_AUG_CLASSES else cfg.aug_count
                views = make_views(ref_paths, aug, stable_seed(ds, cls, seed))
                ref_feats = extract(model, processor, views, cfg.res, cfg.layers, cfg.device, cfg.batch)
                refs.append({"dataset": ds, "class": cls, "seed": seed, "views": len(views),
                             "references": ";".join(p.name for p in ref_paths)})
                per = {}
                for scorer in ("pca", "knn"):
                    patch = patch_scores(scorer, ref_feats, test_feats, cfg.device)
                    img, maps = postprocess(patch, cfg.res, fm)
                    null = reference_null(scorer, ref_feats, cfg.res, cfg.device, fm)
                    np.save(out / "patch" / f"{ds}__{cls}__s{seed}__{scorer}.npy", patch.astype(np.float16))
                    per[scorer] = (img, null)
                    if seed == cfg.pixel_seed:
                        pixel.setdefault((ds, cls), {})[scorer] = (maps, null)
                for i, (pid, y) in enumerate(zip(z["ids"], z["labels"])):
                    rows.append({"dataset": ds, "class": cls, "seed": seed, "id": str(pid), "label": int(y),
                                 "z": float(z["scores"][i]),
                                 **{f"r_{s}": float(per[s][0][i]) for s in per},
                                 **{f"null_{s}_{k}": per[s][1][k] for s in per for k in ("img_mu", "img_sd")}})
                status.data["done"].append(f"{ds}/{cls}/s{seed}")
                status.save()
            pixel.setdefault((ds, cls), {})["z"] = (torch.from_numpy(z["maps"]), None)
            pixel[(ds, cls)]["masks"] = torch.from_numpy(z["masks"])
            del test_feats
            write_csv(out / "image_scores.csv", rows)
            write_csv(out / "references.csv", refs)
    status.phase("fusion and metrics")
    summary = analyse(rows, pixel, cfg, status)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    status.phase("done")
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    if not rows:
        return
    keys = list(rows[0])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ fusion and metrics
def fit_ratio(x: np.ndarray, y: np.ndarray, balanced: bool = False) -> np.ndarray:
    """Logistic-regression weights (no intercept returned) on features x (n, 2), labels y (n,): only their ratio
    matters for AUROC within a class."""
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=1e6, max_iter=2000, class_weight="balanced" if balanced else None)
    clf.fit(x, y)
    return clf.coef_[0]


def analyse(rows: list[dict], pixel: dict, cfg: Config, status: Status) -> dict:
    """Image-level variants per (dataset, class, seed), cross-fitted F1, F3, correlations, prediction, kill rule;
    pixel metrics for cfg.pixel_seed. Writes metrics_image.csv and metrics_pixel.csv."""
    from scipy.stats import rankdata

    fm, out = cfg.fm, Path(cfg.out)
    import pandas as pd

    df = pd.DataFrame(rows)
    zf, zmode = zero_shot_feature(df["z"].to_numpy())
    df["zf"] = zf
    for s in ("pca", "knn"):
        df[f"rf_{s}"] = (df[f"r_{s}"] - df[f"null_{s}_img_mu"]) / df[f"null_{s}_img_sd"]
    datasets = sorted(df["dataset"].unique())
    weights = {}
    for s in ("pca", "knn"):
        for ds in datasets:
            other = df[df["dataset"] != ds]
            if other.empty:  # one dataset only (smoke runs): fit on itself and say so
                other = df
            w = fit_ratio(other[["zf", f"rf_{s}"]].to_numpy(), other["label"].to_numpy())
            weights[(s, ds)] = w
            sel = df["dataset"] == ds
            df.loc[sel, f"f1_{s}"] = df.loc[sel, ["zf", f"rf_{s}"]].to_numpy() @ w
    for s in ("pca", "knn"):
        df[f"f3_{s}"] = np.nan
        for _, g in df.groupby(["dataset", "class", "seed"]):
            df.loc[g.index, f"f3_{s}"] = (rankdata(g["zf"]) + rankdata(g[f"rf_{s}"])) / 2
    variants = {"Z": "zf", "R_pca": "r_pca", "R_knn": "r_knn", "F1_pca": "f1_pca", "F1_knn": "f1_knn",
                "F3_pca": "f3_pca", "F3_knn": "f3_knn"}
    mrows, corr = [], []
    for (ds, cls, seed), g in df.groupby(["dataset", "class", "seed"]):
        y = g["label"].to_numpy()
        for name, col in variants.items():
            m = fm.image_metrics(g[col].to_numpy(), y)
            mrows.append({"dataset": ds, "class": cls, "seed": seed, "variant": name,
                          **{k: 100 * m[k] for k in ("I-AUROC", "I-AP", "I-F1max")}})
        for s in ("pca", "knn"):
            for lab in (0, 1):
                h = g[g["label"] == lab]
                if len(h) >= 3 and h["zf"].std() > 0 and h[f"rf_{s}"].std() > 0:
                    corr.append({"dataset": ds, "class": cls, "seed": seed, "scorer": s, "label": lab,
                                 "rho": float(np.corrcoef(h["zf"], h[f"rf_{s}"])[0, 1])})
    mdf = pd.DataFrame(mrows)
    mdf.to_csv(out / "metrics_image.csv", index=False)
    pd.DataFrame(corr).to_csv(out / "correlations.csv", index=False)
    cdf = pd.DataFrame(corr)
    summary: dict = {"zero_shot_feature": zmode, "datasets": {}, "weights": {f"{s}/{ds}": list(map(float, w))
                                                                           for (s, ds), w in weights.items()}}
    gains = {}
    for ds in datasets:
        d = mdf[mdf["dataset"] == ds]
        per_seed = d.groupby(["variant", "seed"])["I-AUROC"].mean().unstack("seed")  # class mean per seed
        res = {v: {"mean": float(per_seed.loc[v].mean()), "sd": float(per_seed.loc[v].std(ddof=1))
                   if per_seed.shape[1] > 1 else 0.0} for v in per_seed.index}
        best = d[d["variant"].isin(["Z", "R_pca"])].groupby(["class", "seed"])["I-AUROC"].max()
        res["oracle_best_of_two_pca"] = {"mean": float(best.groupby(level="seed").mean().mean())}
        entry = {"I-AUROC": res}
        for s in ("pca", "knn"):
            c = cdf[(cdf["dataset"] == ds) & (cdf["scorer"] == s)] if not cdf.empty else cdf
            rho = float(c["rho"].mean()) if len(c) else float("nan")
            entry[f"rho_{s}"] = rho
            if not math.isnan(rho):
                entry[f"prediction_{s}"] = model_prediction(res["Z"]["mean"], res[f"R_{s}"]["mean"], rho)
        summary["datasets"][ds] = entry
        gains[ds] = res["F1_pca"]["mean"] - max(res["Z"]["mean"], res["R_pca"]["mean"])
    summary["kill_rule_F1_pca"] = kill_rule(gains)
    summary["secondary_F1_knn_gain"] = {
        ds: summary["datasets"][ds]["I-AUROC"]["F1_knn"]["mean"]
        - max(summary["datasets"][ds]["I-AUROC"]["Z"]["mean"], summary["datasets"][ds]["I-AUROC"]["R_knn"]["mean"])
        for ds in datasets}
    status.set("summary_image", summary)
    summary["pixel"] = pixel_metrics(pixel, cfg, status)
    return summary


def pixel_features(z_maps, r_maps, null: dict):
    zf, _ = zero_shot_feature(z_maps.float().numpy())
    rf = (r_maps.float().numpy() - null["pix_mu"]) / null["pix_sd"]
    return zf, rf


def pixel_metrics(pixel: dict, cfg: Config, status: Status) -> dict:
    """Secondary: pixel metrics of Z, R_pca and the pixel-level F1 (weights fitted on the other dataset's pixels)."""
    import pandas as pd
    import torch

    fm, out = cfg.fm, Path(cfg.out)
    rng = np.random.default_rng(0)
    samples: dict[str, list] = {}
    for (ds, cls), p in pixel.items():
        if "pca" not in p:
            continue
        zf, rf = pixel_features(p["z"][0], p["pca"][0], p["pca"][1])
        y = p["masks"].numpy().ravel()
        take = rng.choice(y.size, size=min(y.size, PIXEL_FIT_SAMPLES // max(1, len(pixel))), replace=False)
        samples.setdefault(ds, []).append((np.stack([zf.ravel()[take], rf.ravel()[take]], 1), y[take]))
    weights = {}
    for ds, own in samples.items():
        others = [v for k, vs in samples.items() if k != ds for v in vs] or own  # own only in one-dataset runs
        x = np.concatenate([v[0] for v in others])
        y = np.concatenate([v[1] for v in others])
        weights[ds] = fit_ratio(x, y, balanced=True)
    rows = []
    device = cfg.device
    for (ds, cls), p in pixel.items():
        if "pca" not in p:
            continue
        masks = p["masks"]
        zf, rf = pixel_features(p["z"][0], p["pca"][0], p["pca"][1])
        fused = torch.from_numpy((weights[ds][0] * zf + weights[ds][1] * rf).astype(np.float32))
        for name, maps in (("Z", p["z"][0]), ("R_pca", p["pca"][0]), ("F1_pca", fused)):
            m = fm.evaluate_class(pairs=[(maps.float(), masks)], device=device, aupro=True)
            rows.append({"dataset": ds, "class": cls, "seed": cfg.pixel_seed, "variant": name,
                         **{k: 100 * m[k] for k in ("P-AUROC", "P-AP", "P-F1max", "AUPRO@30", "AUPRO@5")}})
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics_pixel.csv", index=False)
    means = df.groupby(["dataset", "variant"])[["P-AUROC", "P-AP", "P-F1max", "AUPRO@30", "AUPRO@5"]].mean()
    result = {f"{ds}/{v}": {k: float(x) for k, x in row.items()} for (ds, v), row in means.iterrows()}
    result["weights"] = {ds: list(map(float, w)) for ds, w in weights.items()}
    status.set("summary_pixel", result)
    return result


# ------------------------------------------------------------------ Kaggle entry point
def main() -> None:
    import torch

    out = Path("/kaggle/working/t0")
    out.mkdir(parents=True, exist_ok=True)
    work = Path("/kaggle/temp/t0work") if Path("/kaggle/temp").exists() else Path("/tmp/t0work")
    try:
        found = discover(Path("/kaggle/input"))
        fm = load_module(found["bundle"] / FULLMETRICS_REL, "fullmetrics")
        versions = {"python": sys.version.split()[0], "torch": torch.__version__,
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
        for mod in ("transformers", "torchvision", "cv2", "sklearn", "numpy", "scipy", "pandas"):
            try:
                versions[mod] = __import__(mod).__version__
            except Exception as e:  # noqa: BLE001  (recorded, not fatal)
                versions[mod] = f"unavailable: {e}"
        roots = {"mpdd": prepare_mpdd(found["mpdd_tar"], work),
                 "visa": prepare_visa(found["visa_tar"], found["visa_split"], found["bundle"] / SPOTDIFF_REL, work)}
        classes = None
        seeds = SEEDS
        if MODE == "smoke":
            classes = {ds: [min(json.loads((found["zmaps"][ds] / "MAPS_MANIFEST.json").read_text())["classes"])]
                       for ds in DATASETS}
            seeds = (42,)
        info = {"versions": versions, "inputs": {k: str(v) for k, v in found.items() if k != "hash_checks"},
                "hash_checks": found["hash_checks"], "bundle_commit": found["bundle_commit"], "mode": MODE,
                "subspacead_commit": "ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7", "model": MODEL_ID,
                "revision": MODEL_REVISION, "deviations": "fp16 + SDPA; per-class seeded references and rotations"}
        summary = run(Config(out=out, roots=roots, zmaps=found["zmaps"], fm=fm, classes=classes, seeds=seeds,
                             info=info))
        print(json.dumps({"kill_rule": summary["kill_rule_F1_pca"],
                          "image": {ds: summary["datasets"][ds]["I-AUROC"] for ds in summary["datasets"]}},
                         indent=1, default=float))
    except Exception:
        (out / "ERROR.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
