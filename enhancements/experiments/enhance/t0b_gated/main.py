"""T0b: do label-free fixes rescue the zero-shot + few-shot fusion on datasets T0 never touched? (ENHANCE.md §5)

Exploratory confirmation run (registry EXP-T0b-gated, rules fixed 2026-12-08 before any MVTec AD or BTAD number).
Runs as one private Kaggle script on a T4 GPU. Owner request 2026-12-08: "yes test it and also think about all
other ideas".

Plain words. T0 joined AnomalyVFM (zero-shot: knows defects, never saw the product) with SubspaceAD (one good photo
of the product, knows nothing about defects). On MPDD the join lost 11 points: SubspaceAD is miscalibrated on shiny
metal brackets (normal photos look abnormal), and weights fixed in advance cannot notice. diagnose.py found
label-free fixes, but on the same data it was designed on. This script fixes those rules first and tests them on
MVTec AD (15 classes) and BTAD (3 classes):
- G1 (primary): trust SubspaceAD only as much as its ranking of the unlabelled test photos agrees with AnomalyVFM's
  (gate = max(0, Spearman)), then add ranks: rank(Z) + gate x rank(R).
- secondary: F3 plain rank average; G2 gated sum of standardised scores; G3 gate from AnomalyVFM's top/bottom 20%
  as pseudo-labels; R_boot "bootstrapped normality": SubspaceAD fitted on the good photo + its rotations + the 20%
  test photos AnomalyVFM finds most normal (two folds, so no photo is scored by a subspace that saw it), alone and
  fused (B_F3, B_G1); pixel-level gated fusions for draw 42.
All fixes use the unlabelled test photos of a product (the transductive track the owner accepted); no label of the
evaluated dataset is used anywhere.

Reused unchanged from T0 (experiments/enhance/t0_fusion/main.py; tests check the copies are identical): the
hash-checked inputs pattern, SubspaceAD's official 1-shot recipe (DINOv2-G with registers, 672 px, layers -12..-18,
1 good photo + 30 rotations, PCA 99%, squared residual, resize + blur, top-1% image score), the 5 good-photo draws
(seeds 42-46), and the shared evaluator. Dropped from T0 because no rule here needs them: the kNN scorer and the
reference-only null.
Inputs (SHA-256-checked): AnomalyVFM released-checkpoint scores and maps for MVTec AD and BTAD (AnomalyVFM-Repro run
P7-gpu8-v1), the MVTec AD archive (AdaptCLIP-Repro data run), the BTAD archive (AdaptCLIP-Repro data2 run), the
shared evaluator (AnomalyVFM-Repro bundle). Outputs: /kaggle/working/t0b/.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import sys
import tarfile
import time
import traceback
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ fixed before running (registry EXP-T0b-gated)
MODE = "full"  # "smoke": first class of each dataset, seed 42 only (path check); "full": the T0b run
MODEL_ID = "facebook/dinov2-with-registers-giant"
MODEL_REVISION = "8d0d49f77fb8b5dd78842496ff14afe7dd4d85cb"  # Hugging Face commit, as T0
RES = 672
LAYERS = (-12, -13, -14, -15, -16, -17, -18)  # SubspaceAD's hidden-state indices for DINOv2-G (40 layers)
AUG_COUNT = 30
NO_AUG_CLASSES = ("transistor",)  # SubspaceAD default: MVTec AD transistor gets no rotations
PCA_EV = 0.99
TOP_FRAC = 0.01
K_SHOT = 1
SEEDS = (42, 43, 44, 45, 46)  # T0's good-photo draws
PIXEL_SEED = 42
DATASETS = ("mvtec_ad", "btad")
BOOT_Q = 0.2  # share of a class's test photos AnomalyVFM scores lowest, used as extra normal photos (R_boot, G3)
KILL_GAIN = 1.0  # G1 must beat the better single model by >= 1.0 image AUROC on at least one dataset...
KILL_LOSS = 0.5  # ...and lose by no more than 0.5 on any dataset
PRIMARY = "G1"
SECONDARY = ("F3", "G2", "G3", "R_boot", "B_F3", "B_G1")
NORMAL_DIRS = ("good", "ok")  # MVTec AD keeps normal photos in good/, BTAD in ok/ (its defects in ko/)
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}

# Pinned files (SHA-256): evaluator as used by P7 and T0; MVTec AD and BTAD archives (AdaptCLIP-Repro manifests)
FULLMETRICS_SHA256 = "218e6b7c34bbf88f750e36fb3bdbdb9573638dbb8146eba8e48bcd535ca54c80"
MVTEC_TAR_SHA256 = "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"
BTAD_ZIP_SHA256 = "461c9387e515bfed41ecaae07c50cf6b10def647b36c9e31d239ab2736b10d2a"
BUNDLE_KIND = "anomalyvfm-repro-code-bundle"
FULLMETRICS_REL = "repo/src/anomalyvfm_repro/fullmetrics.py"


# ------------------------------------------------------------------ reused unchanged from T0 (tests compare the source)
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


def kill_rule(gains: dict[str, float]) -> dict:
    """Pre-registered rule: pass if some dataset gains >= KILL_GAIN and no dataset loses more than KILL_LOSS."""
    passed = any(g >= KILL_GAIN for g in gains.values()) and all(g >= -KILL_LOSS for g in gains.values())
    return {"gains": gains, "rule": f"gain >= {KILL_GAIN} on one dataset and >= -{KILL_LOSS} on all", "pass": passed}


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


def single(paths: list[Path], what: str) -> Path:
    if len(paths) != 1:
        raise RuntimeError(f"expected exactly one {what}, found {paths}")
    return paths[0]


def extract_tar(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as t:
        t.extractall(dest, filter="data")  # no member may leave dest


def image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in IMAGE_EXT)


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


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    if not rows:
        return
    keys = list(rows[0])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ T0b inputs and data (MVTec AD, BTAD)
def discover(input_root: Path) -> dict:
    """Find and hash-check every input under /kaggle/input (mount paths are not fixed, manifests are)."""
    bundle = single([p.parent for p in input_root.rglob("MANIFEST.json")
                     if json.loads(p.read_text()).get("kind") == BUNDLE_KIND], "code bundle")
    bman = json.loads((bundle / "MANIFEST.json").read_text())
    got = sha256_of(bundle / FULLMETRICS_REL)
    if got != FULLMETRICS_SHA256 or bman["files"].get(FULLMETRICS_REL) != FULLMETRICS_SHA256:
        raise RuntimeError(f"{FULLMETRICS_REL}: SHA-256 {got} (bundle manifest {bman['files'].get(FULLMETRICS_REL)}) "
                           f"!= pinned {FULLMETRICS_SHA256}")

    def outside_bundle(p: Path) -> bool:
        return not p.is_relative_to(bundle)

    data = single([p.parent for p in input_root.rglob("DATA_MANIFEST.json") if outside_bundle(p)
                   and json.loads(p.read_text()).get("kind") == "adaptclip-repro-data"], "MVTec AD data output")
    data2 = single([p.parent for p in input_root.rglob("DATA2_MANIFEST.json") if outside_bundle(p)
                    and json.loads(p.read_text()).get("kind") == "adaptclip-repro-data2"], "BTAD data output")
    dman = json.loads((data / "DATA_MANIFEST.json").read_text())["files"]
    d2man = json.loads((data2 / "DATA2_MANIFEST.json").read_text())["files"]
    mvtec_tar, btad_zip = data / "mvtec" / dman["mvtec"]["file"], data2 / "btad" / d2man["btad"]["file"]
    checks = {str(mvtec_tar): MVTEC_TAR_SHA256, str(btad_zip): BTAD_ZIP_SHA256}
    if dman["mvtec"]["sha256"] != MVTEC_TAR_SHA256 or d2man["btad"]["sha256"] != BTAD_ZIP_SHA256:
        raise RuntimeError("an attached data manifest lists another archive than the pinned one")
    for path, pinned in checks.items():
        got = sha256_of(Path(path))
        if got != pinned:
            raise RuntimeError(f"{path}: SHA-256 {got} != {pinned}")
    zmaps = {}
    for ds in DATASETS:
        zmaps[ds] = single([p.parent for p in input_root.rglob("MAPS_MANIFEST.json") if outside_bundle(p)
                            and p.parent.as_posix().endswith(f"maps/released/{ds}")], f"AnomalyVFM maps for {ds}")
    return {"bundle": bundle, "bundle_commit": bman.get("repo_commit"), "mvtec_tar": mvtec_tar, "btad_zip": btad_zip,
            "zmaps": zmaps, "hash_checks": checks}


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


# ------------------------------------------------------------------ bootstrapped normality (R_boot)
def pseudo_folds(z_scores, q: float = BOOT_Q) -> tuple[np.ndarray, np.ndarray]:
    """Label-free split of one class's test photos by the zero-shot score.

    Input: (N,) zero-shot scores. Output: fold (N,) in {0, 1}, alternating along the zero-shot ranking (so both
    folds see similar photos), and pseudo (N,) bool, True for the ceil(q N) lowest-scored photos (taken as extra
    normal photos). Ties keep their file order (stable sort)."""
    order = np.argsort(np.asarray(z_scores, dtype=np.float64), kind="stable")
    fold = np.empty(len(order), dtype=int)
    fold[order] = np.arange(len(order)) % 2
    pseudo = np.zeros(len(order), dtype=bool)
    pseudo[order[:math.ceil(q * len(order))]] = True
    return fold, pseudo


def boot_patch_scores(ref_feats, test_feats, fold: np.ndarray, pseudo: np.ndarray, device: str) -> np.ndarray:
    """(V, h, w, D) reference views + (N, h, w, D) test features -> (N, h, w) float32 patch scores.

    For each fold f: PCA (SubspaceAD's fit) on the reference views plus the pseudo-normal photos of fold f, then the
    squared residual of the photos of the other fold. So every photo is scored by a subspace that never saw it."""
    import torch

    n, h, w, d = test_feats.shape
    out = np.empty((n, h, w), dtype=np.float32)
    R = ref_feats.reshape(-1, d)
    for f in (0, 1):
        fit_idx = np.nonzero(pseudo & (fold == f))[0]
        score_idx = np.nonzero(fold != f)[0]
        if len(fit_idx) == 0:
            raise RuntimeError(f"fold {f} has no pseudo-normal photo (N = {n}, q = {BOOT_Q})")
        X = torch.cat([R, test_feats[torch.from_numpy(fit_idx)].reshape(-1, d)])
        mu, C = fit_pca(X.to(device))
        s = pca_residual(test_feats[torch.from_numpy(score_idx)].reshape(-1, d), mu, C, device)
        out[score_idx] = s.reshape(len(score_idx), h, w).numpy()
    return out


# ------------------------------------------------------------------ label-free fusion rules
def rank(x) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(np.asarray(x, dtype=np.float64))


def zstd(x) -> np.ndarray:
    """(x - mean) / sd over the given values (sd 0 -> unchanged scale)."""
    x = np.asarray(x, dtype=np.float64)
    s = x.std()
    return (x - x.mean()) / (s if s > 0 else 1.0)


def spearman(a, b) -> float:
    """Spearman correlation; 0 when undefined (a constant score)."""
    from scipy.stats import spearmanr

    r = spearmanr(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)).statistic
    return float(r) if np.isfinite(r) else 0.0


def pseudo_gate(zf, r, q: float = BOOT_Q) -> float:
    """max(0, 2 AUROC - 1) of r on pseudo-labels: the zero-shot score's top ceil(qN) photos = 1, bottom ceil(qN) = 0."""
    from sklearn.metrics import roc_auc_score

    zf, r = np.asarray(zf, dtype=np.float64), np.asarray(r, dtype=np.float64)
    order = np.argsort(zf, kind="stable")
    k = math.ceil(q * len(zf))
    if 2 * k > len(zf) or k == 0:
        return 0.0
    idx = np.concatenate([order[:k], order[-k:]])
    y = np.r_[np.zeros(k), np.ones(k)]
    return max(0.0, 2 * float(roc_auc_score(y, r[idx])) - 1)


def fusion_variants(zf, r_pca, r_boot) -> tuple[dict, dict]:
    """Every image-level score for one class and draw (label-free; the test photos are used unlabelled).

    zf: zero-shot log-odds; r_pca, r_boot: few-shot image scores. Returns ({variant: (N,) scores}, gates)."""
    g, gb, gp = max(0.0, spearman(zf, r_pca)), max(0.0, spearman(zf, r_boot)), pseudo_gate(zf, r_pca)
    variants = {"Z": np.asarray(zf, dtype=np.float64), "R_pca": np.asarray(r_pca, dtype=np.float64),
                "R_boot": np.asarray(r_boot, dtype=np.float64),
                "F3": rank(zf) + rank(r_pca), "G1": rank(zf) + g * rank(r_pca),
                "G2": zstd(zf) + g * zstd(r_pca), "G3": rank(zf) + gp * rank(r_pca),
                "B_F3": rank(zf) + rank(r_boot), "B_G1": rank(zf) + gb * rank(r_boot)}
    return variants, {"gate_spearman": g, "gate_spearman_boot": gb, "gate_pseudo": gp}


# ------------------------------------------------------------------ the run
@dataclass
class Config:
    out: Path
    roots: dict  # dataset -> folder with <cls>/{train/<good|ok>, test/<defect>}
    zmaps: dict  # dataset -> folder with AnomalyVFM <cls>.npz + MAPS_MANIFEST.json
    fm: object  # the shared evaluator module (fullmetrics.py)
    model_id: str = MODEL_ID
    revision: str | None = MODEL_REVISION
    res: int = RES
    layers: tuple = LAYERS
    aug_count: int = AUG_COUNT
    seeds: tuple = SEEDS
    pixel_seed: int = PIXEL_SEED
    boot_q: float = BOOT_Q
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
    out.mkdir(parents=True, exist_ok=True)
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
            zscores = np.asarray(z["scores"], dtype=np.float64)
            fold, pseudo = pseudo_folds(zscores, cfg.boot_q)
            train_dir = normal_train_dir(Path(cfg.roots[ds]), cls)
            for seed in cfg.seeds:
                ref_paths = pick_references(train_dir, seed)
                aug = 0 if cls in NO_AUG_CLASSES else cfg.aug_count
                views = make_views(ref_paths, aug, stable_seed(ds, cls, seed))
                ref_feats = extract(model, processor, views, cfg.res, cfg.layers, cfg.device, cfg.batch)
                img_r, maps_r = postprocess(patch_scores("pca", ref_feats, test_feats, cfg.device), cfg.res, fm)
                img_b, maps_b = postprocess(boot_patch_scores(ref_feats, test_feats, fold, pseudo, cfg.device),
                                            cfg.res, fm)
                refs.append({"dataset": ds, "class": cls, "seed": seed, "views": len(views),
                             "references": ";".join(p.name for p in ref_paths), "pseudo_normal": int(pseudo.sum()),
                             "pseudo_normal_true_anomalies": int((pseudo & (np.asarray(z["labels"]) == 1)).sum())})
                for i, (pid, y) in enumerate(zip(z["ids"], z["labels"])):
                    rows.append({"dataset": ds, "class": cls, "seed": seed, "id": str(pid), "label": int(y),
                                 "z": float(zscores[i]), "r_pca": float(img_r[i]), "r_boot": float(img_b[i]),
                                 "pseudo": int(pseudo[i]), "fold": int(fold[i])})
                if seed == cfg.pixel_seed:
                    zf_c, _ = zero_shot_feature(zscores)
                    pixel[(ds, cls)] = {"pca": maps_r, "boot": maps_b, "gate": max(0.0, spearman(zf_c, img_r)),
                                        "gate_boot": max(0.0, spearman(zf_c, img_b))}
                status.data["done"].append(f"{ds}/{cls}/s{seed}")
                status.save()
            if (ds, cls) in pixel:
                pixel[(ds, cls)]["z"] = torch.from_numpy(np.asarray(z["maps"]))
                pixel[(ds, cls)]["masks"] = torch.from_numpy(np.asarray(z["masks"]))
            del test_feats
            write_csv(out / "image_scores.csv", rows)
            write_csv(out / "references.csv", refs)
    status.phase("fusion and metrics")
    summary = analyse(rows, pixel, cfg, status)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    status.phase("done")
    return summary


def analyse(rows: list[dict], pixel: dict, cfg: Config, status: Status) -> dict:
    """Every variant per (dataset, class, draw) with the shared evaluator, the gates, the registered rule."""
    import pandas as pd

    fm, out = cfg.fm, Path(cfg.out)
    df = pd.DataFrame(rows)
    zf, zmode = zero_shot_feature(df["z"].to_numpy())
    df["zf"] = zf
    mrows, grows = [], []
    for (ds, cls, seed), g in df.groupby(["dataset", "class", "seed"]):
        variants, gates = fusion_variants(g["zf"].to_numpy(), g["r_pca"].to_numpy(), g["r_boot"].to_numpy())
        y = g["label"].to_numpy()
        for name, s in variants.items():
            m = fm.image_metrics(s, y)
            mrows.append({"dataset": ds, "class": cls, "seed": seed, "variant": name,
                          **{k: 100 * m[k] for k in ("I-AUROC", "I-AP", "I-F1max")}})
        grows.append({"dataset": ds, "class": cls, "seed": seed, **gates})
    mdf = pd.DataFrame(mrows)
    mdf.to_csv(out / "metrics_image.csv", index=False)
    pd.DataFrame(grows).to_csv(out / "gates.csv", index=False)
    summary: dict = {"zero_shot_feature": zmode, "datasets": {}}
    gains: dict = {v: {} for v in (PRIMARY, *SECONDARY)}
    for ds in sorted(mdf["dataset"].unique()):
        d = mdf[mdf["dataset"] == ds]
        per_seed = d.groupby(["variant", "seed"])["I-AUROC"].mean().unstack("seed")  # class mean per draw
        res = {v: {"mean": float(per_seed.loc[v].mean()),
                   "sd": float(per_seed.loc[v].std(ddof=1)) if per_seed.shape[1] > 1 else 0.0}
               for v in per_seed.index}
        base = max(res["Z"]["mean"], res["R_pca"]["mean"])
        summary["datasets"][ds] = {"I-AUROC": res, "better_single": base}
        for v, per_ds in gains.items():
            per_ds[ds] = res[v]["mean"] - base
    summary["kill_rule_G1"] = kill_rule(gains[PRIMARY])
    summary["secondary_gains"] = {v: gains[v] for v in SECONDARY}
    status.set("summary_image", summary)
    summary["pixel"] = pixel_metrics(pixel, cfg, status)
    return summary


def pixel_metrics(pixel: dict, cfg: Config, status: Status) -> dict:
    """Secondary, draw PIXEL_SEED: maps of Z, R_pca, R_boot and two label-free pixel fusions (standardised maps,
    the few-shot map weighted by the image-level gate of the same class)."""
    import pandas as pd

    def zstd_t(x):
        x = x.float()
        s = x.std()
        return (x - x.mean()) / (s if s > 0 else 1.0)

    fm, out = cfg.fm, Path(cfg.out)
    rows = []
    for (ds, cls), p in pixel.items():
        if "masks" not in p:
            continue
        variants = {"Z": p["z"].float(), "R_pca": p["pca"].float(), "R_boot": p["boot"].float(),
                    "PG": zstd_t(p["z"]) + p["gate"] * zstd_t(p["pca"]),
                    "PB": zstd_t(p["z"]) + p["gate_boot"] * zstd_t(p["boot"])}
        for name, maps in variants.items():
            m = fm.evaluate_class(pairs=[(maps, p["masks"])], device=cfg.device, aupro=True)
            rows.append({"dataset": ds, "class": cls, "seed": cfg.pixel_seed, "variant": name,
                         **{k: 100 * m[k] for k in ("P-AUROC", "P-AP", "P-F1max", "AUPRO@30", "AUPRO@5")}})
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics_pixel.csv", index=False)
    cols = ["P-AUROC", "P-AP", "P-F1max", "AUPRO@30", "AUPRO@5"]
    means = df.groupby(["dataset", "variant"])[cols].mean()
    result = {f"{ds}/{v}": {k: float(x) for k, x in row.items()} for (ds, v), row in means.iterrows()}
    status.set("summary_pixel", result)
    return result


# ------------------------------------------------------------------ Kaggle entry point
def main() -> None:
    import torch

    out = Path("/kaggle/working/t0b")
    out.mkdir(parents=True, exist_ok=True)
    work = Path("/kaggle/temp/t0bwork") if Path("/kaggle/temp").exists() else Path("/tmp/t0bwork")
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
        roots = {"mvtec_ad": prepare_mvtec(found["mvtec_tar"], work), "btad": prepare_btad(found["btad_zip"], work)}
        classes, seeds = None, SEEDS
        if MODE == "smoke":
            classes = {ds: [min(json.loads((found["zmaps"][ds] / "MAPS_MANIFEST.json").read_text())["classes"])]
                       for ds in DATASETS}
            seeds = (42,)
        info = {"versions": versions, "inputs": {k: str(v) for k, v in found.items() if k != "hash_checks"},
                "hash_checks": found["hash_checks"], "bundle_commit": found["bundle_commit"], "mode": MODE,
                "subspacead_commit": "ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7", "model": MODEL_ID,
                "revision": MODEL_REVISION, "boot_q": BOOT_Q,
                "deviations": "as T0 (fp16 + SDPA; per-class seeded references and rotations); kNN and null dropped"}
        summary = run(Config(out=out, roots=roots, zmaps=found["zmaps"], fm=fm, classes=classes, seeds=seeds,
                             info=info))
        print(json.dumps({"kill_rule": summary["kill_rule_G1"], "secondary": summary["secondary_gains"]},
                         indent=1, default=float))
    except Exception:
        (out / "ERROR.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
