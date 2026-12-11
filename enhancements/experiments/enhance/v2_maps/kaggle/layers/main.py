"""V2 · sharper AnomalyVFM maps: one change at a time, trained on Kaggle's 2×T4 and scored zero-shot on MPDD and VisA.

What and why (ENHANCE.md §7-§8, backlog TASK-58, registry EXP-V2-maps; rules fixed in ../README.md before any run):
AnomalyVFM leads zero-shot image AUROC but its maps are weak (team comparison: MVTec AD pixel AUROC 92.0 vs SubspaceAD
1-shot 97.4; BTAD AU-PRO 61.9). Its decoder reads only the last RADIO layer and is trained on coarse masks. Each
notebook trains AnomalyVFM's code config with exactly one FLAG:
- base:   no change (the control: this code, AnomalyVFM-Repro B2's recipe and seed);
- layers: the decoder input also receives RADIO blocks 6, 12 and 18 (LayerNorm + 1x1 conv each, zero at the start);
- edge:   a small CNN on the RGB photo (768 -> 96 px) is added to the decoder's last feature map (zero at the start);
- mask:   training masks refined by the pixel difference of each synthetic pair, only near the released coarse mask;
- dice:   a soft Dice term added to the mask loss.
Zero starts mean every flagged model begins as the baseline. Evaluation is AnomalyVFM's own: k = 0, 96 x 96 maps,
5 x 5 mean filter, the shared evaluator; the parity gate (released checkpoint through this pipeline vs P7) runs first.

One file, three roles (as V1): no arguments = the Kaggle orchestrator; `--role train` = one torch.distributed rank;
`--role eval` = parity gate or evaluation. The five Kaggle notebooks run copies of this file that differ only in the
FLAG line (make_flags.py writes them; a test checks it). Outputs in /kaggle/working/v2.
Licences: AnomalyVFM code and weights state no licence (research evaluation only, never redistributed); RADIO is
for non-commercial research; the synthetic data card declares MIT. Everything stays private.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tarfile
import time
import traceback
import zlib
from pathlib import Path

# ------------------------------------------------------------------ fixed before running (README, registry)
FLAG = "layers"  # one of FLAGS; the Kaggle copies change only this line
FLAGS = ("base", "layers", "edge", "mask", "dice")
MODE = "full"  # "smoke": parity gate, then every flag for 2 steps on both ranks and the first class per dataset; "full": one flag
STEPS = 200  # AnomalyVFM code config (train.py defaults, released README)
MICRO = 8
ACCUM = 4
SEED = 12
LR = 1e-4
WD = 1e-2
PEFT_RANK = 64
TAPS = (5, 11, 17)  # 'layers': 0-based RADIO-L blocks (layers 6, 12, 18 of 24)
EDGE_CH = (32, 64, 64)  # 'edge': three stride-2 convs, 768 -> 96 px
DICE_W = 1.0  # 'dice': weight of the soft Dice term
MASK_SIGMA = 1.5  # 'mask': Gaussian blur of the pair's pixel difference, in pixels at 1024
MASK_DILATE = 33  # 'mask': the refined mask may extend 16 px beyond the released one
MASK_KEEP = (0.1, 3.0)  # 'mask': keep the released mask if the refined area falls outside this share of it
DATASETS = ("mpdd", "visa")
PARITY_CLASS = ("visa", "candle")
PARITY_TOL = {"score_max_abs": 2e-3, "map_mean_abs": 2e-3, "map_max_abs": 5e-2}
KILL_GAIN, KILL_LOSS, IMG_GUARD = 1.0, 0.5, 0.5
SPEC = {"image_size": 768, "feat": 1024, "grid": 48, "map": 96, "mean_kernel": 5, "micro": MICRO, "accum": ACCUM,
        "steps": STEPS, "decoder_width": 512}
SMOKE_STEPS = 2

# ------------------------------------------------------------------ pins (SHA-256; as V1, read 2026-12-08)
BUNDLE_KIND = "anomalyvfm-repro-code-bundle"
BUNDLE_PINS = {
    "repo/src/anomalyvfm_repro/fullmetrics.py": "218e6b7c34bbf88f750e36fb3bdbdb9573638dbb8146eba8e48bcd535ca54c80",
    "repo/reference/spot-diff/prepare_data.py": "bb87854a2cb4713bb47970dec28ebd2e002b2e9e7c2e5b6ff91db700cac89e6f",
    "repo/src/anomalyvfm_repro/notebook.py": "e0632d34f6756c3d036d0e785623cdc0f98d9e981d5445fb19d2859a31455409",
    "repo/src/anomalyvfm_repro/assets.py": "7a49e86a565d5c9b4e1cc763d7c2c4ec7d00eb72ea737991314edd9fbded1fae",
    "repo/outputs/S5-replay-mac/code_config_samples.txt":
        "fcf08793761854805416b8b6865ba02c6d104d5162ad0ccac1e726de9c0f5bad",
}
VISA_TAR_SHA256 = "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362"
VISA_SPLIT_SHA256 = "a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995"
TWINS_KIND, TWIN_COUNT = "defectlens-v1-twins", 2846
SPOTDIFF_REL = "repo/reference/spot-diff/prepare_data.py"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
WORK = Path("/kaggle/working/v2")
TMP = Path("/kaggle/temp/v2") if Path("/kaggle/temp").exists() else Path("/tmp/v2")


# ------------------------------------------------------------------ reused unchanged from V1 (tests compare the source)
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stable_seed(*parts) -> int:
    """Deterministic 32-bit seed from any parts (Python's hash() is salted per process, crc32 is not)."""
    return zlib.crc32("|".join(map(str, parts)).encode())


def load_module(path: Path, name: str):
    """Import a file as a module, registered in sys.modules first (dataclasses need it)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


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


def pick_references(train_dir: Path, seed: int, k: int = 1) -> list[Path]:
    paths = image_files(train_dir)
    random.Random(seed).shuffle(paths)
    return paths[:k]


def single(paths: list, what: str):
    if len(paths) != 1:
        raise RuntimeError(f"expected exactly one {what}, found {paths}")
    return paths[0]


def rank_names(names: list[str], steps: int, micro: int, accum: int, rank: int, world: int) -> list[str]:
    """The training names rank `rank` of `world` processes, in order.

    Step s uses micro-batches a = 0..accum-1, micro-batch a holding names[(s*accum + a)*micro : +micro] (the replay
    order, as in AnomalyVFM-Repro's run B2). Rank r owns a in [r*accum/world, (r+1)*accum/world)."""
    if accum % world:
        raise ValueError(f"accumulation {accum} is not divisible by {world} ranks")
    if len(names) < steps * accum * micro:
        raise ValueError(f"{len(names)} names for {steps} steps of {accum} x {micro}")
    per = accum // world
    return [names[(s * accum + a) * micro + j] for s in range(steps)
            for a in range(rank * per, (rank + 1) * per) for j in range(micro)]


def good_photo_path(name: str, sample: set, synth: Path, twins: Path) -> Path:
    """The good photo of a training name: train/bad/X -> its clean twin train/ok/X; train/ok/Y -> itself.
    The twin lives in the 6,400-draw sample when it was drawn, otherwise in the fetched twins."""
    ok = name.replace("/bad/", "/ok/")
    return (synth if ok in sample else twins) / ok


def code_config_loss(mask_logit, conf, mask_gt, score, score_gt):
    """AnomalyVFM's training loss, code config (train.py lines 226-234): image focal loss + confidence-weighted
    (5 focal + L1 of the clipped sigmoid), C = 1 + exp(c), minus 0.1 log C. Returns (total, image, mask)."""
    from torchvision.ops import sigmoid_focal_loss

    l_img = sigmoid_focal_loss(score, score_gt, reduction="mean")
    inner = 5 * sigmoid_focal_loss(mask_logit, mask_gt, reduction="none") + (
        mask_logit.sigmoid().clip(0.1, 0.9) - mask_gt).abs()
    big_c = 1 + conf.exp()
    l_mask = (big_c * inner - 0.1 * big_c.log()).mean()
    return l_img + l_mask, l_img, l_mask


def allreduce_grads(params, dist) -> None:
    """Sum every parameter's gradient over all ranks (one flat buffer); a missing gradient counts as zero."""
    import torch

    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    flat = torch.cat([p.grad.reshape(-1) for p in params])
    dist.all_reduce(flat)
    offset = 0
    for p in params:
        n = p.numel()
        p.grad.copy_(flat[offset:offset + n].view_as(p))
        offset += n


def postprocess_maps(mask_logit, size: int, kernel: int):
    """AnomalyVFM test.py's map: sigmoid -> nearest resize to size -> kernel x kernel mean filter (zero padding)."""
    import torch
    from torch import nn

    m = torch.nn.functional.interpolate(mask_logit.float().sigmoid(), (size, size)).squeeze(1)
    return nn.AvgPool2d((kernel, kernel), 1, kernel // 2)(m)


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def parity_verdict(parity: list[dict]) -> tuple[bool, str]:
    """The gate: every class within PARITY_TOL of P7 (scores and 256 maps)."""
    for p in parity:
        for key, tol in PARITY_TOL.items():
            if not p[key] <= tol:
                return False, f"{p['dataset']}/{p['class']}: {key} {p[key]:.4g} > {tol}"
    return bool(parity), "ok" if parity else "no parity rows"


def check_bundle(bundle: Path) -> str:
    manifest = json.loads((bundle / "MANIFEST.json").read_text())
    for rel, want in BUNDLE_PINS.items():
        got = sha256_of(bundle / rel)
        if not (got == want == manifest["files"].get(rel)):
            raise RuntimeError(f"{rel}: SHA-256 {got} (manifest {manifest['files'].get(rel)}, pinned {want})")
    return manifest["repo_commit"]


# ------------------------------------------------------------------ V2 model pieces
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


def make_taps(dim: int, n: int):
    """'layers': per tapped block a LayerNorm and a 1x1 conv (zero start); their sum is added to the final tokens."""
    from torch import nn

    class Taps(nn.Module):
        def __init__(self):
            super().__init__()
            self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(n))
            self.projs = nn.ModuleList(nn.Conv2d(dim, dim, 1) for _ in range(n))
            for p in self.projs:
                nn.init.zeros_(p.weight)
                nn.init.zeros_(p.bias)

        def forward(self, feats, inters, grid: int):
            """feats (B, D, G, G) final tokens; inters: n tensors (B, G*G, D). Returns (B, D, G, G)."""
            out = feats
            for norm, proj, t in zip(self.norms, self.projs, inters):
                out = out + proj(norm(t).transpose(1, 2).reshape(t.shape[0], -1, grid, grid))
            return out

    return Taps()


def make_edge(out_ch: int, ch=EDGE_CH):
    """'edge': stride-2 convs on the RGB photo (768 -> 96 px) projected by a 1x1 conv (zero start) to out_ch."""
    from torch import nn

    class Edge(nn.Module):
        def __init__(self):
            super().__init__()
            layers, c_in = [], 3
            for c in ch:
                layers += [nn.Conv2d(c_in, c, 3, 2, 1), nn.GroupNorm(min(8, c), c), nn.ReLU()]
                c_in = c
            self.body = nn.Sequential(*layers)
            self.proj = nn.Conv2d(c_in, out_ch, 1)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)

        def forward(self, img):
            return self.proj(self.body(img))

    return Edge()


def decode(decoder, x, edge_feat=None):
    """AnomalyVFM's SimpleDecoder.forward (decoder.py) with one optional addition before its two final 1x1 convs."""
    x = decoder.bot(x)
    for b in decoder.blocks:
        x = b(x)
    if edge_feat is not None:
        x = x + edge_feat
    return decoder.final(x), decoder.final_conf(x)


def build_base(tree: Path, spec: dict):
    """AnomalyVFM exactly as train.py / test.py build it (code config): (model, decoder, predictor, img_transform)."""
    sys.path.insert(0, str(tree))
    from decoder import SimpleDecoder, SimplePredictor
    from models.model import BACKBONES, FeatureExtractor
    from peft_local.peft_func import PeftType

    model = FeatureExtractor(BACKBONES.RADIO, spec["image_size"]).model
    for p in model.parameters():
        p.requires_grad = False
    model.add_peft(PEFT_RANK, peft_type=PeftType.DORA)
    decoder = SimpleDecoder(spec["feat"], 1, 1)
    predictor = SimplePredictor(spec["feat"] * 3)
    return model, decoder, predictor, model.get_img_transform()


def build_extras(flag: str, spec: dict) -> dict:
    """The new modules of a flag, created after the baseline ones (their random start values stay the official ones)."""
    if flag not in FLAGS:
        raise ValueError(f"unknown flag {flag!r}")
    if flag == "layers":
        return {"taps": make_taps(spec["feat"], len(TAPS))}
    if flag == "edge":  # as many stride-2 convs as halve the photo down to the decoder's map (768 -> 96: three)
        levels = round(math.log2(spec["image_size"] / spec["map"]))
        if 2**levels * spec["map"] != spec["image_size"] or not 1 <= levels <= len(EDGE_CH):
            raise ValueError(f"edge branch: photo {spec['image_size']} px is not 2^k x map {spec['map']} px")
        return {"edge": make_edge(spec["decoder_width"], EDGE_CH[:levels])}
    return {}


def v2_forward(model, decoder, predictor, extras: dict, x, spec: dict, recorder=None):
    """One batch (B, 3, S, S) in [0, 1] -> mask logits (B, 1, M, M), confidence (B, 1, M, M), image logits (B,)."""
    summary, ftrs = model(x)
    g = spec["grid"]
    fq = ftrs.permute(0, 2, 1).reshape(x.shape[0], spec["feat"], g, g)
    if "taps" in extras:
        fq = extras["taps"](fq, recorder.take(), g)
    edge = extras["edge"](x) if "edge" in extras else None
    mask_logit, conf = decode(decoder, fq, edge)
    return mask_logit, conf, predictor(summary).squeeze(1)


# ------------------------------------------------------------------ 'mask' and 'dice'
def gaussian_blur(img, sigma: float):
    """(H, W) float tensor blurred by a separable Gaussian (radius 3 sigma, reflect padding)."""
    import torch

    r = max(1, round(3 * sigma))
    k = torch.exp(-(torch.arange(-r, r + 1, dtype=img.dtype) ** 2) / (2 * sigma * sigma))
    k = (k / k.sum()).to(img.device)
    x = torch.nn.functional.pad(img[None, None], (r, r, r, r), mode="reflect")
    x = torch.nn.functional.conv2d(x, k.view(1, 1, 1, -1))
    x = torch.nn.functional.conv2d(x, k.view(1, 1, -1, 1))
    return x[0, 0]


def otsu(values, bins: int = 256) -> float:
    """Otsu's threshold of a 1-D tensor: the cut maximising the between-class variance of a 256-bin histogram
    (middle of the plateau when several cuts tie, e.g. across an empty gap)."""
    import torch

    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return lo
    hist = torch.histc(values.float(), bins=bins, min=lo, max=hi).double()
    centers = torch.linspace(lo, hi, bins + 1, dtype=torch.float64)
    centers = (centers[:-1] + centers[1:]) / 2
    w0 = torch.cumsum(hist, 0)
    w1 = hist.sum() - w0
    m0 = torch.cumsum(hist * centers, 0) / w0.clamp(min=1e-12)
    m1 = ((hist * centers).sum() - torch.cumsum(hist * centers, 0)) / w1.clamp(min=1e-12)
    between = w0 * w1 * (m0 - m1) ** 2
    between[(w0 == 0) | (w1 == 0)] = -1
    # every cut inside an empty gap between the two groups scores the same: take the middle of that plateau
    best = torch.isclose(between, between.max(), rtol=1e-9, atol=0.0)
    return float(centers[best].mean())


def exact_mask(bad, ok, coarse):
    """'mask' flag: refine the released coarse mask with the pair's pixel difference, only near the coarse mask.

    bad, ok: (3, H, W) float tensors in [0, 1] (the defect photo and its clean twin); coarse: (H, W) bool.
    The generator repaints a whole rectangle, so raw pixel differences also mark repainted normal texture; hence the
    refined mask is (blurred difference > Otsu threshold inside the dilated coarse mask). Returns (H, W) bool and
    whether the released mask was kept (refined area outside MASK_KEEP times the coarse area)."""
    import torch

    d = gaussian_blur((bad - ok).abs().mean(0), MASK_SIGMA)
    pad = MASK_DILATE // 2
    region = torch.nn.functional.max_pool2d(coarse.float()[None, None], MASK_DILATE, 1, pad)[0, 0] > 0
    if not bool(region.any()):
        return coarse, True
    refined = (d > otsu(d[region])) & region
    a, c = float(refined.sum()), float(coarse.sum())
    if c == 0 or not (MASK_KEEP[0] * c <= a <= MASK_KEEP[1] * c):
        return coarse, True
    return refined, False


def soft_dice(prob, gt, eps: float = 1.0):
    """1 - (2 sum(p g) + eps) / (sum p + sum g + eps) over the whole micro-batch (normal photos have empty masks)."""
    return 1 - (2 * (prob * gt).sum() + eps) / (prob.sum() + gt.sum() + eps)


def make_v2_dataset(names: list[str], sample: set, synth: Path, twins: Path, img_transform, mask_size: int, flag: str):
    """Training samples read exactly as AnomalyVFM's aux_dataset.py (photo, mask -> Resize(mask_size) -> > 0.5, label);
    with the 'mask' flag the defect masks are refined first (exact_mask, the twin read from the sample or twins/)."""
    import torch
    import torchvision.transforms as T
    from PIL import Image

    mask_transform = T.Compose([T.Resize((mask_size, mask_size))])

    class V2Dataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(names)

        def __getitem__(self, i):
            name = names[i]
            is_anom = "/bad/" in name
            img = img_transform(Image.open(synth / name))
            kept = False
            if is_anom:
                mask = T.ToTensor()(Image.open(synth / name.replace("train", "ground_truth")).convert("L"))
                if flag == "mask":
                    bad = T.ToTensor()(Image.open(synth / name).convert("RGB"))
                    ok = T.ToTensor()(Image.open(good_photo_path(name, sample, synth, twins)).convert("RGB"))
                    refined, kept = exact_mask(bad, ok, mask[0] > 0.5)
                    mask = refined.float()[None]
            else:
                mask = torch.zeros((1, img.shape[-1], img.shape[-1]))
            mask = torch.where(mask_transform(mask) > 0.5, 1.0, 0.0)
            return {"image": img, "mask": mask, "is_anom": float(is_anom), "kept_released_mask": kept}

    return V2Dataset()


# ------------------------------------------------------------------ training worker
def trainable_state(model, decoder, predictor, extras: dict) -> dict:
    """Everything training changes: the backbone's trainable tensors (DoRA), decoder, predictor, the flag's modules."""
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {"model": {k: v.detach().cpu() for k, v in model.state_dict().items() if k in keep},
            "decoder": {k: v.cpu() for k, v in decoder.state_dict().items()},
            "predictor": {k: v.cpu() for k, v in predictor.state_dict().items()},
            "extras": {name: {k: v.cpu() for k, v in m.state_dict().items()} for name, m in extras.items()}}


def load_trainable(state: dict, model, decoder, predictor, extras: dict) -> None:
    want = {n for n, p in model.named_parameters() if p.requires_grad}
    if set(state["model"]) != want:
        raise RuntimeError("trainable backbone tensors differ from the saved state")
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if unexpected or set(missing) & want:
        raise RuntimeError(f"backbone load: unexpected {unexpected[:3]}, missing {sorted(set(missing) & want)[:3]}")
    decoder.load_state_dict(state["decoder"])
    predictor.load_state_dict(state["predictor"])
    if set(state["extras"]) != set(extras):
        raise RuntimeError(f"flag modules differ: saved {sorted(state['extras'])}, built {sorted(extras)}")
    for name, m in extras.items():
        m.load_state_dict(state["extras"][name])


def train_worker(args, builder=None) -> dict:
    """One rank of a V2 training run. builder (tests only) replaces build_base."""
    import torch
    import torch.distributed as dist

    spec = json.loads(args.spec) if isinstance(args.spec, str) else args.spec
    flag = args.flag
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

        torch_seed(SEED)
        model, decoder, predictor, img_transform = build_base(Path(args.tree), spec)
        extras = build_extras(flag, spec)
        from repro_train import (
            enable_grad_checkpointing,  # AnomalyVFM-Repro patch 0005 (timm, non-reentrant)
        )

        enable_grad_checkpointing(model)
    else:
        torch.manual_seed(SEED)
        model, decoder, predictor, img_transform = builder(spec)
        extras = build_extras(flag, spec)
    recorder = TapRecorder(model, TAPS) if "taps" in extras else None
    mods = [model, decoder, predictor, *extras.values()]
    for m in mods:
        m.to(device).train()
    optimizer = torch.optim.AdamW([{"params": m.parameters()} for m in mods], lr=LR, weight_decay=WD)
    params = [p for g in optimizer.param_groups for p in g["params"] if p.requires_grad]
    names = Path(args.samples).read_text().split()
    mine = rank_names(names, spec["steps"], spec["micro"], spec["accum"], rank, world)
    ds = make_v2_dataset(mine, set(names), Path(args.synth), Path(args.twins), img_transform, spec["map"], flag)
    loader = torch.utils.data.DataLoader(ds, batch_size=spec["micro"], shuffle=False, num_workers=args.workers)
    it = iter(loader)
    per = spec["accum"] // world
    log, kept, t_start = [], 0, time.time()
    for step in range(spec["steps"]):
        t0 = time.time()
        for _ in range(per):
            batch = next(it)
            kept += int(batch["kept_released_mask"].sum())
            x = batch["image"].to(device)
            mask_gt = batch["mask"].to(device)
            mask_logit, conf, score = v2_forward(model, decoder, predictor, extras, x, spec, recorder)
            loss, l_img, l_mask = code_config_loss(mask_logit, conf, mask_gt, score,
                                                   batch["is_anom"].float().to(device))
            if flag == "dice":
                loss = loss + DICE_W * soft_dice(mask_logit.sigmoid(), mask_gt)
            (loss / spec["accum"]).backward()  # the official loop divides by the 4 accumulation steps
        if world > 1:
            allreduce_grads(params, dist)
        optimizer.step()
        optimizer.zero_grad()
        loss_v, img_v, mask_v = loss.detach().item(), l_img.detach().item(), l_mask.detach().item()
        if not math.isfinite(loss_v):
            raise RuntimeError(f"step {step}: loss {loss_v} is not finite (registry stop rule)")
        row = {"step": step, "loss": loss_v, "l_img": img_v, "l_mask": mask_v, "seconds": round(time.time() - t0, 2),
               "kept_released_masks": kept}
        if cuda:
            row["peak_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
        log.append(row)
        if rank == 0 and (step % 10 == 0 or step == spec["steps"] - 1):
            print(json.dumps(row), flush=True)
            write_rows(out / "train_log.csv", log)
        if world > 1 and step % 25 == 0:  # every rank must hold the same parameters (identical steps)
            fp = torch.stack([p.detach().double().sum() for p in params]).sum().reshape(1)
            fps = [torch.zeros_like(fp) for _ in range(world)]
            dist.all_gather(fps, fp)
            if len({float(f) for f in fps}) != 1:
                raise RuntimeError(f"step {step}: ranks diverged ({[float(f) for f in fps]})")
    if rank == 0:
        torch.save(trainable_state(model, decoder, predictor, extras), out / "v2_trainable.pt")
        write_rows(out / "train_log.csv", log)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return {"flag": flag, "steps": spec["steps"], "seconds": round(time.time() - t_start, 1),
            "last": log[-1] if log else None}


# ------------------------------------------------------------------ evaluation worker
def eval_worker(args, builder=None) -> dict:
    """Parity gate (--weights *.safetensors, the released checkpoint, no flag) or a V2 model, k = 0, every class."""
    import numpy as np
    import torch
    from PIL import Image

    spec = json.loads(args.spec) if isinstance(args.spec, str) else args.spec
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fm = load_module(Path(args.fm), "fullmetrics_v2")
    released = str(args.weights).endswith(".safetensors")
    flag = "base" if released else args.flag
    model, decoder, predictor, img_transform = builder(spec) if builder else build_base(Path(args.tree), spec)
    extras = build_extras(flag, spec)
    if released:  # the released checkpoint, in AnomalyVFM-Repro patch 0007's layout
        from safetensors.torch import load_file

        parts = {"model": {}, "decoder": {}, "predictor": {}}
        for key, tensor in load_file(args.weights).items():
            head, _, rest = key.partition(".")
            parts[head][rest] = tensor
        model.load_state_dict(parts["model"])
        decoder.load_state_dict(parts["decoder"])
        predictor.load_state_dict(parts["predictor"])
    else:
        load_trainable(torch.load(args.weights, map_location="cpu"), model, decoder, predictor, extras)
    recorder = TapRecorder(model, TAPS) if "taps" in extras else None
    for m in (model, decoder, predictor, *extras.values()):
        m.to(device).eval()
    roots, zmaps, classes = json.loads(args.roots), json.loads(args.zmaps), json.loads(args.classes)
    img_rows, pix_rows, parity = [], [], []
    for ds, cls_list in classes.items():
        manifest = json.loads((Path(zmaps[ds]) / "MAPS_MANIFEST.json").read_text())
        for cls in cls_list:
            entry = manifest["classes"][cls]
            zpath = Path(zmaps[ds]) / entry["file"]
            if fm.sha256_of(zpath) != entry["sha256"]:
                raise RuntimeError(f"{zpath}: SHA-256 differs from MAPS_MANIFEST.json")
            z = fm.load_maps(zpath)
            paths = check_ids(Path(roots[ds]), cls, z["ids"], z["labels"])
            labels = np.asarray(z["labels"]).astype(int)
            scores, maps = [], []
            for i in range(0, len(paths), 8):
                x = torch.stack([img_transform(Image.open(p).convert("RGB")) for p in paths[i:i + 8]]).to(device)
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    mask_logit, _, logit = v2_forward(model, decoder, predictor, extras, x, spec, recorder)
                scores.extend(logit.float().sigmoid().cpu().tolist())
                maps.append(postprocess_maps(mask_logit, spec["map"], spec["mean_kernel"]).cpu())
            scores_np = np.asarray(scores)
            maps256 = fm.to_map_size(torch.cat(maps))
            im = fm.image_metrics(scores_np, labels)
            img_rows.append({"dataset": ds, "class": cls, "flag": flag,
                             **{m: 100 * im[m] for m in ("I-AUROC", "I-AP", "I-F1max")}})
            if released:
                d = (maps256.float() - torch.from_numpy(np.asarray(z["maps"])).float()).abs()
                parity.append({"dataset": ds, "class": cls,
                               "score_max_abs": float(np.abs(scores_np - np.asarray(z["scores"])).max()),
                               "map_mean_abs": float(d.mean()), "map_max_abs": float(d.max()),
                               "i_auroc_ours": 100 * im["I-AUROC"],
                               "i_auroc_p7": 100 * fm.image_metrics(np.asarray(z["scores"]), labels)["I-AUROC"]})
            else:
                pm = fm.evaluate_class(pairs=[(maps256.float(), torch.from_numpy(np.asarray(z["masks"])))],
                                       device=str(device), aupro=True)
                pix_rows.append({"dataset": ds, "class": cls, "flag": flag,
                                 **{m: 100 * pm[m] for m in ("P-AUROC", "P-AP", "P-F1max", "AUPRO@30", "AUPRO@5")}})
            write_rows(out / "metrics_image.csv", img_rows)
            write_rows(out / "metrics_pixel.csv", pix_rows)
            print(json.dumps({"done": f"{ds}/{cls}"}), flush=True)
    if parity:
        (out / "parity.json").write_text(json.dumps(parity, indent=1))
    return {"image_rows": len(img_rows), "pixel_rows": len(pix_rows), "parity": parity}


def dataset_means(img_csv: Path, pix_csv: Path) -> dict:
    """{dataset: {metric: class mean}} from a run's two CSVs (pixel CSV may be absent)."""
    out: dict = {}
    for path in (img_csv, pix_csv):
        if not Path(path).exists():
            continue
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k, v in r.items():
                if k in ("dataset", "class", "flag"):
                    continue
                out.setdefault(r["dataset"], {}).setdefault(k, []).append(float(v))
    return {ds: {k: sum(v) / len(v) for k, v in m.items()} for ds, m in out.items()}


def p7_means(fm, folder: Path, classes: list[str]) -> dict:
    """Image and pixel metrics of a P7 maps folder (released or code model), class means, same evaluator."""
    import numpy as np
    import torch

    man = json.loads((folder / "MAPS_MANIFEST.json").read_text())
    acc: dict = {}
    for cls in classes:
        z = fm.load_maps(folder / man["classes"][cls]["file"])
        im = fm.image_metrics(np.asarray(z["scores"]), np.asarray(z["labels"]))
        pm = fm.evaluate_class(pairs=[(torch.from_numpy(np.asarray(z["maps"])).float(),
                                       torch.from_numpy(np.asarray(z["masks"])))], device="cpu", aupro=True)
        for k, v in {**im, **pm}.items():
            if k in ("I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max", "AUPRO@30", "AUPRO@5"):
                acc.setdefault(k, []).append(100 * v)
    return {k: sum(v) / len(v) for k, v in acc.items()}


# ------------------------------------------------------------------ orchestrator (Kaggle)
def worker_main(argv) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=["train", "eval"], required=True)
    p.add_argument("--flag", default=FLAG, choices=FLAGS)
    p.add_argument("--tree")
    p.add_argument("--spec", default=json.dumps(SPEC))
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
    args = p.parse_args(argv)
    result = train_worker(args) if args.role == "train" else eval_worker(args)
    print(json.dumps({"result": result}, default=str), flush=True)


def orchestrate() -> None:  # pragma: no cover  (Kaggle only; its pieces are tested one by one)
    WORK.mkdir(parents=True, exist_ok=True)
    logs = WORK / "logs"
    inp = Path("/kaggle/input")
    status = {"ok": False, "phase": "start", "flag": FLAG, "mode": MODE,
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ")}
    t_start = time.time()

    def save(phase: str) -> None:
        status["phase"], status["elapsed_s"] = phase, round(time.time() - t_start)
        (WORK / "STATUS.json").write_text(json.dumps(status, indent=1, default=str))
        print(f"===== [{status['elapsed_s']:6d} s] {phase}", flush=True)

    try:
        if FLAG not in FLAGS:
            raise ValueError(f"unknown FLAG {FLAG!r}")
        save("bundle")
        bundle_in = single([p.parent for p in inp.rglob("MANIFEST.json")
                            if json.loads(p.read_text()).get("kind") == BUNDLE_KIND], "code bundle")
        status["bundle_commit"] = check_bundle(bundle_in)
        sys.path.insert(0, str(bundle_in / "repo" / "src"))
        from anomalyvfm_repro import assets, notebook

        TMP.mkdir(parents=True, exist_ok=True)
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
        Tw = notebook.find_output(TWINS_KIND, "TWINS_MANIFEST.json", inp, exclude=(bundle_in,))
        if json.loads((Tw / "TWINS_MANIFEST.json").read_text())["count"] != TWIN_COUNT:
            raise RuntimeError("the twins output does not hold the 2,846 twins")
        samples = B / "repo" / "outputs" / "S5-replay-mac" / "code_config_samples.txt"
        data = notebook.find_output("adaptclip-repro-data", "DATA_MANIFEST.json", inp, exclude=(bundle_in,))
        data2 = notebook.find_output("adaptclip-repro-data2", "DATA2_MANIFEST.json", inp, exclude=(bundle_in,))
        visa_tar, visa_split = data / "visa" / "VisA_20220922.tar", data / "visa" / "split_csv" / "1cls.csv"
        mpdd_tar = data2 / "mpdd" / "mpdd.tar"
        pins = {visa_tar: VISA_TAR_SHA256, visa_split: VISA_SPLIT_SHA256,
                mpdd_tar: json.loads((data2 / "DATA2_MANIFEST.json").read_text())["files"]["mpdd"]["sha256"]}
        for path, want in pins.items():
            if sha256_of(path) != want:
                raise RuntimeError(f"{path}: SHA-256 differs from {want}")

        def maps_dir(model: str, ds: str) -> str:
            return str(single([p.parent for p in inp.rglob("MAPS_MANIFEST.json") if not p.is_relative_to(bundle_in)
                               and p.parent.as_posix().endswith(f"maps/{model}/{ds}")], f"P7 {model} maps {ds}"))

        zmaps = {ds: maps_dir("released", ds) for ds in DATASETS}
        code_maps = {ds: maps_dir("code", ds) for ds in DATASETS}
        renv = dict(env, ANOMALYVFM_RADIO_DIR=str(B / "upstream" / "RADIO"), TORCH_HOME=str(W / "torch_home"),
                    PYTHONPATH=os.pathsep.join([str(tree), env.get("PYTHONPATH", "")]))
        save("data")
        roots = {"visa": str(prepare_visa(visa_tar, visa_split, B / SPOTDIFF_REL, TMP)),
                 "mpdd": str(prepare_mpdd(mpdd_tar, TMP))}
        me = TMP / "v2_main.py"
        me.write_bytes(Path(__file__).read_bytes())
        fm_path = B / "repo" / "src" / "anomalyvfm_repro" / "fullmetrics.py"
        smoke = MODE == "smoke"
        classes = {ds: sorted(json.loads((Path(zmaps[ds]) / "MAPS_MANIFEST.json").read_text())["classes"])
                   for ds in DATASETS}
        if smoke:
            classes = {ds: [c[0]] for ds, c in classes.items()}

        save("parity gate (released checkpoint, k = 0)")
        hf = assets.download(assets.BY_KEY["hf_radio"], TMP / "weights")
        status["released_weights"] = hf
        notebook.run([py, me, "--role", "eval", "--tree", tree, "--out", WORK / "parity", "--fm", fm_path,
                      "--weights", TMP / "weights" / assets.BY_KEY["hf_radio"].dest, "--roots", json.dumps(roots),
                      "--zmaps", json.dumps(zmaps), "--classes", json.dumps({PARITY_CLASS[0]: [PARITY_CLASS[1]]})],
                     logs / "parity.log", renv, cwd=tree)
        parity = json.loads((WORK / "parity" / "parity.json").read_text())
        ok, why = parity_verdict(parity)
        status["parity"] = {"ok": ok, "why": why, "rows": parity}
        if not ok:
            raise RuntimeError(f"parity gate failed: {why} (registry stop rule)")

        flags = FLAGS if smoke else (FLAG,)  # one smoke session tries every flag for SMOKE_STEPS steps
        spec = dict(SPEC, steps=SMOKE_STEPS if smoke else STEPS)
        fm = load_module(fm_path, "fullmetrics_orch")
        summary = {"mode": MODE, "flags": {}, "p7_code_B2": {}, "p7_released": {}}
        for flag in flags:
            out = WORK / flag if smoke else WORK
            out.mkdir(parents=True, exist_ok=True)
            save(f"train ({flag})")
            text = notebook.run([py, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2", me,
                                 "--role", "train", "--flag", flag, "--tree", tree, "--out", out,
                                 "--synth", S / "synth", "--twins", Tw / "twins", "--samples", samples,
                                 "--spec", json.dumps(spec)], logs / f"train_{flag}.log", renv, cwd=tree,
                                timeout=9.5 * 3600)
            results = [json.loads(line) for line in text.splitlines() if line.startswith('{"result"')]
            status.setdefault("train", {})[flag] = results[-1] if results else None
            save(f"evaluate ({flag}, k = 0)")
            notebook.run([py, me, "--role", "eval", "--flag", flag, "--tree", tree, "--out", out, "--fm", fm_path,
                          "--weights", out / "v2_trainable.pt", "--roots", json.dumps(roots),
                          "--zmaps", json.dumps(zmaps), "--classes", json.dumps(classes)],
                         logs / f"eval_{flag}.log", renv, cwd=tree)
            summary["flags"][flag] = dataset_means(out / "metrics_image.csv", out / "metrics_pixel.csv")
        save("summary")
        summary["p7_code_B2"] = {ds: p7_means(fm, Path(code_maps[ds]), classes[ds]) for ds in DATASETS}
        summary["p7_released"] = {ds: p7_means(fm, Path(zmaps[ds]), classes[ds]) for ds in DATASETS}
        (WORK / "summary.json").write_text(json.dumps(summary, indent=1))
        status["summary"] = summary
        status["ok"] = True
        save("done")
    except Exception as e:  # recorded in STATUS.json, then re-raised so Kaggle marks the run failed
        status["error"] = f"{type(e).__name__}: {e}"
        status["traceback"] = traceback.format_exc()
        save(status["phase"])
        raise


if __name__ == "__main__":
    if "--role" in sys.argv:
        worker_main(sys.argv[1:])
    else:
        orchestrate()
