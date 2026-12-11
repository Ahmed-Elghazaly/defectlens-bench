"""V1 · AnomalyVFM good-photo path: train on Kaggle's 2×T4, then evaluate with 0, 1, 2 and 4 good photos.

What and why (ENHANCE.md §7, backlog TASK-57, registry EXP-V1-goodphoto; design fixed in ../README.md before any
run): AnomalyVFM, the best zero-shot detector, never looks at good photos of the product. V1 adds a compare block
between its RADIO encoder and its decoder. For every token of the test photo the block finds the most similar token
in the good photos and passes the difference to the decoder. The block's last layer starts at zero, so before
training V1 is exactly AnomalyVFM. It is trained with AnomalyVFM's own code-config recipe on its synthetic photos;
each defect photo gets its clean twin (augmented) as the good photo.

One file, three roles (Kaggle script notebooks are a single file):
- no arguments (Kaggle): the orchestrator. It builds the owner's AnomalyVFM-Repro environment (code bundle, locked
  Python 3.10 venv, patched AnomalyVFM tree, RADIO base weights), finds the inputs by their manifests, prepares
  VisA and MPDD exactly as T0 did, then runs the two workers below with the venv's Python.
- `--role train`: one rank of the training (torch.distributed, one rank per T4; each rank computes 2 of the 4
  micro-batches of a step, gradients are summed across ranks before every optimizer step).
- `--role eval`: the parity gate (released checkpoint through this pipeline vs the P7 maps) or the V1 evaluation.
Outputs in /kaggle/working/v1: STATUS.json, logs/, train_log.csv, v1_trainable.pt, metrics_image.csv,
metrics_pixel.csv, parity.json, summary.json.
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
MODE = "full"  # "smoke": parity gate, 2 training steps on both ranks, first class per dataset; "full": the run
STEPS = 200  # AnomalyVFM code config: 200 steps of 4 micro-batches of 8 (train.py defaults, released README)
MICRO = 8
ACCUM = 4
SEED = 12  # code-config seed (released train.py default; AnomalyVFM-Repro run B2-gpu2-v1-code)
LR = 1e-4
WD = 1e-2
PEFT_RANK = 64
REF_DROP = 0.3  # share of training samples without a good photo, so k = 0 keeps working
HIDDEN = 256  # compare block width
TOP_FRAC = 0.01  # image-score feature: mean of the top 1% of z
MAD_EPS = 1e-6
K_LIST = (0, 1, 2, 4)
DRAW_SEEDS = (42, 43, 44, 45, 46)  # T0's good-photo draws (same function, so k = 1 uses T0's photos)
PIXEL_SEED = 42
PIXEL_K = (0, 1, 4)
TEST_ROT90 = (0, 1, 2, 3)  # test-time views of each good photo: 0, 90, 180, 270 degrees
DATASETS = ("mpdd", "visa")
PARITY_CLASS = ("visa", "candle")
PARITY_TOL = {"score_max_abs": 2e-3, "map_mean_abs": 2e-3, "map_max_abs": 5e-2}
KILL_GAIN, KILL_LOSS, ZS_GUARD = 1.0, 0.5, 0.5
SPEC = {"image_size": 768, "feat": 1024, "grid": 48, "map": 96, "mean_kernel": 5, "micro": MICRO, "accum": ACCUM,
        "steps": STEPS, "hidden": HIDDEN}

# ------------------------------------------------------------------ pins (SHA-256; all read 2026-12-08)
BUNDLE_KIND = "anomalyvfm-repro-code-bundle"
BUNDLE_PINS = {  # files of the owner's code bundle this notebook relies on (bundle repo commit 80cc190)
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
SMOKE_STEPS = 2
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
WORK = Path("/kaggle/working/v1")
TMP = Path("/kaggle/temp/v1") if Path("/kaggle/temp").exists() else Path("/tmp/v1")


# ------------------------------------------------------------------ small helpers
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


# ------------------------------------------------------------------ data (copied from the frozen T0 code)
# extract_tar, visa_counts, prepare_visa, prepare_mpdd, image_files, check_ids and pick_references are copies of
# experiments/enhance/t0_fusion/main.py (tests/enhance/test_v1_train_eval.py checks they stay identical), so V1 is
# scored on the same images and the same good photos as T0.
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


# ------------------------------------------------------------------ training pairs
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


def ref_plan(name: str) -> tuple[bool, random.Random]:
    """Whether a training name gets a good photo, and the generator for its augmentation (both from its name)."""
    rng = random.Random(stable_seed("v1-ref", name))
    return rng.random() >= REF_DROP, rng


def augment_reference(img, rng: random.Random):
    """A plausible 'other good photo': rotation, crop, colour and blur drawn from rng (README "Training").

    Input: a PIL RGB image. Output: a PIL RGB image of the same size. Black corners after rotation, as in
    SubspaceAD's rotations."""
    import torchvision.transforms.functional as TF
    from PIL import ImageFilter
    from torchvision.transforms import InterpolationMode

    w, h = img.size
    angle = rng.uniform(0.0, 360.0) if rng.random() < 0.5 else rng.uniform(-10.0, 10.0)
    img = TF.rotate(img, angle, interpolation=InterpolationMode.BILINEAR, fill=0)
    area, box = w * h, (0, 0, h, w)
    for _ in range(10):  # torchvision RandomResizedCrop's sampling: scale 0.7-1.0, aspect ratio 3/4-4/3
        target = area * rng.uniform(0.7, 1.0)
        ratio = math.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3)))
        cw, ch = round(math.sqrt(target * ratio)), round(math.sqrt(target / ratio))
        if 0 < cw <= w and 0 < ch <= h:
            box = (rng.randint(0, h - ch), rng.randint(0, w - cw), ch, cw)
            break
    img = TF.resized_crop(img, *box, [h, w], interpolation=InterpolationMode.BILINEAR)
    img = TF.adjust_brightness(img, rng.uniform(0.7, 1.3))
    img = TF.adjust_contrast(img, rng.uniform(0.7, 1.3))
    img = TF.adjust_saturation(img, rng.uniform(0.7, 1.3))
    img = TF.adjust_hue(img, rng.uniform(-0.05, 0.05))
    sigma = rng.uniform(0.0, 1.5)
    return img.filter(ImageFilter.GaussianBlur(sigma)) if sigma > 0.1 else img


def make_pair_dataset(names: list[str], sample: set, synth: Path, twins: Path, img_transform, mask_size: int):
    """Torch dataset of training samples: query, mask, label, good photo and whether it has one.

    Query, mask and label are read exactly as AnomalyVFM's aux_dataset.py does (PIL open, the model's transform;
    mask: L-mode PNG -> tensor -> torchvision Resize to mask_size -> > 0.5; normal photo: zero mask)."""
    import torch
    import torchvision.transforms as T
    from PIL import Image

    mask_transform = T.Compose([T.Resize((mask_size, mask_size))])

    class PairDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(names)

        def __getitem__(self, i):
            name = names[i]
            path = synth / name
            is_anom = "/bad/" in name
            img = img_transform(Image.open(path))
            if is_anom:
                mask = T.ToTensor()(Image.open(synth / name.replace("train", "ground_truth")).convert("L"))
            else:
                mask = torch.zeros((1, img.shape[-1], img.shape[-1]))
            mask = torch.where(mask_transform(mask) > 0.5, 1.0, 0.0)
            has_ref, rng = ref_plan(name)
            if has_ref:
                ref_img = Image.open(good_photo_path(name, sample, synth, twins)).convert("RGB")
                ref = img_transform(augment_reference(ref_img, rng))
            else:
                ref = torch.zeros_like(img)
            return {"image": img, "mask": mask, "is_anom": float(is_anom), "ref": ref, "has_ref": has_ref,
                    "name": name}

    return PairDataset()


# ------------------------------------------------------------------ the compare block
def robust_z(s):
    """(B, N) distances -> (B, N) robust z-scores over each row: (s - median) / (1.4826 MAD + eps)."""
    med = s.median(dim=1, keepdim=True).values
    mad = (s - med).abs().median(dim=1, keepdim=True).values
    return (s - med) / (1.4826 * mad + MAD_EPS)


def nn_match(q, bank, chunk: int = 8192):
    """Nearest bank row for every query row by cosine similarity (both already L2-normalised).

    q: (N, D), bank: (M, D) -> distance 1 - cos (N,) in [0, 2], index (N,). Chunked over the bank."""
    import torch

    best = torch.full((q.shape[0],), -2.0, device=q.device, dtype=q.dtype)
    idx = torch.zeros(q.shape[0], dtype=torch.long, device=q.device)
    for j in range(0, bank.shape[0], chunk):
        sim = q @ bank[j:j + chunk].T
        m, a = sim.max(dim=1)
        better = m > best
        best = torch.where(better, m, best)
        idx = torch.where(better, a + j, idx)
    return 1.0 - best, idx


def topk_mean_t(z, frac: float = TOP_FRAC):
    """Mean of the largest ceil(frac * n) values of a 1-D tensor."""
    k = max(1, math.ceil(frac * z.numel()))
    return z.topk(k).values.mean()


def make_compare_block(dim: int, hidden: int):
    """The compare block (README "Model"): c = W2 GELU(W1 [q̂ - r̂*; z]) with W2 = 0, extra score = w [topk(z), max z]
    with w = 0, so it adds nothing before training."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    class CompareBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Conv2d(dim + 1, hidden, 1)
            self.act = nn.GELU()
            self.w2 = nn.Conv2d(hidden, dim, 1)
            nn.init.zeros_(self.w2.weight)  # zero start: the decoder input is the query tokens unchanged
            nn.init.zeros_(self.w2.bias)
            self.img = nn.Linear(2, 1, bias=False)
            nn.init.zeros_(self.img.weight)

        def forward(self, fq, banks):
            """fq: (B, D, G, G) query tokens; banks: B entries, each an (M, D) L2-normalised tensor or None.
            Returns c (B, D, G, G) to add to fq, extra image logit (B,), and the z maps (B, G, G) (zeros if no bank)."""
            b, d, g, _ = fq.shape
            c = torch.zeros_like(fq)
            extra = fq.new_zeros(b)
            zmaps = fq.new_zeros(b, g, g)
            for i, bank in enumerate(banks):
                if bank is None:
                    continue
                q = F.normalize(fq[i].flatten(1).T, dim=1)  # (G*G, D)
                s, j = nn_match(q, bank.to(q.dtype))
                z = robust_z(s[None])[0]
                feat = torch.cat([(q - bank[j].to(q.dtype)).T, z[None]], 0).reshape(1, d + 1, g, g)
                c[i] = self.w2(self.act(self.w1(feat)))[0]
                extra[i] = self.img(torch.stack([topk_mean_t(z), z.max()]))[0]
                zmaps[i] = z.reshape(g, g)
            return c, extra, zmaps

    return CompareBlock()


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


# ------------------------------------------------------------------ model construction
def build_anomalyvfm(tree: Path, spec: dict):
    """AnomalyVFM exactly as train.py / test.py build it (code config), then the compare block.

    Returns (model, decoder, predictor, compare, img_transform). The compare block is created last, so the random
    initial values of everything else are those of the official script with the same seed."""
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
    compare = make_compare_block(spec["feat"], spec["hidden"])
    return model, decoder, predictor, compare, model.get_img_transform()


def trainable_state(model, decoder, predictor, compare) -> dict:
    """Everything training changes: the backbone's trainable tensors (DoRA), decoder, predictor, compare block."""
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {"model": {k: v.detach().cpu() for k, v in model.state_dict().items() if k in keep},
            "decoder": {k: v.cpu() for k, v in decoder.state_dict().items()},
            "predictor": {k: v.cpu() for k, v in predictor.state_dict().items()},
            "compare": {k: v.cpu() for k, v in compare.state_dict().items()}}


def load_trainable(state: dict, model, decoder, predictor, compare) -> None:
    """Inverse of trainable_state; stops if a trainable backbone tensor is missing or an unknown one is given."""
    want = {n for n, p in model.named_parameters() if p.requires_grad}
    got = set(state["model"])
    if want != got:
        raise RuntimeError(f"trainable backbone tensors differ: missing {sorted(want - got)[:3]}, "
                           f"unexpected {sorted(got - want)[:3]}")
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if unexpected or set(missing) & want:
        raise RuntimeError(f"backbone load: unexpected {unexpected[:3]}, missing trainable {sorted(set(missing) & want)}")
    decoder.load_state_dict(state["decoder"])
    predictor.load_state_dict(state["predictor"])
    compare.load_state_dict(state["compare"])


# ------------------------------------------------------------------ training worker
def train_worker(args, builder=None) -> dict:
    """One rank of V1's training. builder (tests only) replaces build_anomalyvfm."""
    import torch
    import torch.distributed as dist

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

        torch_seed(SEED)
        model, decoder, predictor, compare, img_transform = build_anomalyvfm(Path(args.tree), spec)
        from repro_train import (
            enable_grad_checkpointing,  # AnomalyVFM-Repro patch 0005 (timm, non-reentrant)
        )

        enable_grad_checkpointing(model)
    else:
        torch.manual_seed(SEED)
        model, decoder, predictor, compare, img_transform = builder(spec)
    for m in (model, decoder, predictor, compare):
        m.to(device).train()
    groups = [model, decoder, predictor, compare]
    optimizer = torch.optim.AdamW([{"params": m.parameters()} for m in groups], lr=LR, weight_decay=WD)
    params = [p for g in optimizer.param_groups for p in g["params"] if p.requires_grad]

    names = Path(args.samples).read_text().split()
    sample = set(names)
    mine = rank_names(names, spec["steps"], spec["micro"], spec["accum"], rank, world)
    ds = make_pair_dataset(mine, sample, Path(args.synth), Path(args.twins), img_transform, spec["map"])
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
            banks = [None] * len(has)
            if has.any():  # good photos first, with no gradient and the encoder in eval mode (no random draws)
                model.eval()
                with torch.no_grad():
                    _, rf = model(batch["ref"][has].to(device))
                model.train()
                rf = torch.nn.functional.normalize(rf.float(), dim=-1)
                for j, i in enumerate(torch.nonzero(has).flatten().tolist()):
                    banks[i] = rf[j]
            x = batch["image"].to(device)
            summary, ftrs = model(x)
            g = spec["grid"]
            fq = ftrs.permute(0, 2, 1).reshape(x.shape[0], spec["feat"], g, g)
            c, extra, _ = compare(fq, banks)
            mask_logit, conf = decoder(fq + c)
            score = predictor(summary).squeeze(1) + extra
            loss, l_img, l_mask = code_config_loss(mask_logit, conf, batch["mask"].to(device), score,
                                                   batch["is_anom"].float().to(device))
            (loss / spec["accum"]).backward()  # the official loop divides by the 4 accumulation steps
        if world > 1:
            allreduce_grads(params, dist)
        optimizer.step()
        optimizer.zero_grad()
        loss_v, img_v, mask_v = loss.detach().item(), l_img.detach().item(), l_mask.detach().item()
        if not math.isfinite(loss_v):
            raise RuntimeError(f"step {step}: loss {loss_v} is not finite (registry stop rule)")
        row = {"step": step, "loss": loss_v, "l_img": img_v, "l_mask": mask_v,
               "seconds": round(time.time() - t0, 2),
               "w2_norm": float(compare.w2.weight.norm()), "img_w": compare.img.weight.detach().cpu().tolist()[0]}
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
        torch.save(trainable_state(model, decoder, predictor, compare), out / "v1_trainable.pt")
        write_rows(out / "train_log.csv", log)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return {"steps": spec["steps"], "seconds": round(time.time() - t_start, 1), "last": log[-1] if log else None}


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ evaluation worker
def encode(model, img_transform, paths_or_imgs, device, batch: int = 8, rot90: int = 0):
    """(summary (N, 3D), tokens (N, G*G, D)) for image paths or PIL images, fp16 autocast as AnomalyVFM test.py."""
    import torch
    from PIL import Image

    sums, toks = [], []
    for i in range(0, len(paths_or_imgs), batch):
        chunk = paths_or_imgs[i:i + batch]
        imgs = [Image.open(p).convert("RGB") if isinstance(p, (str, Path)) else p for p in chunk]
        x = torch.stack([img_transform(im) for im in imgs]).to(device)
        if rot90:
            x = torch.rot90(x, rot90, dims=(2, 3))
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            s, t = model(x)
        sums.append(s.float().cpu())
        toks.append(t.float().cpu())
    return torch.cat(sums), torch.cat(toks)


def eval_worker(args, builder=None) -> dict:
    """Parity gate (--weights *.safetensors: the released checkpoint, k = 0, one class) or V1's evaluation."""
    import numpy as np
    import torch

    spec = json.loads(args.spec) if isinstance(args.spec, str) else args.spec
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fm = load_module(Path(args.fm), "fullmetrics_v1")
    if builder is None:
        model, decoder, predictor, compare, img_transform = build_anomalyvfm(Path(args.tree), spec)
    else:
        model, decoder, predictor, compare, img_transform = builder(spec)
    if str(args.weights).endswith(".safetensors"):  # the released checkpoint (AnomalyVFM-Repro patch 0007 layout)
        from safetensors.torch import load_file

        parts = {"model": {}, "decoder": {}, "predictor": {}}
        for key, tensor in load_file(args.weights).items():
            head, _, rest = key.partition(".")
            parts[head][rest] = tensor
        model.load_state_dict(parts["model"])
        decoder.load_state_dict(parts["decoder"])
        predictor.load_state_dict(parts["predictor"])
        k_list = (0,)
    else:
        load_trainable(torch.load(args.weights, map_location="cpu"), model, decoder, predictor, compare)
        k_list = tuple(json.loads(args.k_list))
    for m in (model, decoder, predictor, compare):
        m.to(device).eval()
    roots, zmaps = json.loads(args.roots), json.loads(args.zmaps)
    classes = json.loads(args.classes)
    seeds = tuple(json.loads(args.seeds))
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
            summ, toks = encode(model, img_transform, paths, device)
            g = spec["grid"]
            train_dir = Path(roots[ds]) / cls / "train" / "good"
            settings = [(0, None)] + [(k, s) for k in k_list if k > 0 for s in seeds]
            bank_cache: dict = {}
            for k, seed in settings:
                bank = None
                if k > 0:
                    refs = pick_references(train_dir, seed, max(k for k in k_list))[:k]
                    views = []
                    for p in refs:
                        for r in TEST_ROT90:
                            key = (str(p), r)
                            if key not in bank_cache:
                                bank_cache[key] = torch.nn.functional.normalize(
                                    encode(model, img_transform, [p], device, rot90=r)[1][0], dim=-1)
                            views.append(bank_cache[key])
                    bank = torch.cat(views).to(device)
                scores, maps = [], []
                for i in range(len(paths)):
                    fq = toks[i].to(device).T.reshape(1, spec["feat"], g, g)
                    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16,
                                                         enabled=device.type == "cuda"):
                        c, extra, _ = compare(fq.float(), [bank])
                        mask_logit, _ = decoder(fq + c)
                        logit = predictor(summ[i:i + 1].to(device)).squeeze(1) + extra
                    scores.append(float(logit.float().sigmoid()))
                    maps.append(postprocess_maps(mask_logit, spec["map"], spec["mean_kernel"]).cpu())
                scores_np = np.asarray(scores)
                maps96 = torch.cat(maps)
                maps256 = fm.to_map_size(maps96)
                im = fm.image_metrics(scores_np, labels)
                img_rows.append({"dataset": ds, "class": cls, "k": k, "seed": seed if seed is not None else "",
                                 **{m: 100 * im[m] for m in ("I-AUROC", "I-AP", "I-F1max")}})
                if str(args.weights).endswith(".safetensors"):
                    ref_maps = torch.from_numpy(np.asarray(z["maps"])).float()
                    d = (maps256.float() - ref_maps).abs()
                    parity.append({"dataset": ds, "class": cls,
                                   "score_max_abs": float(np.abs(scores_np - np.asarray(z["scores"])).max()),
                                   "map_mean_abs": float(d.mean()), "map_max_abs": float(d.max()),
                                   "i_auroc_ours": 100 * im["I-AUROC"],
                                   "i_auroc_p7": 100 * fm.image_metrics(np.asarray(z["scores"]), labels)["I-AUROC"]})
                if k in PIXEL_K and (seed in (None, PIXEL_SEED)) and not str(args.weights).endswith(".safetensors"):
                    masks = torch.from_numpy(np.asarray(z["masks"]))
                    pm = fm.evaluate_class(pairs=[(maps256.float(), masks)], device=str(device), aupro=True)
                    pix_rows.append({"dataset": ds, "class": cls, "k": k, "seed": seed if seed is not None else "",
                                     **{m: 100 * pm[m] for m in ("P-AUROC", "P-AP", "P-F1max", "AUPRO@30",
                                                                 "AUPRO@5")}})
                write_rows(out / "metrics_image.csv", img_rows)
                write_rows(out / "metrics_pixel.csv", pix_rows)
            print(json.dumps({"done": f"{ds}/{cls}", "settings": len(settings)}), flush=True)
    if parity:
        (out / "parity.json").write_text(json.dumps(parity, indent=1))
    return {"image_rows": len(img_rows), "pixel_rows": len(pix_rows), "parity": parity}


def parity_verdict(parity: list[dict]) -> tuple[bool, str]:
    """The gate: every class within PARITY_TOL of P7 (scores and 256 maps)."""
    for p in parity:
        for key, tol in PARITY_TOL.items():
            if not p[key] <= tol:
                return False, f"{p['dataset']}/{p['class']}: {key} {p[key]:.4g} > {tol}"
    return bool(parity), "ok" if parity else "no parity rows"


def summarise(img_csv: Path, p7_means: dict) -> dict:
    """Dataset means (class mean of I-AUROC, then mean over draws) per k, and the registered decision rule.

    p7_means: {dataset: AnomalyVFM released I-AUROC dataset mean}. SubspaceAD (T0) enters later, on the Mac."""
    with open(img_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    by: dict = {}
    for r in rows:
        by.setdefault((r["dataset"], int(r["k"]), r["seed"]), []).append(float(r["I-AUROC"]))
    means: dict = {}
    for (ds, k, seed), vals in by.items():
        means.setdefault((ds, k), []).append(sum(vals) / len(vals))
    out = {f"{ds}/k{k}": sum(v) / len(v) for (ds, k), v in sorted(means.items())}
    guard = {ds: out.get(f"{ds}/k0", float("nan")) - p7_means[ds] for ds in p7_means}
    out["zero_shot_guard_pass"] = all(abs(v) <= ZS_GUARD for v in guard.values())
    out["zero_shot_delta"] = guard
    out["gain_k1_vs_anomalyvfm"] = {ds: out.get(f"{ds}/k1", float("nan")) - p7_means[ds] for ds in p7_means}
    return out


# ------------------------------------------------------------------ orchestrator (Kaggle)
def worker_main(argv) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=["train", "eval"], required=True)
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
    p.add_argument("--seeds", default=json.dumps(list(DRAW_SEEDS)))
    p.add_argument("--k-list", dest="k_list", default=json.dumps(list(K_LIST)))
    args = p.parse_args(argv)
    result = train_worker(args) if args.role == "train" else eval_worker(args)
    print(json.dumps({"result": result}, default=str), flush=True)


def check_bundle(bundle: Path) -> str:
    manifest = json.loads((bundle / "MANIFEST.json").read_text())
    for rel, want in BUNDLE_PINS.items():
        got = sha256_of(bundle / rel)
        if not (got == want == manifest["files"].get(rel)):
            raise RuntimeError(f"{rel}: SHA-256 {got} (manifest {manifest['files'].get(rel)}, pinned {want})")
    return manifest["repo_commit"]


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
        zmaps = {ds: str(single([p.parent for p in inp.rglob("MAPS_MANIFEST.json")
                                 if not p.is_relative_to(bundle_in)
                                 and p.parent.as_posix().endswith(f"maps/released/{ds}")], f"P7 maps {ds}"))
                 for ds in DATASETS}
        renv = dict(env, ANOMALYVFM_RADIO_DIR=str(B / "upstream" / "RADIO"), TORCH_HOME=str(W / "torch_home"),
                    PYTHONPATH=os.pathsep.join([str(tree), env.get("PYTHONPATH", "")]))
        save("data")
        roots = {"visa": str(prepare_visa(visa_tar, visa_split, B / SPOTDIFF_REL, TMP)),
                 "mpdd": str(prepare_mpdd(mpdd_tar, TMP))}
        me = TMP / "v1_main.py"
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
        pclasses = {PARITY_CLASS[0]: [PARITY_CLASS[1]]}
        notebook.run([py, me, "--role", "eval", "--tree", tree, "--out", WORK / "parity", "--fm", fm_path,
                      "--weights", TMP / "weights" / assets.BY_KEY["hf_radio"].dest, "--roots", json.dumps(roots),
                      "--zmaps", json.dumps(zmaps), "--classes", json.dumps(pclasses)],
                     logs / "parity.log", renv, cwd=tree)
        parity = json.loads((WORK / "parity" / "parity.json").read_text())
        ok, why = parity_verdict(parity)
        status["parity"] = {"ok": ok, "why": why, "rows": parity}
        if not ok:
            raise RuntimeError(f"parity gate failed: {why} (registry stop rule: V1 is not trained or evaluated)")

        save("train")
        spec = dict(SPEC, steps=SMOKE_STEPS if smoke else STEPS)
        train_cmd = [py, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2", me,
                     "--role", "train", "--tree", tree, "--out", WORK, "--synth", S / "synth", "--twins", Tw / "twins",
                     "--samples", samples, "--spec", json.dumps(spec)]
        text = notebook.run(train_cmd, logs / "train.log", renv, cwd=tree, timeout=9.5 * 3600)
        results = [json.loads(line) for line in text.splitlines() if line.startswith('{"result"')]
        status["train"] = results[-1] if results else None  # rank 0's summary (both ranks print one)
        save("evaluate V1")
        notebook.run([py, me, "--role", "eval", "--tree", tree, "--out", WORK, "--fm", fm_path,
                      "--weights", WORK / "v1_trainable.pt", "--roots", json.dumps(roots),
                      "--zmaps", json.dumps(zmaps), "--classes", json.dumps(classes)],
                     logs / "eval.log", renv, cwd=tree)
        save("summary")
        p7 = {}
        fm = load_module(fm_path, "fullmetrics_orch")
        import numpy as np

        for ds in DATASETS:
            man = json.loads((Path(zmaps[ds]) / "MAPS_MANIFEST.json").read_text())
            vals = []
            for cls in classes[ds]:
                zz = fm.load_maps(Path(zmaps[ds]) / man["classes"][cls]["file"])
                vals.append(100 * fm.image_metrics(np.asarray(zz["scores"]), np.asarray(zz["labels"]))["I-AUROC"])
            p7[ds] = sum(vals) / len(vals)
        summary = summarise(WORK / "metrics_image.csv", p7)
        summary["anomalyvfm_released"] = p7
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
