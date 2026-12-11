"""Phase 6 A1: compute the frozen CLIP image features of every training image once, then train from them.

What: `build` runs the frozen image encoder (as train.py loads it: ViT-L/14@336px, DPAM from layer 20, layers
6/12/18/24, 518 px) once over every image training can use (the dataset's test split = the queries, and its train
split = every possible reference), and stores the outputs in two float32 arrays on disk. `FeatureCache` is what
train.py (patch 0005, --feature_cache) reads instead of calling `model.encode_image` every step. `check` compares
cached features with live ones on the GPU before the cache is trusted.
Why: the encoder is frozen and run under no_grad, and the image transform has no randomness, so every epoch
recomputes identical features; this is most of the training time (KNOWLEDGE §4: 1.2-1.3 s per sample per epoch).
Layout of a cache folder: info.json (settings it was built with, checked on open), index.json (image path relative
to the dataset root -> row), global.npy [N, D] and patch.npy [N, layers, tokens, D] (numpy memory maps).
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from . import protocol

FORMAT = 1
DPAM_LAYER = 20  # train.py's value for ViT-L/14@336px
MODEL_NAME = "ViT-L/14@336px"
Encoder = Callable[[torch.Tensor], tuple[torch.Tensor, list[torch.Tensor]]]


def image_paths(meta: dict) -> list[str]:
    """Every image train.py can feed the encoder: test-split queries, then train-split references (meta.json order)."""
    paths = [item["img_path"] for split in ("test", "train") for items in meta[split].values() for item in items]
    if len(set(paths)) != len(paths):
        raise ValueError("meta.json lists an image twice; a cache row must belong to exactly one image")
    return paths


def load_image(root: str, rel_path: str, transform: Callable) -> torch.Tensor:
    """The query image path of upstream Dataset.__getitem__ (PIL, tiff fallback, grey -> RGB), then its transform.

    The reference path of __getitem__ is the same without the tiff fallback, so both give the same tensor whenever
    PIL can open the file (tests/test_feature_cache.py checks this against upstream Dataset).
    """
    import tifffile as tiff  # noqa: PLC0415  (upstream's dependency, only needed here)
    from PIL import Image, UnidentifiedImageError  # noqa: PLC0415

    try:
        img = Image.open(os.path.join(root, rel_path))
    except UnidentifiedImageError:
        img = Image.fromarray(tiff.imread(os.path.join(root, rel_path)))
    if img.mode == "L":
        img = Image.merge("RGB", (img.copy(), img.copy(), img.copy()))
    return transform(img)


def write(out: Path, paths: Sequence[str], batches, info: dict) -> None:
    """Store encoder outputs row by row; `batches` yields (global [B, D], [layers x [B, T, D]]) in `paths` order."""
    out.mkdir(parents=True, exist_ok=False)
    glob = patch = None
    row = 0
    for g, layers in batches:
        g = g.detach().float().cpu().numpy()
        p = torch.stack([x.detach().float().cpu() for x in layers], dim=1).numpy()  # B, layers, T, D
        if glob is None:  # shapes are known only after the first batch
            glob = np.lib.format.open_memmap(out / "global.npy", "w+", np.float32, (len(paths), *g.shape[1:]))
            patch = np.lib.format.open_memmap(out / "patch.npy", "w+", np.float32, (len(paths), *p.shape[1:]))
        glob[row:row + len(g)] = g
        patch[row:row + len(p)] = p
        row += len(g)
    if row != len(paths):
        raise RuntimeError(f"encoder produced {row} rows for {len(paths)} images")
    glob.flush()
    patch.flush()
    (out / "index.json").write_text(json.dumps({p: i for i, p in enumerate(paths)}))
    (out / "info.json").write_text(json.dumps(dict(info, format=FORMAT, images=len(paths),
                                                   global_shape=list(glob.shape), patch_shape=list(patch.shape)),
                                              indent=1))


def encode_batches(paths: Sequence[str], root: str, transform: Callable, encoder: Encoder, device: str,
                   batch_size: int):
    """Encoder outputs for `paths` in order, `batch_size` images at a time (train.py's batch size by default)."""
    for start in range(0, len(paths), batch_size):
        images = torch.stack([load_image(root, p, transform) for p in paths[start:start + batch_size]]).to(device)
        with torch.no_grad():
            yield encoder(images)


class FeatureCache:
    """Read side, used by train.py (patch 0005). Refuses a cache built with other settings: no silent mismatch."""

    def __init__(self, folder: str | Path, data_root: str, model_name: str, image_size: int,
                 features_list: Sequence[int], dpam_layer: int):
        folder = Path(folder)
        info = json.loads((folder / "info.json").read_text())
        expected = {"format": FORMAT, "model_name": model_name, "image_size": image_size,
                    "features_list": list(features_list), "dpam_layer": dpam_layer}
        wrong = {k: (info.get(k), v) for k, v in expected.items() if info.get(k) != v}
        if wrong:
            raise ValueError(f"feature cache {folder} was built with other settings (cache, run): {wrong}")
        self.data_root = data_root
        self.index = json.loads((folder / "index.json").read_text())
        self.glob = np.load(folder / "global.npy", mmap_mode="r")
        self.patch = np.load(folder / "patch.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.index)

    def rows(self, paths: Sequence[str]) -> list[int]:
        """Rows of `paths`, given relative to the dataset root (prompt_path) or joined with it (img_path)."""
        keys = [os.path.relpath(os.path.join(self.data_root, p), self.data_root) for p in paths]
        missing = [k for k in keys if k not in self.index]
        if missing:
            raise KeyError(f"{len(missing)} image(s) not in the feature cache, e.g. {missing[0]}")
        return [self.index[k] for k in keys]

    def get(self, paths: Sequence[str], device: str) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Same structure as model.encode_image: global [B, D] and a list of per-layer [B, T, D] float32 tensors."""
        rows = self.rows(paths)
        g = torch.from_numpy(np.ascontiguousarray(self.glob[rows])).to(device)
        p = torch.from_numpy(np.ascontiguousarray(self.patch[rows])).to(device)
        return g, [p[:, i].contiguous() for i in range(p.shape[1])]  # contiguous, like encode_image's


# ---- GPU side (Kaggle): needs the prepared upstream copy on sys.path ----------------------------------------
def load_encoder(upstream: Path, device: str) -> tuple[Encoder, Callable]:
    """The frozen encoder exactly as train.py sets it up, and the upstream image transform."""
    sys.path.insert(0, str(upstream))
    import adaptcliplib  # noqa: PLC0415
    from tools import get_transform, setup_seed  # noqa: PLC0415

    setup_seed(10)  # train.py calls it first; it also sets cudnn.deterministic (the encoder's first layer is a conv)
    model, _ = adaptcliplib.load(MODEL_NAME, device=device)
    model.visual.DAPM_replace(DPAM_layer=DPAM_LAYER)
    model.to(device).eval()
    preprocess, _ = get_transform(image_size=protocol.IMAGE_SIZE)

    def encoder(images: torch.Tensor):
        return model.encode_image(images, protocol.FEATURES_LIST, DPAM_layer=DPAM_LAYER)

    return encoder, preprocess


def settings_info() -> dict:
    """The settings FeatureCache checks against train.py's arguments."""
    return {"model_name": MODEL_NAME, "image_size": protocol.IMAGE_SIZE, "features_list": list(protocol.FEATURES_LIST),
            "dpam_layer": DPAM_LAYER}


def build(upstream: Path, data_root: Path, out: Path, device: str = "cuda") -> dict:
    """Encode every image of one dataset folder (with meta.json) into `out`; returns info.json's content."""
    meta = json.loads((data_root / "meta.json").read_text())
    paths = image_paths(meta)
    encoder, preprocess = load_encoder(upstream, device)
    start = time.time()
    write(out, paths, encode_batches(paths, str(data_root), preprocess, encoder, device, protocol.BATCH_SIZE),
          dict(settings_info(), data_root=str(data_root), batch_size=protocol.BATCH_SIZE))
    info = json.loads((out / "info.json").read_text())
    info["seconds"] = round(time.time() - start, 1)
    (out / "info.json").write_text(json.dumps(info, indent=1))
    return info


def compare(cached: tuple[torch.Tensor, list[torch.Tensor]], live: tuple[torch.Tensor, list[torch.Tensor]]) -> dict:
    """Largest absolute difference and the largest live magnitude, global and per layer."""
    diffs = [(cached[0] - live[0]).abs().max().item()] + [(c - x).abs().max().item() for c, x in zip(cached[1], live[1])]
    scale = max([live[0].abs().max().item()] + [x.abs().max().item() for x in live[1]])
    return {"max_abs_diff": max(diffs), "per_output": diffs, "max_abs_value": scale}


def check(upstream: Path, data_root: Path, folder: Path, n_batches: int = 2, device: str = "cuda") -> dict:
    """Re-encode a few batches live and compare with the cache: the first `n_batches` batches as built (same batch
    composition), and the same number shifted by 3 images (other batch-mates, as in training's shuffled batches)."""
    cache = FeatureCache(folder, str(data_root), **settings_info())
    encoder, preprocess = load_encoder(upstream, device)
    paths, b = list(cache.index), protocol.BATCH_SIZE
    chunks = [paths[i * b:(i + 1) * b] for i in range(n_batches)] + [paths[3 + i * b:3 + (i + 1) * b]
                                                                     for i in range(n_batches)]
    results = [compare(cache.get(c, device), next(encode_batches(c, str(data_root), preprocess, encoder, device, b)))
               for c in chunks]
    return {"aligned": results[:n_batches], "shifted": results[n_batches:],
            "max_abs_diff": max(r["max_abs_diff"] for r in results),
            "max_abs_value": max(r["max_abs_value"] for r in results)}


def main() -> None:
    """CLI: build --upstream U --data-root D/<dataset> --out C ; check --upstream U --data-root D/<dataset> --cache C"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("build", "check"):
        p = sub.add_parser(name)
        p.add_argument("--upstream", type=Path, required=True, help="prepared (patched) upstream copy")
        p.add_argument("--data-root", type=Path, required=True, help="one dataset folder holding meta.json")
        p.add_argument("--out" if name == "build" else "--cache", type=Path, required=True)
        p.add_argument("--report", type=Path, help="also write the result JSON here (logs may hold other output)")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no GPU: the feature cache is built and checked on Kaggle only (AGENTS.md §2)")
    if args.cmd == "build":
        result = build(args.upstream, args.data_root, args.out)
    else:
        result = check(args.upstream, args.data_root, args.cache)
    print(json.dumps(result, indent=1))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
