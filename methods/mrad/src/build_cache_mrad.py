"""Upgraded MRAD two-level memory-bank builder with strict validation and SHA-256 manifests."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from src.env_utils import (
    CLIP_SHA256,
    PINNED_COMMIT,
    atomic_json_dump,
    atomic_torch_save,
    make_worker_init_fn,
    setup_seed,
    sha256_file,
    torch_load_compat,
)
from src.param_audit import freeze_clip_backbone

PAPER_MEMORY_COUNTS = {
    "mvtec": (1725, 2976),
    "visa": (2162, 3093),
}


def validate_bank_tensors(
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    expected_dim: Optional[int] = None,
    bank_name: str = "bank",
) -> Dict[str, Any]:
    """Verify tensor shape, finite values, unit L2 norms, one-hot labels, and class balance."""
    if keys.ndim != 2 or values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"[{bank_name}] Unexpected shapes: keys={tuple(keys.shape)}, values={tuple(values.shape)}")
    if keys.shape[0] != values.shape[0] or keys.shape[0] == 0:
        raise ValueError(f"[{bank_name}] Entry count mismatch or empty: keys={keys.shape[0]}, values={values.shape[0]}")
    if expected_dim is not None and keys.shape[1] != expected_dim:
        raise ValueError(f"[{bank_name}] Feature dim mismatch: got {keys.shape[1]}, expected {expected_dim}")

    kf = keys.detach().cpu().float()
    vf = values.detach().cpu().float()
    if not torch.isfinite(kf).all() or not torch.isfinite(vf).all():
        raise ValueError(f"[{bank_name}] Contains NaN or Inf values.")

    norms = kf.norm(dim=-1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=1e-3):
        raise ValueError(
            f"[{bank_name}] Keys are not L2-normalized: norm range [{norms.min().item():.6f}, {norms.max().item():.6f}]"
        )

    row_sums = vf.sum(dim=-1)
    if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5):
        raise ValueError(f"[{bank_name}] Values rows do not sum to 1.0.")

    n_norm = int((vf[:, 0] > 0.5).sum().item())
    n_anom = int((vf[:, 1] > 0.5).sum().item())
    if n_norm == 0 or n_anom == 0:
        raise ValueError(f"[{bank_name}] Imbalanced/degenerate bank: normal={n_norm}, anomaly={n_anom}")

    return {
        "shape_keys": list(keys.shape),
        "shape_values": list(values.shape),
        "dtype_keys": str(keys.dtype),
        "dtype_values": str(values.dtype),
        "entries": int(keys.shape[0]),
        "normal_count": n_norm,
        "anomaly_count": n_anom,
        "row_l2_norm_min": round(float(norms.min().item()), 6),
        "row_l2_norm_max": round(float(norms.max().item()), 6),
        "nan_or_inf": False,
    }


def validate_existing_memory_banks(
    cache_dir: str,
    dataset: str,
    *,
    expected_dataset_manifest_hash: Optional[str] = None,
    expected_clip_sha: Optional[str] = None,
    expected_git_commit: Optional[str] = None,
    expected_image_size: Optional[int] = None,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Validate existing cache files + counts_<DATASET>.json checksums & metadata.

    Returns (is_valid, manifest_dict_or_none, reason_message).
    """
    f_img = os.path.join(cache_dir, f"cache_model_{dataset}.pt")
    f_pat = os.path.join(cache_dir, f"cache_patch_model_{dataset}.pt")
    f_cnt = os.path.join(cache_dir, f"counts_{dataset}.json")

    for p in (f_img, f_pat, f_cnt):
        if not os.path.isfile(p):
            return False, None, f"Missing required cache artifact: {os.path.basename(p)}"

    try:
        meta = json.load(open(f_cnt, "r", encoding="utf-8"))
    except Exception as e:
        return False, None, f"Unreadable {os.path.basename(f_cnt)}: {e!r}"

    if meta.get("schema_version") != "mrad_cache_v2":
        return False, None, f"Legacy or invalid cache manifest schema: {meta.get('schema_version')!r}"
    if meta.get("dataset") != dataset:
        return False, None, f"Dataset mismatch: manifest={meta.get('dataset')!r} vs expected={dataset!r}"
    if expected_dataset_manifest_hash and meta.get("dataset_manifest_hash") != expected_dataset_manifest_hash:
        return False, None, "dataset_manifest_hash mismatch"
    if expected_clip_sha and meta.get("clip_weights_sha256") != expected_clip_sha:
        return False, None, "clip_weights_sha256 mismatch"
    if expected_git_commit and meta.get("git_commit") != expected_git_commit:
        return False, None, "git_commit mismatch"
    if expected_image_size and int(meta.get("image_size", -1)) != int(expected_image_size):
        return False, None, "image_size mismatch"

    sha_img = sha256_file(f_img)
    sha_pat = sha256_file(f_pat)
    if sha_img != meta.get("image_bank", {}).get("sha256"):
        return False, None, "image bank SHA-256 checksum mismatch"
    if sha_pat != meta.get("patch_bank", {}).get("sha256"):
        return False, None, "patch bank SHA-256 checksum mismatch"

    # Quick tensor integrity verification on CPU
    try:
        d_img = torch_load_compat(f_img, map_location="cpu")
        d_pat = torch_load_compat(f_pat, map_location="cpu")
        validate_bank_tensors(d_img["keys"], d_img["values"], bank_name="image_bank")
        validate_bank_tensors(d_pat["keys"], d_pat["values"], bank_name="patch_bank")
    except Exception as e:
        return False, None, f"Tensor validation failed: {e!r}"

    return True, meta, "OK"


@torch.no_grad()
def build_memory_banks_from_loader(
    *,
    clip_model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    cache_dir: str,
    dataset: str,
    device: str,
    average_neighbor_fn,
    image_size: int = 518,
    batch_size: int = 8,
    seed: int = 111,
    features_list=(6, 12, 18, 24),
    dataset_manifest_hash: str = "unprovided",
    clip_weights_sha256: str = CLIP_SHA256,
    git_commit: str = PINNED_COMMIT,
) -> Dict[str, Any]:
    """Build image-level and patch-level memory banks in one clean, B=1-safe pass."""
    os.makedirs(cache_dir, exist_ok=True)
    freeze_clip_backbone(clip_model)
    clip_model.to(device)

    img_features_list = []
    img_labels_list = []
    pat_features_list = []
    pat_labels_list = []

    for items in dataloader:
        images = items["img"].to(device)
        labels = items["anomaly"].to(device).reshape(-1)
        gt = items["img_mask"].to(device)
        if gt.ndim == 4 and gt.shape[1] == 1:
            gt = gt.squeeze(1)
        elif gt.ndim == 2:
            gt = gt.unsqueeze(0)
        gt = (gt > 0.5).float()

        image_features, patch_features, _, _ = clip_model.encode_image(
            images, list(features_list), DPAM_layer=24
        )
        # Image-level bank: L2-normalized CLS features
        image_features_norm = image_features / image_features.norm(dim=-1, keepdim=True)
        img_features_list.append(image_features_norm.detach().cpu())
        img_labels_list.append(labels.detach().cpu())

        # Patch-level bank: last-layer V-V patch features + average_neighbor + bilinear mask downsampling
        pf = average_neighbor_fn(patch_features[3])
        side = int(pf.shape[1] ** 0.5)
        gt_resized = F.interpolate(
            gt.unsqueeze(1), size=(side, side), mode="bilinear", align_corners=False
        ).squeeze(1)

        for i in range(images.size(0)):
            patch = pf[i].view(side, side, -1)
            mask = gt_resized[i]
            pos_mask = mask == 1
            neg_mask = mask == 0

            if pos_mask.sum() > 0:
                pos_feat = patch[pos_mask].mean(dim=0, keepdim=True)
                pos_feat = pos_feat / pos_feat.norm(dim=-1, keepdim=True)
                pat_features_list.append(pos_feat.detach().cpu())
                pat_labels_list.append(torch.tensor([1], dtype=torch.int64))

            if neg_mask.sum() > 0:
                neg_feat = patch[neg_mask].mean(dim=0, keepdim=True)
                neg_feat = neg_feat / neg_feat.norm(dim=-1, keepdim=True)
                pat_features_list.append(neg_feat.detach().cpu())
                pat_labels_list.append(torch.tensor([0], dtype=torch.int64))

    cache_keys = torch.cat(img_features_list, dim=0)
    raw_img_labels = torch.cat(img_labels_list, dim=0).to(torch.int64)
    cache_values = F.one_hot(raw_img_labels, num_classes=2).float()

    cache_keys_patch = torch.cat(pat_features_list, dim=0)
    raw_pat_labels = torch.cat(pat_labels_list, dim=0).to(torch.int64)
    cache_values_patch = F.one_hot(raw_pat_labels, num_classes=2).float()

    img_stats = validate_bank_tensors(cache_keys, cache_values, bank_name="image_bank")
    pat_stats = validate_bank_tensors(cache_keys_patch, cache_values_patch, bank_name="patch_bank")

    f_img = os.path.join(cache_dir, f"cache_model_{dataset}.pt")
    f_pat = os.path.join(cache_dir, f"cache_patch_model_{dataset}.pt")
    f_cnt = os.path.join(cache_dir, f"counts_{dataset}.json")

    atomic_torch_save({"keys": cache_keys, "values": cache_values}, f_img)
    atomic_torch_save({"keys": cache_keys_patch, "values": cache_values_patch}, f_pat)

    img_stats["file"] = os.path.basename(f_img)
    img_stats["size_bytes"] = os.path.getsize(f_img)
    img_stats["sha256"] = sha256_file(f_img)

    pat_stats["file"] = os.path.basename(f_pat)
    pat_stats["size_bytes"] = os.path.getsize(f_pat)
    pat_stats["sha256"] = sha256_file(f_pat)

    manifest = {
        "schema_version": "mrad_cache_v2",
        "built_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "dataset": dataset,
        "dataset_manifest_hash": dataset_manifest_hash,
        "clip_weights_sha256": clip_weights_sha256,
        "git_commit": git_commit,
        "image_size": int(image_size),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "features_list": list(features_list),
        # Backward-compatible keys + full rich metadata
        "image": img_stats["shape_keys"],
        "patch": pat_stats["shape_keys"],
        "image_bank": img_stats,
        "patch_bank": pat_stats,
    }
    atomic_json_dump(f_cnt, manifest)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser("MRAD Memory Bank Builder")
    p.add_argument("--repo_dir", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--image_size", type=int, default=518)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=111)
    p.add_argument("--dataset_manifest_hash", default="unprovided")
    p.add_argument("--clip_weights_sha256", default=CLIP_SHA256)
    p.add_argument("--git_commit", default=PINNED_COMMIT)
    p.add_argument("--force_rebuild", action="store_true")
    args = p.parse_args()

    if not args.force_rebuild:
        ok, meta, reason = validate_existing_memory_banks(
            args.cache_dir,
            args.dataset,
            expected_dataset_manifest_hash=(
                args.dataset_manifest_hash if args.dataset_manifest_hash != "unprovided" else None
            ),
            expected_clip_sha=args.clip_weights_sha256,
            expected_git_commit=args.git_commit,
            expected_image_size=args.image_size,
        )
        if ok:
            print(f"[CACHE VALID] Reusing verified memory banks for {args.dataset}: "
                  f"image={meta['image']} patch={meta['patch']}")
            return
        print(f"[CACHE REBUILD] {reason}")

    sys.path.insert(0, os.path.abspath(args.repo_dir))
    import AnomalyCLIP_lib
    from models.mlp import average_neighbor
    from utils.dataset import Dataset
    from utils.transforms import get_transform

    setup_seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    params = {"Prompt_length": 12, "learnabel_text_embedding_depth": 9, "learnabel_text_embedding_length": 4}
    model, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=device, design_details=params)
    freeze_clip_backbone(model)
    model.to(device)
    model.visual.DAPM_replace(DPAM_layer=24)

    preprocess, target_transform = get_transform(args)
    ds = Dataset(root=args.data_path, transform=preprocess, target_transform=target_transform, dataset_name=args.dataset)
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
        worker_init_fn=make_worker_init_fn(args.seed) if args.num_workers > 0 else None,
    )

    manifest = build_memory_banks_from_loader(
        clip_model=model,
        dataloader=dl,
        cache_dir=args.cache_dir,
        dataset=args.dataset,
        device=device,
        average_neighbor_fn=average_neighbor,
        image_size=args.image_size,
        batch_size=args.batch_size,
        seed=args.seed,
        dataset_manifest_hash=args.dataset_manifest_hash,
        clip_weights_sha256=args.clip_weights_sha256,
        git_commit=args.git_commit,
    )
    print(
        f"[CACHE BUILT] {args.dataset} | image={manifest['image']} (norm={manifest['image_bank']['normal_count']}, "
        f"anom={manifest['image_bank']['anomaly_count']}) | patch={manifest['patch']} "
        f"(norm={manifest['patch_bank']['normal_count']}, anom={manifest['patch_bank']['anomaly_count']})"
    )


if __name__ == "__main__":
    main()
