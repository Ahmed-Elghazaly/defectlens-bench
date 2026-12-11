"""Dataset metadata builders with filename-stem mask pairing and full integrity auditing."""

from __future__ import annotations

import datetime
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from src.env_utils import atomic_json_dump, sha256_file, sha256_json

MVTEC_CLS = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]
VISA_CLS = [
    "candle", "capsules", "cashew", "chewinggum", "fryum",
    "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
]
EXPECTED_TEST_COUNTS = {
    "mvtec": (467, 1258),
    "visa": (962, 1200),
}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _is_image_file(name: str) -> bool:
    return not name.startswith(".") and os.path.splitext(name)[1].lower() in IMAGE_EXTS


def _normalize_stem(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    low = stem.lower()
    for suf in ("_mask", "_gt", "_label", "-mask", "_seg"):
        if low.endswith(suf):
            return stem[: -len(suf)]
    return stem


def match_images_and_masks_by_stem(
    img_names: List[str],
    mask_names: List[str],
    context: str = "",
) -> Tuple[List[Tuple[str, str]], List[Dict[str, str]]]:
    """Pair anomalous images with their ground-truth masks strictly by filename stem.

    Never relies on blind sorted-index alignment alone. Raises ValueError if counts
    disagree or if any image cannot be uniquely matched to its mask by stem.
    """
    imgs = sorted(n for n in img_names if _is_image_file(n))
    masks = sorted(n for n in mask_names if _is_image_file(n))

    if len(imgs) != len(masks):
        raise ValueError(
            f"[{context}] Image/mask count mismatch: {len(imgs)} images vs {len(masks)} masks."
        )

    mask_by_stem: Dict[str, List[str]] = defaultdict(list)
    for m in masks:
        mask_by_stem[_normalize_stem(m)].append(m)

    pairs: List[Tuple[str, str]] = []
    exclusions: List[Dict[str, str]] = []
    used_masks = set()

    for img in imgs:
        stem = os.path.splitext(img)[0]
        cands = mask_by_stem.get(stem, [])
        if len(cands) != 1:
            raise ValueError(
                f"[{context}] Filename-stem pairing failed for image {img!r} (stem={stem!r}): "
                f"found {len(cands)} matching mask(s): {cands}"
            )
        m = cands[0]
        if m in used_masks:
            raise ValueError(f"[{context}] Duplicate mask assignment detected: {m!r}")
        used_masks.add(m)
        pairs.append((img, m))

    return pairs, exclusions


def build_mvtec_meta(root: str) -> Tuple[Dict[str, Dict[str, List[Dict[str, Any]]]], List[Dict[str, str]]]:
    """Build MVTec-AD meta.json with strict count + filename-stem mask verification."""
    if not os.path.isdir(root):
        raise FileNotFoundError(f"MVTec root does not exist: {root}")
    info: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"train": {}, "test": {}}
    exclusions: List[Dict[str, str]] = []

    for cls in MVTEC_CLS:
        cls_dir = os.path.join(root, cls)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f"Missing MVTec category directory: {cls_dir}")
        for phase in ("train", "test"):
            phase_dir = os.path.join(cls_dir, phase)
            if not os.path.isdir(phase_dir):
                raise FileNotFoundError(f"Missing MVTec phase directory: {phase_dir}")
            cls_info: List[Dict[str, Any]] = []
            species = sorted(
                s for s in os.listdir(phase_dir)
                if not s.startswith(".") and os.path.isdir(os.path.join(phase_dir, s))
            )
            for specie in species:
                abn = specie != "good"
                img_dir = os.path.join(phase_dir, specie)
                img_files = sorted(n for n in os.listdir(img_dir) if _is_image_file(n))
                if abn:
                    gt_dir = os.path.join(cls_dir, "ground_truth", specie)
                    if not os.path.isdir(gt_dir):
                        raise FileNotFoundError(f"Missing MVTec ground_truth folder: {gt_dir}")
                    mask_files = sorted(n for n in os.listdir(gt_dir) if _is_image_file(n))
                    pairs, excl = match_images_and_masks_by_stem(
                        img_files, mask_files, context=f"mvtec/{cls}/{phase}/{specie}"
                    )
                    exclusions.extend(excl)
                    for img_n, mask_n in pairs:
                        cls_info.append({
                            "img_path": f"{cls}/{phase}/{specie}/{img_n}",
                            "mask_path": f"{cls}/ground_truth/{specie}/{mask_n}",
                            "cls_name": cls,
                            "specie_name": specie,
                            "anomaly": 1,
                        })
                else:
                    for img_n in img_files:
                        cls_info.append({
                            "img_path": f"{cls}/{phase}/{specie}/{img_n}",
                            "mask_path": "",
                            "cls_name": cls,
                            "specie_name": specie,
                            "anomaly": 0,
                        })
            info[phase][cls] = cls_info
    return info, exclusions


def build_visa_meta(
    root: str,
    csv_path: str,
) -> Tuple[Dict[str, Dict[str, List[Dict[str, Any]]]], List[Dict[str, str]]]:
    """Build VisA meta.json from split_csv/1cls.csv with strict stem/path validation."""
    if not os.path.isdir(root):
        raise FileNotFoundError(f"VisA root does not exist: {root}")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"VisA split CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, header=0)
    cols = df.columns
    if len(cols) < 5:
        raise ValueError(f"Malformed VisA CSV {csv_path}: expected >=5 columns, got {list(cols)}")

    info: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"train": {}, "test": {}}
    exclusions: List[Dict[str, str]] = []

    for cls in VISA_CLS:
        for phase in ("train", "test"):
            sub = df[(df[cols[0]] == cls) & (df[cols[1]] == phase)]
            lst: List[Dict[str, Any]] = []
            for row_idx, r in sub.iterrows():
                label_str = str(r.iloc[2]).strip().lower()
                if label_str not in ("normal", "anomaly"):
                    exclusions.append({"row": str(row_idx), "reason": f"unknown label {label_str!r}"})
                    continue
                abn = label_str == "anomaly"
                img_rel = str(r.iloc[3]).strip().replace("\\", "/")
                mask_rel = str(r.iloc[4]).strip().replace("\\", "/") if abn and pd.notna(r.iloc[4]) else ""
                if abn:
                    if not mask_rel:
                        raise ValueError(f"VisA anomaly row {row_idx} ({img_rel}) missing mask path.")
                    if _normalize_stem(img_rel) != _normalize_stem(mask_rel):
                        raise ValueError(
                            f"VisA image/mask filename stem mismatch: {img_rel!r} vs {mask_rel!r}"
                        )
                lst.append({
                    "img_path": img_rel,
                    "mask_path": mask_rel if abn else "",
                    "cls_name": cls,
                    "specie_name": "",
                    "anomaly": 1 if abn else 0,
                })
            info[phase][cls] = lst
    return info, exclusions


def compute_dataset_manifest_hash(dataset_name: str, meta_info: Dict[str, Any]) -> str:
    """Compute deterministic SHA-256 over dataset name and canonical sorted sample entries."""
    canonical: Dict[str, Any] = {"dataset": dataset_name, "splits": {}}
    for split in sorted(meta_info.keys()):
        split_obj: Dict[str, Any] = {}
        for cls in sorted(meta_info[split].keys()):
            items = [
                {
                    "img_path": str(x["img_path"]).replace("\\", "/"),
                    "mask_path": str(x.get("mask_path", "")).replace("\\", "/"),
                    "anomaly": int(x["anomaly"]),
                    "cls_name": str(x["cls_name"]),
                }
                for x in meta_info[split][cls]
            ]
            split_obj[cls] = items
        canonical["splits"][split] = split_obj
    return sha256_json(canonical)


def validate_dataset_integrity(
    root: str,
    dataset_name: str,
    meta_info: Dict[str, Dict[str, List[Dict[str, Any]]]],
    *,
    expected_test_counts: Optional[Tuple[int, int]] = None,
    check_image_hashes: bool = True,
    verify_mask_binary_and_dims: bool = True,
    exclusions: Optional[List[Dict[str, str]]] = None,
    audit_output_path: Optional[str] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Comprehensive dataset integrity validator returning structured audit JSON + manifest hash."""
    errors: List[str] = []
    warnings: List[str] = []
    split_stats: Dict[str, Any] = {}
    seen_paths: Dict[str, str] = {}
    duplicate_paths: List[str] = []
    hash_to_records: Dict[str, List[str]] = defaultdict(list)
    missing_images: List[str] = []
    missing_masks: List[str] = []
    unreadable_files: List[str] = []
    dim_mismatches: List[str] = []
    empty_anomaly_masks: List[str] = []
    non_binary_masks_noted: int = 0
    empty_categories: List[str] = []

    for split in ("train", "test"):
        if split not in meta_info:
            errors.append(f"Missing split {split!r} in meta.json")
            continue
        cls_map = meta_info[split]
        split_normal = 0
        split_anom = 0
        per_cat: Dict[str, Dict[str, int]] = {}
        for cls, items in sorted(cls_map.items()):
            if len(items) == 0:
                empty_categories.append(f"{split}/{cls}")
            c_norm, c_anom = 0, 0
            for item in items:
                rel_img = str(item.get("img_path", "")).replace("\\", "/")
                rel_mask = str(item.get("mask_path", "")).replace("\\", "/")
                anom = int(item.get("anomaly", -1))
                if anom not in (0, 1):
                    errors.append(f"Malformed anomaly label {anom!r} for {rel_img}")
                    continue
                if anom == 0:
                    c_norm += 1
                    split_normal += 1
                else:
                    c_anom += 1
                    split_anom += 1

                key = f"{split}:{rel_img}"
                if rel_img in seen_paths:
                    duplicate_paths.append(f"{rel_img} (first in {seen_paths[rel_img]}, again in {split})")
                else:
                    seen_paths[rel_img] = split

                abs_img = os.path.join(root, rel_img)
                if not os.path.isfile(abs_img):
                    missing_images.append(rel_img)
                    continue

                img_size = None
                try:
                    with Image.open(abs_img) as im:
                        im.verify()
                    with Image.open(abs_img) as im:
                        img_size = im.size  # (W, H)
                except Exception as e:
                    unreadable_files.append(f"{rel_img}: {e!r}")
                    continue

                if check_image_hashes:
                    h = sha256_file(abs_img)
                    hash_to_records[h].append(key)

                if anom == 1:
                    if not rel_mask:
                        missing_masks.append(rel_img)
                    else:
                        abs_mask = os.path.join(root, rel_mask)
                        if not os.path.isfile(abs_mask):
                            missing_masks.append(f"{rel_img} -> {rel_mask}")
                        elif verify_mask_binary_and_dims:
                            try:
                                with Image.open(abs_mask) as mk:
                                    mk_size = mk.size
                                    arr = np.asarray(mk.convert("L"))
                                if img_size is not None and mk_size != img_size:
                                    dim_mismatches.append(f"{rel_img} {img_size} vs {rel_mask} {mk_size}")
                                if (arr > 0).sum() == 0:
                                    empty_anomaly_masks.append(rel_mask)
                                uniq = set(np.unique(arr).tolist())
                                if not uniq.issubset({0, 1, 255}):
                                    non_binary_masks_noted += 1
                            except Exception as e:
                                unreadable_files.append(f"{rel_mask}: {e!r}")
            per_cat[cls] = {"normal": c_norm, "anomaly": c_anom, "total": c_norm + c_anom}
        split_stats[split] = {
            "num_categories": len(cls_map),
            "normal": split_normal,
            "anomaly": split_anom,
            "total": split_normal + split_anom,
            "per_category": per_cat,
        }

    # Duplicate image hash analysis (especially train/test leakage!)
    dup_hashes_within = []
    dup_hashes_cross_split = []
    if check_image_hashes:
        for h, recs in hash_to_records.items():
            if len(recs) > 1:
                splits_present = {r.split(":", 1)[0] for r in recs}
                if len(splits_present) > 1:
                    dup_hashes_cross_split.append({"sha256": h[:16], "records": recs})
                else:
                    dup_hashes_within.append({"sha256": h[:16], "records": recs})

    if expected_test_counts is not None and "test" in split_stats:
        got = (split_stats["test"]["normal"], split_stats["test"]["anomaly"])
        if got != expected_test_counts:
            errors.append(
                f"Test normal/anomaly count mismatch for {dataset_name}: got {got}, expected {expected_test_counts}"
            )

    if missing_images:
        errors.append(f"{len(missing_images)} missing image file(s), e.g. {missing_images[:3]}")
    if missing_masks:
        errors.append(f"{len(missing_masks)} missing anomaly mask file(s), e.g. {missing_masks[:3]}")
    if unreadable_files:
        errors.append(f"{len(unreadable_files)} unreadable file(s), e.g. {unreadable_files[:3]}")
    if duplicate_paths:
        errors.append(f"{len(duplicate_paths)} duplicate path(s), e.g. {duplicate_paths[:3]}")
    if dim_mismatches:
        errors.append(f"{len(dim_mismatches)} image/mask dimension mismatch(es), e.g. {dim_mismatches[:3]}")
    if empty_categories:
        warnings.append(f"{len(empty_categories)} empty split/category entries: {empty_categories[:5]}")
    if empty_anomaly_masks:
        warnings.append(f"{len(empty_anomaly_masks)} anomalous masks have 0 positive pixels: {empty_anomaly_masks[:5]}")
    if non_binary_masks_noted > 0:
        warnings.append(
            f"{non_binary_masks_noted} masks had grayscale values outside {{0,1,255}} (binarized via >0 in Dataset)."
        )
    if dup_hashes_cross_split:
        warnings.append(
            f"{len(dup_hashes_cross_split)} byte-identical duplicate image hash(es) cross train/test splits!"
        )

    manifest_hash = compute_dataset_manifest_hash(dataset_name, meta_info)
    report = {
        "audited_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "dataset": dataset_name,
        "root": os.path.abspath(root),
        "dataset_manifest_hash": manifest_hash,
        "status": "PASS" if not errors else "FAIL",
        "splits": split_stats,
        "integrity_checks": {
            "missing_images_count": len(missing_images),
            "missing_masks_count": len(missing_masks),
            "unreadable_files_count": len(unreadable_files),
            "duplicate_paths_count": len(duplicate_paths),
            "dim_mismatches_count": len(dim_mismatches),
            "empty_anomaly_masks_count": len(empty_anomaly_masks),
            "non_binary_raw_masks_count": non_binary_masks_noted,
            "duplicate_hashes_within_split_count": len(dup_hashes_within),
            "duplicate_hashes_cross_split_count": len(dup_hashes_cross_split),
            "empty_categories": empty_categories,
        },
        "exclusions": exclusions or [],
        "warnings": warnings,
        "errors": errors,
        "sample_issues": {
            "missing_images": missing_images[:10],
            "missing_masks": missing_masks[:10],
            "unreadable_files": unreadable_files[:10],
            "dim_mismatches": dim_mismatches[:10],
            "duplicate_hashes_cross_split": dup_hashes_cross_split[:10],
        },
    }

    if audit_output_path:
        atomic_json_dump(audit_output_path, report)

    if strict and errors:
        raise ValueError(f"Dataset integrity check FAILED for {dataset_name}: {errors}")
    return report
