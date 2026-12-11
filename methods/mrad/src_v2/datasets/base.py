"""Dataset descriptor, non-failing split comparison (MATCH_PAPER / DIFFERS_FROM_PAPER),
TEAM_SPLIT support, integrity validator, and normalized RGB PyTorch Dataset for MRAD v2.

Python 3.11-3.13 compatible syntax only.
"""

from __future__ import annotations

import abc
from collections import defaultdict
import csv
import dataclasses
import datetime
import json
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch.utils.data as data

from src_v2.env_utils import atomic_json_dump, sha256_file, sha256_json

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclasses.dataclass(frozen=True)
class DatasetDescriptorV2:
    name: str
    display_name: str
    benchmark_tier: str  # OFFICIAL_PAPER_MAIN | OFFICIAL_PAPER_APPENDIX_C6 | EXPLORATORY_TEAM_PDF | EXPLORATORY_OTHER
    aux_dataset: str     # "visa" for all targets except "visa" -> "mvtec"
    domain: str
    license: str
    categories: Tuple[str, ...]
    expected_test_counts: Optional[Tuple[int, int]]  # (normal, anomaly) or None if only total is known
    expected_test_total: Optional[int]
    has_image_labels: bool
    has_pixel_masks: bool
    kaggle_slug_status: str
    batch_profile: str   # "small" | "medium" | "large"
    protocol_notes: str
    leakage_notes: str


def disambiguate_meta_sample_ids(meta_info: Dict[str, Any]) -> int:
    """Deterministically disambiguate duplicate sample_id entries in-place before saving meta.json."""
    if not isinstance(meta_info, dict):
        return 0
    seen: set = set()
    renamed = 0
    for split_dict in meta_info.values():
        if not isinstance(split_dict, dict):
            continue
        for recs in split_dict.values():
            if not isinstance(recs, list):
                continue
            for r in recs:
                if not isinstance(r, dict) or "sample_id" not in r:
                    continue
                sid = str(r["sample_id"])
                if sid in seen:
                    anom_tag = f"y{r.get('anomaly')}" if "anomaly" in r else ""
                    tag = str(r.get("specie_name") or anom_tag).strip().replace(" ", "_")
                    ext = os.path.splitext(str(r.get("img_path", "")))[1].lstrip(".").lower()
                    suffix = "_".join(p for p in (tag, ext) if p) or "dup"
                    cand = f"{sid}_{suffix}"
                    k_idx = 2
                    while cand in seen:
                        cand = f"{sid}_{suffix}_{k_idx}"
                        k_idx += 1
                    r["sample_id"] = cand
                    renamed += 1
                seen.add(str(r["sample_id"]))
    return renamed


def compute_dataset_manifest_hash(dataset_name: str, meta_info: Dict[str, Any]) -> str:
    """Deterministic SHA-256 over dataset name and canonical sorted train/test records."""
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
                    "sample_id": str(x.get("sample_id", "")),
                }
                for x in meta_info[split][cls]
            ]
            split_obj[cls] = items
        canonical["splits"][split] = split_obj
    return sha256_json(canonical)


def _safe_link_or_copy_tree(src_root: str, dst_root: str) -> None:
    if os.path.abspath(src_root) == os.path.abspath(dst_root):
        return
    if os.path.exists(dst_root):
        shutil.rmtree(dst_root)
    os.makedirs(dst_root, exist_ok=True)
    for name in os.listdir(src_root):
        if name == "meta.json":
            continue
        src_p = os.path.join(src_root, name)
        dst_p = os.path.join(dst_root, name)
        try:
            os.symlink(src_p, dst_p, target_is_directory=os.path.isdir(src_p))
        except OSError:
            if os.path.isdir(src_p):
                shutil.copytree(src_p, dst_p)
            else:
                shutil.copy2(src_p, dst_p)


def apply_team_split_manifest(
    meta_info: Dict[str, Dict[str, List[Dict[str, Any]]]],
    work_root: str,
    team_split_path: str,
    dataset_name: str,
) -> Tuple[Dict[str, Dict[str, List[Dict[str, Any]]]], str]:
    """Filter or override `meta_info['test']` from a teammate split manifest and return (new_meta, sha256).

    Supported formats:
      1. JSON dict with 'test' mapping {cls_name: [records_or_rel_paths]} or list of dicts / strings
      2. CSV with 'img_path' (optional 'cls_name', 'anomaly', 'mask_path', 'split')
      3. Plain text file with one relative img_path per line
    """
    if not os.path.isfile(team_split_path):
        raise FileNotFoundError(f"[{dataset_name}] TEAM_SPLIT manifest not found: {team_split_path}")
    split_sha = sha256_file(team_split_path)
    ext = os.path.splitext(team_split_path)[1].lower()

    # Build lookup index from full discovered test + train items by normalized relative path
    existing_by_path: Dict[str, Dict[str, Any]] = {}
    for ph in ("test", "train"):
        for cls_name, recs in meta_info.get(ph, {}).items():
            for rec in recs:
                p_norm = str(rec["img_path"]).replace("\\", "/").lstrip("./")
                existing_by_path[p_norm] = dict(rec)

    new_test: Dict[str, List[Dict[str, Any]]] = {}

    def _add_record(rec_obj: Dict[str, Any]) -> None:
        cls_k = str(rec_obj["cls_name"])
        new_test.setdefault(cls_k, []).append(rec_obj)

    def _resolve_path_or_rec(
        img_rel: str,
        cls_opt: Optional[str] = None,
        anom_opt: Optional[int] = None,
        mask_opt: Optional[str] = None,
    ) -> Dict[str, Any]:
        p_norm = str(img_rel).replace("\\", "/").lstrip("./")
        if p_norm in existing_by_path:
            rec = dict(existing_by_path[p_norm])
            if cls_opt is not None:
                rec["cls_name"] = str(cls_opt)
            if anom_opt is not None:
                rec["anomaly"] = int(anom_opt)
            if mask_opt is not None:
                rec["mask_path"] = str(mask_opt).replace("\\", "/").lstrip("./")
            return rec
        abs_img = os.path.join(work_root, p_norm)
        if not os.path.isfile(abs_img):
            raise ValueError(f"[{dataset_name}] TEAM_SPLIT references missing image: {p_norm!r}")
        if anom_opt is None:
            raise ValueError(f"[{dataset_name}] TEAM_SPLIT unknown path {p_norm!r} requires explicit 'anomaly' label")
        cls_val = str(cls_opt or "default")
        m_val = str(mask_opt or "").replace("\\", "/").lstrip("./")
        return {
            "img_path": p_norm,
            "mask_path": m_val if int(anom_opt) == 1 else "",
            "cls_name": cls_val,
            "specie_name": "",
            "anomaly": int(anom_opt),
            "sample_id": f"{dataset_name}:team_split:{cls_val}:{os.path.splitext(os.path.basename(p_norm))[0]}",
            "has_mask": bool(m_val),
        }

    if ext == ".json":
        payload = json.load(open(team_split_path, "r", encoding="utf-8"))
        if isinstance(payload, dict) and "test" in payload:
            test_part = payload["test"]
            if isinstance(test_part, dict):
                for cls_k, entries in test_part.items():
                    for ent in entries:
                        if isinstance(ent, str):
                            _add_record(_resolve_path_or_rec(ent, cls_opt=cls_k))
                        else:
                            _add_record(
                                _resolve_path_or_rec(
                                    ent["img_path"],
                                    cls_opt=ent.get("cls_name", cls_k),
                                    anom_opt=ent.get("anomaly"),
                                    mask_opt=ent.get("mask_path"),
                                )
                            )
            elif isinstance(test_part, list):
                for ent in test_part:
                    if isinstance(ent, str):
                        _add_record(_resolve_path_or_rec(ent))
                    else:
                        _add_record(
                            _resolve_path_or_rec(
                                ent["img_path"],
                                cls_opt=ent.get("cls_name"),
                                anom_opt=ent.get("anomaly"),
                                mask_opt=ent.get("mask_path"),
                            )
                        )
        elif isinstance(payload, list):
            for ent in payload:
                if isinstance(ent, str):
                    _add_record(_resolve_path_or_rec(ent))
                else:
                    _add_record(
                        _resolve_path_or_rec(
                            ent["img_path"],
                            cls_opt=ent.get("cls_name"),
                            anom_opt=ent.get("anomaly"),
                            mask_opt=ent.get("mask_path"),
                        )
                    )
        else:
            raise ValueError(f"[{dataset_name}] Unsupported JSON structure in TEAM_SPLIT: {team_split_path}")
    elif ext == ".csv":
        with open(team_split_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sp = str(row.get("split", "test")).strip().lower()
                if sp not in ("", "test"):
                    continue
                ip = row.get("img_path") or row.get("image") or row.get("path")
                if not ip:
                    raise ValueError(f"[{dataset_name}] TEAM_SPLIT CSV row missing img_path: {row}")
                anom_raw = row.get("anomaly") or row.get("label")
                anom_v = int(anom_raw) if anom_raw not in (None, "") else None
                _add_record(
                    _resolve_path_or_rec(
                        ip,
                        cls_opt=row.get("cls_name") or row.get("category") or None,
                        anom_opt=anom_v,
                        mask_opt=row.get("mask_path") or row.get("mask") or None,
                    )
                )
    else:
        with open(team_split_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                _add_record(_resolve_path_or_rec(s))

    total_kept = sum(len(v) for v in new_test.values())
    if total_kept == 0:
        raise ValueError(f"[{dataset_name}] TEAM_SPLIT produced 0 test samples from {team_split_path}")

    out_meta = {
        "train": meta_info.get("train", {}),
        "test": new_test,
    }
    return out_meta, split_sha


def validate_dataset_integrity_v2(
    root: str,
    descriptor: DatasetDescriptorV2,
    meta_info: Dict[str, Dict[str, List[Dict[str, Any]]]],
    *,
    check_image_hashes: bool = False,
    verify_mask_binary_and_dims: bool = True,
    exclusions: Optional[List[Dict[str, str]]] = None,
    team_split_used: bool = False,
    team_split_sha256: Optional[str] = None,
    audit_output_path: Optional[str] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Validate genuine dataset integrity while treating paper count mismatches as NON-FATAL.

    Hard-fails (when strict=True) ONLY on genuine integrity errors:
      - Missing or unreadable image/mask files
      - Unpaired/missing anomalous mask on pixel-mask datasets
      - Image/mask dimension mismatch
      - Duplicate sample_id or duplicate img_path within test split
      - Invalid label outside {0, 1} or empty test split (0 images)
    """
    dataset_name = descriptor.name
    errors: List[str] = []
    warnings: List[str] = []
    split_stats: Dict[str, Any] = {}
    seen_test_paths: set = set()
    seen_test_ids: set = set()
    duplicate_paths: List[str] = []
    duplicate_ids: List[str] = []
    hash_to_records: Dict[str, List[str]] = defaultdict(list)
    missing_images: List[str] = []
    missing_masks: List[str] = []
    unreadable_files: List[str] = []
    dim_mismatches: List[str] = []
    empty_anomaly_masks: List[str] = []
    non_binary_masks_noted = 0

    for split in ("train", "test"):
        if split not in meta_info:
            errors.append(f"Missing split {split!r} in meta.json")
            continue
        cls_map = meta_info[split]
        split_normal = 0
        split_anom = 0
        per_cat: Dict[str, Dict[str, int]] = {}
        for cls, items in sorted(cls_map.items()):
            c_norm = 0
            c_anom = 0
            for idx_item, item in enumerate(items):
                rel_img = str(item.get("img_path", "")).replace("\\", "/")
                rel_mask = str(item.get("mask_path", "")).replace("\\", "/")
                sample_id = str(item.get("sample_id") or f"{dataset_name}:{split}:{cls}:{idx_item}")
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

                if split == "test":
                    if rel_img in seen_test_paths:
                        duplicate_paths.append(rel_img)
                    else:
                        seen_test_paths.add(rel_img)
                    if sample_id in seen_test_ids:
                        duplicate_ids.append(sample_id)
                    else:
                        seen_test_ids.add(sample_id)

                abs_img = rel_img if os.path.isabs(rel_img) else os.path.join(root, rel_img)
                if not os.path.isfile(abs_img):
                    missing_images.append(rel_img)
                    continue

                img_size: Optional[Tuple[int, int]] = None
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
                    hash_to_records[h].append(f"{split}:{rel_img}")

                if anom == 1 and descriptor.has_pixel_masks:
                    if not rel_mask:
                        missing_masks.append(rel_img)
                    else:
                        abs_mask = rel_mask if os.path.isabs(rel_mask) else os.path.join(root, rel_mask)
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

    test_stats = split_stats.get("test", {"normal": 0, "anomaly": 0, "total": 0})
    obs_norm = int(test_stats["normal"])
    obs_anom = int(test_stats["anomaly"])
    obs_total = int(test_stats["total"])
    if obs_total == 0:
        errors.append(f"Empty test split for {dataset_name}: 0 test images")

    if missing_images:
        errors.append(f"{len(missing_images)} missing image file(s), e.g. {missing_images[:3]}")
    if missing_masks:
        errors.append(f"{len(missing_masks)} missing anomaly mask file(s), e.g. {missing_masks[:3]}")
    if unreadable_files:
        errors.append(f"{len(unreadable_files)} unreadable file(s), e.g. {unreadable_files[:3]}")
    if duplicate_paths:
        errors.append(f"{len(duplicate_paths)} duplicate test path(s), e.g. {duplicate_paths[:3]}")
    if duplicate_ids:
        errors.append(f"{len(duplicate_ids)} duplicate test sample_id(s), e.g. {duplicate_ids[:3]}")
    if dim_mismatches:
        errors.append(f"{len(dim_mismatches)} image/mask dimension mismatch(es), e.g. {dim_mismatches[:3]}")
    if empty_anomaly_masks:
        warnings.append(f"{len(empty_anomaly_masks)} anomalous masks have 0 positive pixels: {empty_anomaly_masks[:5]}")
    if non_binary_masks_noted > 0:
        warnings.append(f"{non_binary_masks_noted} masks had grayscale values outside {{0,1,255}} (binarized via >0).")

    # Compare against paper expected counts WITHOUT raising a hard error!
    split_comparison_status = "MATCH_PAPER"
    if team_split_used:
        split_comparison_status = (
            f"DIFFERS_FROM_PAPER (TEAM_SPLIT active; got=(norm={obs_norm}, anom={obs_anom}, total={obs_total}))"
        )
    elif descriptor.expected_test_counts is not None:
        exp_n, exp_a = descriptor.expected_test_counts
        if (obs_norm, obs_anom) != (exp_n, exp_a):
            dn = obs_norm - exp_n
            da = obs_anom - exp_a
            dt = obs_total - (exp_n + exp_a)
            split_comparison_status = (
                f"DIFFERS_FROM_PAPER (Δ_norm={dn:+d}, Δ_anom={da:+d}, Δ_total={dt:+d}; "
                f"got=({obs_norm},{obs_anom}), paper=({exp_n},{exp_a}))"
            )
            warnings.append(f"{split_comparison_status} -> tagged 'team split, not paper-comparable'")
    elif descriptor.expected_test_total is not None:
        exp_t = int(descriptor.expected_test_total)
        if obs_total != exp_t:
            dt = obs_total - exp_t
            split_comparison_status = (
                f"DIFFERS_FROM_PAPER (Δ_total={dt:+d}; got={obs_total}, paper={exp_t})"
            )
            warnings.append(f"{split_comparison_status} -> tagged 'team split, not paper-comparable'")

    paper_comparable = (split_comparison_status == "MATCH_PAPER") and (
        descriptor.benchmark_tier in ("OFFICIAL_PAPER_MAIN", "OFFICIAL_PAPER_APPENDIX_C6")
    )
    if split_comparison_status != "MATCH_PAPER":
        comparability_note = "team split, not paper-comparable"
    elif descriptor.benchmark_tier == "EXPLORATORY_TEAM_PDF":
        comparability_note = "exploratory dataset (N/R in MRAD paper)"
    else:
        comparability_note = ""

    # Determine actual applicability based on observed test classes and pixel masks
    obs_has_image_labels = bool(obs_norm > 0 and obs_anom > 0)
    obs_has_pixel_masks = bool(descriptor.has_pixel_masks and obs_anom > 0)

    manifest_hash = compute_dataset_manifest_hash(dataset_name, meta_info)
    report: Dict[str, Any] = {
        "schema_version": "mrad_dataset_audit_v2",
        "audited_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "dataset": dataset_name,
        "display_name": descriptor.display_name,
        "benchmark_tier": descriptor.benchmark_tier,
        "aux_dataset": descriptor.aux_dataset,
        "kaggle_slug_status": descriptor.kaggle_slug_status,
        "root": os.path.abspath(root),
        "dataset_manifest_hash": manifest_hash,
        "status": "PASS" if not errors else "FAIL",
        "split_comparison_status": split_comparison_status,
        "paper_comparable": paper_comparable,
        "comparability_note": comparability_note,
        "team_split_used": bool(team_split_used),
        "team_split_sha256": team_split_sha256,
        "observed_has_image_labels": obs_has_image_labels,
        "observed_has_pixel_masks": obs_has_pixel_masks,
        "splits": split_stats,
        "integrity_checks": {
            "missing_images_count": len(missing_images),
            "missing_masks_count": len(missing_masks),
            "unreadable_files_count": len(unreadable_files),
            "duplicate_paths_count": len(duplicate_paths),
            "duplicate_ids_count": len(duplicate_ids),
            "dim_mismatches_count": len(dim_mismatches),
            "empty_anomaly_masks_count": len(empty_anomaly_masks),
            "non_binary_raw_masks_count": non_binary_masks_noted,
        },
        "exclusions": exclusions or [],
        "warnings": warnings,
        "errors": errors,
        "descriptor": dataclasses.asdict(descriptor),
    }

    if audit_output_path:
        atomic_json_dump(audit_output_path, report)

    if strict and errors:
        raise ValueError(f"Dataset integrity check FAILED for {dataset_name}: {errors}")
    return report


class BaseDatasetAdapterV2(abc.ABC):
    descriptor: DatasetDescriptorV2

    @abc.abstractmethod
    def matches_root(self, candidate_dir: str) -> bool:
        """Return True if candidate_dir matches this dataset's recognizable layout."""

    @abc.abstractmethod
    def build_meta(
        self, root: str, **kwargs: Any
    ) -> Tuple[Dict[str, Dict[str, List[Dict[str, Any]]]], List[Dict[str, str]]]:
        """Build MRAD-compatible meta.json dict {'train': {...}, 'test': {...}} and exclusions."""

    def prepare_and_audit(
        self,
        src_root: str,
        work_root: str,
        *,
        audit_output_path: Optional[str] = None,
        check_image_hashes: bool = False,
        verify_mask_binary_and_dims: bool = True,
        strict: bool = True,
        team_split_path: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if not os.path.isdir(src_root):
            raise FileNotFoundError(f"[{self.descriptor.name}] Source root does not exist: {src_root}")
        _safe_link_or_copy_tree(src_root, work_root)
        meta_info, exclusions = self.build_meta(work_root, **kwargs)
        disambiguate_meta_sample_ids(meta_info)
        team_split_sha: Optional[str] = None
        team_split_used = False
        if team_split_path:
            meta_info, team_split_sha = apply_team_split_manifest(
                meta_info, work_root, team_split_path, self.descriptor.name
            )
            disambiguate_meta_sample_ids(meta_info)
            team_split_used = True
        atomic_json_dump(os.path.join(work_root, "meta.json"), meta_info)
        return validate_dataset_integrity_v2(
            work_root,
            self.descriptor,
            meta_info,
            check_image_hashes=check_image_hashes,
            verify_mask_binary_and_dims=verify_mask_binary_and_dims and self.descriptor.has_pixel_masks,
            exclusions=exclusions,
            team_split_used=team_split_used,
            team_split_sha256=team_split_sha,
            audit_output_path=audit_output_path,
            strict=strict,
        )


class NormalizedAnomalyDatasetV2(data.Dataset):
    """Dataset-agnostic PyTorch Dataset yielding RGB images, (H, W) uint8 masks, and sample_id."""

    def __init__(
        self,
        root: str,
        dataset_name: str,
        *,
        mode: str = "test",
        transform: Any = None,
        target_transform: Any = None,
    ) -> None:
        self.root = os.path.abspath(root)
        self.dataset_name = dataset_name
        self.mode = mode
        self.transform = transform
        self.target_transform = target_transform

        meta_path = os.path.join(self.root, "meta.json")
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(f"meta.json not found under {self.root}")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta_all = json.load(f)
        if mode not in meta_all:
            raise KeyError(f"Split {mode!r} not found in {meta_path}; available: {list(meta_all.keys())}")
        split_map = meta_all[mode]

        self.obj_list: List[str] = list(split_map.keys())
        self.class_name_map_class_id: Dict[str, int] = {c: i for i, c in enumerate(self.obj_list)}
        self.data_all: List[Dict[str, Any]] = []
        for cls_name in self.obj_list:
            self.data_all.extend(split_map[cls_name])

    def __len__(self) -> int:
        return len(self.data_all)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        rec = self.data_all[index]
        rel_img = str(rec["img_path"])
        rel_mask = str(rec.get("mask_path", "") or "")
        cls_name = str(rec["cls_name"])
        anomaly = int(rec["anomaly"])
        sample_id = str(rec.get("sample_id") or f"{self.dataset_name}:{self.mode}:{cls_name}:{index:05d}")

        abs_img = rel_img if os.path.isabs(rel_img) else os.path.join(self.root, rel_img)
        with Image.open(abs_img) as raw_im:
            if raw_im.mode == "I;16":
                arr16 = np.asarray(raw_im, dtype=np.float32)
                hi = float(arr16.max())
                scaled = (arr16 / hi * 255.0) if hi > 0.0 else arr16
                img = Image.fromarray(scaled.astype(np.uint8)).convert("RGB")
            else:
                img = raw_im.convert("RGB")
        w, h = img.size

        if anomaly == 0 or not rel_mask:
            img_mask = Image.fromarray(np.zeros((h, w), dtype=np.uint8))
            has_mask = False
            abs_mask = ""
        else:
            abs_mask = rel_mask if os.path.isabs(rel_mask) else os.path.join(self.root, rel_mask)
            if os.path.isfile(abs_mask):
                with Image.open(abs_mask) as raw_mk:
                    mk_bin = (np.asarray(raw_mk.convert("L")) > 0).astype(np.uint8) * 255
                img_mask = Image.fromarray(mk_bin)
                has_mask = True
            else:
                img_mask = Image.fromarray(np.zeros((h, w), dtype=np.uint8))
                has_mask = False

        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            img_mask = self.target_transform(img_mask)

        return {
            "img": img,
            "img_mask": img_mask,
            "has_mask": has_mask,
            "cls_name": cls_name,
            "cls_id": self.class_name_map_class_id[cls_name],
            "anomaly": anomaly,
            "sample_id": sample_id,
            "img_path": abs_img,
            "mask_path": abs_mask,
            "dataset_name": self.dataset_name,
        }
