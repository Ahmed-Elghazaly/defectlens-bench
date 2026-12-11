"""18 slug-agnostic dataset adapters for MRAD v2 (16 Paper Main + Appendix C.6 Liver CT + Exploratory TN3K).

Also emits SKIPPED_DATASETS.csv for any unattached or historically skipped datasets and provides
small-to-large batch profile schedules.

Python 3.11-3.13 compatible syntax only.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from src_v2.datasets.base import BaseDatasetAdapterV2, DatasetDescriptorV2, IMAGE_EXTS

MVTEC_CLS = (
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
)
VISA_CLS = (
    "candle", "capsules", "cashew", "chewinggum", "fryum",
    "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
)
MPDD_CLS = ("bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes")
BTAD_CLS = ("01", "02", "03")
DTD_CLS = (
    "Woven_001", "Woven_127", "Woven_104", "Stratified_154",
    "Blotchy_099", "Woven_068", "Woven_125", "Marbled_078",
    "Perforated_037", "Mesh_114", "Fibrous_183", "Matted_069",
)
KSDD2_CLS = ("electrical commutators",)
SDD_CLS = ("electrical commutators",)
DAGM_CLS = ("Class1", "Class2", "Class3", "Class4", "Class5", "Class6", "Class7", "Class8", "Class9", "Class10")

DATASET_WALK_PRUNE_DIRS = frozenset({
    "checkpoints", "checkpoints_v2", "results", "outputs", "cache", "cache_v2",
    ".git", "__pycache__", ".pytest_cache", "clip_ckpt", "MRAD", "logs", "logs_v2",
    "maps", "thesis_analysis", "thesis_outputs", "node_modules", "audit_phase0",
    "audit_phase1", "audit_phase1_v2", "work_data_v2",
})

DATASET_FUZZY_HINTS: Dict[str, Tuple[str, ...]] = {
    "headct": ("headct", "head_ct", "head-ct"),
    "endo": ("endo", "endotect"),
    "brainmri": ("brainmri", "brain_mri", "brain_tumor_dataset", "brain-mri"),
    "sdd": ("kolektorsdd", "sdd"),
    "isic": ("isic", "isbi2016", "isbi"),
    "cvc_colondb": ("colondb", "cvc-colondb", "cvc_colondb"),
    "mpdd": ("mpdd", "metal_part", "metal-part"),
    "cvc_clinicdb": ("clinicdb", "cvc-clinicdb", "cvc_clinicdb", "cvc300"),
    "tn3k": ("tn3k", "thyroid"),
    "btad": ("btad", "btech", "beantech", "btech_dataset"),
    "kvasir": ("kvasir",),
    "ksdd2": ("ksdd2", "kolektorsdd2"),
    "dtd_synthetic": ("dtd_synthetic", "dtd-synthetic", "dtd_synth", "dtd"),
    "liver_ct": ("liver_ct", "liver-ct", "liver_ad", "liver"),
    "mvtec": ("mvtec", "mvtec_ad", "mvtec-ad"),
    "visa": ("visa", "visual_anomaly", "visual-anomaly"),
    "br35h": ("br35h", "br35"),
    "dagm": ("dagm",),
}

_GT_FOLDER_CANDIDATES: Tuple[str, ...] = (
    "ground_truth", "GT", "gt", "groundtruth", "label", "labels", "mask", "masks",
)

# Small-to-large ordered batch profiles (ordered strictly by test_total ascending)
BATCH_PROFILE_ORDER: Dict[str, Tuple[str, ...]] = {
    "small": ("headct", "endo", "brainmri", "sdd", "isic", "cvc_colondb", "mpdd", "cvc_clinicdb", "tn3k"),
    "medium": ("btad", "kvasir", "ksdd2", "dtd_synthetic", "liver_ct"),
    "large": ("mvtec", "visa", "br35h", "dagm"),
    "all_small_to_large": (
        "headct", "endo", "brainmri", "sdd", "isic", "cvc_colondb", "mpdd", "cvc_clinicdb", "tn3k",
        "btad", "kvasir", "ksdd2", "dtd_synthetic", "liver_ct",
        "mvtec", "visa", "br35h", "dagm",
    ),
}

STATIC_SKIPPED_DATASETS_LEDGER: Dict[str, Dict[str, str]] = {
    "MVTec AD 2": {
        "decision": "SKIPPED",
        "reason": "~30 GB size and private test masks hidden on evaluation server (not zero-shot self-contained).",
    },
    "Real-IAD": {
        "decision": "SKIPPED",
        "reason": "Gated HF release (53-507 GB; 114,585 test views) exceeds Kaggle T4/session quota.",
    },
    "Real-IAD D3": {
        "decision": "SKIPPED",
        "reason": "Gated HF release + documented sample-count conflict (8,450 vs 10,874).",
    },
    "MVTec 3D-AD (RGB)": {
        "decision": "SKIPPED",
        "reason": "No standalone RGB archive (~13 GB multi-modal 3D point-cloud release outside 2D scope).",
    },
    "MIAD": {
        "decision": "SKIPPED",
        "reason": "35,000 test images exceed Kaggle session quota.",
    },
    "3CAD": {
        "decision": "SKIPPED",
        "reason": "Unresolved license + exact-duplicate leakage crossing upstream train/test splits.",
    },
    "WFDD": {
        "decision": "SKIPPED",
        "reason": "Severe upstream train/test contamination (146/444 test images SHA-256 identical to train).",
    },
    "CableInspect-AD": {
        "decision": "SKIPPED",
        "reason": "Position-aware CV split incompatible with standard ZSAD train/test protocol.",
    },
    "COVID-19 Radiography": {
        "decision": "NOT_IN_PAPER_OR_PDF",
        "reason": "Omitted from MRAD paper and Anomaly Detection Training Results.pdf.",
    },
    "MVTec LOCO AD": {
        "decision": "NOT_IN_PAPER_OR_PDF",
        "reason": "Logical/structural anomalies omitted from MRAD paper and Team PDF.",
    },
}


def _is_image_file(name: str) -> bool:
    return not name.startswith(".") and os.path.splitext(name)[1].lower() in IMAGE_EXTS


def _normalize_stem(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    low = stem.lower()
    for suf in ("_segmentation", "_mask", "_gt", "_label", "-mask", "_seg", "_anno"):
        if low.endswith(suf):
            return stem[: -len(suf)]
    return stem


def match_images_and_masks_by_stem(
    img_names: List[str],
    mask_names: List[str],
    context: str = "",
) -> Tuple[List[Tuple[str, str]], List[Dict[str, str]]]:
    """Pair anomalous images with ground-truth masks strictly by normalized filename stem."""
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
        norm_img_stem = _normalize_stem(img)
        cands = mask_by_stem.get(stem) or mask_by_stem.get(norm_img_stem) or []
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


def _match_by_stem_allow_unpaired(
    img_names: List[str],
    mask_names: List[str],
    context: str = "",
) -> Tuple[List[Tuple[str, str]], List[Dict[str, str]]]:
    """Strict stem pairing for unused KSDD2 train/ where mirror has stray unpaired images."""
    imgs = sorted(n for n in img_names if _is_image_file(n))
    masks = sorted(n for n in mask_names if _is_image_file(n))
    mask_by_stem: Dict[str, List[str]] = {}
    for m in masks:
        mask_by_stem.setdefault(_normalize_stem(m), []).append(m)

    pairs: List[Tuple[str, str]] = []
    exclusions: List[Dict[str, str]] = []
    used_masks = set()
    for img in imgs:
        stem = os.path.splitext(img)[0]
        cands = mask_by_stem.get(stem, [])
        if len(cands) == 1:
            m = cands[0]
            if m in used_masks:
                raise ValueError(f"[{context}] Duplicate mask assignment detected: {m!r}")
            used_masks.add(m)
            pairs.append((img, m))
        elif len(cands) == 0:
            exclusions.append({"context": context, "file": img, "reason": "unpaired_image_in_unused_train_split"})
        else:
            raise ValueError(f"[{context}] Ambiguous multiple masks for {img!r}: {cands}")

    for m in masks:
        if m not in used_masks:
            exclusions.append({"context": context, "file": m, "reason": "unpaired_mask_in_unused_train_split"})
    return pairs, exclusions


def _resolve_child_dir(parent: str, expected_name: str) -> Optional[str]:
    if not os.path.isdir(parent):
        return None
    exact = os.path.join(parent, expected_name)
    if os.path.isdir(exact):
        return expected_name
    low = expected_name.lower()
    try:
        for entry in sorted(os.listdir(parent)):
            if entry.lower() == low and os.path.isdir(os.path.join(parent, entry)):
                return entry
    except OSError:
        return None
    return None


def _resolve_gt_root(cls_dir: str) -> Optional[str]:
    for cand in _GT_FOLDER_CANDIDATES:
        found = _resolve_child_dir(cls_dir, cand)
        if found is not None:
            return found
    return None


def _build_mvtec_style_meta(
    root: str,
    categories: Tuple[str, ...],
    dataset_name: str,
    normal_folder_names: Sequence[str] = ("good",),
    *,
    category_dir_overrides: Optional[Dict[str, str]] = None,
    has_pixel_masks: bool = True,
) -> Tuple[Dict[str, Dict[str, List[Dict[str, Any]]]], List[Dict[str, str]]]:
    info: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"train": {}, "test": {}}
    exclusions: List[Dict[str, str]] = []
    normal_low = {n.lower() for n in normal_folder_names}

    for cls in categories:
        if category_dir_overrides and cls in category_dir_overrides:
            rel_cls = category_dir_overrides[cls]
            cls_dir = root if rel_cls in ("", ".") else os.path.join(root, rel_cls)
        else:
            actual_cls = _resolve_child_dir(root, cls)
            if actual_cls is None:
                raise FileNotFoundError(f"[{dataset_name}] Missing category directory: {os.path.join(root, cls)}")
            rel_cls = actual_cls
            cls_dir = os.path.join(root, actual_cls)

        rel_prefix = "" if rel_cls in ("", ".") else f"{rel_cls}/"
        gt_root_name = _resolve_gt_root(cls_dir) if has_pixel_masks else None

        for phase in ("train", "test"):
            actual_phase = _resolve_child_dir(cls_dir, phase)
            if actual_phase is None:
                info[phase][cls] = []
                continue
            phase_dir = os.path.join(cls_dir, actual_phase)
            cls_info: List[Dict[str, Any]] = []
            species = sorted(
                s for s in os.listdir(phase_dir)
                if not s.startswith(".") and os.path.isdir(os.path.join(phase_dir, s))
            )
            for specie in species:
                is_abn = specie.lower() not in normal_low
                img_dir = os.path.join(phase_dir, specie)
                img_files = sorted(n for n in os.listdir(img_dir) if _is_image_file(n))
                if is_abn and has_pixel_masks:
                    if gt_root_name is None:
                        raise FileNotFoundError(f"[{dataset_name}] Missing ground_truth/GT/label folder in: {cls_dir}")
                    gt_root_dir = os.path.join(cls_dir, gt_root_name)
                    actual_specie_gt = _resolve_child_dir(gt_root_dir, specie)
                    if actual_specie_gt is not None:
                        gt_dir = os.path.join(gt_root_dir, actual_specie_gt)
                        gt_rel_prefix = f"{rel_prefix}{gt_root_name}/{actual_specie_gt}/"
                    else:
                        direct_masks = sorted(n for n in os.listdir(gt_root_dir) if _is_image_file(n))
                        abn_species_cnt = len([s for s in species if s.lower() not in normal_low])
                        if direct_masks and abn_species_cnt == 1:
                            gt_dir = gt_root_dir
                            gt_rel_prefix = f"{rel_prefix}{gt_root_name}/"
                        else:
                            raise FileNotFoundError(
                                f"[{dataset_name}] Missing ground_truth subfolder {specie!r} under {gt_root_dir}"
                            )
                    mask_files = sorted(n for n in os.listdir(gt_dir) if _is_image_file(n))
                    pairs, excl = match_images_and_masks_by_stem(
                        img_files, mask_files, context=f"{dataset_name}/{cls}/{phase}/{specie}"
                    )
                    exclusions.extend(excl)
                    for img_n, mask_n in pairs:
                        stem_n = os.path.splitext(img_n)[0]
                        cls_info.append({
                            "img_path": f"{rel_prefix}{actual_phase}/{specie}/{img_n}",
                            "mask_path": f"{gt_rel_prefix}{mask_n}",
                            "cls_name": cls,
                            "specie_name": specie,
                            "anomaly": 1,
                            "sample_id": f"{dataset_name}:{phase}:{cls}:{specie}:{stem_n}",
                            "has_mask": True,
                        })
                elif is_abn:
                    for img_n in img_files:
                        stem_n = os.path.splitext(img_n)[0]
                        cls_info.append({
                            "img_path": f"{rel_prefix}{actual_phase}/{specie}/{img_n}",
                            "mask_path": "",
                            "cls_name": cls,
                            "specie_name": specie,
                            "anomaly": 1,
                            "sample_id": f"{dataset_name}:{phase}:{cls}:{specie}:{stem_n}",
                            "has_mask": False,
                        })
                else:
                    for img_n in img_files:
                        stem_n = os.path.splitext(img_n)[0]
                        cls_info.append({
                            "img_path": f"{rel_prefix}{actual_phase}/{specie}/{img_n}",
                            "mask_path": "",
                            "cls_name": cls,
                            "specie_name": specie,
                            "anomaly": 0,
                            "sample_id": f"{dataset_name}:{phase}:{cls}:{specie}:{stem_n}",
                            "has_mask": bool(has_pixel_masks),
                        })
            info[phase][cls] = cls_info
    return info, exclusions


def _build_pair_folders_pixel_only_meta(
    root: str,
    dataset_name: str,
    cls_name: str,
    img_subdir: str,
    mask_subdir: str,
) -> Tuple[Dict[str, Dict[str, List[Dict[str, Any]]]], List[Dict[str, str]]]:
    img_dir = os.path.join(root, img_subdir) if img_subdir else root
    mask_dir = os.path.join(root, mask_subdir)
    img_files = sorted(n for n in os.listdir(img_dir) if _is_image_file(n))
    mask_files = sorted(n for n in os.listdir(mask_dir) if _is_image_file(n))
    pairs, excl = match_images_and_masks_by_stem(img_files, mask_files, context=f"{dataset_name}/test")
    img_pre = f"{img_subdir}/" if img_subdir else ""
    mask_pre = f"{mask_subdir}/"
    test_recs: List[Dict[str, Any]] = []
    for img_n, mask_n in pairs:
        stem_n = os.path.splitext(img_n)[0]
        test_recs.append({
            "img_path": f"{img_pre}{img_n}",
            "mask_path": f"{mask_pre}{mask_n}",
            "cls_name": cls_name,
            "specie_name": "",
            "anomaly": 1,
            "sample_id": f"{dataset_name}:test:{cls_name}:{stem_n}",
            "has_mask": True,
        })
    return {"train": {cls_name: []}, "test": {cls_name: test_recs}}, excl


def _build_binary_folder_image_only_meta(
    root: str,
    dataset_name: str,
    cls_name: str,
    base_rel: str,
    normal_folders: Sequence[str],
    anomaly_folders: Sequence[str],
    ignored_folders: Sequence[str] = (),
) -> Tuple[Dict[str, Dict[str, List[Dict[str, Any]]]], List[Dict[str, str]]]:
    scan_dir = os.path.join(root, base_rel) if base_rel else root
    prefix = f"{base_rel}/" if base_rel else ""
    norm_low = {s.lower() for s in normal_folders}
    anom_low = {s.lower() for s in anomaly_folders}
    ign_low = {s.lower() for s in ignored_folders}
    test_recs: List[Dict[str, Any]] = []
    exclusions: List[Dict[str, str]] = []

    for entry in sorted(os.listdir(scan_dir)):
        if entry.startswith("."):
            continue
        full = os.path.join(scan_dir, entry)
        if not os.path.isdir(full):
            continue
        el = entry.lower()
        if el in ign_low:
            exclusions.append({"context": dataset_name, "file": f"{prefix}{entry}", "reason": "excluded_unlabeled_dir"})
            continue
        if el in norm_low:
            is_abn = False
        elif el in anom_low:
            is_abn = True
        else:
            continue
        img_dir = full
        rel_sub = ""
        direct_imgs = sorted(n for n in os.listdir(full) if _is_image_file(n))
        if not direct_imgs:
            for cand in ("img", "images", "imgs", "image"):
                sub = _resolve_child_dir(full, cand)
                if sub:
                    cand_dir = os.path.join(full, sub)
                    cand_imgs = sorted(n for n in os.listdir(cand_dir) if _is_image_file(n))
                    if cand_imgs:
                        img_dir = cand_dir
                        rel_sub = f"{sub}/"
                        direct_imgs = cand_imgs
                        break
        for img_n in direct_imgs:
            stem_n = os.path.splitext(img_n)[0]
            test_recs.append({
                "img_path": f"{prefix}{entry}/{rel_sub}{img_n}",
                "mask_path": "",
                "cls_name": cls_name,
                "specie_name": entry,
                "anomaly": 1 if is_abn else 0,
                "sample_id": f"{dataset_name}:test:{cls_name}:{entry}:{stem_n}",
                "has_mask": False,
            })

    return {"train": {cls_name: []}, "test": {cls_name: test_recs}}, exclusions


# ======================== 18 ADAPTER IMPLEMENTATIONS ========================

class MVTecAdapterV2(BaseDatasetAdapterV2):
    descriptor = DatasetDescriptorV2(
        name="mvtec", display_name="MVTec AD", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="visa",
        domain="industrial (10 objects + 5 textures)", license="CC BY-NC-SA 4.0", categories=MVTEC_CLS,
        expected_test_counts=(467, 1258), expected_test_total=1725, has_image_labels=True, has_pixel_masks=True,
        kaggle_slug_status="CONFIRMED_HISTORICAL (ipythonx/mvtec-ad)", batch_profile="large",
        protocol_notes="Official Table 3: train 3,629; test 467 normal + 1,258 anomalous = 1,725.",
        leakage_notes="Disjoint from VisA auxiliary bank.",
    )

    def matches_root(self, candidate_dir: str) -> bool:
        b = _resolve_child_dir(candidate_dir, "bottle")
        if not b:
            return False
        b_dir = os.path.join(candidate_dir, b)
        t_dir = _resolve_child_dir(b_dir, "test")
        return bool(t_dir and _resolve_child_dir(os.path.join(b_dir, t_dir), "good") and _resolve_gt_root(b_dir))

    def build_meta(self, root: str, **kwargs: Any):
        return _build_mvtec_style_meta(root, MVTEC_CLS, "mvtec", normal_folder_names=("good",))


class VisAAdapterV2(BaseDatasetAdapterV2):
    descriptor = DatasetDescriptorV2(
        name="visa", display_name="VisA", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="mvtec",
        domain="industrial (12 objects)", license="CC BY 4.0", categories=VISA_CLS,
        expected_test_counts=(962, 1200), expected_test_total=2162, has_image_labels=True, has_pixel_masks=True,
        kaggle_slug_status="UNVERIFIED (downloaded via AWS S3 tar historically)", batch_profile="large",
        protocol_notes="Reverse target with MVTec-AD auxiliary bank (1,725/2,976).",
        leakage_notes="Contains pcb1..4 and macaroni1..2 families (hold out whole families in Phase 2).",
    )

    def matches_root(self, candidate_dir: str) -> bool:
        return os.path.isdir(os.path.join(candidate_dir, "candle", "Data", "Images"))

    def build_meta(self, root: str, csv_path: Optional[str] = None, **kwargs: Any):
        resolved_csv = csv_path or os.path.join(root, "split_csv", "1cls.csv")
        if not os.path.isfile(resolved_csv):
            raise FileNotFoundError(f"VisA split CSV not found: {resolved_csv}")
        df = pd.read_csv(resolved_csv, header=0)
        cols = df.columns
        if len(cols) < 5:
            raise ValueError(f"Malformed VisA CSV {resolved_csv}: expected >=5 cols, got {list(cols)}")
        info: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"train": {}, "test": {}}
        exclusions: List[Dict[str, str]] = []
        for cls in VISA_CLS:
            for phase in ("train", "test"):
                sub = df[(df[cols[0]] == cls) & (df[cols[1]] == phase)]
                lst: List[Dict[str, Any]] = []
                for row_idx, r in sub.iterrows():
                    lbl = str(r.iloc[2]).strip().lower()
                    if lbl not in ("normal", "anomaly"):
                        exclusions.append({"row": str(row_idx), "reason": f"unknown label {lbl!r}"})
                        continue
                    abn = lbl == "anomaly"
                    img_rel = str(r.iloc[3]).strip().replace("\\", "/")
                    mask_rel = str(r.iloc[4]).strip().replace("\\", "/") if abn and pd.notna(r.iloc[4]) else ""
                    if abn:
                        if not mask_rel:
                            raise ValueError(f"VisA anomaly row {row_idx} missing mask path")
                        if _normalize_stem(img_rel) != _normalize_stem(mask_rel):
                            raise ValueError(f"VisA stem mismatch: {img_rel!r} vs {mask_rel!r}")
                    stem_n = os.path.splitext(os.path.basename(img_rel))[0]
                    lst.append({
                        "img_path": img_rel,
                        "mask_path": mask_rel if abn else "",
                        "cls_name": cls,
                        "specie_name": "",
                        "anomaly": 1 if abn else 0,
                        "sample_id": f"visa:{phase}:{cls}:{stem_n}",
                        "has_mask": True,
                    })
                info[phase][cls] = lst
        return info, exclusions


class MPDDAdapterV2(BaseDatasetAdapterV2):
    descriptor = DatasetDescriptorV2(
        name="mpdd", display_name="MPDD", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="visa",
        domain="industrial (6 metal parts)", license="CC BY-NC-SA 4.0", categories=MPDD_CLS,
        expected_test_counts=(176, 282), expected_test_total=458, has_image_labels=True, has_pixel_masks=True,
        kaggle_slug_status="CONFIRMED_HISTORICAL (duongkaiba/mpdd-dataset)", batch_profile="small",
        protocol_notes="Official Table 3: test 176 normal + 282 anomalous = 458.",
        leakage_notes="Disjoint from VisA.",
    )

    def matches_root(self, candidate_dir: str) -> bool:
        bb = _resolve_child_dir(candidate_dir, "bracket_black")
        tb = _resolve_child_dir(candidate_dir, "tubes")
        if not (bb and tb):
            return False
        t_bb = _resolve_child_dir(os.path.join(candidate_dir, bb), "test")
        return bool(t_bb and _resolve_child_dir(os.path.join(candidate_dir, bb, t_bb), "good") and _resolve_gt_root(os.path.join(candidate_dir, tb)))

    def build_meta(self, root: str, **kwargs: Any):
        return _build_mvtec_style_meta(root, MPDD_CLS, "mpdd", normal_folder_names=("good",))


class BTADAdapterV2(BaseDatasetAdapterV2):
    descriptor = DatasetDescriptorV2(
        name="btad", display_name="BTAD", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="visa",
        domain="industrial (3 products)", license="CC BY-SA", categories=BTAD_CLS,
        expected_test_counts=(451, 290), expected_test_total=741, has_image_labels=True, has_pixel_masks=True,
        kaggle_slug_status="CONFIRMED_HISTORICAL (thtuan/btad-beantech-anomaly-detection)", batch_profile="medium",
        protocol_notes="Official Table 3: test 451 normal ('ok') + 290 anomalous ('ko') = 741.",
        leakage_notes="11 empty anomalous GT masks upstream handled cleanly.",
    )

    def matches_root(self, candidate_dir: str) -> bool:
        c01, c03 = _resolve_child_dir(candidate_dir, "01"), _resolve_child_dir(candidate_dir, "03")
        if not (c01 and c03):
            return False
        t01 = _resolve_child_dir(os.path.join(candidate_dir, c01), "test")
        gt03 = _resolve_gt_root(os.path.join(candidate_dir, c03))
        if not (t01 and gt03):
            return False
        t01_dir = os.path.join(candidate_dir, c01, t01)
        return bool(_resolve_child_dir(t01_dir, "ok") or _resolve_child_dir(t01_dir, "good"))

    def build_meta(self, root: str, **kwargs: Any):
        return _build_mvtec_style_meta(root, BTAD_CLS, "btad", normal_folder_names=("ok", "good"))


class DTDSyntheticAdapterV2(BaseDatasetAdapterV2):
    descriptor = DatasetDescriptorV2(
        name="dtd_synthetic", display_name="DTD-Synthetic", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="visa",
        domain="industrial/texture (12 synthetic textures)", license="UNRESOLVED upstream (research-only)", categories=DTD_CLS,
        expected_test_counts=(357, 947), expected_test_total=1304, has_image_labels=True, has_pixel_masks=True,
        kaggle_slug_status="CONFIRMED_HISTORICAL (lephonghao/dtd-synthetic)", batch_profile="medium",
        protocol_notes="Official Table 3: test 357 normal + 947 anomalous = 1,304.",
        leakage_notes="Disjoint from VisA.",
    )

    def matches_root(self, candidate_dir: str) -> bool:
        w = _resolve_child_dir(candidate_dir, "Woven_001")
        if not w:
            return False
        w_dir = os.path.join(candidate_dir, w)
        t_dir = _resolve_child_dir(w_dir, "test")
        return bool(t_dir and _resolve_child_dir(os.path.join(w_dir, t_dir), "good") and _resolve_gt_root(w_dir))

    def build_meta(self, root: str, **kwargs: Any):
        return _build_mvtec_style_meta(root, DTD_CLS, "dtd_synthetic", normal_folder_names=("good",))


class KSDD2AdapterV2(BaseDatasetAdapterV2):
    descriptor = DatasetDescriptorV2(
        name="ksdd2", display_name="KSDD2", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="visa",
        domain="industrial (electrical commutators)", license="CC BY-NC-SA 4.0", categories=KSDD2_CLS,
        expected_test_counts=(894, 110), expected_test_total=1004, has_image_labels=True, has_pixel_masks=True,
        kaggle_slug_status="CONFIRMED_HISTORICAL (vadimzavadskyi/kolektorsdd2-ksdd2)", batch_profile="medium",
        protocol_notes="Official Table 3: test 894 normal + 110 anomalous = 1,004.",
        leakage_notes="Disambiguated from SDD v1 (181/74).",
    )

    _MVTEC_SUBS = ("electrical commutators", "electrical_commutators", "ksdd2", "kolektorsdd2")

    def _is_native_flat(self, candidate_dir: str) -> bool:
        t = _resolve_child_dir(candidate_dir, "test")
        if not t:
            return False
        tdir = os.path.join(candidate_dir, t)
        try:
            files = [f for f in os.listdir(tdir) if _is_image_file(f)]
        except OSError:
            return False
        gt_files = [f for f in files if _normalize_stem(f) != os.path.splitext(f)[0]]
        return len(gt_files) >= 100 and (len(files) - len(gt_files)) >= 100

    def _find_mvtec_sub(self, candidate_dir: str) -> Optional[str]:
        low_p = candidate_dir.replace("\\", "/").lower()
        for sub in self._MVTEC_SUBS:
            act = _resolve_child_dir(candidate_dir, sub)
            if act is not None:
                cdir = os.path.join(candidate_dir, act)
                t_dir = _resolve_child_dir(cdir, "test")
                if t_dir and _resolve_child_dir(os.path.join(cdir, t_dir), "good") and _resolve_gt_root(cdir):
                    # Disambiguate single-class MVTec-converted KSDD2 vs SDD if path hints exist
                    if act.lower().startswith("electrical") and "sdd" in low_p and "ksdd2" not in low_p:
                        return None
                    return act
        if any(h in low_p for h in ("ksdd2", "kolektorsdd2")):
            t_dir = _resolve_child_dir(candidate_dir, "test")
            if t_dir and _resolve_child_dir(os.path.join(candidate_dir, t_dir), "good") and _resolve_gt_root(candidate_dir):
                return ""
        return None

    def matches_root(self, candidate_dir: str) -> bool:
        return self._is_native_flat(candidate_dir) or (self._find_mvtec_sub(candidate_dir) is not None)

    def build_meta(self, root: str, **kwargs: Any):
        mv_sub = self._find_mvtec_sub(root)
        if mv_sub is not None:
            return _build_mvtec_style_meta(
                root, KSDD2_CLS, "ksdd2", normal_folder_names=("good", "ok"),
                category_dir_overrides={"electrical commutators": mv_sub},
            )
        info: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"train": {"electrical commutators": []}, "test": {"electrical commutators": []}}
        exclusions: List[Dict[str, str]] = []
        cls = "electrical commutators"
        for phase in ("train", "test"):
            act_ph = _resolve_child_dir(root, phase)
            if not act_ph:
                continue
            ph_dir = os.path.join(root, act_ph)
            all_f = sorted(n for n in os.listdir(ph_dir) if _is_image_file(n))
            gt_f = [n for n in all_f if _normalize_stem(n) != os.path.splitext(n)[0]]
            im_f = [n for n in all_f if n not in set(gt_f)]
            if phase == "test":
                pairs, excl = match_images_and_masks_by_stem(im_f, gt_f, context="ksdd2/test")
            else:
                pairs, excl = _match_by_stem_allow_unpaired(im_f, gt_f, context="ksdd2/train")
            exclusions.extend(excl)
            lst: List[Dict[str, Any]] = []
            for img_n, gt_n in pairs:
                with Image.open(os.path.join(ph_dir, gt_n)) as mk:
                    has_def = bool((np.asarray(mk.convert("L")) > 0).any())
                lst.append({
                    "img_path": f"{act_ph}/{img_n}",
                    "mask_path": f"{act_ph}/{gt_n}" if has_def else "",
                    "cls_name": cls,
                    "specie_name": "defect" if has_def else "good",
                    "anomaly": 1 if has_def else 0,
                    "sample_id": f"ksdd2:{phase}:{os.path.splitext(img_n)[0]}",
                    "has_mask": True,
                })
            info[phase][cls] = lst
        return info, exclusions


class SDDAdapterV2(BaseDatasetAdapterV2):
    descriptor = DatasetDescriptorV2(
        name="sdd", display_name="SDD (KolektorSDD)", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="visa",
        domain="industrial (electrical commutators)", license="CC BY-NC-SA 4.0", categories=SDD_CLS,
        expected_test_counts=(181, 74), expected_test_total=255, has_image_labels=True, has_pixel_masks=True,
        kaggle_slug_status="UNVERIFIED", batch_profile="small",
        protocol_notes="Paper Table 3: test 181 normal + 74 anomalous = 255.",
        leakage_notes="Distinct from KSDD2 (894/110).",
    )

    def _find_sub(self, candidate_dir: str) -> Optional[str]:
        low_p = candidate_dir.replace("\\", "/").lower()
        if "ksdd2" in low_p or "kolektorsdd2" in low_p:
            return None
        for sub in ("electrical commutators", "electrical_commutators"):
            act = _resolve_child_dir(candidate_dir, sub)
            if act is not None:
                cdir = os.path.join(candidate_dir, act)
                t_dir = _resolve_child_dir(cdir, "test")
                if t_dir and _resolve_child_dir(os.path.join(cdir, t_dir), "good") and _resolve_gt_root(cdir):
                    # Verify test count is not KSDD2 (~1004) unless path explicitly says sdd
                    good_cnt = len([n for n in os.listdir(os.path.join(cdir, t_dir, _resolve_child_dir(os.path.join(cdir, t_dir), "good"))) if _is_image_file(n)])
                    if good_cnt < 500 or ("sdd" in low_p and "ksdd2" not in low_p):
                        return act
        if any(h in low_p for h in ("/sdd", "\\sdd", "kolektorsdd")) and "ksdd2" not in low_p:
            t_dir = _resolve_child_dir(candidate_dir, "test")
            if t_dir and _resolve_child_dir(os.path.join(candidate_dir, t_dir), "good") and _resolve_gt_root(candidate_dir):
                return ""
        return None

    def matches_root(self, candidate_dir: str) -> bool:
        return self._find_sub(candidate_dir) is not None

    def build_meta(self, root: str, **kwargs: Any):
        sub = self._find_sub(root)
        if sub is None:
            raise FileNotFoundError(f"[sdd] Unrecognized SDD directory layout: {root}")
        return _build_mvtec_style_meta(
            root, SDD_CLS, "sdd", normal_folder_names=("good",),
            category_dir_overrides={"electrical commutators": sub},
        )


class DAGMAdapterV2(BaseDatasetAdapterV2):
    descriptor = DatasetDescriptorV2(
        name="dagm", display_name="DAGM", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="visa",
        domain="industrial (10 synthetic textures)", license="Non-canonical competition mirror license", categories=DAGM_CLS,
        expected_test_counts=(2000, 2000), expected_test_total=4000, has_image_labels=True, has_pixel_masks=True,
        kaggle_slug_status="UNVERIFIED", batch_profile="large",
        protocol_notes="Paper Table 3 matches DAGM_KaggleUpload split (2,000/2,000 = 4,000); full DAGM 2007 (7,000/1,050) logs DIFFERS_FROM_PAPER non-fatally.",
        leakage_notes="Weak elliptical masks lower official PRO sensitivity.",
    )

    def matches_root(self, candidate_dir: str) -> bool:
        c1 = _resolve_child_dir(candidate_dir, "Class1")
        c10 = _resolve_child_dir(candidate_dir, "Class10")
        if not (c1 and c10):
            return False
        d1 = os.path.join(candidate_dir, c1)
        t1 = _resolve_child_dir(d1, "Test") or _resolve_child_dir(d1, "test")
        return bool(t1)

    def build_meta(self, root: str, **kwargs: Any):
        # Support both Class1/{Train,Test}/Label/*.PNG AND MVTec-style Class1/{train,test}/{good,...}
        c1 = _resolve_child_dir(root, "Class1")
        if c1 is None:
            raise FileNotFoundError(f"[dagm] Missing Class1 directory in {root}")
        t1 = _resolve_child_dir(os.path.join(root, c1), "Test") or _resolve_child_dir(os.path.join(root, c1), "test")
        if t1 and _resolve_child_dir(os.path.join(root, c1, t1), "good"):
            return _build_mvtec_style_meta(root, DAGM_CLS, "dagm", normal_folder_names=("good",))

        info: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"train": {}, "test": {}}
        exclusions: List[Dict[str, str]] = []
        for cls in DAGM_CLS:
            act_cls = _resolve_child_dir(root, cls)
            if act_cls is None:
                raise FileNotFoundError(f"[dagm] Missing {cls} in {root}")
            cls_dir = os.path.join(root, act_cls)
            for canonical_ph, src_cands in (("train", ("Train", "train")), ("test", ("Test", "test"))):
                act_ph = None
                for sc in src_cands:
                    act_ph = _resolve_child_dir(cls_dir, sc)
                    if act_ph is not None:
                        break
                if act_ph is None:
                    info[canonical_ph][cls] = []
                    continue
                ph_dir = os.path.join(cls_dir, act_ph)
                lbl_name = _resolve_child_dir(ph_dir, "Label") or _resolve_child_dir(ph_dir, "label") or _resolve_child_dir(ph_dir, "Labels")
                img_files = sorted(n for n in os.listdir(ph_dir) if _is_image_file(n))
                mask_by_stem: Dict[str, str] = {}
                if lbl_name is not None:
                    lbl_dir = os.path.join(ph_dir, lbl_name)
                    for mn in sorted(os.listdir(lbl_dir)):
                        if _is_image_file(mn):
                            mask_by_stem[_normalize_stem(mn).lower()] = mn

                recs: List[Dict[str, Any]] = []
                for im_n in img_files:
                    stem_low = os.path.splitext(im_n)[0].lower()
                    matched_mask = mask_by_stem.get(stem_low)
                    if matched_mask is not None and lbl_name is not None:
                        recs.append({
                            "img_path": f"{act_cls}/{act_ph}/{im_n}",
                            "mask_path": f"{act_cls}/{act_ph}/{lbl_name}/{matched_mask}",
                            "cls_name": cls,
                            "specie_name": "defect",
                            "anomaly": 1,
                            "sample_id": f"dagm:{canonical_ph}:{cls}:{os.path.splitext(im_n)[0]}",
                            "has_mask": True,
                        })
                    else:
                        recs.append({
                            "img_path": f"{act_cls}/{act_ph}/{im_n}",
                            "mask_path": "",
                            "cls_name": cls,
                            "specie_name": "good",
                            "anomaly": 0,
                            "sample_id": f"dagm:{canonical_ph}:{cls}:{os.path.splitext(im_n)[0]}",
                            "has_mask": True,
                        })
                # Verify all labels in Label/ matched an existing image
                matched_masks = {os.path.basename(r["mask_path"]) for r in recs if r["mask_path"]}
                for mn in mask_by_stem.values():
                    if mn not in matched_masks:
                        raise ValueError(f"[dagm/{cls}/{canonical_ph}] Unpaired label mask: {mn}")
                info[canonical_ph][cls] = recs
        return info, exclusions


class HeadCTAdapterV2(BaseDatasetAdapterV2):
    descriptor = DatasetDescriptorV2(
        name="headct", display_name="HeadCT", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="visa",
        domain="medical (brain CT, image-only)", license="Verify upstream source", categories=("brain",),
        expected_test_counts=(100, 100), expected_test_total=200, has_image_labels=True, has_pixel_masks=False,
        kaggle_slug_status="UNVERIFIED", batch_profile="small",
        protocol_notes="Paper Table 3: test 100 normal + 100 hemorrhage = 200 (image-only).",
        leakage_notes="No pixel GT masks; pixel metrics n/a.",
    )

    def _find_mode(self, candidate_dir: str) -> Optional[str]:
        low_p = candidate_dir.replace("\\", "/").lower()
        br = _resolve_child_dir(candidate_dir, "brain")
        if br and _resolve_child_dir(os.path.join(candidate_dir, br), "test"):
            return "brain_test"
        if any(h in low_p for h in ("headct", "head_ct", "head-ct")):
            if _resolve_child_dir(candidate_dir, "test"):
                return "direct_test"
            if (_resolve_child_dir(candidate_dir, "normal") or _resolve_child_dir(candidate_dir, "good") or _resolve_child_dir(candidate_dir, "no")) and (
                _resolve_child_dir(candidate_dir, "hemorrhage") or _resolve_child_dir(candidate_dir, "anomaly") or _resolve_child_dir(candidate_dir, "yes")
            ):
                return "binary_root"
        return None

    def matches_root(self, candidate_dir: str) -> bool:
        return self._find_mode(candidate_dir) is not None

    def build_meta(self, root: str, **kwargs: Any):
        mode = self._find_mode(root)
        if mode == "brain_test":
            return _build_mvtec_style_meta(root, ("brain",), "headct", normal_folder_names=("good", "normal", "no"), has_pixel_masks=False)
        if mode == "direct_test":
            t_dir = _resolve_child_dir(root, "test") or "test"
            return _build_binary_folder_image_only_meta(
                root, "headct", "brain", t_dir, ("good", "normal", "no"), ("defect", "anomaly", "hemorrhage", "yes")
            )
        if mode == "binary_root":
            return _build_binary_folder_image_only_meta(
                root, "headct", "brain", "", ("good", "normal", "no"), ("defect", "anomaly", "hemorrhage", "yes")
            )
        raise FileNotFoundError(f"[headct] Unrecognized layout: {root}")


class BrainMRIAdapterV2(BaseDatasetAdapterV2):
    descriptor = DatasetDescriptorV2(
        name="brainmri", display_name="BrainMRI", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="visa",
        domain="medical (brain MRI, image-only)", license="Verify upstream source", categories=("brain",),
        expected_test_counts=(98, 155), expected_test_total=253, has_image_labels=True, has_pixel_masks=False,
        kaggle_slug_status="UNVERIFIED", batch_profile="small",
        protocol_notes="Paper Table 3: test 98 normal + 155 tumor = 253 (image-only).",
        leakage_notes="Fixes upstream brainmri.py absolute-path bug; disambiguated from Br35H (3,000).",
    )

    def _find_base_rel(self, candidate_dir: str) -> Optional[str]:
        sub = _resolve_child_dir(candidate_dir, "brain_tumor_dataset")
        if sub:
            d = os.path.join(candidate_dir, sub)
            if _resolve_child_dir(d, "no") and _resolve_child_dir(d, "yes"):
                return sub
        low_p = candidate_dir.replace("\\", "/").lower()
        if any(h in low_p for h in ("brainmri", "brain_mri", "brain-mri")):
            n_dir, y_dir = _resolve_child_dir(candidate_dir, "no"), _resolve_child_dir(candidate_dir, "yes")
            if n_dir and y_dir:
                return ""
            br = _resolve_child_dir(candidate_dir, "brain")
            if br and _resolve_child_dir(os.path.join(candidate_dir, br), "test"):
                return "MVTEC_STYLE"
        return None

    def matches_root(self, candidate_dir: str) -> bool:
        return self._find_base_rel(candidate_dir) is not None

    def build_meta(self, root: str, **kwargs: Any):
        rel = self._find_base_rel(root)
        if rel is None:
            raise FileNotFoundError(f"[brainmri] Unrecognized layout: {root}")
        if rel == "MVTEC_STYLE":
            return _build_mvtec_style_meta(root, ("brain",), "brainmri", normal_folder_names=("good", "no", "normal"), has_pixel_masks=False)
        return _build_binary_folder_image_only_meta(
            root, "brainmri", "brain", rel, ("no", "good", "normal"), ("yes", "anomaly", "defect", "tumor")
        )


class Br35HAdapterV2(BaseDatasetAdapterV2):
    descriptor = DatasetDescriptorV2(
        name="br35h", display_name="Br35H", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="visa",
        domain="medical (brain MRI, image-only)", license="Verify upstream source", categories=("brain",),
        expected_test_counts=(1500, 1500), expected_test_total=3000, has_image_labels=True, has_pixel_masks=False,
        kaggle_slug_status="UNVERIFIED", batch_profile="large",
        protocol_notes="Paper Table 3: test 1,500 normal ('no') + 1,500 tumor ('yes') = 3,000 (image-only).",
        leakage_notes="Explicitly excludes unlabeled pred/ & Br35H-Mask-RCNN/ dirs.",
    )

    def _find_mode(self, candidate_dir: str) -> Optional[str]:
        low_p = candidate_dir.replace("\\", "/").lower()
        if any(h in low_p for h in ("brainmri", "brain_mri", "brain_tumor_dataset")):
            return None
        n_dir, y_dir = _resolve_child_dir(candidate_dir, "no"), _resolve_child_dir(candidate_dir, "yes")
        if n_dir and y_dir:
            n_cnt = len([f for f in os.listdir(os.path.join(candidate_dir, n_dir)) if _is_image_file(f)])
            if n_cnt >= 500 or any(h in low_p for h in ("br35", "br35h")):
                return "binary_root"
        if any(h in low_p for h in ("br35", "br35h")):
            t_dir = _resolve_child_dir(candidate_dir, "test")
            if t_dir and _resolve_child_dir(os.path.join(candidate_dir, t_dir), "no") and _resolve_child_dir(os.path.join(candidate_dir, t_dir), "yes"):
                return "binary_test"
        return None

    def matches_root(self, candidate_dir: str) -> bool:
        return self._find_mode(candidate_dir) is not None

    def build_meta(self, root: str, **kwargs: Any):
        mode = self._find_mode(root)
        if mode == "binary_root":
            return _build_binary_folder_image_only_meta(
                root, "br35h", "brain", "", ("no", "good", "normal"), ("yes",),
                ignored_folders=("pred", "Br35H-Mask-RCNN", "annotations"),
            )
        if mode == "binary_test":
            t_dir = _resolve_child_dir(root, "test") or "test"
            return _build_binary_folder_image_only_meta(
                root, "br35h", "brain", t_dir, ("no", "good", "normal"), ("yes",),
                ignored_folders=("pred", "Br35H-Mask-RCNN"),
            )
        raise FileNotFoundError(f"[br35h] Unrecognized layout: {root}")


class LiverCTAdapterV2(BaseDatasetAdapterV2):
    descriptor = DatasetDescriptorV2(
        name="liver_ct", display_name="Liver CT (BMAD)", benchmark_tier="OFFICIAL_PAPER_APPENDIX_C6", aux_dataset="visa",
        domain="medical (liver CT slices, image-only)", license="Verify BMAD upstream", categories=("liver_ct",),
        expected_test_counts=None, expected_test_total=1493, has_image_labels=True, has_pixel_masks=False,
        kaggle_slug_status="UNVERIFIED", batch_profile="medium",
        protocol_notes="Paper Appendix C.6 Table 8 (p. 22): 1,493 CT slices with image-level labels (normal/anomaly counts N/R in paper text).",
        leakage_notes="No pixel GT masks; pixel metrics n/a.",
    )

    def _find_mode(self, candidate_dir: str) -> Optional[str]:
        lc = _resolve_child_dir(candidate_dir, "liver_ct")
        if lc and _resolve_child_dir(os.path.join(candidate_dir, lc), "test"):
            return "sub_mvtec"
        low_p = candidate_dir.replace("\\", "/").lower()
        if any(h in low_p for h in ("liver_ct", "liver-ct", "liver_ad", "liver")):
            if _resolve_child_dir(candidate_dir, "test"):
                return "direct_test"
            if (_resolve_child_dir(candidate_dir, "good") or _resolve_child_dir(candidate_dir, "normal")) and (
                _resolve_child_dir(candidate_dir, "ungood") or _resolve_child_dir(candidate_dir, "anomaly") or _resolve_child_dir(candidate_dir, "defect")
            ):
                return "binary_root"
        return None

    def matches_root(self, candidate_dir: str) -> bool:
        return self._find_mode(candidate_dir) is not None

    def build_meta(self, root: str, **kwargs: Any):
        mode = self._find_mode(root)
        if mode == "sub_mvtec":
            return _build_mvtec_style_meta(
                root, ("liver_ct",), "liver_ct", normal_folder_names=("good", "normal", "0"), has_pixel_masks=False
            )
        if mode == "direct_test":
            t_dir = _resolve_child_dir(root, "test") or "test"
            return _build_binary_folder_image_only_meta(
                root, "liver_ct", "liver_ct", t_dir, ("good", "normal", "0"), ("ungood", "anomaly", "defect", "1")
            )
        if mode == "binary_root":
            return _build_binary_folder_image_only_meta(
                root, "liver_ct", "liver_ct", "", ("good", "normal", "0"), ("ungood", "anomaly", "defect", "1")
            )
        raise FileNotFoundError(f"[liver_ct] Unrecognized layout: {root}")


class ISICAdapterV2(BaseDatasetAdapterV2):
    descriptor = DatasetDescriptorV2(
        name="isic", display_name="ISIC (ISBI 2016 Skin Lesion)", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="visa",
        domain="medical (skin lesion, pixel-only)", license="CC0 / ISIC archive", categories=("skin",),
        expected_test_counts=(0, 379), expected_test_total=379, has_image_labels=False, has_pixel_masks=True,
        kaggle_slug_status="UNVERIFIED", batch_profile="small",
        protocol_notes="Paper Table 3: 0 normal + 379 anomalous test images with pixel masks.",
        leakage_notes="Pixel-only: 0 normal test images -> 6 image metrics n/a.",
    )

    def _find_paths(self, candidate_dir: str) -> Optional[Tuple[str, str]]:
        # Layout A: AnomalyCLIP processed skin/test/{anom_specie}/ + skin/ISBI2016_ISIC_Part1_Test_GroundTruth/
        sk = _resolve_child_dir(candidate_dir, "skin")
        if sk:
            sk_dir = os.path.join(candidate_dir, sk)
            t_dir = _resolve_child_dir(sk_dir, "test")
            gt_dir = _resolve_child_dir(sk_dir, "ISBI2016_ISIC_Part1_Test_GroundTruth") or _resolve_gt_root(sk_dir)
            if t_dir and gt_dir:
                specs = [s for s in sorted(os.listdir(os.path.join(sk_dir, t_dir))) if os.path.isdir(os.path.join(sk_dir, t_dir, s)) and s.lower() != "good"]
                if specs:
                    return f"{sk}/{t_dir}/{specs[0]}", f"{sk}/{gt_dir}"
        # Layout B: Raw ISBI2016_ISIC_Part1_Test_Data + ISBI2016_ISIC_Part1_Test_GroundTruth
        td = _resolve_child_dir(candidate_dir, "ISBI2016_ISIC_Part1_Test_Data")
        tg = _resolve_child_dir(candidate_dir, "ISBI2016_ISIC_Part1_Test_GroundTruth")
        if td and tg:
            return td, tg
        # Layout C: images/ + masks/ with isic/isbi hint
        low_p = candidate_dir.replace("\\", "/").lower()
        if any(h in low_p for h in ("isic", "isbi")):
            im, mk = _resolve_child_dir(candidate_dir, "images"), _resolve_child_dir(candidate_dir, "masks")
            if im and mk:
                return im, mk
        return None

    def matches_root(self, candidate_dir: str) -> bool:
        return self._find_paths(candidate_dir) is not None

    def build_meta(self, root: str, **kwargs: Any):
        res = self._find_paths(root)
        if res is None:
            raise FileNotFoundError(f"[isic] Unrecognized layout: {root}")
        return _build_pair_folders_pixel_only_meta(root, "isic", "skin", res[0], res[1])


class PixelOnlyPairAdapterV2(BaseDatasetAdapterV2):
    """Shared strict stem-paired pixel-only adapter (ColonDB, ClinicDB, Kvasir, Endo, TN3K)."""

    def __init__(
        self,
        descriptor: DatasetDescriptorV2,
        category_name: str,
        positive_hints: Tuple[str, ...],
        folder_pairs: Tuple[Tuple[str, str], ...],
        sub_container_names: Tuple[str, ...] = (),
    ) -> None:
        self.descriptor = descriptor
        self.category_name = category_name
        self.positive_hints = positive_hints
        self.folder_pairs = folder_pairs
        self.sub_container_names = sub_container_names

    def _find_pair(self, candidate_dir: str) -> Optional[Tuple[str, str]]:
        low_p = candidate_dir.replace("\\", "/").lower()
        # Allow explicit folder hint OR unambiguous container subdir
        for cont in ("",) + self.sub_container_names:
            base = os.path.join(candidate_dir, cont) if cont else candidate_dir
            if not os.path.isdir(base):
                continue
            pre = f"{cont}/" if cont else ""
            hint_match = cont != "" or any(h in low_p for h in self.positive_hints)
            if not hint_match:
                continue
            for im_cand, mk_cand in self.folder_pairs:
                # Handle nested e.g. PNG/Original + PNG/Ground Truth
                im_parts = im_cand.split("/")
                mk_parts = mk_cand.split("/")
                cur_im, cur_mk = base, base
                rel_im_parts, rel_mk_parts = [], []
                ok_im = True
                for p in im_parts:
                    ch = _resolve_child_dir(cur_im, p)
                    if ch is None:
                        ok_im = False
                        break
                    rel_im_parts.append(ch)
                    cur_im = os.path.join(cur_im, ch)
                ok_mk = True
                for p in mk_parts:
                    ch = _resolve_child_dir(cur_mk, p)
                    if ch is None:
                        ok_mk = False
                        break
                    rel_mk_parts.append(ch)
                    cur_mk = os.path.join(cur_mk, ch)
                if ok_im and ok_mk:
                    return pre + "/".join(rel_im_parts), pre + "/".join(rel_mk_parts)
        return None

    def matches_root(self, candidate_dir: str) -> bool:
        return self._find_pair(candidate_dir) is not None

    def build_meta(self, root: str, **kwargs: Any):
        pair = self._find_pair(root)
        if pair is None:
            raise FileNotFoundError(f"[{self.descriptor.name}] Unrecognized layout: {root}")
        return _build_pair_folders_pixel_only_meta(root, self.descriptor.name, self.category_name, pair[0], pair[1])


CVCColonDBAdapterV2 = PixelOnlyPairAdapterV2(
    descriptor=DatasetDescriptorV2(
        name="cvc_colondb", display_name="CVC-ColonDB", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="visa",
        domain="medical (colon polyp, pixel-only)", license="Academic research", categories=("colon",),
        expected_test_counts=(0, 380), expected_test_total=380, has_image_labels=False, has_pixel_masks=True,
        kaggle_slug_status="UNVERIFIED", batch_profile="small",
        protocol_notes="Paper Table 3: 0 normal + 380 polyp test images.",
        leakage_notes="Pixel-only: 0 normal test images -> 6 image metrics n/a.",
    ),
    category_name="colon",
    positive_hints=("colondb", "cvc-colondb", "cvc_colondb"),
    folder_pairs=(("images", "masks"), ("Original", "Ground Truth"), ("images", "mask")),
    sub_container_names=("CVC-ColonDB", "ColonDB"),
)

CVCClinicDBAdapterV2 = PixelOnlyPairAdapterV2(
    descriptor=DatasetDescriptorV2(
        name="cvc_clinicdb", display_name="CVC-ClinicDB", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="visa",
        domain="medical (colon polyp, pixel-only)", license="Academic research", categories=("colon",),
        expected_test_counts=(0, 612), expected_test_total=612, has_image_labels=False, has_pixel_masks=True,
        kaggle_slug_status="UNVERIFIED", batch_profile="small",
        protocol_notes="Paper Table 3: 0 normal + 612 polyp images (fixes upstream clinicDB.py CVC300 bug; 300-image mirror logs DIFFERS_FROM_PAPER).",
        leakage_notes="Pixel-only: 0 normal test images -> 6 image metrics n/a.",
    ),
    category_name="colon",
    positive_hints=("clinicdb", "cvc-clinicdb", "cvc_clinicdb", "cvc300"),
    folder_pairs=(("images", "masks"), ("PNG/Original", "PNG/Ground Truth"), ("TIF/Original", "TIF/Ground Truth"), ("Original", "Ground Truth")),
    sub_container_names=("CVC-ClinicDB", "ClinicDB"),
)

KvasirAdapterV2 = PixelOnlyPairAdapterV2(
    descriptor=DatasetDescriptorV2(
        name="kvasir", display_name="Kvasir", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="visa",
        domain="medical (colon polyp, pixel-only)", license="Research/educational (Kvasir-SEG)", categories=("colon",),
        expected_test_counts=(0, 1000), expected_test_total=1000, has_image_labels=False, has_pixel_masks=True,
        kaggle_slug_status="UNVERIFIED", batch_profile="medium",
        protocol_notes="Paper Table 3: 0 normal + 1,000 polyp test images.",
        leakage_notes="Pixel-only: 0 normal test images -> 6 image metrics n/a.",
    ),
    category_name="colon",
    positive_hints=("kvasir",),
    folder_pairs=(("images", "masks"), ("Kvasir-SEG/images", "Kvasir-SEG/masks")),
    sub_container_names=("Kvasir-SEG", "Kvasir"),
)

EndoAdapterV2 = PixelOnlyPairAdapterV2(
    descriptor=DatasetDescriptorV2(
        name="endo", display_name="Endo (EndoTect)", benchmark_tier="OFFICIAL_PAPER_MAIN", aux_dataset="visa",
        domain="medical (colon polyp, pixel-only)", license="Academic research", categories=("colon",),
        expected_test_counts=(0, 200), expected_test_total=200, has_image_labels=False, has_pixel_masks=True,
        kaggle_slug_status="UNVERIFIED", batch_profile="small",
        protocol_notes="Paper Table 3: 0 normal + 200 polyp test images.",
        leakage_notes="Pixel-only: 0 normal test images -> 6 image metrics n/a.",
    ),
    category_name="colon",
    positive_hints=("endo", "endotect"),
    folder_pairs=(("images", "masks"), ("defect", "masks"), ("anomaly", "masks")),
    sub_container_names=("EndoTect_2020_Segmentation_Test_Dataset", "Endo"),
)

TN3KAdapterV2 = PixelOnlyPairAdapterV2(
    descriptor=DatasetDescriptorV2(
        name="tn3k", display_name="TN3K", benchmark_tier="EXPLORATORY_TEAM_PDF", aux_dataset="visa",
        domain="medical (thyroid ultrasound, pixel-only)", license="Academic research", categories=("thyroid",),
        expected_test_counts=(0, 614), expected_test_total=614, has_image_labels=False, has_pixel_masks=True,
        kaggle_slug_status="UNVERIFIED", batch_profile="small",
        protocol_notes="Exploratory dataset from Team PDF (AnomalyVFM); N/R in MRAD paper.",
        leakage_notes="Pixel-only: 0 normal test images -> 6 image metrics n/a.",
    ),
    category_name="thyroid",
    positive_hints=("tn3k", "thyroid"),
    folder_pairs=(("test-image", "test-mask"), ("images", "masks"), ("test/images", "test/masks")),
    sub_container_names=("tn3k", "TN3K"),
)


ADAPTER_REGISTRY: Dict[str, BaseDatasetAdapterV2] = {
    "headct": HeadCTAdapterV2(),
    "endo": EndoAdapterV2,
    "brainmri": BrainMRIAdapterV2(),
    "sdd": SDDAdapterV2(),
    "isic": ISICAdapterV2(),
    "cvc_colondb": CVCColonDBAdapterV2,
    "mpdd": MPDDAdapterV2(),
    "cvc_clinicdb": CVCClinicDBAdapterV2,
    "tn3k": TN3KAdapterV2,
    "btad": BTADAdapterV2(),
    "kvasir": KvasirAdapterV2,
    "ksdd2": KSDD2AdapterV2(),
    "dtd_synthetic": DTDSyntheticAdapterV2(),
    "liver_ct": LiverCTAdapterV2(),
    "mvtec": MVTecAdapterV2(),
    "visa": VisAAdapterV2(),
    "br35h": Br35HAdapterV2(),
    "dagm": DAGMAdapterV2(),
}

_ALIASES: Dict[str, str] = {
    "mvtec_ad": "mvtec",
    "mvtec-ad": "mvtec",
    "dtd": "dtd_synthetic",
    "dtd-synthetic": "dtd_synthetic",
    "btech": "btad",
    "kolektorsdd": "sdd",
    "kolektorsdd2": "ksdd2",
    "head_ct": "headct",
    "head-ct": "headct",
    "brain_mri": "brainmri",
    "brain-mri": "brainmri",
    "br35": "br35h",
    "isbi": "isic",
    "colondb": "cvc_colondb",
    "cvc-colondb": "cvc_colondb",
    "clinicdb": "cvc_clinicdb",
    "cvc-clinicdb": "cvc_clinicdb",
    "endotect": "endo",
    "liver-ct": "liver_ct",
    "liver": "liver_ct",
}


def get_adapter(name: str) -> BaseDatasetAdapterV2:
    key = name.strip().lower().replace("-", "_")
    key = _ALIASES.get(key, key)
    if key not in ADAPTER_REGISTRY:
        raise KeyError(f"Unknown dataset adapter {name!r}. Supported: {sorted(ADAPTER_REGISTRY.keys())}")
    return ADAPTER_REGISTRY[key]


def list_adapters() -> List[str]:
    return list(BATCH_PROFILE_ORDER["all_small_to_large"])


def get_batch_datasets(profile_name: str) -> Tuple[str, ...]:
    key = profile_name.strip().lower()
    if key not in BATCH_PROFILE_ORDER:
        raise KeyError(f"Unknown batch_profile {profile_name!r}; expected one of {list(BATCH_PROFILE_ORDER.keys())}")
    return BATCH_PROFILE_ORDER[key]


def find_directory_deep(
    search_roots: Sequence[str],
    pred: Callable[[str], bool],
    *,
    max_depth: int = 8,
    prune_dirs: Iterable[str] = DATASET_WALK_PRUNE_DIRS,
    prefer_hints: Sequence[str] = (),
) -> Optional[str]:
    """Deeply walk search_roots (max_depth=8) with pruning and fuzzy hints (100% slug-agnostic)."""
    prune_set = set(prune_dirs)
    hints_low = tuple(h.lower() for h in prefer_hints if h)
    matches: List[Tuple[int, int, str]] = []
    visited_real = set()

    for root in search_roots:
        if not root or not os.path.isdir(root):
            continue
        base_depth = root.rstrip("/\\").count(os.sep)
        for dp, dns, _ in os.walk(root, followlinks=True):
            real_dp = os.path.realpath(dp)
            if real_dp in visited_real:
                dns[:] = []
                continue
            visited_real.add(real_dp)
            depth = dp.count(os.sep) - base_depth
            if depth > max_depth:
                dns[:] = []
                continue
            filtered = [d for d in sorted(dns) if d not in prune_set]
            if hints_low:
                filtered.sort(key=lambda d: (0 if any(h in d.lower() for h in hints_low) else 1, d))
            dns[:] = filtered
            try:
                if pred(dp):
                    low_dp = dp.replace("\\", "/").lower()
                    hint_rank = 0 if (hints_low and any(h in low_dp for h in hints_low)) else 1
                    matches.append((hint_rank, depth, dp))
                    dns[:] = []
            except OSError:
                continue

    if not matches:
        return None
    matches.sort(key=lambda t: (t[0], t[1], t[2]))
    return matches[0][2]


def discover_dataset_root(name: str, search_roots: Sequence[str], max_depth: int = 8) -> Optional[str]:
    adapter = get_adapter(name)
    hints = DATASET_FUZZY_HINTS.get(adapter.descriptor.name, ())
    return find_directory_deep(
        search_roots,
        adapter.matches_root,
        max_depth=max_depth,
        prune_dirs=DATASET_WALK_PRUNE_DIRS,
        prefer_hints=hints,
    )


def auto_discover_all_datasets(
    search_roots: Sequence[str],
    dataset_names: Optional[Sequence[str]] = None,
    *,
    max_depth: int = 8,
) -> Dict[str, str]:
    targets = list(dataset_names) if dataset_names is not None else list_adapters()
    found: Dict[str, str] = {}
    for ds in targets:
        try:
            key = get_adapter(ds).descriptor.name
            hit = discover_dataset_root(key, search_roots, max_depth=max_depth)
            if hit:
                found[key] = hit
        except Exception:
            continue
    return found


def write_skipped_datasets_csv(
    out_path: str,
    requested_datasets: Sequence[str],
    discovered_map: Dict[str, str],
    skip_reasons: Optional[Dict[str, str]] = None,
    *,
    include_static_ledger: bool = True,
) -> str:
    """Write explicit SKIPPED_DATASETS.csv covering both unattached requested datasets and static exclusions."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    rows: List[Dict[str, str]] = []
    reasons = skip_reasons or {}

    for ds in requested_datasets:
        ad = get_adapter(ds)
        key = ad.descriptor.name
        if key not in discovered_map:
            rows.append({
                "dataset": key,
                "display_name": ad.descriptor.display_name,
                "benchmark_tier": ad.descriptor.benchmark_tier,
                "kaggle_slug_status": ad.descriptor.kaggle_slug_status,
                "status": "SKIPPED_NOT_ATTACHED",
                "reason": reasons.get(key, "Dataset directory not found under active Kaggle/Colab/Local search roots (max_depth=8)."),
            })
        elif key in reasons:
            rows.append({
                "dataset": key,
                "display_name": ad.descriptor.display_name,
                "benchmark_tier": ad.descriptor.benchmark_tier,
                "kaggle_slug_status": ad.descriptor.kaggle_slug_status,
                "status": "SKIPPED_RUNTIME",
                "reason": reasons[key],
            })

    if include_static_ledger:
        for ds_name, info in STATIC_SKIPPED_DATASETS_LEDGER.items():
            rows.append({
                "dataset": ds_name,
                "display_name": ds_name,
                "benchmark_tier": "EXCLUDED_STATIC_LEDGER",
                "kaggle_slug_status": "UNVERIFIED",
                "status": info["decision"],
                "reason": info["reason"],
            })

    cols = ["dataset", "display_name", "benchmark_tier", "kaggle_slug_status", "status", "reason"]
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out_path)
    return out_path
