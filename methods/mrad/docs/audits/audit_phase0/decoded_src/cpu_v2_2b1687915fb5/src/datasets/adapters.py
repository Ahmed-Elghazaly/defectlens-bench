"""Concrete dataset adapters for Group A (MVTec-AD, VisA) and Group B (MPDD, BTAD, DTD-Synthetic, KSDD2, optional MVTec LOCO).

All counts, splits, licensing notes, and caveats are sourced directly from datasets_researched_complete.md
and Paper Table 3 (arXiv:2602.00522).
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from src.dataset_integrity import (
    MVTEC_CLS,
    VISA_CLS,
    _is_image_file,
    _normalize_stem,
    build_mvtec_meta,
    build_visa_meta,
    match_images_and_masks_by_stem,
)
from src.datasets.base import BaseDatasetAdapter, DatasetDescriptor

MPDD_CLS = ("bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes")
BTAD_CLS = ("01", "02", "03")
DTD_CLS = (
    "Woven_001", "Woven_127", "Woven_104", "Stratified_154",
    "Blotchy_099", "Woven_068", "Woven_125", "Marbled_078",
    "Perforated_037", "Mesh_114", "Fibrous_183", "Matted_069",
)
KSDD2_CLS = ("electrical commutators",)
MVTEC_LOCO_CLS = ("breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors")

DATASET_WALK_PRUNE_DIRS = frozenset({
    "checkpoints",
    "results",
    "cache",
    ".git",
    "__pycache__",
    ".pytest_cache",
    "clip_ckpt",
    "MRAD",
    "logs",
    "maps",
    "thesis_analysis",
    "thesis_outputs",
    "node_modules",
})

DATASET_FUZZY_HINTS: Dict[str, Tuple[str, ...]] = {
    "mvtec": ("mvtec", "mvtec_ad", "mvtec-ad"),
    "visa": ("visa", "visual_anomaly", "visual-anomaly"),
    "mpdd": ("mpdd", "metal_part", "metal-part"),
    "btad": ("btad", "btech", "beantech", "btech_dataset"),
    "dtd_synthetic": ("dtd", "dtd_synthetic", "dtd-synthetic", "dtd_synth"),
    "ksdd2": ("ksdd2", "kolektor", "kolektorsdd2", "ksdd"),
    "mvtec_loco": ("loco", "mvtec_loco", "mvtec-loco"),
}

_GT_FOLDER_CANDIDATES: Tuple[str, ...] = (
    "ground_truth",
    "GT",
    "gt",
    "groundtruth",
    "label",
    "labels",
    "mask",
    "masks",
)


def _resolve_child_dir(parent: str, expected_name: str) -> Optional[str]:
    """Return actual child directory name matching expected_name (exact first, then case-insensitive)."""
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
    """Return ground-truth folder name inside cls_dir across common Kaggle mirror conventions."""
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
) -> Tuple[Dict[str, Dict[str, List[Dict[str, Any]]]], List[Dict[str, str]]]:
    """Generic strict filename-stem MVTec-style directory builder (MPDD, BTAD, DTD-Synthetic, KSDD2)."""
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
        gt_root_name = _resolve_gt_root(cls_dir)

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
                if is_abn:
                    if gt_root_name is None:
                        raise FileNotFoundError(f"[{dataset_name}] Missing ground_truth/GT/label folder in: {cls_dir}")
                    gt_root_dir = os.path.join(cls_dir, gt_root_name)
                    actual_specie_gt = _resolve_child_dir(gt_root_dir, specie)
                    if actual_specie_gt is not None:
                        gt_dir = os.path.join(gt_root_dir, actual_specie_gt)
                        gt_rel_prefix = f"{rel_prefix}{gt_root_name}/{actual_specie_gt}/"
                    else:
                        # Some single-defect mirrors store masks directly under ground_truth/ without defect subdir
                        direct_masks = sorted(n for n in os.listdir(gt_root_dir) if _is_image_file(n))
                        if direct_masks and len([s for s in species if s.lower() not in normal_low]) == 1:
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
                        cls_info.append({
                            "img_path": f"{rel_prefix}{actual_phase}/{specie}/{img_n}",
                            "mask_path": f"{gt_rel_prefix}{mask_n}",
                            "cls_name": cls,
                            "specie_name": specie,
                            "anomaly": 1,
                            "sample_id": f"{dataset_name}:{phase}:{cls}:{specie}:{os.path.splitext(img_n)[0]}",
                            "has_mask": True,
                        })
                else:
                    for img_n in img_files:
                        cls_info.append({
                            "img_path": f"{rel_prefix}{actual_phase}/{specie}/{img_n}",
                            "mask_path": "",
                            "cls_name": cls,
                            "specie_name": specie,
                            "anomaly": 0,
                            "sample_id": f"{dataset_name}:{phase}:{cls}:{specie}:{os.path.splitext(img_n)[0]}",
                            "has_mask": True,
                        })
            info[phase][cls] = cls_info
    return info, exclusions


class MVTecAdapter(BaseDatasetAdapter):
    descriptor = DatasetDescriptor(
        name="mvtec",
        display_name="MVTec-AD",
        benchmark_group="Group A — Paper Benchmark Reproduction",
        domain="industrial (10 objects + 5 textures)",
        license="CC BY-NC-SA 4.0 (non-commercial)",
        categories=tuple(MVTEC_CLS),
        expected_test_counts=(467, 1258),
        has_pixel_masks=True,
        protocol_notes="Official zero-shot protocol: auxiliary VisA memory bank/training -> zero-shot MVTec-AD test (1,725 images).",
        limitations_and_caveats="Non-commercial license; standard benchmark reference.",
    )

    def matches_root(self, candidate_dir: str) -> bool:
        return (
            os.path.isdir(os.path.join(candidate_dir, "bottle", "test", "good"))
            and os.path.isdir(os.path.join(candidate_dir, "bottle", "ground_truth"))
        )

    def build_meta(self, root: str, **kwargs: Any):
        return build_mvtec_meta(root)


class VisAAdapter(BaseDatasetAdapter):
    descriptor = DatasetDescriptor(
        name="visa",
        display_name="VisA",
        benchmark_group="Group A — Paper Benchmark Reproduction",
        domain="industrial (12 object categories)",
        license="CC BY 4.0",
        categories=tuple(VISA_CLS),
        expected_test_counts=(962, 1200),
        has_pixel_masks=True,
        protocol_notes="Official 1cls split (train 8,659 normal; test 962 normal + 1,200 anomalous). Reverse protocol: MVTec-AD aux -> VisA test.",
        limitations_and_caveats="269 tiny-defect VisA masks vanish under bilinear 37x37 mask==1 downsampling during patch memory-bank construction (yielding paper's 3,093 entries).",
    )

    def matches_root(self, candidate_dir: str) -> bool:
        return os.path.isdir(os.path.join(candidate_dir, "candle", "Data", "Images"))

    def build_meta(self, root: str, csv_path: Optional[str] = None, **kwargs: Any):
        resolved_csv = csv_path or os.path.join(root, "split_csv", "1cls.csv")
        return build_visa_meta(root, resolved_csv)


class MPDDAdapter(BaseDatasetAdapter):
    descriptor = DatasetDescriptor(
        name="mpdd",
        display_name="MPDD",
        benchmark_group="Group B — Extended Cross-Domain Benchmark",
        domain="industrial (6 metal-part categories)",
        license="CC BY-NC-SA 4.0",
        categories=MPDD_CLS,
        expected_test_counts=(176, 282),
        has_pixel_masks=True,
        protocol_notes="Standard release: train 888 normal; test 458 = 176 normal + 282 anomalous. Zero-shot eval using VisA auxiliary memory bank.",
        limitations_and_caveats="Real manufacturing metal parts with non-square aspect ratios and variable lighting.",
    )

    def matches_root(self, candidate_dir: str) -> bool:
        bb = _resolve_child_dir(candidate_dir, "bracket_black")
        tb = _resolve_child_dir(candidate_dir, "tubes")
        if not (bb and tb):
            return False
        bb_dir = os.path.join(candidate_dir, bb)
        tb_dir = os.path.join(candidate_dir, tb)
        return (
            _resolve_child_dir(os.path.join(bb_dir, _resolve_child_dir(bb_dir, "test") or ""), "good") is not None
            and _resolve_gt_root(tb_dir) is not None
        )

    def build_meta(self, root: str, **kwargs: Any):
        return _build_mvtec_style_meta(root, MPDD_CLS, "mpdd", normal_folder_names=("good",))


class BTADAdapter(BaseDatasetAdapter):
    descriptor = DatasetDescriptor(
        name="btad",
        display_name="BTAD (BeanTech Anomaly Detection)",
        benchmark_group="Group B — Extended Cross-Domain Benchmark",
        domain="industrial (3 RGB product categories)",
        license="CC BY-SA (author VT-ADL repo states CC-BY-SA; secondary docs list CC BY-SA 4.0)",
        categories=BTAD_CLS,
        expected_test_counts=(451, 290),
        has_pixel_masks=True,
        protocol_notes="2,540 RGB samples total: train 1,799 normal-only; test 741 = 451 normal ('ok') + 290 anomalous ('ko'). Extension-aware stem matching handles mixed .bmp/.png files across categories 01/02/03.",
        limitations_and_caveats="Documented counting ambiguity: literature often quotes 2,830 by double-counting the 290 ground-truth mask files alongside the 2,540 RGB samples. Our audit tracks exact RGB sample counts (2,540 total; 741 test).",
    )

    def matches_root(self, candidate_dir: str) -> bool:
        c01 = _resolve_child_dir(candidate_dir, "01")
        c03 = _resolve_child_dir(candidate_dir, "03")
        if not (c01 and c03):
            return False
        d01 = os.path.join(candidate_dir, c01)
        d03 = os.path.join(candidate_dir, c03)
        t01 = _resolve_child_dir(d01, "test")
        gt03 = _resolve_gt_root(d03)
        if not (t01 and gt03):
            return False
        t01_dir = os.path.join(d01, t01)
        has_norm = (_resolve_child_dir(t01_dir, "ok") is not None) or (_resolve_child_dir(t01_dir, "good") is not None)
        gt03_dir = os.path.join(d03, gt03)
        has_gt = (
            _resolve_child_dir(gt03_dir, "ko") is not None
            or any(os.path.isdir(os.path.join(gt03_dir, x)) for x in os.listdir(gt03_dir) if not x.startswith("."))
        )
        return has_norm and has_gt

    def build_meta(self, root: str, **kwargs: Any):
        return _build_mvtec_style_meta(root, BTAD_CLS, "btad", normal_folder_names=("ok", "good"))


class DTDSyntheticAdapter(BaseDatasetAdapter):
    descriptor = DatasetDescriptor(
        name="dtd_synthetic",
        display_name="DTD-Synthetic",
        benchmark_group="Group B — Extended Cross-Domain Benchmark",
        domain="textures with synthetic defects (12 classes)",
        license="UNRESOLVED UPSTREAM — treat as research-only (no standalone DTD-Synthetic redistribution license found; underlying DTD web images are research-only)",
        categories=DTD_CLS,
        expected_test_counts=(357, 947),
        has_pixel_masks=True,
        protocol_notes="2,504 total = 1,200 normal train (100/class) + 1,304 test (357 normal + 947 anomalous) with binary pixel masks.",
        limitations_and_caveats="Synthetic texture defects rather than real factory defects; redistribution licence remains explicitly unresolved upstream (research-only).",
    )

    def matches_root(self, candidate_dir: str) -> bool:
        w01 = _resolve_child_dir(candidate_dir, "Woven_001")
        if not w01:
            return False
        w_dir = os.path.join(candidate_dir, w01)
        t_dir = _resolve_child_dir(w_dir, "test")
        if not t_dir:
            return False
        return (
            _resolve_child_dir(os.path.join(w_dir, t_dir), "good") is not None
            and _resolve_gt_root(w_dir) is not None
        )

    def build_meta(self, root: str, **kwargs: Any):
        return _build_mvtec_style_meta(root, DTD_CLS, "dtd_synthetic", normal_folder_names=("good",))


def _match_by_stem_allow_unpaired(
    img_names: List[str],
    mask_names: List[str],
    context: str = "",
) -> Tuple[List[Tuple[str, str]], List[Dict[str, str]]]:
    """Pair images and masks strictly by filename stem while logging stray unpaired files into exclusions.

    Used ONLY for unused auxiliary splits (e.g. KSDD2 train/ in zero-shot evaluation) where a
    third-party mirror may contain stray unmasked files; test splits always use strict matching.
    """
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
            exclusions.append({
                "context": context,
                "file": img,
                "reason": "unpaired_image_in_unused_train_split",
            })
        else:
            raise ValueError(f"[{context}] Ambiguous multiple masks for {img!r}: {cands}")

    for m in masks:
        if m not in used_masks:
            exclusions.append({
                "context": context,
                "file": m,
                "reason": "unpaired_mask_in_unused_train_split",
            })

    return pairs, exclusions


class KSDD2Adapter(BaseDatasetAdapter):
    """Handles BOTH native ViCoS flat layout (train/10000.png + train/10000_GT.png) AND MVTec-style layout."""

    descriptor = DatasetDescriptor(
        name="ksdd2",
        display_name="KSDD2 (KolektorSDD2)",
        benchmark_group="Group B — Extended Cross-Domain Benchmark",
        domain="industrial surface inspection (1 class: electrical commutators)",
        license="CC BY-NC-SA 4.0",
        categories=KSDD2_CLS,
        expected_test_counts=(894, 110),
        has_pixel_masks=True,
        protocol_notes="Official split: train 2,331 (2,085 normal + 246 defective); test 1,004 (894 normal + 110 defective). Supports native ViCoS flat train/test + *_GT.png layout (deriving binary anomaly label strictly from non-zero GT mask pixels) and MVTec-converted layout.",
        limitations_and_caveats="Single category (1 class) with tall non-square images (~230x630) and small surface defects; aspect-ratio warping to 518x518 applies.",
    )

    _MVTEC_SUBDIR_NAMES: Tuple[str, ...] = (
        "electrical commutators",
        "electrical_commutators",
        "ksdd2",
        "kolektorsdd2",
        "commutator",
    )

    def _is_native_flat(self, candidate_dir: str) -> bool:
        t_name = _resolve_child_dir(candidate_dir, "test")
        if not t_name:
            return False
        test_dir = os.path.join(candidate_dir, t_name)
        try:
            files = [f for f in os.listdir(test_dir) if _is_image_file(f)]
        except OSError:
            return False
        gt_files = [f for f in files if _normalize_stem(f) != os.path.splitext(f)[0]]
        img_files = [f for f in files if f not in set(gt_files)]
        return len(gt_files) > 0 and len(img_files) > 0

    def _find_mvtec_converted_subdir(self, candidate_dir: str) -> Optional[str]:
        for cand in self._MVTEC_SUBDIR_NAMES:
            actual = _resolve_child_dir(candidate_dir, cand)
            if actual is not None:
                cdir = os.path.join(candidate_dir, actual)
                t_dir = _resolve_child_dir(cdir, "test")
                if t_dir and _resolve_child_dir(os.path.join(cdir, t_dir), "good") and _resolve_gt_root(cdir):
                    return actual
        # Single-class root-level MVTec-converted mirror (only if path hints at ksdd2/kolektor)
        low_path = candidate_dir.replace("\\", "/").lower()
        if any(h in low_path for h in ("ksdd2", "kolektor")):
            t_dir = _resolve_child_dir(candidate_dir, "test")
            if t_dir and _resolve_child_dir(os.path.join(candidate_dir, t_dir), "good") and _resolve_gt_root(candidate_dir):
                return ""
        return None

    def _is_mvtec_converted(self, candidate_dir: str) -> bool:
        return self._find_mvtec_converted_subdir(candidate_dir) is not None

    def matches_root(self, candidate_dir: str) -> bool:
        return self._is_native_flat(candidate_dir) or self._is_mvtec_converted(candidate_dir)

    def build_meta(self, root: str, **kwargs: Any):
        mv_sub = self._find_mvtec_converted_subdir(root)
        if mv_sub is not None:
            return _build_mvtec_style_meta(
                root,
                KSDD2_CLS,
                "ksdd2",
                normal_folder_names=("good", "ok"),
                category_dir_overrides={"electrical commutators": mv_sub},
            )

        if not self._is_native_flat(root):
            raise FileNotFoundError(
                f"[ksdd2] Directory {root} matches neither native ViCoS flat (*_GT.png) nor MVTec-converted layout."
            )

        info: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"train": {"electrical commutators": []}, "test": {"electrical commutators": []}}
        exclusions: List[Dict[str, str]] = []
        cls = "electrical commutators"

        for phase in ("train", "test"):
            actual_phase = _resolve_child_dir(root, phase)
            if not actual_phase:
                continue
            phase_dir = os.path.join(root, actual_phase)
            all_files = sorted(n for n in os.listdir(phase_dir) if _is_image_file(n))
            gt_files = [n for n in all_files if _normalize_stem(n) != os.path.splitext(n)[0]]
            img_files = [n for n in all_files if n not in set(gt_files)]
            if phase == "test":
                pairs, excl = match_images_and_masks_by_stem(img_files, gt_files, context=f"ksdd2/{phase}")
            else:
                pairs, excl = _match_by_stem_allow_unpaired(img_files, gt_files, context=f"ksdd2/{phase}")
            exclusions.extend(excl)

            lst: List[Dict[str, Any]] = []
            for img_n, gt_n in pairs:
                abs_gt = os.path.join(phase_dir, gt_n)
                with Image.open(abs_gt) as mk:
                    has_defect = bool((np.asarray(mk.convert("L")) > 0).any())
                lst.append({
                    "img_path": f"{actual_phase}/{img_n}",
                    "mask_path": f"{actual_phase}/{gt_n}" if has_defect else "",
                    "cls_name": cls,
                    "specie_name": "defect" if has_defect else "good",
                    "anomaly": 1 if has_defect else 0,
                    "sample_id": f"ksdd2:{phase}:{os.path.splitext(img_n)[0]}",
                    "has_mask": True,
                })
            info[phase][cls] = lst
        return info, exclusions


class MVTecLOCOAdapter(BaseDatasetAdapter):
    """Optional extension adapter for MVTec LOCO AD (merges multi-component GT masks cleanly)."""

    descriptor = DatasetDescriptor(
        name="mvtec_loco",
        display_name="MVTec LOCO AD (Optional Stress Test)",
        benchmark_group="Group B — Extended Cross-Domain Benchmark (Optional)",
        domain="industrial structural + logical anomalies (5 categories)",
        license="CC BY-NC-SA 4.0",
        categories=MVTEC_LOCO_CLS,
        expected_test_counts=(575, 993),
        has_pixel_masks=True,
        protocol_notes="Optional stress-test adapter: merges nested per-defect ground_truth/<type>/<id>/*.png masks into a single binary mask per test image.",
        limitations_and_caveats="Includes logical anomalies (wrong count, placement, combination); zero-shot patch-retrieval methods like MRAD are structurally limited on logical anomalies and results must be interpreted separately from structural defects.",
    )

    def matches_root(self, candidate_dir: str) -> bool:
        return (
            os.path.isdir(os.path.join(candidate_dir, "breakfast_box", "test", "logical_anomalies"))
            and os.path.isdir(os.path.join(candidate_dir, "breakfast_box", "test", "structural_anomalies"))
        )

    def build_meta(self, root: str, **kwargs: Any):
        info: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"train": {}, "test": {}}
        exclusions: List[Dict[str, str]] = []
        merged_dir_rel = "_merged_masks"

        for cls in MVTEC_LOCO_CLS:
            cls_dir = os.path.join(root, cls)
            if not os.path.isdir(cls_dir):
                raise FileNotFoundError(f"[mvtec_loco] Missing category directory: {cls_dir}")
            for phase in ("train", "test"):
                phase_dir = os.path.join(cls_dir, phase)
                cls_info: List[Dict[str, Any]] = []
                if not os.path.isdir(phase_dir):
                    info[phase][cls] = cls_info
                    continue
                for specie in sorted(s for s in os.listdir(phase_dir) if not s.startswith(".") and os.path.isdir(os.path.join(phase_dir, s))):
                    is_abn = specie != "good"
                    img_dir = os.path.join(phase_dir, specie)
                    img_files = sorted(n for n in os.listdir(img_dir) if _is_image_file(n))
                    for img_n in img_files:
                        stem = os.path.splitext(img_n)[0]
                        if not is_abn:
                            cls_info.append({
                                "img_path": f"{cls}/{phase}/{specie}/{img_n}",
                                "mask_path": "",
                                "cls_name": cls,
                                "specie_name": specie,
                                "anomaly": 0,
                                "sample_id": f"mvtec_loco:{phase}:{cls}:{specie}:{stem}",
                                "has_mask": True,
                            })
                        else:
                            gt_sample_dir = os.path.join(cls_dir, "ground_truth", specie, stem)
                            if not os.path.isdir(gt_sample_dir):
                                raise FileNotFoundError(f"[mvtec_loco] Missing GT folder: {gt_sample_dir}")
                            part_masks = sorted(n for n in os.listdir(gt_sample_dir) if _is_image_file(n))
                            if not part_masks:
                                raise FileNotFoundError(f"[mvtec_loco] Empty GT folder: {gt_sample_dir}")
                            if len(part_masks) == 1:
                                mask_rel = f"{cls}/ground_truth/{specie}/{stem}/{part_masks[0]}"
                            else:
                                # Merge multiple component masks into one deterministic binary PNG
                                merged_abs_dir = os.path.join(root, merged_dir_rel, cls, specie)
                                os.makedirs(merged_abs_dir, exist_ok=True)
                                merged_abs = os.path.join(merged_abs_dir, f"{stem}_merged.png")
                                acc = None
                                for pm in part_masks:
                                    with Image.open(os.path.join(gt_sample_dir, pm)) as m_im:
                                        arr = (np.asarray(m_im.convert("L")) > 0)
                                    acc = arr if acc is None else np.logical_or(acc, arr)
                                Image.fromarray((acc.astype(np.uint8)) * 255).save(merged_abs)
                                mask_rel = f"{merged_dir_rel}/{cls}/{specie}/{stem}_merged.png"
                            cls_info.append({
                                "img_path": f"{cls}/{phase}/{specie}/{img_n}",
                                "mask_path": mask_rel,
                                "cls_name": cls,
                                "specie_name": specie,
                                "anomaly": 1,
                                "sample_id": f"mvtec_loco:{phase}:{cls}:{specie}:{stem}",
                                "has_mask": True,
                            })
                info[phase][cls] = cls_info
        return info, exclusions


ADAPTER_REGISTRY: Dict[str, BaseDatasetAdapter] = {
    "mvtec": MVTecAdapter(),
    "visa": VisAAdapter(),
    "mpdd": MPDDAdapter(),
    "btad": BTADAdapter(),
    "dtd_synthetic": DTDSyntheticAdapter(),
    "ksdd2": KSDD2Adapter(),
    "mvtec_loco": MVTecLOCOAdapter(),
}


SKIPPED_DATASETS_LEDGER: Dict[str, Dict[str, str]] = {
    "MVTec AD 2": {
        "decision": "SKIPPED",
        "reason": "~30 GB download exceeds Kaggle T4 storage budget, and private test labels/masks (test_private, test_private_mixed) are hidden/server-evaluated only.",
    },
    "Real-IAD": {
        "decision": "SKIPPED",
        "reason": "Gated Hugging Face dataset (~53 GB at 1024px / ~507 GB raw; 114,585 test images across 5 camera views) infeasible under Kaggle 30h T4 quota and requires multi-view object grouping.",
    },
    "Real-IAD D3": {
        "decision": "SKIPPED",
        "reason": "Gated Hugging Face dataset (~278 GB full / ~20.2 GB 2D extraction) with documented paper-vs-manifest count discrepancy (8,450 vs 10,874 resolvable RGB).",
    },
    "MVTec 3D-AD (RGB)": {
        "decision": "SKIPPED",
        "reason": "~13 GB full RGB+3D archive with no standalone RGB-only distribution; multi-modal 3D benchmark outside pure-RGB ZSAD scope under T4 disk limits.",
    },
    "MIAD": {
        "decision": "SKIPPED",
        "reason": "105,000 synthetic outdoor images (35,000 test) exceeds Kaggle T4 evaluation quota (~18h+ for full PRO at 518x518).",
    },
    "3CAD": {
        "decision": "SKIPPED",
        "reason": "Unresolved upstream dataset license AND documented exact-duplicate leakage crossing upstream train/test and cross-category boundaries (datasets_researched_complete.md).",
    },
    "WFDD": {
        "decision": "SKIPPED",
        "reason": "Documented severe upstream split contamination (146 of 444 test images are SHA-256 byte-identical to train images).",
    },
    "CableInspect-AD": {
        "decision": "SKIPPED",
        "reason": "~13 GB download; uses cable/position-aware cross-validation rather than a single standard zero-shot train/test split due to strong consecutive-frame spatial correlation.",
    },
    "DAGM 2007": {
        "decision": "DEFERRED",
        "reason": "Weak elliptical region ground truth (not pixel-precise contours) and non-canonical competition license; prioritized pixel-precise industrial datasets (MPDD, BTAD, DTD-Synthetic, KSDD2) instead.",
    },
}


def get_adapter(name: str) -> BaseDatasetAdapter:
    key = name.strip().lower().replace("-", "_")
    aliases = {
        "mvtec_ad": "mvtec",
        "dtd": "dtd_synthetic",
        "btech": "btad",
        "kolektorsdd2": "ksdd2",
        "mvtec_loco_ad": "mvtec_loco",
    }
    key = aliases.get(key, key)
    if key not in ADAPTER_REGISTRY:
        raise KeyError(f"Unknown dataset adapter {name!r}. Supported: {sorted(ADAPTER_REGISTRY.keys())}")
    return ADAPTER_REGISTRY[key]


def find_directory_deep(
    search_roots: List[str],
    pred: Callable[[str], bool],
    *,
    max_depth: int = 8,
    prune_dirs: Iterable[str] = DATASET_WALK_PRUNE_DIRS,
    prefer_hints: Sequence[str] = (),
) -> Optional[str]:
    """Deeply walk search_roots (up to max_depth=8) with pruning & optional fuzzy-hint ranking.

    Supports Kaggle's nested mount layouts (`/kaggle/input/datasets/<owner>/<slug>/...`,
    `/kaggle/input/notebooks/<owner>/<slug>/...`, `/kaggle/input/<slug>/...`) without
    hardcoding dataset slugs.
    """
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
            # Prune irrelevant heavy dirs, and sort hint-matching children first
            filtered = [d for d in sorted(dns) if d not in prune_set]
            if hints_low:
                filtered.sort(key=lambda d: (0 if any(h in d.lower() for h in hints_low) else 1, d))
            dns[:] = filtered
            try:
                if pred(dp):
                    low_dp = dp.replace("\\", "/").lower()
                    hint_rank = 0 if (hints_low and any(h in low_dp for h in hints_low)) else 1
                    matches.append((hint_rank, depth, dp))
                    # Do not descend inside a matched dataset root
                    dns[:] = []
            except OSError:
                continue

    if not matches:
        return None
    matches.sort(key=lambda t: (t[0], t[1], t[2]))
    return matches[0][2]


def discover_dataset_root(name: str, search_roots: List[str], max_depth: int = 8) -> Optional[str]:
    """Discover a dataset root using fuzzy directory hints + strict structural validation (max_depth=8)."""
    adapter = get_adapter(name)
    hints = DATASET_FUZZY_HINTS.get(adapter.descriptor.name, ())
    return find_directory_deep(
        search_roots,
        adapter.matches_root,
        max_depth=max_depth,
        prune_dirs=DATASET_WALK_PRUNE_DIRS,
        prefer_hints=hints,
    )


def auto_discover_data_roots(
    search_roots: List[str],
    dataset_names: Optional[Sequence[str]] = None,
    *,
    max_depth: int = 8,
) -> Dict[str, str]:
    """Discover all available Group A / Group B image dataset roots under search_roots."""
    targets = list(dataset_names) if dataset_names is not None else [
        "mvtec", "visa", "mpdd", "btad", "dtd_synthetic", "ksdd2", "mvtec_loco"
    ]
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
