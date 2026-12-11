"""Concrete dataset adapters for Group A (MVTec-AD, VisA) and Group B (MPDD, BTAD, DTD-Synthetic, KSDD2, optional MVTec LOCO).

All counts, splits, licensing notes, and caveats are sourced directly from datasets_researched_complete.md
and Paper Table 3 (arXiv:2602.00522).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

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


def _build_mvtec_style_meta(
    root: str,
    categories: Tuple[str, ...],
    dataset_name: str,
    normal_folder_name: str = "good",
) -> Tuple[Dict[str, Dict[str, List[Dict[str, Any]]]], List[Dict[str, str]]]:
    """Generic strict filename-stem MVTec-style directory builder (used by MPDD, BTAD, DTD-Synthetic)."""
    info: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"train": {}, "test": {}}
    exclusions: List[Dict[str, str]] = []

    for cls in categories:
        cls_dir = os.path.join(root, cls)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f"[{dataset_name}] Missing category directory: {cls_dir}")
        for phase in ("train", "test"):
            phase_dir = os.path.join(cls_dir, phase)
            if not os.path.isdir(phase_dir):
                info[phase][cls] = []
                continue
            cls_info: List[Dict[str, Any]] = []
            species = sorted(
                s for s in os.listdir(phase_dir)
                if not s.startswith(".") and os.path.isdir(os.path.join(phase_dir, s))
            )
            for specie in species:
                is_abn = specie != normal_folder_name
                img_dir = os.path.join(phase_dir, specie)
                img_files = sorted(n for n in os.listdir(img_dir) if _is_image_file(n))
                if is_abn:
                    gt_dir = os.path.join(cls_dir, "ground_truth", specie)
                    if not os.path.isdir(gt_dir):
                        raise FileNotFoundError(f"[{dataset_name}] Missing ground_truth folder: {gt_dir}")
                    mask_files = sorted(n for n in os.listdir(gt_dir) if _is_image_file(n))
                    pairs, excl = match_images_and_masks_by_stem(
                        img_files, mask_files, context=f"{dataset_name}/{cls}/{phase}/{specie}"
                    )
                    exclusions.extend(excl)
                    for img_n, mask_n in pairs:
                        cls_info.append({
                            "img_path": f"{cls}/{phase}/{specie}/{img_n}",
                            "mask_path": f"{cls}/ground_truth/{specie}/{mask_n}",
                            "cls_name": cls,
                            "specie_name": specie,
                            "anomaly": 1,
                            "sample_id": f"{dataset_name}:{phase}:{cls}:{specie}:{os.path.splitext(img_n)[0]}",
                            "has_mask": True,
                        })
                else:
                    for img_n in img_files:
                        cls_info.append({
                            "img_path": f"{cls}/{phase}/{specie}/{img_n}",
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
        return (
            os.path.isdir(os.path.join(candidate_dir, "bracket_black", "test", "good"))
            and os.path.isdir(os.path.join(candidate_dir, "tubes", "ground_truth"))
        )

    def build_meta(self, root: str, **kwargs: Any):
        return _build_mvtec_style_meta(root, MPDD_CLS, "mpdd", normal_folder_name="good")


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
        return (
            os.path.isdir(os.path.join(candidate_dir, "01", "test", "ok"))
            and os.path.isdir(os.path.join(candidate_dir, "03", "ground_truth", "ko"))
        )

    def build_meta(self, root: str, **kwargs: Any):
        return _build_mvtec_style_meta(root, BTAD_CLS, "btad", normal_folder_name="ok")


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
        return (
            os.path.isdir(os.path.join(candidate_dir, "Woven_001", "test", "good"))
            and os.path.isdir(os.path.join(candidate_dir, "Woven_001", "ground_truth"))
        )

    def build_meta(self, root: str, **kwargs: Any):
        return _build_mvtec_style_meta(root, DTD_CLS, "dtd_synthetic", normal_folder_name="good")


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

    def _is_native_flat(self, candidate_dir: str) -> bool:
        test_dir = os.path.join(candidate_dir, "test")
        if not os.path.isdir(test_dir):
            return False
        files = os.listdir(test_dir)
        return any(f.endswith("_GT.png") for f in files)

    def _is_mvtec_converted(self, candidate_dir: str) -> bool:
        return os.path.isdir(os.path.join(candidate_dir, "electrical commutators", "test", "good"))

    def matches_root(self, candidate_dir: str) -> bool:
        return self._is_native_flat(candidate_dir) or self._is_mvtec_converted(candidate_dir)

    def build_meta(self, root: str, **kwargs: Any):
        if self._is_mvtec_converted(root):
            return _build_mvtec_style_meta(root, KSDD2_CLS, "ksdd2", normal_folder_name="good")

        if not self._is_native_flat(root):
            raise FileNotFoundError(
                f"[ksdd2] Directory {root} matches neither native ViCoS flat (*_GT.png) nor MVTec-converted layout."
            )

        info: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"train": {"electrical commutators": []}, "test": {"electrical commutators": []}}
        exclusions: List[Dict[str, str]] = []
        cls = "electrical commutators"

        for phase in ("train", "test"):
            phase_dir = os.path.join(root, phase)
            if not os.path.isdir(phase_dir):
                continue
            all_files = sorted(n for n in os.listdir(phase_dir) if _is_image_file(n))
            gt_files = [n for n in all_files if _normalize_stem(n) != os.path.splitext(n)[0]]
            img_files = [n for n in all_files if n not in set(gt_files)]
            pairs, excl = match_images_and_masks_by_stem(img_files, gt_files, context=f"ksdd2/{phase}")
            exclusions.extend(excl)

            lst: List[Dict[str, Any]] = []
            for img_n, gt_n in pairs:
                abs_gt = os.path.join(phase_dir, gt_n)
                with Image.open(abs_gt) as mk:
                    has_defect = bool((np.asarray(mk.convert("L")) > 0).any())
                lst.append({
                    "img_path": f"{phase}/{img_n}",
                    "mask_path": f"{phase}/{gt_n}" if has_defect else "",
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
    aliases = {"mvtec_ad": "mvtec", "dtd": "dtd_synthetic", "kolektorsdd2": "ksdd2", "mvtec_loco_ad": "mvtec_loco"}
    key = aliases.get(key, key)
    if key not in ADAPTER_REGISTRY:
        raise KeyError(f"Unknown dataset adapter {name!r}. Supported: {sorted(ADAPTER_REGISTRY.keys())}")
    return ADAPTER_REGISTRY[key]


def discover_dataset_root(name: str, search_roots: List[str], max_depth: int = 5) -> Optional[str]:
    adapter = get_adapter(name)
    for root in search_roots:
        if not root or not os.path.isdir(root):
            continue
        base_depth = root.rstrip("/\\").count(os.sep)
        for dp, dns, _ in os.walk(root, followlinks=True):
            if dp.count(os.sep) - base_depth > max_depth:
                dns[:] = []
                continue
            if adapter.matches_root(dp):
                return dp
    return None
