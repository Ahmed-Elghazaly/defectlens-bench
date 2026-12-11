"""Normalized dataset adapter base classes, RGB/grayscale handling, and integrity orchestration."""

from __future__ import annotations

import abc
import dataclasses
import json
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch.utils.data as data
from PIL import Image

from src.dataset_integrity import validate_dataset_integrity
from src.env_utils import atomic_json_dump


@dataclasses.dataclass(frozen=True)
class DatasetDescriptor:
    name: str
    display_name: str
    benchmark_group: str  # "Group A — Paper Benchmark Reproduction" | "Group B — Extended Cross-Domain Benchmark"
    domain: str
    license: str
    categories: Tuple[str, ...]
    expected_test_counts: Optional[Tuple[int, int]]  # (normal, anomaly)
    has_pixel_masks: bool
    protocol_notes: str
    limitations_and_caveats: str


@dataclasses.dataclass
class NormalizedSample:
    sample_id: str
    dataset_name: str
    split: str
    category: str
    specie_name: str
    image_label: int  # 0 = normal, 1 = anomaly
    img_path: str     # relative path inside dataset root
    mask_path: str    # relative path inside dataset root, or "" if normal / unavailable
    has_mask: bool
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_meta_record(self) -> Dict[str, Any]:
        return {
            "img_path": self.img_path.replace("\\", "/"),
            "mask_path": self.mask_path.replace("\\", "/") if self.has_mask else "",
            "cls_name": self.category,
            "specie_name": self.specie_name,
            "anomaly": int(self.image_label),
            "sample_id": self.sample_id,
            "has_mask": bool(self.has_mask),
        }


def _safe_link_or_copy_tree(src_root: str, dst_root: str) -> None:
    """Create a writable workspace directory pointing to read-only dataset files."""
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
            # Windows without symlink privileges: copy tree/file safely
            if os.path.isdir(src_p):
                shutil.copytree(src_p, dst_p)
            else:
                shutil.copy2(src_p, dst_p)


class BaseDatasetAdapter(abc.ABC):
    """Abstract adapter normalizing heterogeneous anomaly-detection datasets into MRAD's schema."""

    descriptor: DatasetDescriptor

    @abc.abstractmethod
    def matches_root(self, candidate_dir: str) -> bool:
        """Return True if candidate_dir has this dataset's recognizable layout."""

    @abc.abstractmethod
    def build_meta(
        self, root: str, **kwargs: Any
    ) -> Tuple[Dict[str, Dict[str, List[Dict[str, Any]]]], List[Dict[str, str]]]:
        """Build MRAD-compatible meta.json dict {'train': {...}, 'test': {...}} and explicit exclusion list."""

    def prepare_and_audit(
        self,
        src_root: str,
        work_root: str,
        *,
        audit_output_path: Optional[str] = None,
        check_image_hashes: bool = True,
        verify_mask_binary_and_dims: bool = True,
        strict: bool = True,
        check_expected_counts: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Link/prepare dataset into work_root, write meta.json, and run full integrity audit."""
        if not os.path.isdir(src_root):
            raise FileNotFoundError(f"[{self.descriptor.name}] Source root does not exist: {src_root}")
        _safe_link_or_copy_tree(src_root, work_root)
        meta_info, exclusions = self.build_meta(work_root, **kwargs)
        atomic_json_dump(os.path.join(work_root, "meta.json"), meta_info)

        audit = validate_dataset_integrity(
            work_root,
            self.descriptor.name,
            meta_info,
            expected_test_counts=self.descriptor.expected_test_counts if check_expected_counts else None,
            check_image_hashes=check_image_hashes,
            verify_mask_binary_and_dims=verify_mask_binary_and_dims and self.descriptor.has_pixel_masks,
            exclusions=exclusions,
            audit_output_path=None,
            strict=strict,
        )
        # Compute mask coverage statistics explicitly
        test_items = [x for v in meta_info.get("test", {}).values() for x in v]
        anom_items = [x for x in test_items if int(x["anomaly"]) == 1]
        masked_anom = [x for x in anom_items if str(x.get("mask_path", "")).strip() != ""]
        audit["descriptor"] = dataclasses.asdict(self.descriptor)
        audit["mask_coverage"] = {
            "has_pixel_masks": self.descriptor.has_pixel_masks,
            "test_anomalous_total": len(anom_items),
            "test_anomalous_with_mask": len(masked_anom),
            "coverage_ratio": round(len(masked_anom) / max(1, len(anom_items)), 6) if anom_items else 1.0,
            "recommended_eval_metrics_mode": (
                "image-pixel-level" if (self.descriptor.has_pixel_masks and len(masked_anom) == len(anom_items)) else "image-level"
            ),
        }
        if audit_output_path:
            atomic_json_dump(audit_output_path, audit)
        return audit


class NormalizedAnomalyDataset(data.Dataset):
    """Dataset-agnostic PyTorch Dataset yielding normalized RGB images and (H, W) uint8 binary masks.

    Handles grayscale (L), RGBA, and palette images cleanly without hardcoding dataset names.
    """

    def __init__(
        self,
        root: str,
        dataset_name: str,
        *,
        mode: str = "test",
        transform=None,
        target_transform=None,
    ):
        self.root = os.path.abspath(root)
        self.dataset_name = dataset_name
        self.mode = mode
        self.transform = transform
        self.target_transform = target_transform

        meta_path = os.path.join(self.root, "meta.json")
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(f"meta.json not found under {self.root}")
        meta_all = json.load(open(meta_path, "r", encoding="utf-8"))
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

        abs_img = os.path.join(self.root, rel_img)
        with Image.open(abs_img) as raw_im:
            img = raw_im.convert("RGB")  # Robust RGB/grayscale/RGBA handling
        w, h = img.size

        has_mask = False
        if anomaly == 0 or not rel_mask:
            # Correct (H, W) uint8 zero mask!
            img_mask = Image.fromarray(np.zeros((h, w), dtype=np.uint8))
            has_mask = (anomaly == 0)
        else:
            abs_mask = os.path.join(self.root, rel_mask)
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
            "mask_path": os.path.join(self.root, rel_mask) if rel_mask else "",
            "dataset_name": self.dataset_name,
        }
