"""MRAD v2 dataset descriptors, non-failing paper-count comparison, TEAM_SPLIT loader, and 18 adapters."""

from __future__ import annotations

from src_v2.datasets.adapters import (
    ADAPTER_REGISTRY,
    BATCH_PROFILE_ORDER,
    DATASET_FUZZY_HINTS,
    DATASET_WALK_PRUNE_DIRS,
    STATIC_SKIPPED_DATASETS_LEDGER,
    auto_discover_all_datasets,
    discover_dataset_root,
    find_directory_deep,
    get_adapter,
    get_batch_datasets,
    list_adapters,
    match_images_and_masks_by_stem,
    write_skipped_datasets_csv,
)
from src_v2.datasets.base import (
    BaseDatasetAdapterV2,
    DatasetDescriptorV2,
    NormalizedAnomalyDatasetV2,
    apply_team_split_manifest,
    compute_dataset_manifest_hash,
    validate_dataset_integrity_v2,
)

__all__ = [
    "ADAPTER_REGISTRY",
    "BATCH_PROFILE_ORDER",
    "BaseDatasetAdapterV2",
    "DATASET_FUZZY_HINTS",
    "DATASET_WALK_PRUNE_DIRS",
    "DatasetDescriptorV2",
    "NormalizedAnomalyDatasetV2",
    "STATIC_SKIPPED_DATASETS_LEDGER",
    "apply_team_split_manifest",
    "auto_discover_all_datasets",
    "compute_dataset_manifest_hash",
    "discover_dataset_root",
    "find_directory_deep",
    "get_adapter",
    "get_batch_datasets",
    "list_adapters",
    "match_images_and_masks_by_stem",
    "validate_dataset_integrity_v2",
    "write_skipped_datasets_csv",
]
