"""Generalized industrial anomaly detection dataset adapters (Group A & Group B)."""

from src.datasets.adapters import (
    ADAPTER_REGISTRY,
    BTADAdapter,
    DTDSyntheticAdapter,
    KSDD2Adapter,
    MPDDAdapter,
    MVTecAdapter,
    MVTecLOCOAdapter,
    SKIPPED_DATASETS_LEDGER,
    VisAAdapter,
    discover_dataset_root,
    get_adapter,
)
from src.datasets.base import BaseDatasetAdapter, DatasetDescriptor, NormalizedAnomalyDataset, NormalizedSample

__all__ = [
    "ADAPTER_REGISTRY",
    "BaseDatasetAdapter",
    "BTADAdapter",
    "DatasetDescriptor",
    "DTDSyntheticAdapter",
    "KSDD2Adapter",
    "MPDDAdapter",
    "MVTecAdapter",
    "MVTecLOCOAdapter",
    "NormalizedAnomalyDataset",
    "NormalizedSample",
    "SKIPPED_DATASETS_LEDGER",
    "VisAAdapter",
    "discover_dataset_root",
    "get_adapter",
]
