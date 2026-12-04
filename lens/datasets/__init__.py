"""Industrial anomaly detection dataset loaders (MVTec-AD, VisA, Real-IAD, MVTec LOCO)."""

from lens.datasets.industrial import (
    IndustrialSample,
    IndustrialTestDataset,
    build_lens_transforms,
    list_categories,
    load_support_tensors,
    sample_support_images,
    stratified_subsample_indices,
)

__all__ = [
    "IndustrialSample",
    "IndustrialTestDataset",
    "build_lens_transforms",
    "list_categories",
    "load_support_tensors",
    "sample_support_images",
    "stratified_subsample_indices",
]
