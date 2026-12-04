#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluation metrics for image-level detection, pixel-level localization, PRO, and AUPRO@0.3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage import measure
from skimage.morphology import skeletonize
from sklearn.metrics import auc, average_precision_score, roc_auc_score


@dataclass(frozen=True)
class AnomalyMetrics:
    image_auroc: float
    image_ap: float
    pixel_auroc: float
    pixel_ap: float
    pixel_pro: float
    aupro_03: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "image_auroc": float(self.image_auroc),
            "image_ap": float(self.image_ap),
            "pixel_auroc": float(self.pixel_auroc),
            "pixel_ap": float(self.pixel_ap),
            "pixel_pro": float(self.pixel_pro),
            "aupro_03": float(self.aupro_03),
        }


def compute_image_metrics(labels: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    """Compute image-level AUROC and Average Precision."""
    labels_arr = np.asarray(labels, dtype=np.int32)
    scores_arr = np.asarray(scores, dtype=np.float64)
    return float(roc_auc_score(labels_arr, scores_arr)), float(average_precision_score(labels_arr, scores_arr))


def compute_pixel_metrics(masks: np.ndarray, amaps: np.ndarray) -> Tuple[float, float]:
    """Compute pixel-level AUROC and Average Precision across all evaluated pixels."""
    masks_flat = np.asarray(masks, dtype=np.uint8).reshape(-1)
    amaps_flat = np.asarray(amaps, dtype=np.float64).reshape(-1)
    return float(roc_auc_score(masks_flat, amaps_flat)), float(average_precision_score(masks_flat, amaps_flat))


def compute_pro(masks: np.ndarray, amaps: np.ndarray, num_th: int = 200, *, connectivity: int = 2) -> float:
    """Standard Per-Region Overlap (PRO) metric over FPR in [0, 0.3) with observed-max FPR normalization."""
    if masks.shape != amaps.shape or masks.ndim != 3:
        raise ValueError("masks and amaps must have matching (N, H, W) shapes")
    unique_vals = np.unique(masks)
    if not set(unique_vals.tolist()).issubset({0, 1}):
        raise ValueError("masks must be binary {0, 1}")

    min_th = float(amaps.min())
    max_th = float(amaps.max())
    if max_th <= min_th:
        return 0.0

    thresholds = np.linspace(min_th, max_th, num=num_th, endpoint=False)
    rows: List[Tuple[float, float]] = []

    inverse_masks = 1 - masks
    inv_sum = float(inverse_masks.sum())
    if inv_sum == 0.0:
        return 0.0

    for th in thresholds:
        binary = (amaps > th).astype(np.uint8)
        pros: List[float] = []
        for binary_amap, mask in zip(binary, masks):
            if mask.sum() == 0:
                continue
            labeled = measure.label(mask, connectivity=int(connectivity))
            for region in measure.regionprops(labeled):
                coords = region.coords
                tp = binary_amap[coords[:, 0], coords[:, 1]].sum()
                pros.append(float(tp) / float(region.area))
        fp = np.logical_and(inverse_masks.astype(bool), binary.astype(bool)).sum()
        fpr = float(fp) / inv_sum
        if fpr < 0.3:
            rows.append((fpr, float(np.mean(pros)) if pros else 0.0))

    if not rows:
        return 0.0
    rows.sort(key=lambda x: x[0])
    fprs = np.array([r[0] for r in rows], dtype=np.float64)
    pros_arr = np.array([r[1] for r in rows], dtype=np.float64)
    if fprs.shape[0] < 2 or np.unique(fprs).shape[0] < 2:
        return 0.0
    if fprs.max() > 0.0:
        fprs = fprs / fprs.max()
    return float(auc(fprs, pros_arr))


def compute_aupro(
    masks: np.ndarray,
    amaps: np.ndarray,
    num_th: int = 200,
    *,
    connectivity: int = 2,
    fpr_limit: float = 0.3,
) -> float:
    """Strict AUPRO@0.3: 200 linear thresholds, explicit connectivity, interpolated crossing at fpr_limit."""
    if masks.shape != amaps.shape or masks.ndim != 3 or not masks.size:
        raise ValueError("Expected matching nonempty (N, H, W) arrays")
    if connectivity not in (1, 2) or num_th < 2 or not (0.0 < fpr_limit <= 1.0):
        raise ValueError("Invalid connectivity, threshold count, or fpr_limit")

    lo, hi = float("inf"), -float("inf")
    for mask, score in zip(masks, amaps):
        if not np.isfinite(score).all() or not np.isin(mask, [0, 1]).all():
            raise ValueError("Finite scores and binary masks are required")
        lo = min(lo, float(score.min()))
        hi = max(hi, float(score.max()))

    thresholds = np.linspace(lo, hi, num_th)
    bg_hist = np.zeros(num_th + 1, dtype=np.float64)
    region_hist = np.zeros_like(bg_hist)
    n_regions = 0

    for mask, score in zip(masks, amaps):
        bins = np.searchsorted(thresholds, score, side="left")
        bg_hist += np.bincount(bins[mask == 0], minlength=num_th + 1)
        labeled = measure.label(mask, connectivity=connectivity)
        for region in measure.regionprops(labeled):
            rr, cc = region.coords.T
            region_hist += np.bincount(bins[rr, cc], minlength=num_th + 1) / float(region.area)
            n_regions += 1

    if bg_hist.sum() == 0 or n_regions == 0:
        raise ValueError("AUPRO requires both background pixels and at least one anomalous component")

    def _curve(hist: np.ndarray) -> np.ndarray:
        tail = np.cumsum(hist[::-1])[::-1]
        return np.r_[0.0, tail[1:][::-1], hist.sum()]

    fpr = _curve(bg_hist) / bg_hist.sum()
    pro = _curve(region_hist) / n_regions
    inside = fpr <= fpr_limit
    x, y = fpr[inside], pro[inside]
    if x[-1] < fpr_limit:
        right = int(np.flatnonzero(~inside)[0])
        left = right - 1
        endpoint = pro[left] + (pro[right] - pro[left]) * (fpr_limit - fpr[left]) / (fpr[right] - fpr[left])
        x = np.r_[x, fpr_limit]
        y = np.r_[y, endpoint]
    return float(auc(x, y) / fpr_limit)


def compute_thin_region_diagnostics(
    mask: np.ndarray,
    amap: np.ndarray,
    sample_id: str,
    *,
    patch_size_pixels: float = 14.0 * 256.0 / 392.0,
) -> List[Dict[str, object]]:
    """Post-hoc component-width and area-stratified localization diagnostics (Figure 6)."""
    background = amap[mask == 0]
    if not background.size:
        return []
    threshold = float(np.quantile(background, 0.99))
    rows: List[Dict[str, object]] = []
    labeled = measure.label(mask, connectivity=2)
    for region in measure.regionprops(labeled):
        rr, cc = region.coords.T
        component = labeled == region.label
        skeleton = skeletonize(component)
        widths = np.maximum(0.0, 2.0 * distance_transform_edt(component)[skeleton] - 1.0)
        width_patches = float(np.median(widths) / patch_size_pixels) if widths.size else 0.0
        fraction = float(region.area / mask.size)
        rows.append(
            {
                "id": sample_id,
                "component": int(region.label),
                "area_fraction": fraction,
                "area_bin": "<1%" if fraction < 0.01 else ("1-5%" if fraction <= 0.05 else ">5%"),
                "median_width_patches": width_patches,
                "width_bin": "<=1" if width_patches <= 1.0 else ("1-2" if width_patches <= 2.0 else ">2"),
                "region_pixel_recall_at_bg_fpr001": float((amap[rr, cc] > threshold).mean()),
                "region_hit_at_bg_fpr001": bool((amap[rr, cc] > threshold).any()),
                "region_mean_response": float(amap[rr, cc].mean()),
                "background_mean_response": float(background.mean()),
                "within_image_bg_q99_threshold": threshold,
            }
        )
    return rows
