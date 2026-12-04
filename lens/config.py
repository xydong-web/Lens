#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Configuration dataclasses and paper-aligned method presets for LENS."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple


DEFAULT_WEIGHT_FILENAMES: Dict[str, str] = {
    "small": "dinov2_vits14_reg4_pretrain.pth",
    "base": "dinov2_vitb14_reg4_pretrain.pth",
    "large": "dinov2_vitl14_reg4_pretrain.pth",
}


def default_layers_for_arch(arch: str) -> Tuple[int, ...]:
    """Return 0-indexed middle-layer transformer block indices for DINOv2-R.

    - ViT-S/14-R, ViT-B/14-R (12 blocks): middle 8 layers [2..9].
    - ViT-L/14-R (24 blocks): middle 15 layers [4..18].
    """
    if arch in ("small", "base"):
        return (2, 3, 4, 5, 6, 7, 8, 9)
    if arch == "large":
        return tuple(range(4, 19))
    raise ValueError(f"Unsupported DINOv2 architecture: {arch!r}")


def num_blocks_for_arch(arch: str) -> int:
    if arch in ("small", "base"):
        return 12
    if arch == "large":
        return 24
    raise ValueError(f"Unsupported DINOv2 architecture: {arch!r}")


@dataclass(frozen=True)
class DinoV2Config:
    """Frozen DINOv2(-R) ViT backbone configuration."""

    arch: Literal["small", "base", "large"] = "large"
    patch_size: int = 14
    with_register_tokens: bool = True
    num_register_tokens: int = 4
    img_size: int = 518
    weights_path: Optional[Path] = None


RenderMode = Literal[
    "none",
    "measured_guided_two_scale",
    "measured_guided_corr",
    "measured_guided_footprint",
    "measured_gaussian_px",
    "measured_gaussian_patch",
    "fixed_gaussian_px",
    "fixed_guided_two_scale",
]


@dataclass(frozen=True)
class LENSConfig:
    """Complete configuration for LENS (Leave-out Empirical Null Scoring).

    Defaults correspond to the full LENS configuration evaluated in the paper
    (DINOv2-R ViT-L/14, LRE + PQW, Marchenko-Pastur RWR, two-scale MR).
    """

    # Backbone & support memory bank
    encoder: DinoV2Config = DinoV2Config()
    memory_bank_batch_size: int = 4
    selected_layers: Tuple[int, ...] = tuple(range(4, 19))
    layer_groups: Optional[Tuple[Tuple[int, ...], ...]] = None
    layer_fusion: Literal["mean", "concat"] = "mean"
    apply_encoder_norm: bool = False

    # Support augmentation & pseudo multi-view retrieval
    support_augmentations: Tuple[str, ...] = ("none", "rot90", "rot180", "rot270")
    query_views: Tuple[str, ...] = ("none", "pos_clamp", "yflip")
    view_aggregation: Literal["sum", "mean", "median"] = "sum"
    knn_k: int = 1

    # Stage 1: Leave-out Residual Estimation (LRE) & Pseudo-Query Warping (PQW)
    scoring_mode: Literal["cosine", "rwr"] = "rwr"
    leave_out_radius: int = 3
    max_lre_samples: int = 4096
    use_pqw: bool = True
    pqw_num_warps: int = 8
    pqw_amplitude: float = 1.0
    pqw_seed: int = 20261024
    pqw_max_residuals: int = 8192
    affine_rotate_deg: float = 15.0
    affine_translate_frac: float = 0.1
    affine_scale_min: float = 0.9
    affine_scale_max: float = 1.2
    # Default False reproduces the frozen benchmark coordinate layout documented in
    # Section 3.3 and Supplementary Section S-I. Set True for view-aware yflip layout.
    invert_vflip_layout: bool = False

    # Stage 2: Residual-Whitened Retrieval (RWR) & covariance controls
    shortlist_size: int = 8
    cov_source: Literal["residual", "feature"] = "residual"
    cov_estimator: Literal["mp", "ledoit_wolf", "ridge"] = "mp"

    # Stage 3: Support-Measured Spatial Rendering (MR) & rendering controls
    render_mode: RenderMode = "measured_guided_two_scale"
    haar_edge_factor: float = 3.0
    fixed_gaussian_sigma_px: float = 0.0
    fixed_guided_radius_px: int = 0

    # Image scoring & evaluation resolution
    topk_percent: float = 0.01
    metric_resolution: int = 256


# Paper Table 2 rows (a)-(i) + Supplementary per-view patch-Gaussian control.
LENS_PRESETS: Dict[str, Dict[str, object]] = {
    "baseline": {
        "scoring_mode": "cosine",
        "use_pqw": False,
        "render_mode": "none",
    },
    "rwr": {
        "scoring_mode": "rwr",
        "use_pqw": False,
        "render_mode": "none",
    },
    "rwr_pqw": {
        "scoring_mode": "rwr",
        "use_pqw": True,
        "render_mode": "none",
    },
    "rwr_pqw_gaussian": {
        "scoring_mode": "rwr",
        "use_pqw": True,
        "render_mode": "measured_gaussian_px",
    },
    "lens": {
        "scoring_mode": "rwr",
        "use_pqw": True,
        "render_mode": "measured_guided_two_scale",
    },
    "lens_no_pqw": {
        "scoring_mode": "rwr",
        "use_pqw": False,
        "render_mode": "measured_guided_two_scale",
    },
    "baseline_mr": {
        "scoring_mode": "cosine",
        "use_pqw": False,
        "render_mode": "measured_guided_two_scale",
    },
    "lens_corr_only": {
        "scoring_mode": "rwr",
        "use_pqw": True,
        "render_mode": "measured_guided_corr",
    },
    "lens_fp_only": {
        "scoring_mode": "rwr",
        "use_pqw": True,
        "render_mode": "measured_guided_footprint",
    },
    "rwr_pqw_patch_gaussian": {
        "scoring_mode": "rwr",
        "use_pqw": True,
        "render_mode": "measured_gaussian_patch",
    },
}


def validate_lens_config(cfg: LENSConfig) -> None:
    """Validate parameter invariants before model construction or inference."""
    if int(cfg.leave_out_radius) < 0:
        raise ValueError(f"leave_out_radius must be >= 0, got {cfg.leave_out_radius}")
    if int(cfg.shortlist_size) < 1 or int(cfg.max_lre_samples) < 1:
        raise ValueError("shortlist_size and max_lre_samples must be >= 1")
    if int(cfg.pqw_num_warps) < 0:
        raise ValueError("pqw_num_warps must be >= 0")
    if not (0.0 < float(cfg.pqw_amplitude) < 5.0):
        raise ValueError("pqw_amplitude must lie in (0, 5)")
    if float(cfg.haar_edge_factor) <= 0.0:
        raise ValueError("haar_edge_factor must be > 0")
    if cfg.scoring_mode not in ("cosine", "rwr"):
        raise ValueError(f"Unknown scoring_mode: {cfg.scoring_mode!r}")
    if cfg.cov_source not in ("residual", "feature"):
        raise ValueError(f"Unknown cov_source: {cfg.cov_source!r}")
    if cfg.cov_estimator not in ("mp", "ledoit_wolf", "ridge"):
        raise ValueError(f"Unknown cov_estimator: {cfg.cov_estimator!r}")
    if cfg.scoring_mode == "cosine" and cfg.use_pqw:
        raise ValueError("Pseudo-Query Warping (use_pqw=True) requires scoring_mode='rwr'")
    if cfg.cov_source == "feature" and cfg.use_pqw and int(cfg.pqw_num_warps) > 0:
        raise ValueError("Feature covariance control is defined without PQW (set use_pqw=False)")
    if cfg.render_mode == "fixed_gaussian_px" and float(cfg.fixed_gaussian_sigma_px) <= 0.0:
        raise ValueError("render_mode='fixed_gaussian_px' requires fixed_gaussian_sigma_px > 0")
    if cfg.render_mode == "fixed_guided_two_scale" and int(cfg.fixed_guided_radius_px) < 1:
        raise ValueError("render_mode='fixed_guided_two_scale' requires fixed_guided_radius_px >= 1")
    if cfg.render_mode == "measured_gaussian_patch" and cfg.scoring_mode != "rwr":
        raise ValueError("render_mode='measured_gaussian_patch' requires scoring_mode='rwr'")
    if cfg.render_mode == "measured_gaussian_px" and cfg.scoring_mode != "rwr":
        raise ValueError("render_mode='measured_gaussian_px' requires scoring_mode='rwr'")
    if int(cfg.knn_k) < 1:
        raise ValueError("knn_k must be >= 1")
    if not (0.0 < float(cfg.topk_percent) <= 1.0):
        raise ValueError("topk_percent must lie in (0, 1]")


def build_lens_config(
    method: str = "lens",
    *,
    arch: Literal["small", "base", "large"] = "large",
    weights_path: Optional[Path] = None,
    **overrides: object,
) -> LENSConfig:
    """Construct a validated LENSConfig from a named paper preset plus optional overrides."""
    key = str(method).strip().lower()
    if key not in LENS_PRESETS:
        raise ValueError(f"Unknown method preset {method!r}; valid: {tuple(LENS_PRESETS)}")
    encoder = DinoV2Config(arch=arch, weights_path=weights_path)
    fields: Dict[str, object] = {
        "encoder": encoder,
        "selected_layers": default_layers_for_arch(arch),
    }
    fields.update(LENS_PRESETS[key])
    fields.update(overrides)
    cfg = replace(LENSConfig(), **fields)  # type: ignore[arg-type]
    validate_lens_config(cfg)
    return cfg
