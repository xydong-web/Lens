#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-contained CPU smoke and invariant tests for the LENS release package.

Runs without any external dataset or pretrained weights (~2 seconds on CPU).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lens.backbones.dinov2_vit import vit_small
from lens.calibration import (
    QUANTIZATION_NOISE_FLOOR,
    box_radius_from_sigma,
    estimate_haar_noise_sigma,
)
from lens.config import LENS_PRESETS, build_lens_config
from lens.corruptions import apply_query_corruption
from lens.datasets.industrial import stratified_subsample_indices
from lens.detector import LENSDetector
from lens.metrics import compute_aupro, compute_image_metrics, compute_pixel_metrics, compute_pro


class _TinyDeterministicViT(nn.Module):
    """Lightweight ViT-compatible encoder (patch_size=14, dim=32, 6 blocks) for fast CPU tests."""

    def __init__(self, patch_size: int = 14, dim: int = 32, depth: int = 6, num_reg: int = 4) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.num_register_tokens = num_reg
        torch.manual_seed(0)
        self.proj = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.reg_tokens = nn.Parameter(torch.randn(1, num_reg, dim) * 0.02)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, dim),
                    nn.GELU(),
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)

    def prepare_tokens(self, x: torch.Tensor) -> torch.Tensor:
        p = self.proj(x).flatten(2).transpose(1, 2)
        b = x.shape[0]
        return torch.cat([self.cls_token.expand(b, -1, -1), self.reg_tokens.expand(b, -1, -1), p], dim=1)


def _make_synthetic_data() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(12345)
    # 112x112 => 8x8 patch grid at P=14 (fast CPU execution while supporting R=3 exclusion)
    support = torch.randn((2, 3, 112, 112), generator=g)
    query = support[:1] + 0.15 * torch.randn((1, 3, 112, 112), generator=g)
    # Inject a localized synthetic defect patch in the center.
    query[:, :, 42:64, 42:64] += 2.5
    return support, query


def test_all_presets_and_image_score_decoupling() -> None:
    enc = _TinyDeterministicViT()
    support, query = _make_synthetic_data()
    device = torch.device("cpu")

    image_scores = {}
    for preset in LENS_PRESETS:
        cfg = build_lens_config(
            method=preset,
            arch="small",
            selected_layers=(1, 2, 3, 4),
            pqw_num_warps=2,
            leave_out_radius=2,
        )
        det = LENSDetector(cfg, device=device, encoder_override=enc)
        bank = det.build_support_memory(support, category="synthetic")
        amap, score = det.predict(query, bank, category="synthetic")
        assert amap.shape == (1, 1, 112, 112), f"Bad map shape for {preset}: {amap.shape}"
        assert score.shape == (1,) and torch.isfinite(score).all()
        assert torch.isfinite(amap).all()
        image_scores[preset] = float(score.item())

    # Rendering MUST NOT alter image-level scores for the same scoring stage (Section 3.5).
    for variant in ("rwr_pqw", "rwr_pqw_gaussian", "lens", "lens_corr_only", "lens_fp_only", "rwr_pqw_patch_gaussian"):
        diff = abs(image_scores[variant] - image_scores["lens"])
        assert diff < 1e-5, f"Image score decoupling violated for {variant}: diff={diff}"

    assert abs(image_scores["baseline"] - image_scores["baseline_mr"]) < 1e-5
    assert abs(image_scores["rwr"] - image_scores["lens_no_pqw"]) < 1e-5


def test_covariance_radius_and_fixed_render_controls() -> None:
    enc = _TinyDeterministicViT()
    support, query = _make_synthetic_data()
    device = torch.device("cpu")

    # Table 3 covariance controls
    for src, est in (
        ("residual", "mp"),
        ("residual", "ledoit_wolf"),
        ("residual", "ridge"),
        ("feature", "mp"),
        ("feature", "ledoit_wolf"),
        ("feature", "ridge"),
    ):
        cfg = build_lens_config(
            method="rwr",
            arch="small",
            selected_layers=(1, 2, 3, 4),
            cov_source=src,
            cov_estimator=est,
            leave_out_radius=2,
        )
        det = LENSDetector(cfg, device=device, encoder_override=enc)
        bank = det.build_support_memory(support, category="synthetic")
        amap, score = det.predict(query, bank, category="synthetic")
        assert torch.isfinite(amap).all() and torch.isfinite(score).all()

    # Exclusion radii R in {0, 1, 2, 3} + view-aware yflip layout
    for r in (0, 1, 2, 3):
        cfg = build_lens_config(
            method="lens",
            arch="small",
            selected_layers=(1, 2, 3, 4),
            pqw_num_warps=2,
            leave_out_radius=r,
            invert_vflip_layout=(r == 2),
        )
        det = LENSDetector(cfg, device=device, encoder_override=enc)
        bank = det.build_support_memory(support, category="synthetic")
        amap, score = det.predict(query, bank, category="synthetic")
        assert torch.isfinite(amap).all() and torch.isfinite(score).all()

    # Fixed Gaussian & fixed guided-scale rendering controls
    for extra in (
        {"render_mode": "fixed_gaussian_px", "fixed_gaussian_sigma_px": 4.0},
        {"render_mode": "fixed_guided_two_scale", "fixed_guided_radius_px": 12},
    ):
        cfg = build_lens_config(
            method="lens",
            arch="small",
            selected_layers=(1, 2, 3, 4),
            pqw_num_warps=2,
            leave_out_radius=2,
            **extra,
        )
        det = LENSDetector(cfg, device=device, encoder_override=enc)
        bank = det.build_support_memory(support, category="synthetic")
        amap, score = det.predict(query, bank, category="synthetic")
        assert torch.isfinite(amap).all() and torch.isfinite(score).all()


def test_calibration_primitives_and_corruptions() -> None:
    # Footprint box radius at P=14 must be exactly 7 px (Table 5 & Section 3.5).
    assert box_radius_from_sigma(14.0 / math.sqrt(12.0)) == 7

    # Constant image hits the 8-bit quantization floor.
    flat = torch.full((1, 3, 64, 64), 0.5)
    sig = estimate_haar_noise_sigma(flat)
    assert abs(float(sig.item()) - QUANTIZATION_NOISE_FLOOR) < 1e-9

    # Deterministic query corruptions
    pil = Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))
    n1 = np.asarray(apply_query_corruption(pil, "noise", 0.03, "cat/000.png", seed=20261027))
    n2 = np.asarray(apply_query_corruption(pil, "noise", 0.03, "cat/000.png", seed=20261027))
    assert np.array_equal(n1, n2)
    b_img = np.asarray(apply_query_corruption(pil, "brightness", 0.8, "cat/000.png"))
    assert b_img.mean() < 128.0
    j_img = np.asarray(apply_query_corruption(pil, "jpeg", 60, "cat/000.png"))
    assert j_img.shape == (64, 64, 3)


def test_metrics_and_stratified_subsampling() -> None:
    masks = np.zeros((4, 32, 32), dtype=np.uint8)
    masks[2, 10:18, 10:18] = 1
    masks[3, 4:10, 20:26] = 1
    rng = np.random.default_rng(0)
    amaps = masks.astype(np.float32) * 0.8 + rng.uniform(0.0, 0.2, masks.shape).astype(np.float32)
    ia, iap = compute_image_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    pa, pap = compute_pixel_metrics(masks, amaps)
    pro = compute_pro(masks, amaps)
    aupro = compute_aupro(masks, amaps)
    assert ia == 1.0 and iap == 1.0 and pa == 1.0 and pap == 1.0
    assert pro > 0.95 and aupro > 0.95

    labels = [0] * 600 + [1] * 400
    defects = ["good"] * 600 + ["scratch"] * 250 + ["dent"] * 150
    keep = stratified_subsample_indices(labels, defects, n_total=500, min_per_class=8)
    assert len(keep) == 500
    assert keep == stratified_subsample_indices(labels, defects, n_total=500, min_per_class=8)


def test_bundled_dinov2_vit_forward() -> None:
    model = vit_small(patch_size=14, img_size=518, init_values=1e-8, num_register_tokens=4)
    model.eval()
    x = torch.randn((1, 3, 112, 112))
    with torch.no_grad():
        toks = model.prepare_tokens(x)
        # 1 CLS + 4 register + 64 patch tokens = 69
        assert toks.shape == (1, 1 + 4 + 64, 384)


if __name__ == "__main__":
    test_all_presets_and_image_score_decoupling()
    test_covariance_radius_and_fixed_render_controls()
    test_calibration_primitives_and_corruptions()
    test_metrics_and_stratified_subsampling()
    test_bundled_dinov2_vit_forward()
    print("ALL LENS SMOKE TESTS PASSED.")
