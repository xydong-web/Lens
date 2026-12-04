#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Support-only empirical null calibration, residual whitening, and spatial rendering.

Implements the three training-free stages of LENS (Leave-out Empirical Null Scoring):
  1. Leave-out Residual Estimation (LRE) and physical memory layout (Section 3.3).
  2. Marchenko-Pastur spectral splitting and Residual-Whitened Retrieval (RWR)
     plus covariance ablation controls (Section 3.4, Table 3).
  3. Support-Measured Spatial Rendering (MR): lag-1 Spearman spatial autocorrelation,
     stride-2 Haar MAD noise floor, closed-form color guided filtering, two-scale
     footprint/correlation fusion, and isotropic Gaussian controls (Section 3.5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

CORRELATION_WIDTH_CAP: float = 2.0  # cells (Eq. 9 upper cap)
LATTICE_FOOTPRINT_SIGMA: float = 1.0 / math.sqrt(12.0)  # std of 1-patch uniform box
HAAR_EDGE_FACTOR: float = 3.0  # kappa = 3 sigma edge threshold
QUANTIZATION_NOISE_FLOOR: float = 1.0 / (255.0 * math.sqrt(12.0))  # 8-bit floor
RIDGE_FRACTION: float = 0.01  # 1% mean eigenvalue ridge control
GAUSSIAN_TRUNCATE: float = 4.0  # matches scipy.ndimage.gaussian_filter default


def grid_coordinates(grid_h: int, grid_w: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return flattened row-major (x, y) patch coordinates for a (grid_h, grid_w) lattice."""
    ys, xs = torch.meshgrid(
        torch.arange(grid_h, device=device, dtype=torch.float32),
        torch.arange(grid_w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return xs.reshape(-1), ys.reshape(-1)


def build_memory_layout(
    num_support: int,
    aug_names: Sequence[str],
    grid_h: int,
    grid_w: int,
    device: torch.device,
    *,
    invert_vflip: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (support_id, physical_x, physical_y) for each token in the support memory.

    Token ordering matches SupportMemoryBank: (support, augmentation, patch_cell).
    Set `invert_vflip=True` to mirror physical y-coordinates under the vertical-flip
    pseudo-view; `False` matches the frozen benchmark coordinate layout (Section 3.3).
    """
    base = torch.arange(grid_h * grid_w, device=device).view(grid_h, grid_w)
    xs0, ys0 = grid_coordinates(grid_h, grid_w, device)
    support_ids: List[torch.Tensor] = []
    coord_x: List[torch.Tensor] = []
    coord_y: List[torch.Tensor] = []

    for s in range(int(num_support)):
        for name in aug_names:
            if name == "rot90":
                idx = torch.rot90(base, 1, dims=(0, 1))
            elif name == "rot180":
                idx = torch.rot90(base, 2, dims=(0, 1))
            elif name == "rot270":
                idx = torch.rot90(base, 3, dims=(0, 1))
            elif name == "hflip":
                idx = torch.flip(base, dims=(1,))
            elif name == "vflip":
                idx = torch.flip(base, dims=(0,))
            else:
                idx = base
            if invert_vflip:
                idx = torch.flip(idx, dims=(0,))
            flat = idx.reshape(-1)
            support_ids.append(torch.full_like(flat, s))
            coord_x.append(xs0[flat])
            coord_y.append(ys0[flat])

    return torch.cat(support_ids), torch.cat(coord_x), torch.cat(coord_y)


# ---------------------------------------------------------------------------
# Stage 2: Residual-Whitened Retrieval (RWR) & covariance controls
# ---------------------------------------------------------------------------
@dataclass
class ResidualWhitener:
    """Category- and view-specific empirical residual whitening operator."""

    basis: torch.Tensor  # (D, r) retained eigenvectors
    inv_eigenvalues: torch.Tensor  # (r,) inverse eigenvalues
    inv_noise_floor: float  # 1 / sigma_v^2 for the isotropic tail (0 for full-spectrum controls)
    c0: float  # median whitened norm of LRE residuals (Eq. 8)
    c1: float  # median leave-out cosine distance (Eq. 8)
    retained_rank: int
    num_lre_samples: int
    noise_floor: float
    effective_rank: float = 0.0
    residual_mean: Optional[torch.Tensor] = None
    spectrum: Optional[torch.Tensor] = None
    correlation_width_cells: Optional[float] = None
    lag1_autocorr: Optional[float] = None
    ridge: Optional[float] = None
    lw_shrinkage: Optional[float] = None


def compute_whitened_norm(residuals: torch.Tensor, whitener: ResidualWhitener) -> torch.Tensor:
    """Evaluate ||r||_{Sigma^{-1}} via the low-rank plus isotropic decomposition (Eq. 6)."""
    proj = residuals @ whitener.basis
    signal_term = (proj * proj * whitener.inv_eigenvalues).sum(dim=-1)
    tail_norm_sq = (residuals * residuals).sum(dim=-1) - (proj * proj).sum(dim=-1)
    return torch.sqrt((signal_term + tail_norm_sq.clamp_min(0.0) * whitener.inv_noise_floor).clamp_min(1e-12))


def compute_feature_second_moment(features: torch.Tensor) -> torch.Tensor:
    """Centered feature covariance control (Table 3, Feature source)."""
    xd = features.double()
    xc = xd - xd.mean(dim=0, keepdim=True)
    return (xc.t() @ xc) / float(xd.shape[0])


def ledoit_wolf_shrinkage(samples: torch.Tensor, second_moment: torch.Tensor) -> Tuple[float, float]:
    """Ledoit-Wolf (2004) analytic linear shrinkage intensity toward mu * I."""
    x = samples.double()
    n, d = int(x.shape[0]), int(x.shape[1])
    mu = float(torch.trace(second_moment)) / float(d)
    sq = (x * x).sum(dim=1)
    quad = ((x @ second_moment) * x).sum(dim=1)
    b2 = float((sq * sq).sum() - 2.0 * quad.sum() + float(n) * (second_moment * second_moment).sum()) / float(n * n)
    eye = torch.eye(d, dtype=second_moment.dtype, device=second_moment.device)
    d2 = float(((second_moment - mu * eye) ** 2).sum())
    if d2 <= 0.0:
        return 1.0, mu
    return float(min(1.0, max(0.0, b2 / d2))), mu


def fit_full_spectrum_whitener(
    eigenvalues: torch.Tensor,
    eigenvectors: torch.Tensor,
    *,
    estimator: str,
    samples: Optional[torch.Tensor] = None,
    second_moment: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, float, int, Dict[str, float]]:
    """Full-spectrum whitening controls without Marchenko-Pastur splitting (Table 3)."""
    if estimator == "ridge":
        ridge = RIDGE_FRACTION * float(eigenvalues.mean())
        lam = eigenvalues + ridge
        info = {"ridge": float(ridge)}
    elif estimator == "ledoit_wolf":
        if samples is None or second_moment is None:
            raise ValueError("Ledoit-Wolf shrinkage requires samples and second_moment")
        delta, mu = ledoit_wolf_shrinkage(samples, second_moment)
        lam = (1.0 - delta) * eigenvalues + delta * mu
        info = {"lw_shrinkage": float(delta), "lw_target_mu": float(mu)}
    else:
        raise ValueError(f"Unknown full-spectrum covariance estimator: {estimator!r}")

    basis = eigenvectors.float()
    inv_lam = (1.0 / lam.clamp_min(1e-12)).float()
    return basis, inv_lam, 0.0, int(eigenvalues.numel()), info


@torch.no_grad()
def fit_residual_whitener(
    memory: torch.Tensor,
    support_ids: torch.Tensor,
    coord_x: torch.Tensor,
    coord_y: torch.Tensor,
    *,
    leave_out_radius: int = 3,
    max_lre_samples: int = 4096,
    chunk_size: int = 256,
    pqw_residuals: Optional[torch.Tensor] = None,
    cov_source: str = "residual",
    cov_estimator: str = "mp",
) -> ResidualWhitener:
    """Estimate the empirical null covariance (LRE + optional PQW) and fit RWR (Eqs. 2-8)."""
    m_tot, dim = int(memory.shape[0]), int(memory.shape[1])
    device = memory.device
    if m_tot > int(max_lre_samples):
        idx = torch.linspace(0, m_tot - 1, int(max_lre_samples), device=device).round().long().unique()
    else:
        idx = torch.arange(m_tot, device=device)

    nn_list: List[torch.Tensor] = []
    sim_list: List[torch.Tensor] = []
    for start in range(0, int(idx.numel()), int(chunk_size)):
        ii = idx[start : start + int(chunk_size)]
        sim = memory[ii] @ memory.t()
        excl = (
            (support_ids[ii][:, None] == support_ids[None, :])
            & ((coord_x[ii][:, None] - coord_x[None, :]).abs() <= float(leave_out_radius))
            & ((coord_y[ii][:, None] - coord_y[None, :]).abs() <= float(leave_out_radius))
        )
        sim = sim.masked_fill(excl, -2.0)
        vals, best_j = sim.max(dim=1)
        nn_list.append(best_j)
        sim_list.append(vals)

    nn_idx = torch.cat(nn_list)
    s_nn = torch.cat(sim_list)
    valid = s_nn > -1.5
    residuals = (memory[idx] - memory[nn_idx])[valid]
    s_nn = s_nn[valid]
    n_lre = int(residuals.shape[0])
    if n_lre < 16:
        raise RuntimeError(f"Too few valid leave-out residuals ({n_lre}) to calibrate RWR.")

    if cov_source not in ("residual", "feature") or cov_estimator not in ("mp", "ledoit_wolf", "ridge"):
        raise ValueError(f"Unsupported covariance control: source={cov_source!r}, estimator={cov_estimator!r}")

    if cov_source == "feature":
        if pqw_residuals is not None and int(pqw_residuals.shape[0]) > 0:
            raise ValueError("Feature covariance control is defined without PQW residuals.")
        cov = compute_feature_second_moment(memory[idx][valid])
    else:
        cov = (residuals.t() @ residuals).double() / float(n_lre)

    if pqw_residuals is not None and int(pqw_residuals.shape[0]) > 0:
        cov = cov + (pqw_residuals.t() @ pqw_residuals).double() / float(pqw_residuals.shape[0])

    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.clamp_min(1e-12)
    noise_floor = float(evals.median())

    extra_info: Dict[str, float] = {}
    if cov_estimator == "mp":
        mp_edge = noise_floor * (1.0 + math.sqrt(float(dim) / float(n_lre))) ** 2
        keep = evals > mp_edge
        rank = int(min(int(keep.sum()), dim // 2))
        if rank > 0:
            order = torch.argsort(evals, descending=True)[:rank]
            basis = evecs[:, order].float()
            inv_lam = (1.0 / evals[order]).float()
        else:
            basis = torch.zeros((dim, 1), device=device)
            inv_lam = torch.zeros((1,), device=device)
        inv_noise_floor = float(1.0 / noise_floor)
    else:
        estimator_rows = residuals
        if cov_source == "feature":
            estimator_rows = memory[idx][valid].double()
            estimator_rows = estimator_rows - estimator_rows.mean(dim=0, keepdim=True)
        basis, inv_lam, inv_noise_floor, rank, extra_info = fit_full_spectrum_whitener(
            evals,
            evecs,
            estimator=cov_estimator,
            samples=estimator_rows,
            second_moment=cov,
        )

    whitener = ResidualWhitener(
        basis=basis,
        inv_eigenvalues=inv_lam,
        inv_noise_floor=inv_noise_floor,
        c0=1.0,
        c1=1.0,
        retained_rank=rank,
        num_lre_samples=n_lre,
        noise_floor=noise_floor,
        ridge=extra_info.get("ridge"),
        lw_shrinkage=extra_info.get("lw_shrinkage"),
    )

    lre_norms = compute_whitened_norm(residuals, whitener)
    whitener.c0 = float(lre_norms.median().clamp_min(1e-6))
    whitener.c1 = float((1.0 - s_nn).median().clamp_min(1e-6))
    whitener.residual_mean = residuals.mean(dim=0).detach().cpu()
    whitener.spectrum = evals.detach().cpu()
    probs = evals / evals.sum()
    whitener.effective_rank = float(torch.exp(-(probs * probs.log()).sum()))
    return whitener


@torch.no_grad()
def score_residual_whitened(
    query_tokens: torch.Tensor,
    memory: torch.Tensor,
    whitener: ResidualWhitener,
    *,
    shortlist_size: int = 8,
) -> torch.Tensor:
    """Shortlist top-L cosine neighbors, re-rank by whitened norm, and match cosine units (Eqs. 7-8)."""
    sim = query_tokens @ memory.t()
    k = int(min(int(shortlist_size), int(memory.shape[0])))
    _, idx = sim.topk(k, dim=1)
    candidates = memory[idx]
    residuals = query_tokens[:, None, :] - candidates
    wn = compute_whitened_norm(residuals, whitener)
    return wn.min(dim=1).values / whitener.c0 * whitener.c1


@torch.no_grad()
def compute_leave_out_rwr_scores(
    memory: torch.Tensor,
    support_ids: torch.Tensor,
    coord_x: torch.Tensor,
    coord_y: torch.Tensor,
    whitener: ResidualWhitener,
    *,
    index: Optional[torch.Tensor] = None,
    leave_out_radius: int = 3,
    max_lre_samples: int = 4096,
    chunk_size: int = 256,
    shortlist_size: int = 8,
) -> torch.Tensor:
    """Compute leave-out RWR scores on selected support memory indices."""
    m_tot = int(memory.shape[0])
    device = memory.device
    if index is None:
        if m_tot > int(max_lre_samples):
            index = torch.linspace(0, m_tot - 1, int(max_lre_samples), device=device).round().long().unique()
        else:
            index = torch.arange(m_tot, device=device)

    k = int(min(int(shortlist_size), m_tot))
    outs: List[torch.Tensor] = []
    for start in range(0, int(index.numel()), int(chunk_size)):
        ii = index[start : start + int(chunk_size)]
        q = memory[ii]
        sim = q @ memory.t()
        excl = (
            (support_ids[ii][:, None] == support_ids[None, :])
            & ((coord_x[ii][:, None] - coord_x[None, :]).abs() <= float(leave_out_radius))
            & ((coord_y[ii][:, None] - coord_y[None, :]).abs() <= float(leave_out_radius))
        )
        sim = sim.masked_fill(excl, -2.0)
        vals, idx = sim.topk(k, dim=1)
        residuals = q[:, None, :] - memory[idx]
        wn = compute_whitened_norm(residuals, whitener)
        wn = torch.where(vals > -1.5, wn, torch.full_like(wn, float("inf")))
        outs.append(wn.min(dim=1).values / whitener.c0 * whitener.c1)
    return torch.cat(outs)


# ---------------------------------------------------------------------------
# Stage 3: Support-Measured Spatial Rendering (MR) & smoothing controls
# ---------------------------------------------------------------------------
def correlation_width_from_autocorr(rho1: float, *, max_width: float = CORRELATION_WIDTH_CAP) -> float:
    """Convert lag-1 autocorrelation rho1 to Gaussian correlation width in patch cells (Eq. 9)."""
    rho_clamped = float(min(max(rho1, 0.02), 0.98))
    return float(min(1.0 / (2.0 * math.sqrt(-math.log(rho_clamped))), float(max_width)))


def measure_field_correlation_width(field: torch.Tensor) -> Tuple[float, float]:
    """Measure (sigma_c in cells, lag-1 Spearman autocorrelation) of a support null field (S, gh, gw)."""
    if field.ndim == 4:
        field = field[:, 0]
    gh, gw = int(field.shape[-2]), int(field.shape[-1])
    rhos: List[torch.Tensor] = []
    for f in field:
        ranks = f.reshape(-1).argsort().argsort().float().view(gh, gw)
        ranks = (ranks - ranks.mean()) / ranks.std().clamp_min(1e-6)
        rho_h = (ranks[:, :-1] * ranks[:, 1:]).mean()
        rho_v = (ranks[:-1, :] * ranks[1:, :]).mean()
        rhos.append(0.5 * (rho_h + rho_v))
    rho1 = float(torch.stack(rhos).mean())
    return correlation_width_from_autocorr(rho1), rho1


@torch.no_grad()
def measure_rwr_correlation_width(
    memory: torch.Tensor,
    support_ids: torch.Tensor,
    coord_x: torch.Tensor,
    coord_y: torch.Tensor,
    whitener: ResidualWhitener,
    num_support: int,
    num_aug: int,
    identity_aug_idx: int,
    grid_h: int,
    grid_w: int,
    *,
    leave_out_radius: int = 3,
    shortlist_size: int = 8,
) -> Tuple[float, float]:
    """Measure correlation width of the support leave-out RWR null field (Section 3.5)."""
    n_cells = int(grid_h * grid_w)
    idx = torch.cat(
        [
            (s * int(num_aug) + int(identity_aug_idx)) * n_cells + torch.arange(n_cells, device=memory.device)
            for s in range(int(num_support))
        ]
    )
    scores = compute_leave_out_rwr_scores(
        memory,
        support_ids,
        coord_x,
        coord_y,
        whitener,
        index=idx,
        leave_out_radius=leave_out_radius,
        shortlist_size=shortlist_size,
    )
    finite = torch.isfinite(scores)
    scores = torch.where(finite, scores, scores[finite].median())
    field = scores.view(int(num_support), int(grid_h), int(grid_w))
    return measure_field_correlation_width(field)


@torch.no_grad()
def measure_cosine_correlation_width(
    memory: torch.Tensor,
    support_ids: torch.Tensor,
    coord_x: torch.Tensor,
    coord_y: torch.Tensor,
    num_support: int,
    num_aug: int,
    identity_aug_idx: int,
    grid_h: int,
    grid_w: int,
    *,
    leave_out_radius: int = 3,
    chunk_size: int = 256,
) -> Tuple[float, float]:
    """Measure correlation width of the support leave-out cosine null field (Table 2 row g)."""
    n_cells = int(grid_h * grid_w)
    idx = torch.cat(
        [
            (s * int(num_aug) + int(identity_aug_idx)) * n_cells + torch.arange(n_cells, device=memory.device)
            for s in range(int(num_support))
        ]
    )
    fields: List[torch.Tensor] = []
    for chunk in idx.split(int(chunk_size)):
        sim = memory[chunk] @ memory.t()
        excl = (
            (support_ids[chunk, None] == support_ids[None, :])
            & ((coord_x[chunk, None] - coord_x[None, :]).abs() <= float(leave_out_radius))
            & ((coord_y[chunk, None] - coord_y[None, :]).abs() <= float(leave_out_radius))
        )
        if bool(excl.all(dim=1).any()):
            raise ValueError("No valid leave-out cosine candidate remains; reduce leave_out_radius.")
        fields.append(1.0 - sim.masked_fill(excl, -2.0).max(dim=1).values)
    field = torch.cat(fields).view(int(num_support), int(grid_h), int(grid_w))
    return measure_field_correlation_width(field)


def denormalize_imagenet_rgb(images_norm: torch.Tensor) -> torch.Tensor:
    """Invert ImageNet normalization: (B, 3, H, W) -> [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, device=images_norm.device, dtype=images_norm.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images_norm.device, dtype=images_norm.dtype).view(1, 3, 1, 1)
    return (images_norm * std + mean).clamp(0.0, 1.0)


def estimate_haar_noise_sigma(rgb01: torch.Tensor) -> torch.Tensor:
    """Donoho MAD noise estimator from stride-2 Haar diagonal subband, floored at 8-bit quantization."""
    lum = rgb01.mean(dim=1, keepdim=True)
    h2, w2 = (lum.shape[-2] // 2) * 2, (lum.shape[-1] // 2) * 2
    a = lum[:, :, 0:h2:2, 0:w2:2]
    b = lum[:, :, 0:h2:2, 1:w2:2]
    c = lum[:, :, 1:h2:2, 0:w2:2]
    d = lum[:, :, 1:h2:2, 1:w2:2]
    hh = (a - b - c + d) * 0.5
    sigma = hh.abs().flatten(1).median(dim=1).values / 0.6745
    return sigma.clamp_min(QUANTIZATION_NOISE_FLOOR)


def box_radius_from_sigma(sigma_px: float) -> int:
    """Integer box radius w whose discrete uniform variance w(w+1)/3 matches sigma_px^2."""
    r = -0.5 + math.sqrt(0.25 + 3.0 * float(sigma_px) ** 2)
    return max(1, int(round(r)))


def _box_mean(x: torch.Tensor, radius: int) -> torch.Tensor:
    r = int(radius)
    return F.avg_pool2d(x, kernel_size=2 * r + 1, stride=1, padding=r, count_include_pad=False)


def color_guided_filter(guide: torch.Tensor, score_map: torch.Tensor, radius: int, eps: float) -> torch.Tensor:
    """Closed-form 3-channel color guided filter (He et al., TPAMI 2013).

    Args:
      guide: (B, 3, H, W) RGB query image in [0, 1]
      score_map: (B, 1, H, W) unrendered anomaly map
      radius: box half-width in pixels
      eps: regularization floor (kappa * sigma_noise)^2
    """
    b, _, h, w = guide.shape
    mean_i = _box_mean(guide, radius)
    mean_p = _box_mean(score_map, radius)
    cov_ip = _box_mean(guide * score_map, radius) - mean_i * mean_p

    mean_ii = torch.stack(
        [
            _box_mean(guide[:, i : i + 1] * guide[:, j : j + 1], radius)[:, 0]
            for i in range(3)
            for j in range(3)
        ],
        dim=1,
    ).view(b, 3, 3, h, w)
    var_i = mean_ii - mean_i.unsqueeze(2) * mean_i.unsqueeze(1)
    var_i = var_i + float(eps) * torch.eye(3, device=guide.device, dtype=guide.dtype).view(1, 3, 3, 1, 1)

    sig = var_i.permute(0, 3, 4, 1, 2).reshape(-1, 3, 3)
    rhs = cov_ip.permute(0, 2, 3, 1).reshape(-1, 3, 1)
    coeff_a = torch.linalg.solve(sig, rhs).reshape(b, h, w, 3).permute(0, 3, 1, 2)
    coeff_b = mean_p - (coeff_a * mean_i).sum(dim=1, keepdim=True)
    return (_box_mean(coeff_a, radius) * guide).sum(dim=1, keepdim=True) + _box_mean(coeff_b, radius)


def guided_filter_render(
    raw_pixel_map: torch.Tensor,
    images_norm: torch.Tensor,
    sigma_cells: float,
    patch_size: int,
    *,
    haar_edge_factor: float = HAAR_EDGE_FACTOR,
    radius_override: Optional[int] = None,
) -> Tuple[torch.Tensor, int, float]:
    """Single-scale color-guided rendering with noise-adaptive regularization."""
    guide = denormalize_imagenet_rgb(images_norm.to(raw_pixel_map.dtype))
    if guide.shape[-2:] != raw_pixel_map.shape[-2:]:
        guide = F.interpolate(guide, size=raw_pixel_map.shape[-2:], mode="bilinear", align_corners=False)
    eps = (float(haar_edge_factor) * estimate_haar_noise_sigma(guide)) ** 2
    radius = (
        int(radius_override)
        if radius_override is not None
        else box_radius_from_sigma(float(sigma_cells) * float(patch_size))
    )
    outs = [
        color_guided_filter(guide[i : i + 1], raw_pixel_map[i : i + 1], radius, float(eps[i]))
        for i in range(raw_pixel_map.shape[0])
    ]
    return torch.cat(outs, dim=0), radius, float(eps.mean())


def measured_two_scale_render(
    raw_pixel_map: torch.Tensor,
    images_norm: torch.Tensor,
    corr_width_cells: float,
    patch_size: int,
    *,
    haar_edge_factor: float = HAAR_EDGE_FACTOR,
    fixed_second_radius_px: Optional[int] = None,
) -> Tuple[torch.Tensor, int, int, float]:
    """Two-scale support-measured color-guided rendering (Eq. 10).

    Takes the pixel-wise maximum of:
      - Footprint branch at w_fp = box_radius(patch_size / sqrt(12)) (= 7 px at P = 14)
      - Correlation branch at w_c = box_radius(patch_size * sigma_c) (or fixed_second_radius_px)
    """
    fp_map, r_fp, eps_mean = guided_filter_render(
        raw_pixel_map,
        images_norm,
        LATTICE_FOOTPRINT_SIGMA,
        patch_size,
        haar_edge_factor=haar_edge_factor,
    )
    corr_map, r_corr, _ = guided_filter_render(
        raw_pixel_map,
        images_norm,
        corr_width_cells,
        patch_size,
        haar_edge_factor=haar_edge_factor,
        radius_override=fixed_second_radius_px,
    )
    return torch.maximum(fp_map, corr_map), r_fp, r_corr, eps_mean


# ---------------------------------------------------------------------------
# Isotropic Gaussian smoothing controls (Table 2 row d, Fig. 5, Table S3/S5)
# ---------------------------------------------------------------------------
def _gaussian_kernel_1d(sigma: float, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, int]:
    radius = int(GAUSSIAN_TRUNCATE * float(sigma) + 0.5)
    t = torch.arange(-radius, radius + 1, device=device, dtype=torch.float64)
    kernel = torch.exp(-0.5 * (t / float(sigma)) ** 2)
    return (kernel / kernel.sum()).to(dtype), radius


def _pad_scipy_reflect(x: torch.Tensor, radius: int, dim: int) -> torch.Tensor:
    """SciPy 'reflect' padding (d c b a | a b c d | d c b a) repeating boundary samples."""
    n = int(x.shape[dim])
    if radius > n:
        idx = torch.arange(-radius, n + radius, device=x.device).remainder(2 * n)
        idx = torch.where(idx < n, idx, 2 * n - 1 - idx)
        return x.index_select(dim, idx)
    flipped = x.flip(dim)
    return torch.cat([flipped.narrow(dim, n - radius, radius), x, flipped.narrow(dim, 0, radius)], dim=dim)


def isotropic_gaussian_blur_px(score_map: torch.Tensor, sigma_px: float) -> torch.Tensor:
    """Separable pixel-space Gaussian blur matching scipy.ndimage.gaussian_filter(mode='reflect', truncate=4)."""
    if float(sigma_px) <= 0.0:
        return score_map
    kernel, radius = _gaussian_kernel_1d(sigma_px, score_map.device, score_map.dtype)
    y = F.conv2d(_pad_scipy_reflect(score_map, radius, -1), kernel.view(1, 1, 1, -1))
    return F.conv2d(_pad_scipy_reflect(y, radius, -2), kernel.view(1, 1, -1, 1))


def isotropic_gaussian_blur_patch(patch_map: torch.Tensor, sigma_cells: float) -> torch.Tensor:
    """Separable patch-grid Gaussian blur (3-sigma truncation, reflect padding) for Table S3/S5 control."""
    if float(sigma_cells) <= 0.0:
        return patch_map
    radius = max(1, int(math.ceil(3.0 * float(sigma_cells))))
    x = torch.arange(-radius, radius + 1, device=patch_map.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / float(sigma_cells)) ** 2)
    k = (k / k.sum()).to(patch_map.dtype)
    y = F.pad(patch_map, (radius, radius, radius, radius), mode="reflect")
    y = F.conv2d(y, k.view(1, 1, 1, -1))
    return F.conv2d(y, k.view(1, 1, -1, 1))
