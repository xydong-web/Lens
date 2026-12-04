#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LENSDetector: training-free few-shot anomaly detector with Leave-out Empirical Null Scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from lens.backbones.dinov2 import load_dinov2
from lens.calibration import (
    CORRELATION_WIDTH_CAP,
    LATTICE_FOOTPRINT_SIGMA,
    ResidualWhitener,
    build_memory_layout,
    fit_residual_whitener,
    guided_filter_render,
    isotropic_gaussian_blur_patch,
    isotropic_gaussian_blur_px,
    measure_cosine_correlation_width,
    measure_rwr_correlation_width,
    measured_two_scale_render,
    score_residual_whitened,
)
from lens.config import LENSConfig, validate_lens_config


def l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.normalize(x, dim=-1, eps=eps)


def augment_support_images(images: torch.Tensor, aug: str, *, cfg: LENSConfig) -> torch.Tensor:
    """Apply deterministic support-bank geometric augmentations."""
    if aug == "none":
        return images
    if aug == "rot90":
        return torch.rot90(images, k=1, dims=(2, 3))
    if aug == "rot180":
        return torch.rot90(images, k=2, dims=(2, 3))
    if aug == "rot270":
        return torch.rot90(images, k=3, dims=(2, 3))
    if aug == "hflip":
        return torch.flip(images, dims=(3,))
    if aug == "vflip":
        return torch.flip(images, dims=(2,))
    if aug == "affine":
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.functional import affine as tv_affine

        b, _, h, w = images.shape
        outs: List[torch.Tensor] = []
        for i in range(b):
            angle = float(torch.empty(1).uniform_(-cfg.affine_rotate_deg, cfg.affine_rotate_deg).item())
            tx = float(torch.empty(1).uniform_(-cfg.affine_translate_frac, cfg.affine_translate_frac).item() * w)
            ty = float(torch.empty(1).uniform_(-cfg.affine_translate_frac, cfg.affine_translate_frac).item() * h)
            scale = float(torch.empty(1).uniform_(cfg.affine_scale_min, cfg.affine_scale_max).item())
            outs.append(
                tv_affine(
                    images[i],
                    angle=angle,
                    translate=[tx, ty],
                    scale=scale,
                    shear=[0.0, 0.0],
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0.0,
                )
            )
        return torch.stack(outs, dim=0)
    raise ValueError(f"Unknown support augmentation: {aug!r}")


def apply_view_transform(
    images: torch.Tensor, view: str
) -> Tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
    """Apply a pseudo multi-view projection and return (transformed_images, inverse_map_fn)."""
    if view == "none":
        return images, (lambda m: m)
    if view == "pos_clamp":
        return torch.clamp(images, min=0.0), (lambda m: m)
    if view == "neg_clamp":
        return torch.clamp(images, max=0.0), (lambda m: m)
    if view in ("hflip", "xflip"):
        return torch.flip(images, dims=(3,)), (lambda m: torch.flip(m, dims=(3,)))
    if view in ("vflip", "yflip"):
        return torch.flip(images, dims=(2,)), (lambda m: torch.flip(m, dims=(2,)))
    if view in ("rbswap", "rb_swap"):
        return images[:, [2, 1, 0], :, :], (lambda m: m)
    if view == "rot90":
        return torch.rot90(images, k=1, dims=(2, 3)), (lambda m: torch.rot90(m, k=3, dims=(2, 3)))
    if view == "rot180":
        return torch.rot90(images, k=2, dims=(2, 3)), (lambda m: torch.rot90(m, k=2, dims=(2, 3)))
    if view == "rot270":
        return torch.rot90(images, k=3, dims=(2, 3)), (lambda m: torch.rot90(m, k=1, dims=(2, 3)))
    raise ValueError(f"Unknown query view transform: {view!r}")


@torch.no_grad()
def extract_patch_tokens(
    model: torch.nn.Module,
    images: torch.Tensor,
    layers: Sequence[int],
    *,
    apply_norm: bool = False,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Extract CLS token and selected intermediate transformer block patch tokens."""
    max_layer = max(layers)
    want = set(layers)

    if hasattr(model, "prepare_tokens"):
        x = model.prepare_tokens(images)
    elif hasattr(model, "prepare_tokens_with_masks"):
        x = model.prepare_tokens_with_masks(images)
    else:
        raise AttributeError("Backbone must implement prepare_tokens or prepare_tokens_with_masks")

    outs: List[torch.Tensor] = []
    last: Optional[torch.Tensor] = None
    for idx, blk in enumerate(model.blocks):
        x = blk(x)
        if idx <= max_layer:
            if idx in want:
                out = model.norm(x) if apply_norm else x
                last = out
                outs.append(out)
        else:
            break
    if last is None:
        last = model.norm(x) if apply_norm else x

    num_reg = int(getattr(model, "num_register_tokens", 0))
    cls_tokens = last[:, 0, :]
    patch_tokens_per_layer = [o[:, 1 + num_reg :, :] for o in outs]
    return cls_tokens, patch_tokens_per_layer


def fuse_layer_tokens(
    patch_tokens: List[torch.Tensor],
    mode: Literal["mean", "concat"] = "mean",
) -> torch.Tensor:
    """Fuse multi-layer patch tokens and L2-normalize (Eq. 1)."""
    if not patch_tokens:
        raise ValueError("patch_tokens is empty")
    if mode == "mean":
        return l2_normalize(torch.stack(patch_tokens, dim=0).mean(dim=0))
    if mode == "concat":
        return l2_normalize(torch.cat(patch_tokens, dim=-1))
    raise ValueError(f"Unknown layer_fusion mode: {mode!r}")


@dataclass
class SupportMemoryBank:
    """Category-indexed normal patch memory bank built strictly from K normal supports."""

    global_tokens: Dict[str, torch.Tensor]
    support_cls_tokens: Dict[str, torch.Tensor]
    patch_tokens: Dict[Tuple[str, str, int], torch.Tensor]  # (view, category, group_idx) -> (M, D)
    patch_tokens_by_support: Dict[Tuple[str, str, int], torch.Tensor]  # -> (S, A, Np, D)
    grid_hw: Tuple[int, int]
    support_images: Optional[torch.Tensor] = None  # CPU tensor (S, 3, H, W) retained when PQW is enabled


def merge_memory_banks(banks: Sequence[SupportMemoryBank]) -> SupportMemoryBank:
    """Merge single-category banks into one multi-category bank."""
    if not banks:
        raise ValueError("banks is empty")
    global_tokens: Dict[str, torch.Tensor] = {}
    support_cls_tokens: Dict[str, torch.Tensor] = {}
    patch_tokens: Dict[Tuple[str, str, int], torch.Tensor] = {}
    patch_tokens_by_support: Dict[Tuple[str, str, int], torch.Tensor] = {}
    grid_hw = banks[0].grid_hw

    for bank in banks:
        if bank.grid_hw != grid_hw:
            raise ValueError(f"Mismatched patch grids: {bank.grid_hw} vs {grid_hw}")
        global_tokens.update(bank.global_tokens)
        support_cls_tokens.update(bank.support_cls_tokens)
        patch_tokens.update(bank.patch_tokens)
        patch_tokens_by_support.update(bank.patch_tokens_by_support)

    return SupportMemoryBank(
        global_tokens=global_tokens,
        support_cls_tokens=support_cls_tokens,
        patch_tokens=patch_tokens,
        patch_tokens_by_support=patch_tokens_by_support,
        grid_hw=grid_hw,
        support_images=None,
    )


class LENSDetector:
    """Training-free few-shot anomaly detector implementing LENS (Algorithm 1)."""

    def __init__(
        self,
        cfg: LENSConfig,
        device: torch.device,
        *,
        encoder_override: Optional[torch.nn.Module] = None,
    ) -> None:
        validate_lens_config(cfg)
        self.cfg = cfg
        self.device = device
        if encoder_override is not None:
            self.encoder = encoder_override.to(device)
            self.encoder.eval()
        else:
            self.encoder = load_dinov2(cfg.encoder, device=device)

        self._whiteners: Dict[Tuple[int, str, str, int], ResidualWhitener] = {}
        self._cosine_corr_widths: Dict[Tuple[int, str, str, int], Tuple[float, float]] = {}
        self.calibration_stats: Dict[str, List[float]] = {}
        self.last_raw_pixel_map: Optional[torch.Tensor] = None

    @property
    def patch_size(self) -> int:
        return int(getattr(self.encoder, "patch_size", self.cfg.encoder.patch_size))

    def _layer_groups(self) -> Tuple[Tuple[int, ...], ...]:
        return self.cfg.layer_groups if self.cfg.layer_groups is not None else (self.cfg.selected_layers,)

    def _record_stat(self, key: str, value: float) -> None:
        self.calibration_stats.setdefault(key, []).append(float(value))

    def _needs_corr_width(self) -> bool:
        return self.cfg.render_mode in (
            "measured_guided_two_scale",
            "measured_guided_corr",
            "measured_gaussian_px",
            "measured_gaussian_patch",
        )

    @torch.no_grad()
    def build_support_memory(
        self,
        support_images: torch.Tensor,
        category: str,
        *,
        global_pick: Literal["first", "mean"] = "first",
    ) -> SupportMemoryBank:
        """Build the normal support patch memory bank for one category."""
        support_cpu = support_images.detach().cpu()
        num_sup = int(support_cpu.shape[0])
        if num_sup < 1:
            raise ValueError("support_images must contain at least one normal image")

        chunk_size = int(self.cfg.memory_bank_batch_size)
        if chunk_size <= 0:
            chunk_size = num_sup

        def _chunks():
            for start in range(0, num_sup, chunk_size):
                yield start, min(start + chunk_size, num_sup)

        cls_chunks: List[torch.Tensor] = []
        for start, end in _chunks():
            x_chunk = support_cpu[start:end].to(self.device)
            cls_chunk, _ = extract_patch_tokens(
                self.encoder,
                x_chunk,
                layers=[max(self.cfg.selected_layers)],
                apply_norm=bool(self.cfg.apply_encoder_norm),
            )
            cls_chunks.append(cls_chunk)
        cls_all = l2_normalize(torch.cat(cls_chunks, dim=0))
        if global_pick == "first":
            global_token = cls_all[0]
        elif global_pick == "mean":
            global_token = l2_normalize(cls_all.mean(dim=0, keepdim=True))[0]
        else:
            raise ValueError(f"Unknown global_pick: {global_pick!r}")

        patch_tokens: Dict[Tuple[str, str, int], torch.Tensor] = {}
        patch_tokens_by_support: Dict[Tuple[str, str, int], torch.Tensor] = {}
        groups = self._layer_groups()
        all_layers = tuple(sorted({layer for g in groups for layer in g}))

        for view in self.cfg.query_views:
            for gi, group_layers in enumerate(groups):
                aug_per_support: List[torch.Tensor] = []
                for aug in self.cfg.support_augmentations:
                    aug_chunks: List[torch.Tensor] = []
                    for start, end in _chunks():
                        sup_aug = augment_support_images(support_cpu[start:end], aug, cfg=self.cfg)
                        sup_view, _ = apply_view_transform(sup_aug, view=view)
                        sup_view = sup_view.to(self.device)
                        _, per_layer_list = extract_patch_tokens(
                            self.encoder,
                            sup_view,
                            layers=all_layers,
                            apply_norm=bool(self.cfg.apply_encoder_norm),
                        )
                        per_layer = {layer: tok for layer, tok in zip(all_layers, per_layer_list)}
                        fused = fuse_layer_tokens([per_layer[layer] for layer in group_layers], mode=self.cfg.layer_fusion)
                        fused = l2_normalize(fused)
                        aug_chunks.append(fused)
                    aug_per_support.append(torch.cat(aug_chunks, dim=0))

                per = torch.stack(aug_per_support, dim=1)  # (S, A, Np, D)
                patch_tokens[(view, category, int(gi))] = per.reshape(-1, per.shape[-1])
                patch_tokens_by_support[(view, category, int(gi))] = per

        _, _, h, w = support_cpu.shape
        gh, gw = h // self.patch_size, w // self.patch_size
        keep_sup = support_cpu if (self.cfg.use_pqw and int(self.cfg.pqw_num_warps) > 0) else None

        return SupportMemoryBank(
            global_tokens={category: global_token},
            support_cls_tokens={category: cls_all},
            patch_tokens=patch_tokens,
            patch_tokens_by_support=patch_tokens_by_support,
            grid_hw=(gh, gw),
            support_images=keep_sup,
        )

    @torch.no_grad()
    def build_support_memory_multi(
        self,
        support_by_category: Dict[str, torch.Tensor],
        *,
        global_pick: Literal["first", "mean"] = "first",
    ) -> SupportMemoryBank:
        """Build a unified multi-category support memory bank."""
        banks = [
            self.build_support_memory(sup, category=cat, global_pick=global_pick)
            for cat, sup in support_by_category.items()
        ]
        return merge_memory_banks(banks)

    @torch.no_grad()
    def compute_pseudo_query_residuals(
        self,
        bank: SupportMemoryBank,
        view: str,
        category: str,
        group_idx: int,
        memory: torch.Tensor,
    ) -> torch.Tensor:
        """Synthesize benign affine-warped pseudo-queries and collect nearest-neighbor residuals (Eq. 3)."""
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.functional import affine as tv_affine

        sup = bank.support_images
        if sup is None:
            raise RuntimeError("PQW requires support_images to be retained in SupportMemoryBank.")

        cfg = self.cfg
        gen = torch.Generator().manual_seed(int(cfg.pqw_seed))
        n_warps = int(cfg.pqw_num_warps)
        amp = float(cfg.pqw_amplitude)

        def _uniform(lo: float, hi: float) -> float:
            return float(torch.empty(1).uniform_(float(lo), float(hi), generator=gen).item())

        n_sup, _, h_img, w_img = sup.shape
        warped: List[torch.Tensor] = []
        for s in range(int(n_sup)):
            for _ in range(n_warps):
                warped.append(
                    tv_affine(
                        sup[s],
                        angle=amp * _uniform(-cfg.affine_rotate_deg, cfg.affine_rotate_deg),
                        translate=[
                            amp * _uniform(-cfg.affine_translate_frac, cfg.affine_translate_frac) * float(w_img),
                            amp * _uniform(-cfg.affine_translate_frac, cfg.affine_translate_frac) * float(h_img),
                        ],
                        scale=1.0 + amp * (_uniform(cfg.affine_scale_min, cfg.affine_scale_max) - 1.0),
                        shear=[0.0, 0.0],
                        interpolation=InterpolationMode.BILINEAR,
                        fill=0.0,
                    )
                )

        imgs, _ = apply_view_transform(torch.stack(warped, dim=0), view=view)
        groups = self._layer_groups()
        all_layers = tuple(sorted({layer for g in groups for layer in g}))
        tok_chunks: List[torch.Tensor] = []
        for start in range(0, int(imgs.shape[0]), 4):
            x = imgs[start : start + 4].to(self.device)
            _, per_layer_list = extract_patch_tokens(
                self.encoder,
                x,
                layers=all_layers,
                apply_norm=bool(cfg.apply_encoder_norm),
            )
            per_layer = {layer: tok for layer, tok in zip(all_layers, per_layer_list)}
            fused = fuse_layer_tokens([per_layer[layer] for layer in groups[int(group_idx)]], mode=cfg.layer_fusion)
            tok_chunks.append(fused.reshape(-1, fused.shape[-1]))

        t_all = torch.cat(tok_chunks, dim=0)
        max_res = int(cfg.pqw_max_residuals)
        if int(t_all.shape[0]) > max_res:
            sel = torch.linspace(0, int(t_all.shape[0]) - 1, max_res, device=t_all.device).round().long().unique()
            t_all = t_all[sel]

        res_chunks: List[torch.Tensor] = []
        for start in range(0, int(t_all.shape[0]), 2048):
            t = t_all[start : start + 2048]
            nn = (t @ memory.t()).argmax(dim=1)
            res_chunks.append(t - memory[nn])
        return torch.cat(res_chunks, dim=0)

    def _fit_or_get_whitener(
        self,
        bank: SupportMemoryBank,
        view: str,
        category: str,
        group_idx: int,
        memory: torch.Tensor,
    ) -> ResidualWhitener:
        key = (id(bank), str(view), str(category), int(group_idx))
        whitener = self._whiteners.get(key)
        if whitener is not None:
            return whitener

        gh, gw = bank.grid_hw
        per = bank.patch_tokens_by_support[(view, category, int(group_idx))]
        num_sup, num_aug = int(per.shape[0]), int(per.shape[1])
        invert_vflip = bool(self.cfg.invert_vflip_layout) and (view in ("vflip", "yflip"))
        support_ids, coord_x, coord_y = build_memory_layout(
            num_sup,
            self.cfg.support_augmentations,
            gh,
            gw,
            memory.device,
            invert_vflip=invert_vflip,
        )

        pqw_res = (
            self.compute_pseudo_query_residuals(bank, view, category, int(group_idx), memory)
            if (self.cfg.use_pqw and int(self.cfg.pqw_num_warps) > 0)
            else None
        )
        whitener = fit_residual_whitener(
            memory,
            support_ids,
            coord_x,
            coord_y,
            leave_out_radius=int(self.cfg.leave_out_radius),
            max_lre_samples=int(self.cfg.max_lre_samples),
            pqw_residuals=pqw_res,
            cov_source=self.cfg.cov_source,
            cov_estimator=self.cfg.cov_estimator,
        )

        if self._needs_corr_width():
            id_aug_idx = list(self.cfg.support_augmentations).index("none")
            sigma_c, rho1 = measure_rwr_correlation_width(
                memory,
                support_ids,
                coord_x,
                coord_y,
                whitener,
                num_sup,
                num_aug,
                id_aug_idx,
                gh,
                gw,
                leave_out_radius=int(self.cfg.leave_out_radius),
                shortlist_size=int(self.cfg.shortlist_size),
            )
            whitener.correlation_width_cells = sigma_c
            whitener.lag1_autocorr = rho1
            self._record_stat("corr_width_cells", sigma_c)
            self._record_stat("lag1_autocorr", rho1)

        self._whiteners[key] = whitener
        self._record_stat("retained_rank", float(whitener.retained_rank))
        self._record_stat("num_lre_samples", float(whitener.num_lre_samples))
        self._record_stat("c0", whitener.c0)
        self._record_stat("c1", whitener.c1)
        self._record_stat("effective_rank", whitener.effective_rank)
        if whitener.ridge is not None:
            self._record_stat("ridge", whitener.ridge)
        if whitener.lw_shrinkage is not None:
            self._record_stat("lw_shrinkage", whitener.lw_shrinkage)
        return whitener

    def _fit_or_get_cosine_corr_width(
        self,
        bank: SupportMemoryBank,
        view: str,
        category: str,
        group_idx: int,
        memory: torch.Tensor,
    ) -> float:
        key = (id(bank), str(view), str(category), int(group_idx))
        cached = self._cosine_corr_widths.get(key)
        if cached is not None:
            return cached[0]

        gh, gw = bank.grid_hw
        per = bank.patch_tokens_by_support[(view, category, int(group_idx))]
        num_sup, num_aug = int(per.shape[0]), int(per.shape[1])
        invert_vflip = bool(self.cfg.invert_vflip_layout) and (view in ("vflip", "yflip"))
        support_ids, coord_x, coord_y = build_memory_layout(
            num_sup,
            self.cfg.support_augmentations,
            gh,
            gw,
            memory.device,
            invert_vflip=invert_vflip,
        )
        id_aug_idx = list(self.cfg.support_augmentations).index("none")
        sigma_c, rho1 = measure_cosine_correlation_width(
            memory,
            support_ids,
            coord_x,
            coord_y,
            num_sup,
            num_aug,
            id_aug_idx,
            gh,
            gw,
            leave_out_radius=int(self.cfg.leave_out_radius),
        )
        self._cosine_corr_widths[key] = (sigma_c, rho1)
        self._record_stat("cosine_corr_width_cells", sigma_c)
        self._record_stat("cosine_lag1_autocorr", rho1)
        return sigma_c

    @torch.no_grad()
    def fit_category_calibration(self, bank: SupportMemoryBank, category: str) -> None:
        """Explicitly precompute support-only calibration (LRE + PQW + RWR + MR) for a category.

        Calling this method upfront is optional; `predict()` also performs calibration
        lazily on the first query with identical numerical results.
        """
        groups = self._layer_groups()
        for view in self.cfg.query_views:
            for gi in range(len(groups)):
                memory = bank.patch_tokens[(view, category, int(gi))]
                if self.cfg.scoring_mode == "rwr":
                    self._fit_or_get_whitener(bank, view, category, gi, memory)
                elif self._needs_corr_width():
                    self._fit_or_get_cosine_corr_width(bank, view, category, gi, memory)

    def _aggregate_view_maps(self, view_maps: torch.Tensor) -> torch.Tensor:
        agg = str(self.cfg.view_aggregation)
        if agg == "sum":
            return view_maps.sum(dim=0)
        if agg == "mean":
            return view_maps.mean(dim=0)
        if agg == "median":
            return view_maps.median(dim=0).values
        raise ValueError(f"Unknown view_aggregation: {agg!r}")

    def _score_view(
        self,
        query_images: torch.Tensor,
        bank: SupportMemoryBank,
        *,
        category: str,
        view: str,
        corr_widths_out: Dict[str, float],
        raw_patch_out: Optional[Dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        q_view, invert_map = apply_view_transform(query_images, view=view)
        groups = self._layer_groups()
        all_layers = tuple(sorted({layer for g in groups for layer in g}))
        _, per_layer_list = extract_patch_tokens(
            self.encoder,
            q_view,
            layers=all_layers,
            apply_norm=bool(self.cfg.apply_encoder_norm),
        )
        per_layer = {layer: tok for layer, tok in zip(all_layers, per_layer_list)}

        gh, gw = bank.grid_hw
        b_sz = int(query_images.shape[0])
        group_maps: List[torch.Tensor] = []

        for gi, group_layers in enumerate(groups):
            fused = fuse_layer_tokens([per_layer[layer] for layer in group_layers], mode=self.cfg.layer_fusion)
            fused = l2_normalize(fused)
            memory = bank.patch_tokens[(view, category, int(gi))]

            if self.cfg.scoring_mode == "cosine":
                sim = torch.matmul(fused, memory.t())
                k_eff = min(int(self.cfg.knn_k), int(sim.shape[-1]))
                topk_sim = sim.topk(k=k_eff, dim=-1).values.mean(dim=-1)
                amap = (1.0 - topk_sim).reshape(b_sz, 1, gh, gw)
                if self._needs_corr_width():
                    corr_widths_out[str(view)] = self._fit_or_get_cosine_corr_width(
                        bank, view, category, gi, memory
                    )
            else:
                whitener = self._fit_or_get_whitener(bank, view, category, gi, memory)
                d = torch.stack(
                    [
                        score_residual_whitened(
                            fused[i],
                            memory,
                            whitener,
                            shortlist_size=int(self.cfg.shortlist_size),
                        )
                        for i in range(b_sz)
                    ],
                    dim=0,
                )
                if self.cfg.render_mode == "measured_gaussian_patch":
                    raw_patch = d.reshape(b_sz, 1, gh, gw)
                    if raw_patch_out is not None:
                        raw_patch_out[str(view)] = (
                            raw_patch_out[str(view)] + raw_patch if str(view) in raw_patch_out else raw_patch
                        )
                    sigma_v = float(whitener.correlation_width_cells or 0.0)
                    d = torch.stack(
                        [
                            isotropic_gaussian_blur_patch(d[i].reshape(1, 1, gh, gw), sigma_v).reshape(-1)
                            for i in range(b_sz)
                        ],
                        dim=0,
                    )
                if whitener.correlation_width_cells is not None:
                    corr_widths_out[str(view)] = float(whitener.correlation_width_cells)
                amap = d.reshape(b_sz, 1, gh, gw).to(dtype=fused.dtype)

            group_maps.append(amap)

        amap_total = torch.stack(group_maps, dim=0).sum(dim=0)
        _, _, h, w = query_images.shape
        amap_px = F.interpolate(amap_total, size=(h, w), mode="bilinear", align_corners=False)
        return invert_map(amap_px)

    @torch.no_grad()
    def predict(
        self,
        query_images: torch.Tensor,
        bank: SupportMemoryBank,
        category: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict pixel-level anomaly maps (B, 1, H, W) and image-level scores (B,)."""
        query_images = query_images.to(self.device)
        corr_widths: Dict[str, float] = {}
        raw_patch_views: Optional[Dict[str, torch.Tensor]] = (
            {} if self.cfg.render_mode == "measured_gaussian_patch" else None
        )

        view_maps = [
            self._score_view(
                query_images,
                bank,
                category=category,
                view=view,
                corr_widths_out=corr_widths,
                raw_patch_out=raw_patch_views,
            )
            for view in self.cfg.query_views
        ]
        pixel_map = self._aggregate_view_maps(torch.stack(view_maps, dim=0))

        # Image-level scoring always uses the unrendered anomaly map (Section 3.5).
        score_map = pixel_map
        sigma_mean = sum(corr_widths.values()) / max(len(corr_widths), 1) if corr_widths else 0.0
        mode = self.cfg.render_mode

        if mode == "none":
            pass
        elif mode == "measured_gaussian_patch":
            assert raw_patch_views is not None
            _, _, h_q, w_q = pixel_map.shape
            raw_views: List[torch.Tensor] = []
            for view in self.cfg.query_views:
                _, inv_fn = apply_view_transform(query_images, view)
                raw_views.append(
                    inv_fn(F.interpolate(raw_patch_views[str(view)], size=(h_q, w_q), mode="bilinear", align_corners=False))
                )
            score_map = self._aggregate_view_maps(torch.stack(raw_views, dim=0))
        elif mode == "measured_gaussian_px":
            pixel_map = isotropic_gaussian_blur_px(pixel_map, sigma_mean * float(self.patch_size)).to(
                dtype=pixel_map.dtype
            )
            self._record_stat("rendered_sigma_cells", sigma_mean)
        elif mode == "fixed_gaussian_px":
            pixel_map = isotropic_gaussian_blur_px(pixel_map, float(self.cfg.fixed_gaussian_sigma_px)).to(
                dtype=pixel_map.dtype
            )
            self._record_stat("fixed_gaussian_sigma_px", float(self.cfg.fixed_gaussian_sigma_px))
        elif mode == "measured_guided_two_scale":
            pixel_map, r_fp, r_corr, eps_mean = measured_two_scale_render(
                pixel_map,
                query_images,
                sigma_mean,
                self.patch_size,
                haar_edge_factor=float(self.cfg.haar_edge_factor),
            )
            self._record_stat("mr_radius_fp_px", float(r_fp))
            self._record_stat("mr_radius_corr_px", float(r_corr))
            self._record_stat("mr_eps", float(eps_mean))
        elif mode == "fixed_guided_two_scale":
            pixel_map, r_fp, r_corr, eps_mean = measured_two_scale_render(
                pixel_map,
                query_images,
                sigma_mean,
                self.patch_size,
                haar_edge_factor=float(self.cfg.haar_edge_factor),
                fixed_second_radius_px=int(self.cfg.fixed_guided_radius_px),
            )
            self._record_stat("mr_radius_fp_px", float(r_fp))
            self._record_stat("mr_radius_fixed_px", float(r_corr))
            self._record_stat("mr_eps", float(eps_mean))
        elif mode == "measured_guided_corr":
            pixel_map, r_px, eps_mean = guided_filter_render(
                pixel_map,
                query_images,
                sigma_mean,
                self.patch_size,
                haar_edge_factor=float(self.cfg.haar_edge_factor),
            )
            self._record_stat("mr_radius_corr_px", float(r_px))
            self._record_stat("mr_eps", float(eps_mean))
        elif mode == "measured_guided_footprint":
            pixel_map, r_px, eps_mean = guided_filter_render(
                pixel_map,
                query_images,
                LATTICE_FOOTPRINT_SIGMA,
                self.patch_size,
                haar_edge_factor=float(self.cfg.haar_edge_factor),
            )
            self._record_stat("mr_radius_fp_px", float(r_px))
            self._record_stat("mr_eps", float(eps_mean))
        else:
            raise ValueError(f"Unknown render_mode: {mode!r}")

        self.last_raw_pixel_map = score_map.detach()
        b_sz = int(pixel_map.shape[0])
        flat = score_map.reshape(b_sz, -1)
        k_top = max(1, int(flat.shape[1] * float(self.cfg.topk_percent)))
        image_score = torch.topk(flat, k=k_top, dim=1).values.mean(dim=1)
        return pixel_map, image_score

    @torch.no_grad()
    def predict_multi(
        self,
        query_images: torch.Tensor,
        bank: SupportMemoryBank,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
        """Multi-class prediction inferring the category from global CLS tokens."""
        query_images = query_images.to(self.device)
        cls, _ = extract_patch_tokens(
            self.encoder,
            query_images,
            layers=[max(self.cfg.selected_layers)],
            apply_norm=bool(self.cfg.apply_encoder_norm),
        )
        cls = l2_normalize(cls)

        cats = list(bank.global_tokens.keys())
        if not cats:
            raise ValueError("SupportMemoryBank.global_tokens is empty")
        glob = l2_normalize(torch.stack([bank.global_tokens[c] for c in cats], dim=0).to(self.device))
        pred_cats = [cats[i] for i in (cls @ glob.t()).argmax(dim=1).tolist()]

        maps: List[torch.Tensor] = []
        scores: List[torch.Tensor] = []
        for bi, cat in enumerate(pred_cats):
            pm, sc = self.predict(query_images[bi : bi + 1], bank, category=cat)
            maps.append(pm)
            scores.append(sc)
        return torch.cat(maps, dim=0), torch.cat(scores, dim=0), pred_cats

    def get_calibration_diagnostics(self, category: Optional[str] = None) -> List[Dict[str, object]]:
        """Export fitted whitener spectra, effective ranks, and correlation widths."""
        rows: List[Dict[str, object]] = []
        for (_, view, cat, gi), w in self._whiteners.items():
            if category is not None and cat != category:
                continue
            rows.append(
                {
                    "view": view,
                    "category": cat,
                    "group": gi,
                    "retained_rank": int(w.retained_rank),
                    "effective_rank": float(w.effective_rank),
                    "num_lre_samples": int(w.num_lre_samples),
                    "c0": float(w.c0),
                    "c1": float(w.c1),
                    "noise_floor": float(w.noise_floor),
                    "corr_width_cells": w.correlation_width_cells,
                    "lag1_autocorr": w.lag1_autocorr,
                    "corr_width_at_cap": bool(
                        w.correlation_width_cells is not None
                        and w.correlation_width_cells >= CORRELATION_WIDTH_CAP
                    ),
                }
            )
        for (_, view, cat, gi), (sigma_c, rho1) in self._cosine_corr_widths.items():
            if category is not None and cat != category:
                continue
            rows.append(
                {
                    "view": view,
                    "category": cat,
                    "group": gi,
                    "scoring_mode": "cosine",
                    "corr_width_cells": float(sigma_c),
                    "lag1_autocorr": float(rho1),
                    "corr_width_at_cap": bool(sigma_c >= CORRELATION_WIDTH_CAP),
                }
            )
        return rows
