#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DINOv2(-R) backbone loader supporting both offline checkpoints and torch.hub."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from lens.backbones import dinov2_vit
from lens.config import DEFAULT_WEIGHT_FILENAMES, DinoV2Config


_ARCH_FACTORIES = {
    "small": dinov2_vit.vit_small,
    "base": dinov2_vit.vit_base,
    "large": dinov2_vit.vit_large,
}

_HUB_NAMES = {
    ("small", True): "dinov2_vits14_reg",
    ("base", True): "dinov2_vitb14_reg",
    ("large", True): "dinov2_vitl14_reg",
    ("small", False): "dinov2_vits14",
    ("base", False): "dinov2_vitb14",
    ("large", False): "dinov2_vitl14",
}


def _resolve_local_checkpoint(cfg: DinoV2Config) -> Optional[Path]:
    if cfg.weights_path is not None:
        ckpt = Path(cfg.weights_path)
        if not ckpt.exists():
            raise FileNotFoundError(
                f"Specified DINOv2 checkpoint not found: {ckpt}. "
                "Provide a valid --weights_path or omit it to use torch.hub."
            )
        return ckpt
    default_local = Path("weights") / DEFAULT_WEIGHT_FILENAMES[cfg.arch]
    return default_local if default_local.exists() else None


def load_dinov2(cfg: DinoV2Config, device: Optional[torch.device] = None) -> torch.nn.Module:
    """Load a frozen DINOv2(-R) Vision Transformer.

    Resolution order:
      1. If `cfg.weights_path` is provided (or `weights/dinov2_vit{s,b,l}14_reg4_pretrain.pth`
         exists locally), instantiate the bundled pure-PyTorch DINOv2 ViT and load the
         state dict strictly (fully offline, zero external repo dependencies).
      2. Otherwise, load the official pretrained weights via `torch.hub.load('facebookresearch/dinov2', ...)`.
    """
    ckpt_path = _resolve_local_checkpoint(cfg)
    if ckpt_path is not None:
        factory = _ARCH_FACTORIES[cfg.arch]
        num_reg = int(cfg.num_register_tokens) if cfg.with_register_tokens else 0
        model = factory(
            patch_size=int(cfg.patch_size),
            img_size=int(cfg.img_size),
            init_values=1e-8,
            num_register_tokens=num_reg,
            interpolate_antialias=False,
            interpolate_offset=0.1,
        )
        state_dict = torch.load(str(ckpt_path), map_location="cpu")
        model.load_state_dict(state_dict, strict=True)
    else:
        hub_name = _HUB_NAMES[(cfg.arch, bool(cfg.with_register_tokens))]
        try:
            model = torch.hub.load("facebookresearch/dinov2", hub_name, pretrained=True)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load {hub_name!r} via torch.hub and no local checkpoint was found under "
                f"weights/{DEFAULT_WEIGHT_FILENAMES[cfg.arch]}. "
                "Download the official Meta DINOv2-R checkpoint and pass --weights_path."
            ) from exc

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    if device is not None:
        model = model.to(device)
    return model
