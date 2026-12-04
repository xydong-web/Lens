#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic query-only imaging corruptions (Table 9)."""

from __future__ import annotations

import hashlib
import io

import numpy as np
from PIL import Image, ImageEnhance


def apply_query_corruption(
    image: Image.Image,
    kind: str,
    value: float,
    sample_id: str,
    seed: int = 20261027,
) -> Image.Image:
    """Apply a deterministic test-time imaging perturbation without altering the support bank.

    Supported corruptions:
      - 'none': identity
      - 'brightness': multiplicative luminance scaling (e.g., 0.8 or 1.2)
      - 'noise': zero-mean additive Gaussian noise with std `value` in [0, 1] (e.g., 0.03)
      - 'jpeg': JPEG compression at quality `int(value)` in 1..100 (e.g., 60)
    """
    if kind == "none":
        return image
    if kind == "brightness":
        if float(value) <= 0.0:
            raise ValueError("Brightness multiplier must be > 0")
        return ImageEnhance.Brightness(image).enhance(float(value))
    if kind == "jpeg":
        q = int(value)
        if not (1 <= q <= 100):
            raise ValueError("JPEG quality must lie in 1..100")
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=q, subsampling=0)
        buf.seek(0)
        return Image.open(buf).convert("RGB").copy()
    if kind == "noise":
        if float(value) <= 0.0:
            raise ValueError("Noise standard deviation must be > 0")
        key = hashlib.sha256(f"{sample_id}|{int(seed)}|noise".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
        arr = np.asarray(image, dtype=np.float64) / 255.0
        noisy = np.clip(arr + rng.normal(0.0, float(value), arr.shape), 0.0, 1.0)
        return Image.fromarray(np.rint(noisy * 255.0).astype(np.uint8))
    raise ValueError(f"Unknown corruption type: {kind!r}")
