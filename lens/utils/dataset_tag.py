#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Infer canonical industrial benchmark tags from dataset paths."""

from __future__ import annotations

from pathlib import Path


def infer_dataset_tag(data_root: Path) -> str:
    """Normalize common industrial anomaly detection directory names."""
    name = data_root.name.lower()
    path = str(data_root).lower()

    # Check MVTec LOCO before MVTec-AD because "loco" paths often contain "mvtec".
    if "loco" in name or "loco" in path:
        return "mvtec_loco"
    if "realiad" in name or "realiad" in path or "real_iad" in path:
        return "realiad"
    if "visa" in name or "visa" in path:
        return "visa"
    if name == "mvtec_anomaly_detection" or ("mvtec" in name and "loco" not in name):
        return "mvtec"
    return data_root.name
