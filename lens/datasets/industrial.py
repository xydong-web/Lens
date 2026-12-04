#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataset helpers for industrial few-shot anomaly detection benchmarks.

Supports:
  - MVTec-AD (and MVTec-style converted Real-IAD / VisA / MVTec LOCO)
  - Raw VisA layout with optional split_csv/1cls.csv
  - Raw MVTec LOCO multi-mask subdirectories (ground_truth/<defect>/<stem>/*.png)
  - Deterministic stratified test-split subsampling (used for Real-IAD 500-image subset)
"""

from __future__ import annotations

import csv
import glob
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".JPG", ".PNG")


def _is_visa_raw_category(category_root: Path) -> bool:
    return (Path(category_root) / "Data" / "Images").is_dir()


def _is_mvtec_style_category(category_root: Path) -> bool:
    p = Path(category_root)
    return (p / "train").is_dir() and (p / "test").is_dir()


def list_categories(data_root: Path) -> List[str]:
    """List valid benchmark categories under `data_root` in sorted order."""
    return sorted(
        [
            p.name
            for p in Path(data_root).iterdir()
            if p.is_dir()
            and not p.name.startswith((".", "_"))
            and (_is_mvtec_style_category(p) or _is_visa_raw_category(p))
        ]
    )


def _glob_images(dir_path: Path) -> List[Path]:
    out: List[Path] = []
    for ext in IMG_EXTS:
        out.extend([Path(p) for p in glob.glob(str(dir_path / f"*{ext}"))])
    return sorted(out)


def _visa_split_csv(category_root: Path) -> Optional[Path]:
    split = Path(category_root).parent / "split_csv" / "1cls.csv"
    return split if split.exists() else None


def _visa_rows(category_root: Path, *, split: Optional[str] = None) -> List[Dict[str, str]]:
    csv_path = _visa_split_csv(category_root)
    if csv_path is None:
        return []
    category = Path(category_root).name
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("object") != category:
                continue
            if split is not None and row.get("split") != split:
                continue
            rows.append(row)
    return rows


def _visa_path(category_root: Path, rel_path: str) -> Path:
    return Path(category_root).parent / rel_path


def _visa_support_images(category_root: Path) -> List[Path]:
    rows = [r for r in _visa_rows(category_root, split="train") if str(r.get("label", "")).lower() == "normal"]
    if rows:
        return sorted([_visa_path(category_root, str(r["image"])) for r in rows])
    return _glob_images(Path(category_root) / "Data" / "Images" / "Normal")


def _normalize_mask_stem(stem: str) -> str:
    """Strip common trailing mask suffixes (_mask, _label, _gt) for stem lookup."""
    s = str(stem)
    while True:
        low = s.lower()
        for suf in ("_mask", "_label", "_gt"):
            if low.endswith(suf):
                s = s[: -len(suf)]
                break
        else:
            return s


def _visa_mask_for_image(category_root: Path, image_path: Path, row_mask: str = "") -> Optional[Path]:
    row_mask = str(row_mask or "").strip()
    if row_mask:
        p = _visa_path(category_root, row_mask)
        return p if p.exists() else None
    mask_dir = Path(category_root) / "Data" / "Masks" / "Anomaly"
    if not mask_dir.is_dir():
        return None
    mask_map = {_normalize_mask_stem(p.stem): p for p in _glob_images(mask_dir)}
    return mask_map.get(_normalize_mask_stem(image_path.stem))


def build_lens_transforms(
    resize: int = 448,
    center_crop: int = 392,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> Tuple[Callable, Callable]:
    """Standard LENS preprocessing: Resize(448) -> CenterCrop(392) -> ImageNet normalization."""
    img_tf = T.Compose(
        [
            T.Resize((resize, resize)),
            T.CenterCrop(center_crop),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )
    mask_tf = T.Compose(
        [
            T.Resize((resize, resize), interpolation=T.InterpolationMode.NEAREST),
            T.CenterCrop(center_crop),
            T.ToTensor(),
        ]
    )
    return img_tf, mask_tf


def sample_support_images(category_root: Path, shots: int, seed: int = 1) -> List[Path]:
    """Deterministically sample K normal support images from train/good (or VisA train normal)."""
    category_root = Path(category_root)
    good_dir = category_root / "train" / "good"
    if _is_visa_raw_category(category_root):
        paths = _visa_support_images(category_root)
        source = f"VisA train normal split under {category_root}"
    else:
        paths = _glob_images(good_dir)
        source = str(good_dir)
    if not paths:
        raise FileNotFoundError(f"No normal support images found under: {source}")
    if shots <= 0:
        raise ValueError("shots must be >= 1")
    if shots > len(paths):
        raise ValueError(f"shots={shots} exceeds available normal images ({len(paths)}) in {source}")

    rng = random.Random(int(seed))
    idx = list(range(len(paths)))
    rng.shuffle(idx)
    return [paths[i] for i in idx[:shots]]


def _largest_remainder(total: int, counts: Dict[str, int]) -> Dict[str, int]:
    names = sorted(counts)
    n_all = int(sum(counts.values()))
    if int(total) >= n_all:
        return dict(counts)
    alloc = {k: (int(total) * int(counts[k])) // n_all for k in names}
    rem = {k: (int(total) * int(counts[k])) / float(n_all) - alloc[k] for k in names}
    left = int(total) - sum(alloc.values())
    for k in sorted(names, key=lambda k_: (-rem[k_], k_))[:left]:
        alloc[k] += 1
    if int(total) >= len(names):
        for k in names:
            if alloc[k] == 0:
                donor = max((d for d in names if alloc[d] > 1), key=lambda d: (alloc[d], d), default=None)
                if donor is None:
                    break
                alloc[donor] -= 1
                alloc[k] = 1
    return {k: min(alloc[k], int(counts[k])) for k in names}


def _evenly_spaced(items: List[int], k: int) -> List[int]:
    m = len(items)
    if k >= m:
        return list(items)
    return [items[int(math.floor((j + 0.5) * m / float(k)))] for j in range(int(k))]


def stratified_subsample_indices(
    labels: Sequence[int],
    defect_types: Sequence[str],
    n_total: int,
    min_per_class: int = 8,
) -> List[int]:
    """Deterministic stratified test-split subsampling (no RNG; preserves normal/anomaly and defect proportions)."""
    n = len(labels)
    n_total = int(n_total)
    if n_total <= 0 or n <= n_total:
        return list(range(n))
    anom = [i for i in range(n) if int(labels[i]) != 0]
    norm = [i for i in range(n) if int(labels[i]) == 0]
    k_a = int(math.floor(n_total * len(anom) / float(n) + 0.5))
    k_a = max(min(k_a, len(anom)), min(int(min_per_class), len(anom)))
    k_n = max(min(n_total - k_a, len(norm)), min(int(min_per_class), len(norm)))
    groups: Dict[str, List[int]] = {}
    for i in anom:
        groups.setdefault(str(defect_types[i]), []).append(i)
    alloc = _largest_remainder(k_a, {k: len(v) for k, v in groups.items()}) if groups else {}
    keep: List[int] = []
    for name in sorted(groups):
        keep.extend(_evenly_spaced(groups[name], alloc[name]))
    keep.extend(_evenly_spaced(norm, k_n))
    return sorted(keep)


@dataclass(frozen=True)
class IndustrialSample:
    image: torch.Tensor  # (3, H, W) normalized
    mask: torch.Tensor  # (1, H, W) binary {0, 1}
    label: int  # 0 normal, 1 anomalous
    defect_type: str
    image_path: str
    mask_path: str


class IndustrialTestDataset(torch.utils.data.Dataset):
    """Test split dataset for one industrial category."""

    def __init__(
        self,
        category_root: Path,
        image_transform: Callable,
        mask_transform: Callable,
        *,
        allow_missing_gt: bool = False,
        subsample: int = 0,
        subsample_min_per_class: int = 8,
    ) -> None:
        self.category_root = Path(category_root)
        self.image_transform = image_transform
        self.mask_transform = mask_transform
        self.allow_missing_gt = bool(allow_missing_gt)

        img_paths: List[Path] = []
        mask_paths: List[Optional[Union[Path, List[Path]]]] = []
        labels: List[int] = []
        defect_types: List[str] = []

        if _is_visa_raw_category(self.category_root):
            rows = _visa_rows(self.category_root, split="test")
            if rows:
                for row in rows:
                    ip = _visa_path(self.category_root, str(row["image"]))
                    is_anom = str(row.get("label", "")).lower() != "normal"
                    mp = _visa_mask_for_image(self.category_root, ip, str(row.get("mask", ""))) if is_anom else None
                    if is_anom and mp is None and not self.allow_missing_gt:
                        raise FileNotFoundError(f"Missing VisA ground-truth mask for {ip}")
                    img_paths.append(ip)
                    mask_paths.append(mp)
                    labels.append(1 if is_anom else 0)
                    defect_types.append("anomaly" if is_anom else "normal")
            else:
                normal_imgs = _glob_images(self.category_root / "Data" / "Images" / "Normal")
                anom_imgs = _glob_images(self.category_root / "Data" / "Images" / "Anomaly")
                img_paths.extend(normal_imgs)
                mask_paths.extend([None] * len(normal_imgs))
                labels.extend([0] * len(normal_imgs))
                defect_types.extend(["normal"] * len(normal_imgs))
                for ip in anom_imgs:
                    mp = _visa_mask_for_image(self.category_root, ip)
                    if mp is None and not self.allow_missing_gt:
                        raise FileNotFoundError(f"Missing VisA ground-truth mask for {ip}")
                    img_paths.append(ip)
                    mask_paths.append(mp)
                    labels.append(1)
                    defect_types.append("anomaly")
            test_root = self.category_root / "Data" / "Images"
        else:
            test_root = self.category_root / "test"
            gt_root = self.category_root / "ground_truth"
            for defect_dir in sorted([p for p in test_root.iterdir() if p.is_dir()]):
                defect = defect_dir.name
                imgs = _glob_images(defect_dir)
                if defect == "good":
                    img_paths.extend(imgs)
                    mask_paths.extend([None] * len(imgs))
                    labels.extend([0] * len(imgs))
                    defect_types.extend([defect] * len(imgs))
                else:
                    gtd = gt_root / defect
                    gts = _glob_images(gtd) if gtd.is_dir() else []
                    gt_map = {_normalize_mask_stem(p.stem): p for p in gts}
                    for ip in imgs:
                        mp: Optional[Union[Path, List[Path]]] = gt_map.get(ip.stem)
                        if mp is None and (gtd / ip.stem).is_dir():
                            # Raw MVTec LOCO stores multiple mask PNGs inside ground_truth/<defect>/<stem>/
                            sub_masks = _glob_images(gtd / ip.stem)
                            if sub_masks:
                                mp = sub_masks
                        if mp is None and not self.allow_missing_gt:
                            raise FileNotFoundError(f"Missing ground-truth mask for {ip} under {gtd}")
                        img_paths.append(ip)
                        mask_paths.append(mp)
                        labels.append(1)
                        defect_types.append(defect)

        if int(subsample) > 0:
            keep = stratified_subsample_indices(labels, defect_types, int(subsample), int(subsample_min_per_class))
            img_paths = [img_paths[i] for i in keep]
            mask_paths = [mask_paths[i] for i in keep]
            labels = [labels[i] for i in keep]
            defect_types = [defect_types[i] for i in keep]

        self._img_paths = img_paths
        self._mask_paths = mask_paths
        self._labels = labels
        self._defect_types = defect_types

        if not self._img_paths:
            raise FileNotFoundError(f"No test images found under: {test_root}")

    def __len__(self) -> int:
        return len(self._img_paths)

    def __getitem__(self, idx: int) -> IndustrialSample:
        img_path = self._img_paths[idx]
        mask_entry = self._mask_paths[idx]
        label = self._labels[idx]
        defect = self._defect_types[idx]

        with Image.open(img_path) as opened:
            img_t = self.image_transform(opened.convert("RGB"))

        if label == 0 or mask_entry is None:
            _, h, w = img_t.shape
            mask_t = torch.zeros((1, h, w), dtype=torch.float32)
            mask_path_str = ""
        elif isinstance(mask_entry, list):
            union_mask: Optional[torch.Tensor] = None
            for mp in mask_entry:
                with Image.open(mp) as m_open:
                    mt = (self.mask_transform(m_open.convert("L")) > 0.5).float()
                union_mask = mt if union_mask is None else torch.maximum(union_mask, mt)
            assert union_mask is not None
            mask_t = union_mask
            mask_path_str = str(mask_entry[0].parent)
        else:
            with Image.open(mask_entry) as m_open:
                mask_t = (self.mask_transform(m_open.convert("L")) > 0.5).float()
            mask_path_str = str(mask_entry)

        return IndustrialSample(
            image=img_t,
            mask=mask_t,
            label=label,
            defect_type=defect,
            image_path=str(img_path),
            mask_path=mask_path_str,
        )


def load_support_tensors(support_paths: Sequence[Path], image_transform: Callable) -> torch.Tensor:
    """Load and transform K normal support images into a (K, 3, H, W) tensor."""
    imgs: List[torch.Tensor] = []
    for p in support_paths:
        with Image.open(p) as opened:
            imgs.append(image_transform(opened.convert("RGB")))
    return torch.stack(imgs, dim=0)
