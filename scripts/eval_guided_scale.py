#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired single-pass guided-filter scale control (Table 5).

Runs LENS once per query, takes `detector.last_raw_pixel_map`, and compares the
support-adaptive two-scale rendering (w_fp = 7 px, w_c = support-measured) against
pre-declared fixed second-branch box radii w in {12, 18, 22} px using the exact same
query image, Haar noise regularization epsilon, footprint branch, and max fusion.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lens.calibration import LATTICE_FOOTPRINT_SIGMA, guided_filter_render
from lens.config import build_lens_config
from lens.datasets.industrial import (
    IndustrialTestDataset,
    build_lens_transforms,
    list_categories,
    load_support_tensors,
    sample_support_images,
)
from lens.detector import LENSDetector
from lens.metrics import compute_aupro, compute_image_metrics, compute_pixel_metrics, compute_pro
from lens.utils.seed import set_seed


def evaluate_guided_scales_category(
    *,
    data_root: Path,
    category: str,
    shots: int,
    seed: int,
    fixed_radii: List[int],
    detector: LENSDetector,
    device: torch.device,
) -> Dict[str, object]:
    cat_root = data_root / category
    img_tf, mask_tf = build_lens_transforms(resize=448, center_crop=392)
    support_paths = sample_support_images(cat_root, shots=shots, seed=seed)
    support = load_support_tensors(support_paths, image_transform=img_tf)
    bank = detector.build_support_memory(support, category=category, global_pick="first")
    detector.fit_category_calibration(bank, category)

    ds = IndustrialTestDataset(cat_root, image_transform=img_tf, mask_transform=mask_tf)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=lambda batch: batch[0])
    resize = int(detector.cfg.metric_resolution)

    labels: List[int] = []
    scores: List[float] = []
    masks_list: List[np.ndarray] = []
    adaptive_maps: List[np.ndarray] = []
    fixed_maps: Dict[int, List[np.ndarray]] = {r: [] for r in fixed_radii}

    for sample in dl:
        img = sample.image.unsqueeze(0).to(device)
        mask = sample.mask.unsqueeze(0)
        with torch.no_grad():
            amap_adaptive, score_t = detector.predict(img, bank, category=category)
            raw_map = detector.last_raw_pixel_map
            assert raw_map is not None
            fp_branch, _, _ = guided_filter_render(
                raw_map,
                img,
                LATTICE_FOOTPRINT_SIGMA,
                detector.patch_size,
                haar_edge_factor=float(detector.cfg.haar_edge_factor),
            )
            for radius in fixed_radii:
                fixed_branch, _, _ = guided_filter_render(
                    raw_map,
                    img,
                    LATTICE_FOOTPRINT_SIGMA,
                    detector.patch_size,
                    haar_edge_factor=float(detector.cfg.haar_edge_factor),
                    radius_override=int(radius),
                )
                fused = torch.maximum(fp_branch, fixed_branch)
                fused_r = F.interpolate(fused, size=(resize, resize), mode="bilinear", align_corners=False)
                fixed_maps[radius].append(fused_r[0, 0].cpu().numpy().astype(np.float32))

        amap_r = F.interpolate(amap_adaptive, size=(resize, resize), mode="bilinear", align_corners=False)
        mask_r = F.interpolate(mask, size=(resize, resize), mode="nearest")
        labels.append(int(sample.label))
        scores.append(float(score_t.detach().cpu().item()))
        adaptive_maps.append(amap_r[0, 0].cpu().numpy().astype(np.float32))
        masks_list.append((mask_r[0, 0].numpy() > 0.5).astype(np.uint8))

    labels_np = np.asarray(labels, dtype=np.int32)
    scores_np = np.asarray(scores, dtype=np.float32)
    masks_np = np.stack(masks_list, axis=0)
    img_auroc, img_ap = compute_image_metrics(labels_np, scores_np)

    def _pixel_stats(arr: np.ndarray) -> Dict[str, float]:
        pa, pp = compute_pixel_metrics(masks_np, arr)
        return {
            "pixel_auroc": float(pa),
            "pixel_ap": float(pp),
            "pixel_pro": float(compute_pro(masks_np, arr, num_th=200)),
            "aupro_03": float(compute_aupro(masks_np, arr, num_th=200, connectivity=2)),
        }

    out: Dict[str, object] = {
        "category": category,
        "shots": int(shots),
        "seed": int(seed),
        "image_auroc": float(img_auroc),
        "image_ap": float(img_ap),
        "adaptive": _pixel_stats(np.stack(adaptive_maps, axis=0)),
        "fixed": {f"w{r}": _pixel_stats(np.stack(fixed_maps[r], axis=0)) for r in fixed_radii},
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired guided-filter scale control (Table 5).")
    ap.add_argument("--data_root", type=Path, required=True)
    ap.add_argument("--category", type=str, default=None)
    ap.add_argument("--shots", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--arch", type=str, default="large", choices=["small", "base", "large"])
    ap.add_argument("--weights_path", type=Path, default=None)
    ap.add_argument("--fixed_radii", type=int, nargs="+", default=[12, 18, 22])
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out_json", type=Path, default=None)
    args = ap.parse_args()

    set_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    cfg = build_lens_config(method="lens", arch=args.arch, weights_path=args.weights_path)
    detector = LENSDetector(cfg, device=device)
    categories = [args.category] if args.category else list_categories(args.data_root)

    rows = []
    for cat in categories:
        row = evaluate_guided_scales_category(
            data_root=args.data_root,
            category=cat,
            shots=int(args.shots),
            seed=int(args.seed),
            fixed_radii=[int(r) for r in args.fixed_radii],
            detector=detector,
            device=device,
        )
        rows.append(row)
        ad = row["adaptive"]
        print(f"[{cat}] Adaptive P-AP={100.0*ad['pixel_ap']:.2f}% PRO={100.0*ad['pixel_pro']:.2f}%", end="")
        for r in args.fixed_radii:
            fx = row["fixed"][f"w{r}"]
            print(f" | w={r}: P-AP={100.0*fx['pixel_ap']:.2f}% PRO={100.0*fx['pixel_pro']:.2f}%", end="")
        print()

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"results": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
