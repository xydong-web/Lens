#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified evaluation CLI for LENS and all ablation/control configurations.

Examples:
  # Full LENS (Table 1 & Table 2 row e) on MVTec-AD 1-shot
  python scripts/eval_lens.py --data_root /path/to/mvtec_ad --method lens --shots 1 --seed 1

  # Baseline cosine retrieval (Table 2 row a)
  python scripts/eval_lens.py --data_root /path/to/mvtec_ad --method baseline --shots 1 --seed 1

  # Covariance control: Residual + Ledoit-Wolf (Table 3)
  python scripts/eval_lens.py --data_root /path/to/mvtec_ad --method rwr --cov_source residual --cov_estimator ledoit_wolf

  # Real-IAD deterministic 500-image stratified subset (Table 6)
  python scripts/eval_lens.py --data_root /path/to/realiad --method lens --shots 1 --seed 1 --test_subsample 500

  # Query corruption stress test (Table 9)
  python scripts/eval_lens.py --data_root /path/to/mvtec_ad --method lens --shots 1 --seed 1 --corruption noise --corruption_value 0.03
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lens.config import LENSConfig, LENS_PRESETS, build_lens_config
from lens.corruptions import apply_query_corruption
from lens.datasets.industrial import (
    IndustrialTestDataset,
    build_lens_transforms,
    list_categories,
    load_support_tensors,
    sample_support_images,
)
from lens.detector import LENSDetector
from lens.metrics import (
    compute_aupro,
    compute_image_metrics,
    compute_pixel_metrics,
    compute_pro,
    compute_thin_region_diagnostics,
)
from lens.utils.dataset_tag import infer_dataset_tag
from lens.utils.seed import set_seed


class _ScratchMapBuffer:
    """Memory-mapped scratch array to keep RAM bounded on large categories."""

    def __init__(self, shape, dtype) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="lens-maps-")
        self.data = np.memmap(Path(self._tmp.name) / "maps.bin", mode="w+", dtype=dtype, shape=shape)
        self.used = 0

    def append(self, value: np.ndarray) -> None:
        self.data[self.used] = value
        self.used += 1

    def array(self) -> np.ndarray:
        return self.data[: self.used]

    def close(self) -> None:
        if self.data is not None:
            self.data.flush()
            self.data._mmap.close()
            self.data = None
            self._tmp.cleanup()


def _normalize_uint8(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    a = a - float(a.min())
    a = a / (float(a.max()) + 1e-8)
    return (a * 255.0).clip(0, 255).astype(np.uint8)


def evaluate_category(
    *,
    data_root: Path,
    category: str,
    shots: int,
    seed: int,
    device: torch.device,
    cfg: LENSConfig,
    detector: Optional[LENSDetector] = None,
    out_dir: Optional[Path] = None,
    metrics_mode: str = "all",
    max_images: int = 0,
    test_subsample: int = 0,
    test_subsample_min_per_class: int = 8,
    corruption: str = "none",
    corruption_value: float = 0.0,
    corruption_seed: int = 20261027,
    scratch_maps: bool = False,
    save_vis: bool = False,
    vis_limit: int = 50,
    save_region_diagnostics: bool = False,
) -> Dict[str, float]:
    """Run few-shot training-free evaluation for one benchmark category."""
    cat_root = data_root / category
    img_tf, mask_tf = build_lens_transforms(resize=448, center_crop=392)
    support_paths = sample_support_images(cat_root, shots=shots, seed=seed)
    support_tensors = load_support_tensors(support_paths, image_transform=img_tf)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    if detector is None:
        detector = LENSDetector(cfg, device=device)
    load_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    bank = detector.build_support_memory(support_tensors, category=category, global_pick="first")
    if device.type == "cuda":
        torch.cuda.synchronize()
    bank_seconds = time.perf_counter() - t0

    mm = str(metrics_mode).strip().lower()
    if mm not in ("all", "image"):
        raise ValueError(f"Unknown metrics_mode: {metrics_mode!r}")

    ds = IndustrialTestDataset(
        cat_root,
        image_transform=img_tf,
        mask_transform=mask_tf,
        allow_missing_gt=(mm != "all"),
        subsample=int(test_subsample),
        subsample_min_per_class=int(test_subsample_min_per_class),
    )

    # Disjointness check between support and test splits.
    sup_resolved = {str(p.resolve()) for p in support_paths}
    test_resolved = {str(p.resolve()) for p in ds._img_paths}
    if sup_resolved & test_resolved:
        raise ValueError(f"Support/test overlap detected in category {category!r}")

    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=lambda batch: batch[0])

    resize = int(cfg.metric_resolution)
    n_eval_cap = min(len(ds), int(max_images)) if int(max_images) > 0 else len(ds)
    masks_store = None
    amaps_store = None
    if mm == "all":
        if scratch_maps:
            masks_store = _ScratchMapBuffer((n_eval_cap, resize, resize), np.uint8)
            amaps_store = _ScratchMapBuffer((n_eval_cap, resize, resize), np.float32)
        else:
            masks_store = []
            amaps_store = []

    img_labels: List[int] = []
    img_scores: List[float] = []
    per_image: List[Dict[str, object]] = []
    region_records: List[Dict[str, object]] = []
    pred_times: List[float] = []

    vis_dir: Optional[Path] = None
    if save_vis and out_dir is not None:
        vis_dir = out_dir / "vis"
        vis_dir.mkdir(parents=True, exist_ok=True)

    for idx, sample in enumerate(dl):
        if int(max_images) > 0 and idx >= int(max_images):
            break

        if corruption != "none":
            sample_id = str(Path(sample.image_path).relative_to(data_root))
            with Image.open(sample.image_path) as opened:
                altered = apply_query_corruption(
                    opened.convert("RGB"),
                    corruption,
                    corruption_value,
                    sample_id,
                    corruption_seed,
                )
            img = img_tf(altered).unsqueeze(0).to(device)
        else:
            img = sample.image.unsqueeze(0).to(device)

        mask = sample.mask.unsqueeze(0).to(device)
        label = int(sample.label)

        if device.type == "cuda":
            torch.cuda.synchronize()
        q_start = time.perf_counter()
        with torch.no_grad():
            amap_t, score_t = detector.predict(img, bank, category=category)
        if device.type == "cuda":
            torch.cuda.synchronize()
        pred_times.append(time.perf_counter() - q_start)

        amap_r = F.interpolate(amap_t, size=(resize, resize), mode="bilinear", align_corners=False)
        amap_np = amap_r.detach().cpu().numpy()[0, 0].astype(np.float32)
        score_val = float(score_t.detach().cpu().item())

        rel_id = str(Path(sample.image_path).relative_to(cat_root))
        img_labels.append(label)
        img_scores.append(score_val)
        per_image.append(
            {
                "id": rel_id,
                "label": label,
                "defect": str(sample.defect_type),
                "score": score_val,
            }
        )

        if masks_store is not None and amaps_store is not None:
            mask_r = F.interpolate(mask, size=(resize, resize), mode="nearest")
            mask_np = (mask_r.detach().cpu().numpy()[0, 0] > 0.5).astype(np.uint8)
            masks_store.append(mask_np)
            amaps_store.append(amap_np)
            if save_region_diagnostics and label == 1:
                region_records.extend(compute_thin_region_diagnostics(mask_np, amap_np, rel_id))

        if vis_dir is not None and idx < int(vis_limit):
            with Image.open(sample.image_path) as q_open:
                q_open.convert("RGB").resize((resize, resize), resample=Image.BICUBIC).save(
                    vis_dir / f"{idx:05d}_query.png"
                )
            if masks_store is not None:
                cur_mask = masks_store.array()[-1] if isinstance(masks_store, _ScratchMapBuffer) else masks_store[-1]
                Image.fromarray((cur_mask * 255).astype(np.uint8)).save(vis_dir / f"{idx:05d}_mask.png")
            Image.fromarray(_normalize_uint8(amap_np)).save(vis_dir / f"{idx:05d}_amap.png")

    labels_np = np.asarray(img_labels, dtype=np.int32)
    scores_np = np.asarray(img_scores, dtype=np.float32)
    i_auroc, i_ap = compute_image_metrics(labels_np, scores_np)

    metrics: Dict[str, float] = {
        "image_auroc": float(i_auroc),
        "image_ap": float(i_ap),
        "shots": int(shots),
        "seed": int(seed),
    }

    masks_np: Optional[np.ndarray] = None
    amaps_np: Optional[np.ndarray] = None
    if masks_store is not None and amaps_store is not None:
        masks_np = masks_store.array() if isinstance(masks_store, _ScratchMapBuffer) else np.stack(masks_store, axis=0)
        amaps_np = amaps_store.array() if isinstance(amaps_store, _ScratchMapBuffer) else np.stack(amaps_store, axis=0)
        p_auroc, p_ap = compute_pixel_metrics(masks_np, amaps_np)
        p_pro = compute_pro(masks_np, amaps_np, num_th=200)
        p_aupro = compute_aupro(masks_np, amaps_np, num_th=200, connectivity=2)
        metrics.update(
            {
                "pixel_auroc": float(p_auroc),
                "pixel_ap": float(p_ap),
                "pixel_pro": float(p_pro),
                "aupro_03": float(p_aupro),
            }
        )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        run_config = {
            "dataset": infer_dataset_tag(data_root),
            "category": category,
            "shots": int(shots),
            "seed": int(seed),
            "n_test": int(len(per_image)),
            "n_test_anomalous": int(sum(img_labels)),
            "support_images": [str(p.relative_to(cat_root)) for p in support_paths],
            "corruption": {
                "kind": corruption,
                "value": float(corruption_value),
                "seed": int(corruption_seed),
            },
            "config": json.loads(json.dumps(asdict(cfg), default=str)),
            "timing": {
                "load_seconds": float(load_seconds),
                "bank_seconds": float(bank_seconds),
                "first_query_seconds": float(pred_times[0]) if pred_times else None,
                "steady_p50_ms": float(1000.0 * np.median(pred_times[1:])) if len(pred_times) > 1 else None,
                "steady_p95_ms": float(1000.0 * np.percentile(pred_times[1:], 95)) if len(pred_times) > 1 else None,
                "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
            },
            "calibration_diagnostics": detector.get_calibration_diagnostics(category),
        }
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        (out_dir / "per_image.json").write_text(json.dumps(per_image, indent=2) + "\n", encoding="utf-8")
        (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
        if save_region_diagnostics:
            (out_dir / "region_diagnostics.json").write_text(
                json.dumps(region_records, indent=2) + "\n", encoding="utf-8"
            )

        # Automatic structural vs. logical subgroup evaluation on MVTec LOCO.
        if "logical_anomalies" in ds._defect_types or "structural_anomalies" in ds._defect_types:
            loco_groups: Dict[str, Dict[str, float]] = {}
            for group_name in ("structural_anomalies", "logical_anomalies"):
                sel = [j for j, row in enumerate(per_image) if row["label"] == 0 or row["defect"] == group_name]
                if not sel or len(set(labels_np[sel].tolist())) < 2:
                    continue
                ga_i, gap_i = compute_image_metrics(labels_np[sel], scores_np[sel])
                entry: Dict[str, float] = {"image_auroc": ga_i, "image_ap": gap_i, "n": len(sel)}
                if masks_np is not None and amaps_np is not None:
                    gm, ga = masks_np[sel], amaps_np[sel]
                    gpa, gpp = compute_pixel_metrics(gm, ga)
                    entry.update(
                        {
                            "pixel_auroc": gpa,
                            "pixel_ap": gpp,
                            "pixel_pro": compute_pro(gm, ga, num_th=200),
                            "aupro_03": compute_aupro(gm, ga, num_th=200, connectivity=2),
                        }
                    )
                loco_groups[group_name] = entry
            (out_dir / "loco_groups.json").write_text(json.dumps(loco_groups, indent=2) + "\n", encoding="utf-8")

    for store in (masks_store, amaps_store):
        if isinstance(store, _ScratchMapBuffer):
            store.close()
    return metrics


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate LENS and ablation/control variants on industrial benchmarks.")
    ap.add_argument("--data_root", type=Path, required=True, help="Root directory of benchmark dataset.")
    ap.add_argument("--category", type=str, default=None, help="Single category to evaluate (omit for all categories).")
    ap.add_argument("--shots", type=int, default=1, help="Number of normal support images K.")
    ap.add_argument("--seed", type=int, default=1, help="Support sampling seed (paper uses 1..5).")
    ap.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, or cpu.")
    ap.add_argument("--out_dir", type=Path, default=None, help="Output directory for JSON metrics and diagnostics.")

    # Method preset & backbone
    ap.add_argument("--method", type=str, default="lens", choices=sorted(LENS_PRESETS.keys()))
    ap.add_argument("--arch", type=str, default="large", choices=["small", "base", "large"])
    ap.add_argument("--weights_path", type=Path, default=None, help="Local DINOv2-R .pth checkpoint path.")
    ap.add_argument("--memory_bank_batch_size", type=int, default=4)

    # Fine-grained paper ablation overrides
    ap.add_argument("--leave_out_radius", type=int, default=3, help="LRE spatial exclusion radius R (default 3).")
    ap.add_argument("--shortlist_size", type=int, default=8, help="RWR cosine shortlist size L (default 8).")
    ap.add_argument("--max_lre_samples", type=int, default=4096, help="Maximum LRE sample count n_max (default 4096).")
    ap.add_argument("--pqw_num_warps", type=int, default=8, help="PQW affine warps per support J (default 8).")
    ap.add_argument("--pqw_amplitude", type=float, default=1.0, help="PQW affine amplitude alpha (default 1.0).")
    ap.add_argument("--pqw_seed", type=int, default=20261024, help="PQW deterministic RNG seed.")
    ap.add_argument("--cov_source", type=str, choices=["residual", "feature"], default=None)
    ap.add_argument("--cov_estimator", type=str, choices=["mp", "ledoit_wolf", "ridge"], default=None)
    ap.add_argument(
        "--render_mode",
        type=str,
        default=None,
        choices=[
            "none",
            "measured_guided_two_scale",
            "measured_guided_corr",
            "measured_guided_footprint",
            "measured_gaussian_px",
            "measured_gaussian_patch",
            "fixed_gaussian_px",
            "fixed_guided_two_scale",
        ],
    )
    ap.add_argument("--haar_edge_factor", type=float, default=3.0, help="Haar noise edge factor kappa (default 3.0).")
    ap.add_argument("--fixed_gaussian_sigma_px", type=float, default=0.0, help="Fixed Gaussian sigma in 392px units.")
    ap.add_argument("--fixed_guided_radius_px", type=int, default=0, help="Fixed second guided-filter box radius (px).")
    ap.add_argument("--invert_vflip_layout", action="store_true", help="Enable view-aware vertical-flip coordinate layout.")

    # Protocol & stress tests
    ap.add_argument("--metrics_mode", type=str, default="all", choices=["all", "image"])
    ap.add_argument("--max_images", type=int, default=0, help="Cap evaluated test images per category (0 = all).")
    ap.add_argument("--test_subsample", type=int, default=0, help="Deterministic stratified test subsample (e.g., 500).")
    ap.add_argument("--test_subsample_min_per_class", type=int, default=8)
    ap.add_argument("--corruption", type=str, default="none", choices=["none", "brightness", "noise", "jpeg"])
    ap.add_argument("--corruption_value", type=float, default=0.0)
    ap.add_argument("--corruption_seed", type=int, default=20261027)
    ap.add_argument("--scratch_maps", action="store_true")
    ap.add_argument("--save_vis", action="store_true")
    ap.add_argument("--vis_limit", type=int, default=50)
    ap.add_argument("--save_region_diagnostics", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(int(args.seed))
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    overrides: Dict[str, object] = {
        "memory_bank_batch_size": int(args.memory_bank_batch_size),
        "leave_out_radius": int(args.leave_out_radius),
        "shortlist_size": int(args.shortlist_size),
        "max_lre_samples": int(args.max_lre_samples),
        "pqw_num_warps": int(args.pqw_num_warps),
        "pqw_amplitude": float(args.pqw_amplitude),
        "pqw_seed": int(args.pqw_seed),
        "haar_edge_factor": float(args.haar_edge_factor),
        "fixed_gaussian_sigma_px": float(args.fixed_gaussian_sigma_px),
        "fixed_guided_radius_px": int(args.fixed_guided_radius_px),
        "invert_vflip_layout": bool(args.invert_vflip_layout),
    }
    if args.cov_source is not None:
        overrides["cov_source"] = args.cov_source
    if args.cov_estimator is not None:
        overrides["cov_estimator"] = args.cov_estimator
    if args.render_mode is not None:
        overrides["render_mode"] = args.render_mode

    cfg = build_lens_config(
        method=args.method,
        arch=args.arch,
        weights_path=args.weights_path,
        **overrides,
    )

    categories = [args.category] if args.category else list_categories(args.data_root)
    if not categories:
        raise FileNotFoundError(f"No valid benchmark categories found under: {args.data_root}")

    detector = LENSDetector(cfg, device=device)
    per_cat: Dict[str, Dict[str, float]] = {}

    for cat in categories:
        cat_out = (args.out_dir / cat) if (args.out_dir is not None and args.category is None) else args.out_dir
        res = evaluate_category(
            data_root=args.data_root,
            category=cat,
            shots=int(args.shots),
            seed=int(args.seed),
            device=device,
            cfg=cfg,
            detector=detector,
            out_dir=cat_out,
            metrics_mode=args.metrics_mode,
            max_images=int(args.max_images),
            test_subsample=int(args.test_subsample),
            test_subsample_min_per_class=int(args.test_subsample_min_per_class),
            corruption=args.corruption,
            corruption_value=float(args.corruption_value),
            corruption_seed=int(args.corruption_seed),
            scratch_maps=bool(args.scratch_maps),
            save_vis=bool(args.save_vis),
            vis_limit=int(args.vis_limit),
            save_region_diagnostics=bool(args.save_region_diagnostics),
        )
        per_cat[cat] = res
        line = f"[{cat}] I-AUROC={100.0*res['image_auroc']:.2f}%"
        if "pixel_auroc" in res:
            line += (
                f" | P-AUROC={100.0*res['pixel_auroc']:.2f}%"
                f" | P-AP={100.0*res['pixel_ap']:.2f}%"
                f" | PRO={100.0*res['pixel_pro']:.2f}%"
                f" | AUPRO@0.3={100.0*res['aupro_03']:.2f}%"
            )
        print(line)

    if len(per_cat) > 1:
        keys = [k for k in ("image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "pixel_pro", "aupro_03") if k in next(iter(per_cat.values()))]
        macro = {k: float(np.mean([v[k] for v in per_cat.values()])) for k in keys}
        summary = {
            "dataset": infer_dataset_tag(args.data_root),
            "method": args.method,
            "shots": int(args.shots),
            "seed": int(args.seed),
            "n_categories": len(per_cat),
            "macro_mean": macro,
            "per_category": per_cat,
        }
        print(
            "[MACRO] "
            + " | ".join(f"{k}={100.0 * macro[k]:.2f}%" for k in keys)
        )
        if args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
