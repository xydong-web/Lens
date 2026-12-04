#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Synchronized latency and peak VRAM benchmark matching Table 10.

Protocol:
  - Builds support memory bank (K shots) and times Bank construction.
  - Times one-time category calibration Fit (separating PQW synthesis vs. RWR+MR).
  - Runs 20 warm-up queries followed by 100 timed single-image queries across 5 repeats.
  - Reports Bank (s), Fit (s), steady-state p50 & p95 (ms/img), and peak VRAM (GB).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lens.config import LENS_PRESETS, build_lens_config
from lens.datasets.industrial import (
    IndustrialTestDataset,
    build_lens_transforms,
    load_support_tensors,
    sample_support_images,
)
from lens.detector import LENSDetector
from lens.utils.seed import set_seed


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_method(
    *,
    method: str,
    arch: str,
    weights_path: Path | None,
    support: torch.Tensor,
    queries: List[torch.Tensor],
    device: torch.device,
    warmups: int,
    timed_queries: int,
    repeats: int,
) -> Dict[str, object]:
    cfg = build_lens_config(method=method, arch=arch, weights_path=weights_path)
    detector = LENSDetector(cfg, device=device)

    bank_times: List[float] = []
    fit_times: List[float] = []
    steady_ms: List[float] = []
    peak_vram_gb: List[float] = []

    for rep in range(int(repeats)):
        detector._whiteners.clear()
        detector._cosine_corr_widths.clear()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        _sync(device)
        t0 = time.perf_counter()
        bank = detector.build_support_memory(support, category=f"bench_{rep}")
        _sync(device)
        bank_times.append(time.perf_counter() - t0)

        _sync(device)
        t0 = time.perf_counter()
        detector.fit_category_calibration(bank, category=f"bench_{rep}")
        _sync(device)
        fit_times.append(time.perf_counter() - t0)

        n_q = len(queries)
        for i in range(int(warmups)):
            detector.predict(queries[i % n_q], bank, category=f"bench_{rep}")
        _sync(device)

        for i in range(int(timed_queries)):
            q = queries[(int(warmups) + i) % n_q]
            _sync(device)
            ts = time.perf_counter()
            detector.predict(q, bank, category=f"bench_{rep}")
            _sync(device)
            steady_ms.append(1000.0 * (time.perf_counter() - ts))

        if device.type == "cuda":
            peak_vram_gb.append(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

    return {
        "method": method,
        "arch": arch,
        "shots": int(support.shape[0]),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "bank_median_s": float(np.median(bank_times)),
        "fit_median_s": float(np.median(fit_times)),
        "steady_p50_ms": float(np.median(steady_ms)),
        "steady_p95_ms": float(np.percentile(steady_ms, 95)),
        "peak_vram_gb": float(np.max(peak_vram_gb)) if peak_vram_gb else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Synchronized latency and VRAM benchmark (Table 10).")
    ap.add_argument("--data_root", type=Path, default=None, help="Dataset root (omit with --synthetic).")
    ap.add_argument("--category", type=str, default="bottle")
    ap.add_argument("--synthetic", action="store_true", help="Benchmark on synthetic 392x392 tensors without dataset.")
    ap.add_argument("--methods", nargs="+", default=["baseline", "lens"], choices=sorted(LENS_PRESETS.keys()))
    ap.add_argument("--shots", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--arch", type=str, default="large", choices=["small", "base", "large"])
    ap.add_argument("--weights_path", type=Path, default=None)
    ap.add_argument("--warmups", type=int, default=20)
    ap.add_argument("--timed_queries", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out_json", type=Path, default=None)
    args = ap.parse_args()

    set_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)

    if args.synthetic or args.data_root is None:
        gen = torch.Generator().manual_seed(int(args.seed))
        support = torch.randn((int(args.shots), 3, 392, 392), generator=gen)
        queries = [torch.randn((1, 3, 392, 392), generator=gen) for _ in range(16)]
    else:
        cat_root = args.data_root / args.category
        img_tf, mask_tf = build_lens_transforms(resize=448, center_crop=392)
        sup_paths = sample_support_images(cat_root, shots=int(args.shots), seed=int(args.seed))
        support = load_support_tensors(sup_paths, image_transform=img_tf)
        ds = IndustrialTestDataset(cat_root, image_transform=img_tf, mask_transform=mask_tf, allow_missing_gt=True)
        queries = [ds[i].image.unsqueeze(0) for i in range(min(len(ds), 32))]

    results = []
    for method in args.methods:
        res = benchmark_method(
            method=method,
            arch=args.arch,
            weights_path=args.weights_path,
            support=support,
            queries=queries,
            device=device,
            warmups=int(args.warmups),
            timed_queries=int(args.timed_queries),
            repeats=int(args.repeats),
        )
        results.append(res)
        print(
            f"[{method:16s}] K={res['shots']} | Bank={res['bank_median_s']:.3f}s | "
            f"Fit={res['fit_median_s']:.3f}s | p50={res['steady_p50_ms']:.2f}ms | "
            f"p95={res['steady_p95_ms']:.2f}ms | VRAM={res['peak_vram_gb']:.2f}GB"
        )

    if len(results) >= 2 and results[0]["method"] == "baseline":
        base_p50 = results[0]["steady_p50_ms"]
        for r in results[1:]:
            pct = 100.0 * (r["steady_p50_ms"] - base_p50) / max(base_p50, 1e-9)
            print(f"Overhead ({r['method']} vs baseline p50): {r['steady_p50_ms'] - base_p50:+.2f} ms ({pct:+.2f}%)")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
