#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Retrospective 5-fold label-disjoint split-conformal operating-point diagnostic (Table S7).

Reads paired `per_image.json` outputs produced by `scripts/eval_lens.py` for Baseline
and LENS. For each category, deterministic SHA-256 hashing partitions images into K
folds without using labels or scores; each held-out fold is thresholded using only the
normal images in the remaining K-1 folds via the non-randomized upper-tail conformal
order statistic ceil((n + 1) * (1 - alpha)) - 1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np


def deterministic_fold(dataset: str, category: str, image_id: str, folds: int) -> int:
    key = f"lens-fpr-v1|{dataset}|{category}|{image_id}"
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16) % int(folds)


def conformal_upper_threshold(normal_scores: List[float], alpha: float) -> float:
    """Non-randomized upper-tail split-conformal threshold (+inf if n is too small)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    vals = sorted(float(s) for s in normal_scores)
    if not all(math.isfinite(s) for s in vals):
        raise ValueError("Non-finite calibration score encountered")
    idx = math.ceil((len(vals) + 1) * (1.0 - alpha)) - 1
    return vals[idx] if 0 <= idx < len(vals) else float("inf")


def read_per_image(path: Path) -> Dict[str, Dict[str, object]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, object]] = {}
    for row in rows:
        key = str(row["id"])
        if key in out:
            raise ValueError(f"Duplicate image id {key!r} in {path}")
        out[key] = row
    return out


def evaluate_paired_category(
    baseline_rows: Dict[str, Dict[str, object]],
    lens_rows: Dict[str, Dict[str, object]],
    *,
    dataset: str,
    category: str,
    alpha: float,
    folds: int,
) -> Dict[str, object]:
    if baseline_rows.keys() != lens_rows.keys():
        raise ValueError(f"Mismatched image IDs in category {category!r}")
    ids = sorted(baseline_rows.keys())
    fold_of = {k: deterministic_fold(dataset, category, k, folds) for k in ids}
    result: Dict[str, object] = {
        "category": category,
        "alpha": float(alpha),
        "n_normal": sum(int(baseline_rows[k]["label"]) == 0 for k in ids),
        "n_anomaly": sum(int(baseline_rows[k]["label"]) == 1 for k in ids),
    }

    for tag, records in (("baseline", baseline_rows), ("lens", lens_rows)):
        fp = tp = n0 = n1 = inf_folds = 0
        for f in range(folds):
            cal = [float(records[k]["score"]) for k in ids if fold_of[k] != f and int(records[k]["label"]) == 0]
            tau = conformal_upper_threshold(cal, alpha)
            if math.isinf(tau):
                inf_folds += 1
            for k in ids:
                if fold_of[k] != f:
                    continue
                flagged = float(records[k]["score"]) > tau
                if int(records[k]["label"]) == 0:
                    n0 += 1
                    fp += int(flagged)
                else:
                    n1 += 1
                    tp += int(flagged)
        result[f"{tag}_fpr"] = (fp / n0) if n0 else None
        result[f"{tag}_tpr"] = (tp / n1) if n1 else None
        result[f"{tag}_infinite_folds"] = inf_folds
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="5-fold split-conformal operating-point diagnostic (Table S7).")
    ap.add_argument("--baseline_dir", type=Path, required=True, help="Directory with <category>/per_image.json for Baseline.")
    ap.add_argument("--lens_dir", type=Path, required=True, help="Directory with <category>/per_image.json for LENS.")
    ap.add_argument("--dataset", type=str, default="mvtec")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.10])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out_json", type=Path, default=None)
    args = ap.parse_args()

    cats = sorted(p.parent.name for p in args.baseline_dir.glob("*/per_image.json"))
    if not cats:
        raise FileNotFoundError(f"No <category>/per_image.json files found under {args.baseline_dir}")

    summary = []
    for alpha in args.alphas:
        rows = []
        for cat in cats:
            b_path = args.baseline_dir / cat / "per_image.json"
            l_path = args.lens_dir / cat / "per_image.json"
            if not l_path.exists():
                raise FileNotFoundError(f"Missing paired LENS output: {l_path}")
            rows.append(
                evaluate_paired_category(
                    read_per_image(b_path),
                    read_per_image(l_path),
                    dataset=args.dataset,
                    category=cat,
                    alpha=float(alpha),
                    folds=int(args.folds),
                )
            )
        macro = {
            "dataset": args.dataset,
            "target_fpr": float(alpha),
            "n_categories": len(rows),
            "baseline_fpr_pct": 100.0 * float(np.mean([r["baseline_fpr"] for r in rows])),
            "lens_fpr_pct": 100.0 * float(np.mean([r["lens_fpr"] for r in rows])),
            "baseline_tpr_pct": 100.0 * float(np.mean([r["baseline_tpr"] for r in rows])),
            "lens_tpr_pct": 100.0 * float(np.mean([r["lens_tpr"] for r in rows])),
            "delta_tpr_pp": 100.0 * float(np.mean([r["lens_tpr"] - r["baseline_tpr"] for r in rows])),
            "per_category": rows,
        }
        summary.append(macro)
        print(
            f"[{args.dataset}] target FPR={100.0*alpha:.0f}% | "
            f"obs FPR {macro['baseline_fpr_pct']:.1f}% -> {macro['lens_fpr_pct']:.1f}% | "
            f"TPR {macro['baseline_tpr_pct']:.1f}% -> {macro['lens_tpr_pct']:.1f}% "
            f"({macro['delta_tpr_pp']:+.1f} pp)"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
