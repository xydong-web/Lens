# LENS: Leave-out Empirical Null Scoring for Training-Free Few-Shot Industrial Anomaly Detection

This repository provides the standalone, double-anonymized reference implementation of **LENS** (*Leave-out Empirical Null Scoring*), a training-free, per-query-independent framework for few-shot industrial visual anomaly detection and localization.

LENS requires **no target-category parameter updates, no auxiliary anomaly training sets, no text prompts, and no test-batch pooling**. Given only $K$ normal support images of a target product category and a frozen DINOv2-R backbone, LENS estimates an empirical null directly from the support bank across three closed-form stages:

1. **Support-Only Empirical Null Calibration (LRE + PQW)** -- Leave-out Residual Estimation (`LRE`) combined with benign affine Pseudo-Query Warping (`PQW`) forms the view-specific normal residual second moment $\widehat{\Sigma}_v = \widehat{\Sigma}_{\mathrm{LRE},v} + \widehat{\Sigma}_{\mathrm{PQW},v}$.
2. **Marchenko-Pastur Spectral Splitting & Residual-Whitened Retrieval (RWR)** -- Spectral splitting separates above-edge nuisance directions from an isotropic noise floor $\hat{\sigma}_v^2 = \mathrm{median}_k(\lambda_k)$, re-ranks the top-$L$ cosine shortlist ($L = 8$) by whitened residual norm, and rescales scores to baseline cosine units via $c_{1,v} / c_{0,v}$.
3. **Support-Measured Spatial Rendering (MR)** -- Lag-1 Spearman spatial autocorrelation of the support leave-out field derives the correlation width $\bar{\sigma}_{\mathrm c}$; stride-2 Haar MAD estimation sets the noise-adaptive regularization $\epsilon(I) = (\kappa \hat{\sigma}_{\mathrm{noise}}(I))^2$ ($\kappa = 3.0$); two-scale color-guided filtering fuses the lattice-footprint branch ($w_{\mathrm{fp}} = 7$ px at $P = 14$) with the correlation branch ($w_{\mathrm c}$) via pixel-wise maximum while computing the image-level anomaly score strictly from the unrendered map.

---

## Repository Structure and Paper Mapping

| File / Symbol | Paper Reference | Role |
| :--- | :--- | :--- |
| `lens/config.py` (`LENSConfig`, `DinoV2Config`, `LENS_PRESETS`) | Sections 3.2-3.5, Table 2 | Declarative configuration and exact presets for Table 2 rows `(a)`-`(i)` |
| `lens/backbones/dinov2_vit.py`, `lens/backbones/dinov2.py` | Section 3.2, Table 8 | Pure-PyTorch DINOv2-R ViT (`small`/`base`/`large`, 4 registers); offline `.pth` + `torch.hub` fallback |
| `lens/calibration.py` (`build_memory_layout`, `fit_residual_whitener`, `score_residual_whitened`, `ResidualWhitener`) | Sections 3.3-3.4, Eqs. (2)-(8), Table 3 | LRE physical exclusion mask, MP spectral splitting, RWR shortlist scoring, Ledoit-Wolf / Ridge / feature-covariance controls |
| `lens/calibration.py` (`measure_rwr_correlation_width`, `estimate_haar_noise_sigma`, `color_guided_filter`, `measured_two_scale_render`, `isotropic_gaussian_blur_px`) | Section 3.5, Eqs. (9)-(10), Tables 4-5, Fig. 5 | Support correlation width $\sigma_{\mathrm c}$, Haar noise floor $\epsilon$, two-scale MR rendering, isotropic Gaussian controls |
| `lens/detector.py` (`SupportMemoryBank`, `LENSDetector`) | Section 3, Algorithm 1 | Support memory construction, PQW residual synthesis, multi-view aggregation, decoupled image scoring |
| `lens/datasets/industrial.py` | Section 4.1, Tables 1, 6, 7 | MVTec-AD, VisA (raw + `1cls.csv`), Real-IAD (deterministic stratified 500-image subset), MVTec LOCO |
| `lens/metrics.py` | Section 4.1, Fig. 6 | Image/Pixel AUROC & AP, standard PRO, strict AUPRO@0.3, thin-region width diagnostics |
| `lens/corruptions.py` | Section 4.5, Table 9 | Deterministic query-only corruptions (`brightness`, `noise`, `jpeg`) |
| `scripts/eval_lens.py` | Tables 1-4, 6-9, Supp. S1-S6, S8-S10 | Unified benchmark evaluation and ablation CLI |
| `scripts/eval_guided_scale.py` | Table 5 | Single-pass paired fixed-radius ($w \in \{12, 18, 22\}$ px) vs. support-adaptive guided-filter control |
| `scripts/eval_operating_point.py` | Supplementary Table S7 | Retrospective 5-fold label-disjoint split-conformal operating-point diagnostic |
| `scripts/benchmark_efficiency.py` | Table 10 | Synchronized GPU latency (Bank, Fit, steady-state p50/p95) and peak VRAM benchmark |
| `tests/test_lens_smoke.py` | Verification | Self-contained CPU smoke and invariant test suite (~2 s, no external data/weights needed) |

---

## Installation

Python 3.10+ with PyTorch 2.1+ (CUDA recommended for full-benchmark runs; CPU supported for unit tests):

```bash
pip install -r requirements.txt
```

Verify the standalone installation immediately (no datasets or pretrained checkpoints required):

```bash
python tests/test_lens_smoke.py
```

---

## Pretrained Backbones and Datasets

### Frozen DINOv2-R Weights

Download the official Meta Research DINOv2 with registers checkpoints into `weights/` (or pass `--weights_path /path/to/checkpoint.pth`):

- `weights/dinov2_vitl14_reg4_pretrain.pth` (ViT-L/14-R, main benchmark backbone, middle layers `4..18`)
- `weights/dinov2_vitb14_reg4_pretrain.pth` (ViT-B/14-R, Table 8 scaling, middle layers `2..9`)
- `weights/dinov2_vits14_reg4_pretrain.pth` (ViT-S/14-R, Table 8 scaling, middle layers `2..9`)

If `--weights_path` is omitted and no local file exists under `weights/`, `lens.backbones.dinov2.load_dinov2` automatically falls back to `torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_reg", pretrained=True)`.

### Supported Benchmark Layouts

Point `--data_root` to any standard MVTec-style directory (`<category>/{train/good, test/<defect>, ground_truth/<defect>}`), raw VisA (`<category>/Data/Images/...` with optional `split_csv/1cls.csv`), Real-IAD, or MVTec LOCO (supports both flat masks and per-image mask subdirectories `ground_truth/<defect>/<stem>/*.png`).

---

## Quick Start and Reproducing Paper Experiments

### 1. Full LENS vs. Baseline (Table 1)

```bash
# Full LENS (ViT-L/14-R, 1-shot, seed 1)
python scripts/eval_lens.py \
  --data_root /path/to/mvtec_ad \
  --method lens --arch large --shots 1 --seed 1 \
  --out_dir runs/mvtec_lens_k1_s1

# Baseline cosine retrieval (ViT-L/14-R, 1-shot, seed 1)
python scripts/eval_lens.py \
  --data_root /path/to/mvtec_ad \
  --method baseline --arch large --shots 1 --seed 1 \
  --out_dir runs/mvtec_baseline_k1_s1
```

### 2. Component Ablation Presets (Table 2, Rows a-i)

`scripts/eval_lens.py --method <preset>` directly reproduces every row of Table 2:

| Table 2 Row | `--method` Preset | Description |
| :---: | :--- | :--- |
| `(a)` | `baseline` | Multi-layer DINOv2-R cosine retrieval + bilinear upsampling |
| `(b)` | `rwr` | Baseline + LRE + Marchenko-Pastur RWR |
| `(c)` | `rwr_pqw` | RWR + Pseudo-Query Warping ($J=8, \alpha=1.0$) |
| `(d)` | `rwr_pqw_gaussian` | RWR + PQW + pixel-space isotropic Gaussian at $14\bar{\sigma}_{\mathrm c}$ |
| `(e)` | `lens` | **Full LENS** (RWR + PQW + two-scale color-guided MR) |
| `(f)` | `lens_no_pqw` | Full LENS without PQW |
| `(g)` | `baseline_mr` | Baseline cosine retrieval + support-measured MR |
| `(h)` | `lens_corr_only` | Full LENS keeping only the correlation-scale guided branch ($w_{\mathrm c}$) |
| `(i)` | `lens_fp_only` | Full LENS keeping only the lattice-footprint guided branch ($w_{\mathrm{fp}} = 7$ px) |
| Supp. S3/S5 | `rwr_pqw_patch_gaussian` | Per-view $28\times 28$ patch-grid isotropic Gaussian at $\sigma_{\mathrm c,v}$ |

### 3. Covariance Controls, Exclusion Radius, and Rendering Controls (Tables 3-5, Fig. 5)

```bash
# Table 3: Feature covariance or Ledoit-Wolf / Ridge shrinkage controls
python scripts/eval_lens.py --data_root /path/to/mvtec_ad --method rwr --cov_source feature --cov_estimator mp
python scripts/eval_lens.py --data_root /path/to/mvtec_ad --method rwr --cov_source residual --cov_estimator ledoit_wolf
python scripts/eval_lens.py --data_root /path/to/mvtec_ad --method rwr --cov_source residual --cov_estimator ridge

# Table 4: Leave-out exclusion radius R in {0, 1, 3, 5}
python scripts/eval_lens.py --data_root /path/to/mvtec_ad --method lens --leave_out_radius 0

# Table 5: Paired single-pass guided-filter scale control (w in {12, 18, 22} px vs. adaptive w_c)
python scripts/eval_guided_scale.py --data_root /path/to/mvtec_ad --shots 1 --seed 1 --fixed_radii 12 18 22

# Figure 5A: Fixed pixel-space isotropic Gaussian smoothing (sigma_px in {2, 4, 8, 12})
python scripts/eval_lens.py --data_root /path/to/mvtec_ad --method rwr_pqw --render_mode fixed_gaussian_px --fixed_gaussian_sigma_px 4.0
```

### 4. Real-IAD, MVTec LOCO, Backbone Scaling, Corruptions, Operating Points, and Efficiency (Tables 6-10 & S7)

See [`reproduce.sh`](reproduce.sh) for the complete command list across all benchmarks, five support seeds (`1..5`), Real-IAD 500-image deterministic stratified subset (`--test_subsample 500`), MVTec LOCO automatic structural/logical subgroup split, query corruptions (`--corruption brightness|noise|jpeg`), 5-fold split-conformal operating points (`scripts/eval_operating_point.py`), and synchronized GPU latency/VRAM profiling (`scripts/benchmark_efficiency.py`).

### Note on Vertical-Flip Coordinate Layout (Section 3.3 & Supplementary S-I)

By default, `LENSConfig.invert_vflip_layout = False` reproduces the exact frozen benchmark results reported in the paper. Passing `--invert_vflip_layout` enables the view-aware vertically mirrored exclusion layout for the `yflip` view (verified in Supplementary Section S-I to agree within 0.08 percentage points on all metrics).
