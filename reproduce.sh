#!/usr/bin/env bash
# Reproducible command reference for all LENS paper experiments (Tables 1-10 & Supplementary).
# Usage:
#   MVTEC_ROOT=/data/mvtec_ad VISA_ROOT=/data/visa REALIAD_ROOT=/data/realiad #   LOCO_ROOT=/data/mvtec_loco WEIGHTS_DIR=./weights bash reproduce.sh
set -euo pipefail

PYTHON="${PYTHON:-python3}"
MVTEC_ROOT="${MVTEC_ROOT:-/path/to/mvtec_ad}"
VISA_ROOT="${VISA_ROOT:-/path/to/visa}"
REALIAD_ROOT="${REALIAD_ROOT:-/path/to/realiad}"
LOCO_ROOT="${LOCO_ROOT:-/path/to/mvtec_loco}"
WEIGHTS_DIR="${WEIGHTS_DIR:-weights}"
OUT_ROOT="${OUT_ROOT:-outputs_repro}"

VITL="${WEIGHTS_DIR}/dinov2_vitl14_reg4_pretrain.pth"
VITB="${WEIGHTS_DIR}/dinov2_vitb14_reg4_pretrain.pth"
VITS="${WEIGHTS_DIR}/dinov2_vits14_reg4_pretrain.pth"

echo "=== 0. Self-contained CPU smoke test ==="
"${PYTHON}" tests/test_lens_smoke.py

cat <<'EOF'

Edit the dataset environment variables (MVTEC_ROOT, VISA_ROOT, REALIAD_ROOT, LOCO_ROOT)
and uncomment the target experiment blocks below to run full GPU evaluations.

--- Table 1: Main Benchmark Evaluation (MVTec-AD & VisA, K in {1, 4}, seeds 1..5) ---
for DATASET_NAME in mvtec visa; do
  DATA_DIR=$([ "$DATASET_NAME" = "mvtec" ] && echo "$MVTEC_ROOT" || echo "$VISA_ROOT")
  for SHOTS in 1 4; do
    for SEED in 1 2 3 4 5; do
      for METHOD in baseline lens; do
        ${PYTHON} scripts/eval_lens.py           --data_root "${DATA_DIR}" --method "${METHOD}" --arch large           --weights_path "${VITL}" --shots "${SHOTS}" --seed "${SEED}"           --out_dir "${OUT_ROOT}/table1/${DATASET_NAME}/${METHOD}_k${SHOTS}_s${SEED}"
      done
    done
  done
done

--- Table 2: Component Ablation Rows (a)-(i) ---
for METHOD in baseline rwr rwr_pqw rwr_pqw_gaussian lens lens_no_pqw baseline_mr lens_corr_only lens_fp_only; do
  for SEED in 1 2 3 4 5; do
    ${PYTHON} scripts/eval_lens.py       --data_root "${MVTEC_ROOT}" --method "${METHOD}" --arch large       --weights_path "${VITL}" --shots 1 --seed "${SEED}"       --out_dir "${OUT_ROOT}/table2/${METHOD}_k1_s${SEED}"
  done
done

--- Table 3: Covariance Source & Spectral Estimator Controls (RWR without PQW) ---
for SRC in residual feature; do
  for EST in mp ledoit_wolf ridge; do
    ${PYTHON} scripts/eval_lens.py       --data_root "${MVTEC_ROOT}" --method rwr --arch large --weights_path "${VITL}"       --cov_source "${SRC}" --cov_estimator "${EST}" --shots 1 --seed 1       --out_dir "${OUT_ROOT}/table3/${SRC}_${EST}_k1_s1"
  done
done

--- Table 4: Leave-out Exclusion Radius R in {0, 1, 3, 5} ---
for R in 0 1 3 5; do
  ${PYTHON} scripts/eval_lens.py     --data_root "${MVTEC_ROOT}" --method lens --arch large --weights_path "${VITL}"     --leave_out_radius "${R}" --shots 1 --seed 1     --out_dir "${OUT_ROOT}/table4/R${R}_k1_s1"
done

--- Table 5: Paired Single-Pass Guided-Filter Scale Control (w in {12, 18, 22} px vs. adaptive w_c) ---
${PYTHON} scripts/eval_guided_scale.py   --data_root "${MVTEC_ROOT}" --arch large --weights_path "${VITL}"   --shots 1 --seed 1 --fixed_radii 12 18 22   --out_json "${OUT_ROOT}/table5/mvtec_k1_s1.json"

--- Table 6: Real-IAD (30 categories, deterministic 500-image stratified subset) ---
for METHOD in baseline lens; do
  ${PYTHON} scripts/eval_lens.py     --data_root "${REALIAD_ROOT}" --method "${METHOD}" --arch large --weights_path "${VITL}"     --shots 1 --seed 1 --test_subsample 500 --scratch_maps     --out_dir "${OUT_ROOT}/table6/${METHOD}_k1_s1"
done

--- Table 7: MVTec LOCO (automatic structural_anomalies vs. logical_anomalies split) ---
for METHOD in baseline lens; do
  ${PYTHON} scripts/eval_lens.py     --data_root "${LOCO_ROOT}" --method "${METHOD}" --arch large --weights_path "${VITL}"     --shots 1 --seed 1 --out_dir "${OUT_ROOT}/table7/${METHOD}_k1_s1"
done

--- Table 8: Backbone Scaling (ViT-S/14-R, ViT-B/14-R, ViT-L/14-R) ---
${PYTHON} scripts/eval_lens.py --data_root "${MVTEC_ROOT}" --method lens --arch small --weights_path "${VITS}" --shots 1 --seed 1
${PYTHON} scripts/eval_lens.py --data_root "${MVTEC_ROOT}" --method lens --arch base  --weights_path "${VITB}" --shots 1 --seed 1
${PYTHON} scripts/eval_lens.py --data_root "${MVTEC_ROOT}" --method lens --arch large --weights_path "${VITL}" --shots 1 --seed 1

--- Table 9: Query Corruption Robustness (brightness 0.8/1.2, noise 0.03, JPEG 60) ---
${PYTHON} scripts/eval_lens.py --data_root "${MVTEC_ROOT}" --method lens --weights_path "${VITL}" --corruption brightness --corruption_value 0.8
${PYTHON} scripts/eval_lens.py --data_root "${MVTEC_ROOT}" --method lens --weights_path "${VITL}" --corruption brightness --corruption_value 1.2
${PYTHON} scripts/eval_lens.py --data_root "${MVTEC_ROOT}" --method lens --weights_path "${VITL}" --corruption noise --corruption_value 0.03
${PYTHON} scripts/eval_lens.py --data_root "${MVTEC_ROOT}" --method lens --weights_path "${VITL}" --corruption jpeg --corruption_value 60

--- Table 10: Synchronized GPU Efficiency & Peak VRAM Benchmark ---
${PYTHON} scripts/benchmark_efficiency.py   --data_root "${MVTEC_ROOT}" --category bottle --methods baseline lens   --arch large --weights_path "${VITL}" --shots 1 --warmups 20 --timed_queries 100 --repeats 5

--- Supplementary Table S7: 5-Fold Split-Conformal Operating-Point Diagnostic ---
${PYTHON} scripts/eval_operating_point.py   --baseline_dir "${OUT_ROOT}/table1/mvtec/baseline_k1_s1"   --lens_dir "${OUT_ROOT}/table1/mvtec/lens_k1_s1"   --dataset mvtec --alphas 0.05 0.10 --folds 5
EOF
