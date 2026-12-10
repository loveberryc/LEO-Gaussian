#!/usr/bin/env bash
set -euo pipefail

# Matched channel-gain control for the plain Eulerian X2-GS baseline.
# This reproduces the control configuration described in Appendix C.6 without
# enabling the LEO anchor module. Defaults match the reported damped-control setting.
# Usage: GPU=0 CASE_ID=1 ITERATIONS=30000 bash scripts/run_x2_gain_control.sh

GPU="${GPU:-0}"
CASE_ID="${CASE_ID:-1}"
ITERATIONS="${ITERATIONS:-30000}"
DX_GAIN="${DX_GAIN:-0.01}"
DS_GAIN="${DS_GAIN:-1.0}"
DR_GAIN="${DR_GAIN:-0.01}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-x2_gain_control}"

data_path="data/dir_4d_case${CASE_ID}_sparse50.pickle"
init_path="data/init_dir_4d_case${CASE_ID}_sparse50.npy"
[[ -f "${data_path}" ]] || { echo "Missing ${data_path}" >&2; exit 1; }
[[ -f "${init_path}" ]] || { echo "Missing ${init_path}" >&2; exit 1; }

run_name="${OUTPUT_PREFIX}_case${CASE_ID}_dx${DX_GAIN}_ds${DS_GAIN}_dr${DR_GAIN}"
mkdir -p log
CUDA_VISIBLE_DEVICES="${GPU}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}" \
  python train.py \
    --source_path "${data_path}" \
    --iterations "${ITERATIONS}" \
    --coarse_iter 5000 \
    --test_iterations "${ITERATIONS}" \
    --save_iterations "${ITERATIONS}" \
    --checkpoint_iterations "${ITERATIONS}" \
    --lambda_tv 0.05 \
    --lambda_prior 1.0 \
    --dx_gain "${DX_GAIN}" \
    --ds_gain "${DS_GAIN}" \
    --dr_gain "${DR_GAIN}" \
    --dirname "${run_name}" \
    --eval_temporal_metrics \
    2>&1 | tee "log/${run_name}.log"
