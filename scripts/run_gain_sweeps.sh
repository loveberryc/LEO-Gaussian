#!/usr/bin/env bash
set -euo pipefail

# Hyperparameter-sweep launcher for the channel-allocation analysis in the appendix.
# Usage examples:
#   GPU=0 CASE_ID=2 SWEEP=wt bash scripts/run_gain_sweeps.sh
#   GPU=0 CASE_ID=2 SWEEP=all ITERATIONS=30000 bash scripts/run_gain_sweeps.sh
# Values can be overridden with WT_VALUES, ES_VALUES, ER_VALUES, ANCHOR_VALUES.

GPU="${GPU:-0}"
CASE_ID="${CASE_ID:-2}"
SWEEP="${SWEEP:-wt}"
ITERATIONS="${ITERATIONS:-40000}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-sweep_case${CASE_ID}}"
WT_VALUES="${WT_VALUES:-0 0.5 0.8 0.9 0.95 0.97 0.99 1.0}"
ES_VALUES="${ES_VALUES:-0 0.001 0.01 0.1 1}"
ER_VALUES="${ER_VALUES:-0 0.001 0.01 0.05 0.1 1}"
ANCHOR_VALUES="${ANCHOR_VALUES:-256 512 1024 2048}"

data_path="data/dir_4d_case${CASE_ID}_sparse50.pickle"
init_path="data/init_dir_4d_case${CASE_ID}_sparse50.npy"
config_path="configs/leo_case${CASE_ID}.yml"
[[ -f "${data_path}" ]] || { echo "Missing ${data_path}" >&2; exit 1; }
[[ -f "${init_path}" ]] || { echo "Missing ${init_path}" >&2; exit 1; }
[[ -f "${config_path}" ]] || { echo "Missing ${config_path}" >&2; exit 1; }
mkdir -p log

run_one() {
  local tag="$1"; shift
  local run_name="${OUTPUT_PREFIX}_${tag}"
  CUDA_VISIBLE_DEVICES="${GPU}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}" \
    python train.py \
      --config "${config_path}" \
      --source_path "${data_path}" \
      --dirname "${run_name}" \
      --iterations "${ITERATIONS}" \
      --test_iterations "${ITERATIONS}" \
      --save_iterations "${ITERATIONS}" \
      --checkpoint_iterations "${ITERATIONS}" \
      --eval_temporal_metrics "$@" \
      2>&1 | tee "log/${run_name}.log"
}

case "${SWEEP}" in
  wt)
    for v in ${WT_VALUES}; do run_one "wt${v}" --s4_dx_anchor_weight "${v}"; done ;;
  eta_s)
    for v in ${ES_VALUES}; do run_one "etas${v}" --s4_ds_hex_weight "${v}"; done ;;
  eta_r)
    for v in ${ER_VALUES}; do run_one "etar${v}" --s4_dr_hex_weight "${v}"; done ;;
  anchors)
    for v in ${ANCHOR_VALUES}; do run_one "anchors${v}" --num_anchors "${v}"; done ;;
  all)
    for v in ${WT_VALUES}; do run_one "wt${v}" --s4_dx_anchor_weight "${v}"; done
    for v in ${ES_VALUES}; do run_one "etas${v}" --s4_ds_hex_weight "${v}"; done
    for v in ${ER_VALUES}; do run_one "etar${v}" --s4_dr_hex_weight "${v}"; done
    for v in ${ANCHOR_VALUES}; do run_one "anchors${v}" --num_anchors "${v}"; done ;;
  *) echo "SWEEP must be one of: wt, eta_s, eta_r, anchors, all" >&2; exit 2 ;;
esac
