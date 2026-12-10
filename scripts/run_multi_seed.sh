#!/usr/bin/env bash
set -euo pipefail

# Reproduce the three-seed diagnostic protocol reported in the appendix.
# Usage: GPU=0 CASES="1" SEEDS="0 1 2" bash scripts/run_multi_seed.sh

GPU="${GPU:-0}"
CASES="${CASES:-1}"
SEEDS="${SEEDS:-0 1 2}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-leo_seed}"

mkdir -p log
for case_id in ${CASES}; do
  data_path="data/dir_4d_case${case_id}_sparse50.pickle"
  init_path="data/init_dir_4d_case${case_id}_sparse50.npy"
  config_path="configs/leo_case${case_id}.yml"
  [[ -f "${data_path}" ]] || { echo "Missing ${data_path}" >&2; exit 1; }
  [[ -f "${init_path}" ]] || { echo "Missing ${init_path}" >&2; exit 1; }
  [[ -f "${config_path}" ]] || { echo "Missing ${config_path}" >&2; exit 1; }

  for seed in ${SEEDS}; do
    run_name="${OUTPUT_PREFIX}${seed}_case${case_id}"
    CUDA_VISIBLE_DEVICES="${GPU}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}" \
      python train.py \
        --config "${config_path}" \
        --source_path "${data_path}" \
        --dirname "${run_name}" \
        --seed "${seed}" \
        --test_iterations 40000 \
        --save_iterations 40000 \
        --checkpoint_iterations 40000 \
        --eval_temporal_metrics \
        2>&1 | tee "log/${run_name}.log"
  done
done
