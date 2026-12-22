#!/bin/bash
# Multi-card DP smoke for the GPT-2 example on MLU (single process, N threads).
#
# Usage: run_dp_smoke.sh <nthread_per_process> <total_batch_size>
# Environment:
#   BUILD_DIR            directory that holds the gpt2 binary (default: build-mlu under the repository root)
#   NUM_ITER             number of training steps (default: 1)
#   MLU_VISIBLE_DEVICES  cards to use (default: first N cards)
#   GPT2_LLMC_FILE       grouped-layout checkpoint from tools/export_gpt2_llmc_grouped.py (required)
#   GPT2_INPUT_BIN       training data .bin        (required)
#
# Step-1 train loss reference (GPT-2 124M FP32, tiny_shakespeare, llmc-official
# data): ~5.25. A world_size-N DP run must report the same value; if it scales
# with N, the kAvg path of the collective is broken (see CnclImpl::ScaleAvg).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build-mlu}"

NTHREAD="${1:?usage: run_dp_smoke.sh <nthread_per_process> <total_batch_size>}"
TOTAL_BATCH="${2:?usage: run_dp_smoke.sh <nthread_per_process> <total_batch_size>}"

: "${GPT2_LLMC_FILE:?run_dp_smoke: set GPT2_LLMC_FILE to the grouped-layout checkpoint}"
: "${GPT2_INPUT_BIN:?run_dp_smoke: set GPT2_INPUT_BIN to the training data .bin}"
for path in "$BUILD_DIR/gpt2" "$GPT2_LLMC_FILE" "$GPT2_INPUT_BIN"; do
  if [ ! -e "$path" ]; then
    echo "run_dp_smoke: not found: $path" >&2
    exit 2
  fi
done

if [ -z "${MLU_VISIBLE_DEVICES:-}" ]; then
  MLU_VISIBLE_DEVICES="$(seq -s, 0 $((NTHREAD - 1)))"
fi
export MLU_VISIBLE_DEVICES
export GLOG_minloglevel=2

cd "$BUILD_DIR"
exec ./gpt2 --device privateuse1 \
  --llmc_filepath "$GPT2_LLMC_FILE" \
  --input_bin "$GPT2_INPUT_BIN" \
  --nthread_per_process "$NTHREAD" \
  --total_batch_size "$TOTAL_BATCH" \
  --num_iteration "${NUM_ITER:-1}"
