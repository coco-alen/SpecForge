#!/bin/bash
set -euo pipefail

ROOT_DIR=/workspace/hanrui/syxin_old/Specforge
NUM_GPUS=8
OUTPUT_DIR=$ROOT_DIR/outputs/qwen3-8b-dflash-direct-inject
if [[ $# -ge 1 ]]; then
  NUM_GPUS=$1
  shift
fi
if [[ $# -ge 1 && "${1:0:1}" != "-" ]]; then
  OUTPUT_DIR=$1
  shift
fi
EXTRA_ARGS=("$@")

export TORCHINDUCTOR_CACHE_DIR=$ROOT_DIR/cache/compiled_kernels
export SPECFORGE_DATA_NUM_PROC=16
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
DEFAULT_SPECFORGE_PY=/workspace/hanrui/specforge/bin/python3
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$DEFAULT_SPECFORGE_PY" ]]; then
    PYTHON_BIN="$DEFAULT_SPECFORGE_PY"
  else
    PYTHON_BIN=python3
  fi
fi

cd $ROOT_DIR

$PYTHON_BIN -m torch.distributed.run \
  --standalone \
  --nproc_per_node $NUM_GPUS \
  scripts/train_dflash.py \
  --target-model-path /workspace/models/Qwen3-8B \
  --target-model-backend sglang \
  --train-data-path /workspace/hanrui/datasets/Nemotron-CodeAlpaca-qwen3-8b-800K \
  --output-dir $OUTPUT_DIR \
  --block-size 16 \
  --num-draft-layers 36 \
  --attention-backend flex_attention \
  --max-length 2048 \
  --batch-size 1 \
  --accumulation-steps 8 \
  --num-epochs 3 \
  --learning-rate 6e-4 \
  --loss-decay-gamma 7 \
  --lm-head-chunk-size 256 \
  --gradient-checkpointing \
  --chat-template qwen \
  --log-interval 50 \
  --save-interval 500 \
  --cache-dir $ROOT_DIR/cache \
  "${EXTRA_ARGS[@]}"
