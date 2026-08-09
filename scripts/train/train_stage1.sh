#!/bin/bash
# Stage 1 — causal initialization (plain DMD, no mid-training validation).
# Usage: bash scripts/train/train_stage1.sh [NGPU]
set -e
cd "$(dirname "$0")/../.."
NGPU=${1:-8}

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

torchrun \
  --nproc_per_node="$NGPU" \
  --master_port=29500 \
  train.py \
  --config_path configs/longlive_train_init.yaml \
  --logdir logs_stage1 \
  --wandb-save-dir wandb
