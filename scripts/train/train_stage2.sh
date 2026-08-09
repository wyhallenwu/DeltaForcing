#!/bin/bash
# Stage 2 — Delta Forcing (main method). Resumes automatically from the latest
# checkpoint in the logdir; validation runs every 100 steps and is logged to wandb.
# Usage: bash scripts/train/train_stage2.sh [NGPU] [CONFIG]
#   CONFIG defaults to the main config; pass configs/longlive_train_long_dense_ckpt.yaml
#   for dense permanent checkpoints (every 100 steps, rotation disabled).
set -e
cd "$(dirname "$0")/../.."
NGPU=${1:-8}
CONFIG=${2:-configs/longlive_train_long.yaml}

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

torchrun \
  --nproc_per_node="$NGPU" \
  --master_port=29506 \
  train.py \
  --config_path "$CONFIG" \
  --logdir logs_stage2 \
  --wandb-save-dir wandb
