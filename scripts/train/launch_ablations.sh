#!/bin/bash
# Sequential sensitivity-ablation queue (configs/ablate/<tag>.yaml, each trains
# stage-1 ckpt 700 -> 1700). Finished ablations (final ckpt present) are skipped,
# so re-running continues the list; each ablation retries on transient failures.
# Usage: nohup bash scripts/train/launch_ablations.sh [NGPU] > ablations.out 2>&1 &
set -u
cd "$(dirname "$0")/../.."
NGPU=${1:-8}

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ABLS="sensitivity_threshold_z0_0.5 sensitivity_threshold_z0_2.0 \
sensitivity_sharpness_gamma_z_0.75 sensitivity_sharpness_gamma_z_3.0 \
sensitivity_fallback_lambda_cont_0.25 sensitivity_fallback_lambda_cont_1.0 \
structural_no_scale_balancing structural_sliding_window_gate"

for tag in $ABLS; do
  LOGDIR=logs_ablate/$tag
  mkdir -p "$LOGDIR"
  attempts=0
  while [ ! -d "$LOGDIR/checkpoint_model_001700" ] && [ "$attempts" -lt 12 ]; do
    attempts=$((attempts + 1))
    echo "=== ABLATION $tag attempt $attempts $(date '+%m-%d %H:%M') ==="
    torchrun --nproc_per_node="$NGPU" --master_port=29509 \
      train.py --config_path "configs/ablate/$tag.yaml" \
      --logdir "$LOGDIR" --wandb-save-dir wandb \
      > "$LOGDIR/train.out" 2>&1
    [ -d "$LOGDIR/checkpoint_model_001700" ] || sleep 600
  done
done
echo "ALL_ABLATIONS_DONE"
