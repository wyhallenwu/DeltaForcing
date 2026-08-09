#!/bin/bash
# Resilient direct-run launcher (no SLURM): retries the training command until
# the target checkpoint exists, with a per-GPU free-memory gate so a co-tenant
# process on a shared node makes the launcher wait instead of crash-looping.
# Transient NCCL timeouts (co-tenancy stalls) are absorbed by auto-resume.
#
# Usage: bash scripts/train/launch_resilient.sh <config> <logdir> <target_step> [min_gpus] [min_free_gib]
# Example:
#   nohup bash scripts/train/launch_resilient.sh \
#     configs/longlive_train_long_dense_ckpt.yaml logs_stage2_rerun 3500 6 100 \
#     > logs_stage2_rerun/launcher.out 2>&1 &
set -u
cd "$(dirname "$0")/../.."

CONFIG=$1
LOGDIR=$2
TARGET=$LOGDIR/checkpoint_model_$(printf "%06d" "$3")
MIN_GPUS=${4:-6}
MIN_FREE_GIB=${5:-100}
mkdir -p "$LOGDIR"

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8

probe_gpus() {  # CUDA-healthy cards with enough free memory, emptiest first
python - "$MIN_FREE_GIB" <<'PYEOF'
import sys, torch
min_free = int(sys.argv[1]) * 1024**3
good = []
for i in range(torch.cuda.device_count()):
    try:
        torch.cuda.set_device(i)
        x = torch.randn(64, 64, device=f"cuda:{i}"); (x @ x).sum().item()
        free_b, _ = torch.cuda.mem_get_info(i)
        if free_b > min_free:
            good.append((free_b, i))
        torch.cuda.empty_cache()
    except Exception:
        pass
good.sort(reverse=True)
print(",".join(str(i) for _, i in good))
PYEOF
}

attempts=0
while [ ! -d "$TARGET" ] && [ "$attempts" -lt 40 ]; do
  DEVS=$(probe_gpus)
  NGPU=$(echo "$DEVS" | awk -F',' '{print NF}')
  if [ -z "$DEVS" ] || [ "$NGPU" -lt "$MIN_GPUS" ]; then
    echo "[launcher] memory gate: <$MIN_GPUS cards with >=${MIN_FREE_GIB}G free; waiting 10 min"
    sleep 600
    continue
  fi
  attempts=$((attempts + 1))
  echo "[launcher] attempt $attempts $(date '+%m-%d %H:%M') on CUDA devs $DEVS"
  CUDA_VISIBLE_DEVICES=$DEVS torchrun --nproc_per_node="$NGPU" --master_port=29777 \
    train.py --config_path "$CONFIG" --logdir "$LOGDIR" --wandb-save-dir wandb \
    > "$LOGDIR/train.out" 2>&1
  echo "[launcher] attempt $attempts exited $(date '+%m-%d %H:%M')"
  [ -d "$TARGET" ] || sleep 300
done
echo "[launcher] DONE"
