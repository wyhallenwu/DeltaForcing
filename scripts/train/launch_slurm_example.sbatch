#!/bin/bash
#SBATCH --job-name=delta-forcing
#SBATCH --partition=gpu
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=96:00:00
#SBATCH --output=slurm_%j.out

# SLURM launcher example. Adjust partition/gres to your cluster and point
# STAGE to the wrapper you want. Activate your environment first, e.g.:
#   source ~/miniconda3/etc/profile.d/conda.sh && conda activate forcing
set -x
cd "$SLURM_SUBMIT_DIR"

STAGE=${STAGE:-scripts/train/train_stage2.sh}
NGPU=${NGPU:-8}

bash "$STAGE" "$NGPU"
