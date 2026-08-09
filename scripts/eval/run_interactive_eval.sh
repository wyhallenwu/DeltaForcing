#!/bin/bash
# Run interactive-benchmark inference for one config on one GPU.
# Usage: bash scripts/eval/run_interactive_eval.sh <config.yaml> [GPU]
set -e
cd "$(dirname "$0")/../.."
CONFIG=$1
GPU=${2:-0}

CUDA_VISIBLE_DEVICES=$GPU python interactive_inference.py --config_path "$CONFIG"
