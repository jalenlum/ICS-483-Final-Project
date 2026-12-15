#!/bin/bash
# Train and grade YOLO26-X on every set and seed, one array task each (12 tasks):
#   sbatch --array=0-11 slurm/train.sbatch
# Task i trains set SETS[i % 4] with seed i / 4 from the one template config, then writes and
# scores its predictions on the set's scored chunks at 960 and 1280 px with both heads. A killed
# task resumes from last.pt when resubmitted. Up to about 9 h per task on an RTX 5000.
#SBATCH --job-name=cv_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gn-16-14-00,gn-09-17-00,gn-16-26-00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
source slurm/koa_env.sh
CONFIG=${CONFIG:-configs/detect/y26x_kf_i960.yaml}
SETS=(fold0 fold1 fold2 heldout)
SET=${SETS[$((SLURM_ARRAY_TASK_ID % 4))]}
SEED=$((SLURM_ARRAY_TASK_ID / 4))
echo "=== GPU"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "=== $CONFIG set $SET seed $SEED"
uv run python -m cdc.detect.run train --config "$CONFIG" --set "$SET" --seed "$SEED"
uv run python -m cdc.detect.run evaluate --config "$CONFIG" --set "$SET" --seed "$SEED"
echo "=== done"
