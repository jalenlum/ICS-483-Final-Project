#!/bin/bash
# The basic full pipeline (ByteTrack + straight-line forecast, official scorers) on the saved
# detections of one run per array task:
#   sbatch --array=0-2 slurm/pipeline.sbatch
#SBATCH --job-name=cv_pipeline
#SBATCH --partition=shared
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
source slurm/koa_env.sh
RUNS=(y26x_kf_i960 y26x_kf_i960_ens3wbf y26x_kf_i960_ens6tta)
uv run python -m cdc.pipeline --run "${RUNS[$SLURM_ARRAY_TASK_ID]}" --head nms --imgsz 960
echo "=== done"
