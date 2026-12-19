#!/bin/bash
# The basic full pipeline (ByteTrack + straight-line forecast, official scorers) on the saved
# detections of every ablation run (slurm/ablate.sh) and of the final recipe's other two seeds,
# one run and grading size per array task, then the seed summary (cdc.score.pipeline_seeds):
#   sbatch --array=0-23 slurm/pipeline_ablate.sbatch
# Writes runs/pipeline_ablate/i<size>/<run>/ (sweep.csv, summary.json, submission files). The
# last task to finish writes runs/pipeline_ablate/pipeline_runs.csv and pipeline_seeds.csv.
#SBATCH --job-name=cv_pipe_abl
#SBATCH --partition=shared
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
source slurm/koa_env.sh
TASKS=()
for r in y26m_kf_lr002 y26l_kf_lr002 y26x_kf_lr002; do
    for s in "" _s1 _s2; do TASKS+=("$r$s 640" "$r$s 960"); done
done
for r in y26x_kf_lr001 y26x_kf_lr0005; do TASKS+=("$r 640" "$r 960"); done
TASKS+=("y26x_kf_i960_s1 960" "y26x_kf_i960_s2 960")
read -r RUN SIZE <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID: $RUN at $SIZE px"
uv run python -m cdc.pipeline --run "$RUN" --head nms --imgsz "$SIZE" --out "runs/pipeline_ablate/i$SIZE"

# Seed 0 of the final recipe comes from slurm/pipeline.sbatch; include it once it exists.
extra=()
[ -f runs/pipeline/y26x_kf_i960/summary.json ] && extra=(--extra runs/pipeline/y26x_kf_i960/summary.json)
uv run python -m cdc.score.pipeline_seeds "${extra[@]}"
echo "=== done"
