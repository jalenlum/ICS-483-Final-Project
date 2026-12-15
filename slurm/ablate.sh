#!/bin/bash
# The ablations behind docs/results.md: model size, learning rate and training size, all on the
# same k-fold sets with 640 px training. Run after the k-fold data is built (slurm/build.sbatch):
#   mkdir -p logs && bash slurm/ablate.sh
# Array tasks 0-11 train seeds 0-2 on the four sets; 0-3 trains seed 0 only. A last CPU job
# rescores every run under runs/detect (kfold.csv) and the spread over seeds (kfold_seeds.csv).
set -euo pipefail
A=configs/detect/ablate
jobs=()
for c in y26m_kf_lr002 y26l_kf_lr002 y26x_kf_lr002; do
    jobs+=($(sbatch --parsable --array=0-11 --export=ALL,CONFIG=$A/$c.yaml slurm/train.sbatch))
done
for c in y26x_kf_lr001 y26x_kf_lr0005; do
    jobs+=($(sbatch --parsable --array=0-3 --export=ALL,CONFIG=$A/$c.yaml slurm/train.sbatch))
done
after=$(IFS=:; echo "${jobs[*]}")
score=$(sbatch --parsable --dependency=afterok:$after --job-name=cv_score --partition=shared \
    --cpus-per-task=2 --mem=16G --time=02:00:00 --output=logs/%x_%j.out \
    --wrap "source slurm/koa_env.sh && uv run python -m cdc.score.kfold \
        && uv run python -m cdc.score.kfold_seeds --csv runs/detect/kfold.csv")
echo "train ${jobs[*]}, score $score"
