#!/bin/bash
# After training: fuse the 3 seeds with weighted box fusion, then score every run on the k-fold
# sets (cutoffs picked on other folds only), the spread over seeds, and where score is lost.
#SBATCH --job-name=cv_fuse
#SBATCH --partition=shared
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
source slurm/koa_env.sh
R=runs/detect
SEEDS="y26x_kf_i960 y26x_kf_i960_s1 y26x_kf_i960_s2"
uv run python -m cdc.detect.ensemble --name y26x_kf_i960_ens3wbf --method wbf \
    --members $(for s in $SEEDS; do echo $R/$s; done)
uv run python -m cdc.score.kfold --runs-root $R
uv run python -m cdc.score.kfold_seeds --csv $R/kfold.csv
uv run python -m cdc.score.kfold_errors --head nms --imgsz 960 --runs $SEEDS y26x_kf_i960_ens3wbf
echo "=== done"
