#!/bin/bash
# Flip test-time augmentation: predict every scored image mirrored with each seed, fuse each
# seed with its mirror, and all six together, with weighted box fusion, then rescore.
#SBATCH --job-name=cv_tta
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gn-16-14-00,gn-09-17-00,gn-16-26-00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
source slurm/koa_env.sh
R=runs/detect
SEEDS="y26x_kf_i960 y26x_kf_i960_s1 y26x_kf_i960_s2"
uv run python -m cdc.detect.flip_tta --runs $SEEDS --head nms --imgsz 960
ALL=""
for s in $SEEDS; do
    uv run python -m cdc.detect.ensemble --name ${s}_tta2 --method wbf --members $R/$s $R/${s}_flip
    ALL="$ALL $R/$s $R/${s}_flip"
done
uv run python -m cdc.detect.ensemble --name y26x_kf_i960_ens6tta --method wbf --members $ALL
uv run python -m cdc.score.kfold --runs-root $R --out $R/kfold_tta.csv
uv run python -m cdc.score.kfold_errors --head nms --imgsz 960 --out $R/kfold_errors_tta \
    --runs y26x_kf_i960_ens3wbf y26x_kf_i960_ens6tta
echo "=== done"
