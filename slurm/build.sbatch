#!/bin/bash
# Build the four k-fold YOLO datasets and COCO ground truths, and fetch the organizers' helper
# (CPU only). Expects the competition package in data/wave_003/participants and the
# organizers' supplement in data/wave_003_supplemental.
#SBATCH --job-name=cv_build
#SBATCH --partition=shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
source slurm/koa_env.sh
uv sync --extra detect
bash scripts/build_synthetic.sh
uv run python -m cdc.data.kfold data/wave_003/participants \
    --supplement data/wave_003_supplemental --out data/kfold
