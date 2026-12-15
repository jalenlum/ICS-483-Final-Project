#!/bin/bash
# Every job of the study in order, each waiting for the one before it. From the repo root:
#   mkdir -p logs && bash slurm/submit_all.sh
set -euo pipefail
build=$(sbatch --parsable slurm/build.sbatch)
train=$(sbatch --parsable --dependency=afterok:$build --array=0-11 slurm/train.sbatch)
fuse=$(sbatch --parsable --dependency=afterok:$train slurm/fuse.sbatch)
tta=$(sbatch --parsable --dependency=afterok:$fuse slurm/tta.sbatch)
pipe=$(sbatch --parsable --dependency=afterok:$tta --array=0-2 slurm/pipeline.sbatch)
echo "build $build, train $train, fuse $fuse, tta $tta, pipeline $pipe"
