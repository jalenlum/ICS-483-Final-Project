#!/bin/bash
# The team's transformer forecaster (9 members) on the official validate chunks:
#   sbatch slurm/forecaster.sbatch
# 1. Each member's settings, read from its checkpoint.
# 2. ADE and FDE against constant velocity on the true tracks (cdc.forecast.evaluate), on the
#    held-out chunks 0306 and 0507, which no member trained on, and on the six tune chunks, which
#    the members fine-tuned on.
# 3. The full pipeline with the forecaster in place of the straight line, on the 6-way TTA
#    detections at the straight line's picked ByteTrack threshold (0.30), so only the forecaster
#    changes. Writes runs/pipeline_forecaster/y26x_kf_i960_ens6tta/.
# Needs the members under checkpoints/members/ (see docs/forecaster.md) and the saved detections.
#SBATCH --job-name=cv_forecaster
#SBATCH --partition=shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
source slurm/koa_env.sh
uv sync -q --extra detect
MEMBERS=(checkpoints/members/tunecv_{cvk9,flip,nb4}_off5_final_seed_{0,1,2}/last.pt)
PKG=data/wave_003/participants
mkdir -p runs/forecast

echo "=== members"
uv run --extra detect python - "${MEMBERS[@]}" <<'EOF'
import sys

from cdc.forecast.predict import load

for path in sys.argv[1:]:
    m = load(path)
    d, heads, layers = m.arch.tolist()
    params = sum(p.numel() for p in m.parameters())
    print(f"{path}: width {d}, heads {heads}, layers {layers}, base velocity over "
          f"{int(m.cv_k)} steps, {int(m.neighbours)} neighbours, {params / 1e6:.2f}M parameters")
EOF

echo "=== true tracks, held-out chunks 0306 and 0507 (never trained on)"
uv run --extra detect python -m cdc.forecast.evaluate "$PKG@0306,0507" --split validate \
    --checkpoint "${MEMBERS[@]}" | tee runs/forecast/heldout.json
echo "=== true tracks, tune chunks (the members fine-tuned on these)"
uv run --extra detect python -m cdc.forecast.evaluate "$PKG@0102,0304,0501,0503,0504,0506" \
    --split validate --checkpoint "${MEMBERS[@]}" | tee runs/forecast/tune.json

echo "=== full pipeline, 6-way TTA detections, ByteTrack 0.30"
uv run --extra detect python -m cdc.pipeline --run y26x_kf_i960_ens6tta --head nms --imgsz 960 \
    --thresholds 0.30 --forecaster "${MEMBERS[@]}" --out runs/pipeline_forecaster
echo "=== done"
