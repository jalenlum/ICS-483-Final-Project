#!/usr/bin/env bash
# Fetch the organizers' helper repo at a pinned commit and build its public synthetic example
# (colored shapes, not fish) as data/demo_001/participants, for tests and a dry run.
# The pipeline's official scorers are imported from the same checkout.
# Set PYTHON=python where python3 is not on PATH (Windows).
set -euo pipefail

REV=b2b4df9c77fd567b302821279e5e64778b11e350
DIR=data/fish-tracking-coco-tools
PY=${PYTHON:-python3}

[ -d "$DIR" ] || git clone https://github.com/Lukas-Moroz/fish-tracking-coco-tools "$DIR"
git -C "$DIR" checkout -q "$REV"
rm -rf data/demo_001

"$PY" "$DIR/release_dataset.py" build "$DIR/examples/dataset" --release-id demo_001 --output data/demo_001/private
"$PY" "$DIR/release_dataset.py" participants data/demo_001/private --output data/demo_001/participants
