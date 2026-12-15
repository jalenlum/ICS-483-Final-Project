# CDC 2026 Fish Challenge: YOLO26-X Detection with a Basic Tracking and Forecasting Pipeline

Final project built on the IEEE CDC 2026 Student Competition "Tracking Life
Underwater": fish detection (Task 1), tracking (Task 2) and motion prediction (Task 3) on
30 FPS underwater video.

This repo holds the YOLO26-X detector study, run with k-fold cross-validation over the
competition's validate chunks, and a deliberately basic pipeline around it:

- **Detection:** YOLO26-X trained at 960 px, three seeds, with weighted box fusion of the seeds
  and flip test-time augmentation.
- **Tracking:** ByteTrack, the stock implementation in `supervision`.
- **Forecasting:** a straight line, where each fish keeps the velocity of its last observed step.

Every number in [docs/results.md](docs/results.md) comes from the commands below and is scored
with the organizers' own scorers.

## Setup

Install uv (https://docs.astral.sh/uv/), then from the repo root:

    uv sync                    # light install: data, tracking, forecasting, scoring, tests
    uv sync --extra detect     # GPU machines: adds torch and ultralytics

Python 3.11 is pinned in .python-version, and uv.lock pins every package.

Fetch the organizers' helper repo at a pinned commit and build its synthetic example (colored
shapes, not fish), used by the tests and as a dry run:

    bash scripts/build_synthetic.sh      # PYTHON=python bash ... where python3 is missing

## Data

The competition data is never committed (the competition rules forbid sharing it), and neither
are weights or predictions. Put the download in the top-level data/ folder, which git ignores:

    data/wave_003/participants/manifest.json            train and validate chunks
    data/wave_003_supplemental/manifest.json            the organizers' supplement package

The format is described in the organizers' helper repo:
https://github.com/Lukas-Moroz/fish-tracking-coco-tools (docs/DATA_FORMAT.md).

## K-fold sets

The 8 validate chunks are split into 6 tune chunks and 2 held-out chunks (src/cdc/data/kfold.py).
Each fold scores 2 tune chunks and trains on the train split, the other 4 tune chunks and the
supplement. The held-out set scores the 2 held-out chunks and trains on everything else.

| Set | Scored chunks | Used for |
|---|---|---|
| fold0 | 0102, 0501 | tune |
| fold1 | 0304, 0503 | tune |
| fold2 | 0504, 0506 | tune |
| heldout | 0306, 0507 | reported once settings are fixed |

So every validate chunk is predicted by a model that never trained on it. Every setting (the
detector's confidence cutoff, ByteTrack's threshold) is chosen on other folds only, and the
held-out chunks never choose anything.

    uv run python -m cdc.data.kfold data/wave_003/participants \
        --supplement data/wave_003_supplemental --out data/kfold

This writes the four YOLO datasets (data/kfold/yolo/<set>/), the COCO ground truth of each set's
scored chunks (data/kfold/coco/<set>.json), and their entries in configs/datasets.yaml.

## Reproduce

On the Koa cluster (Slurm), every job in order, each waiting for the one before:

    mkdir -p logs && bash slurm/submit_all.sh

The steps, which run just as well by hand on any GPU machine:

1. **Train** YOLO26-X on each set and seed. One template config covers all 12 runs:

       uv run python -m cdc.detect.run train --config configs/detect/y26x_kf_i960.yaml --set fold0 --seed 0
       uv run python -m cdc.detect.run evaluate --config configs/detect/y26x_kf_i960.yaml --set fold0 --seed 0

   `evaluate` writes COCO predictions of the set's scored chunks to
   runs/detect/<run>/preds_kfold-<set>_<head>_<size>.json and scores them.
   (`slurm/train.sbatch`, array 0-11.)

2. **Fuse and score**: weighted box fusion of the three seeds, then the official detection score
   (S_D, Document 04) of every run, with each set's cutoff chosen on the other folds.
   (`slurm/fuse.sbatch`.)

       uv run python -m cdc.detect.ensemble --name y26x_kf_i960_ens3wbf --method wbf \
           --members runs/detect/y26x_kf_i960 runs/detect/y26x_kf_i960_s1 runs/detect/y26x_kf_i960_s2
       uv run python -m cdc.score.kfold                  # runs/detect/kfold.csv
       uv run python -m cdc.score.kfold_seeds --csv runs/detect/kfold.csv
       uv run python -m cdc.score.kfold_errors --runs y26x_kf_i960_ens3wbf

3. **Flip test-time augmentation**: predict mirrored images and fuse each seed with its mirror,
   and all six together. (`slurm/tta.sbatch`.)

4. **Full pipeline**: ByteTrack and the straight-line forecast on the saved detections, scored
   for detection, tracking and prediction with the organizers' scorers. ByteTrack's threshold
   is picked on the tune chunks. (`slurm/pipeline.sbatch`.)

       uv run python -m cdc.pipeline --run y26x_kf_i960_ens3wbf --head nms --imgsz 960

   This writes runs/pipeline/<run>/ with the threshold sweep (sweep.csv), the picked threshold's
   scores (summary.json), and that threshold's files in the organizers' submission layout
   (detection/, tracking/, predictions.json). The pipeline then reads those files back through
   the organizers' file-level scorers, the code behind their command-line tools, and stores the
   result in summary.json next to its own scores for all 8 validate chunks; the two must agree.
   (The package's manifest also lists the supplement's chunks, which ship separately, so the
   organizers' loader is given the manifest without them; see cdc.pipeline.load_dataset.)

### Ablations

The model size, learning rate and training size ablations that chose the recipe are five more
templates in configs/detect/ablate/, trained the same way at 640 px. After the k-fold data is
built:

    mkdir -p logs && bash slurm/ablate.sh

This queues 44 training tasks (three seeds for YOLO26-M, -L and -X, one seed for the two other
learning rates) and then rescores everything under runs/detect. Any one of them by hand:

    uv run python -m cdc.detect.run train --config configs/detect/ablate/y26l_kf_lr002.yaml --set fold0 --seed 0

## Layout

    configs/detect/y26x_kf_i960.yaml   the final training recipe, a template over set and seed
    configs/detect/ablate/             the ablations that chose it (model size, learning rate)
    configs/datasets.yaml              scored images and ground truth of each set
    src/cdc/data/                      release loader, COCO and YOLO converters, k-fold sets
    src/cdc/detect/                    training and prediction (run, yolo26), box fusion, flip TTA
    src/cdc/track/bytetrack.py         ByteTrack over saved detections
    src/cdc/forecast/straight.py       last-step straight-line forecast
    src/cdc/score/                     official detection score, k-fold scoring, error breakdown
    src/cdc/pipeline.py                detection, tracking and forecast scored end to end
    slurm/                             the Koa jobs: submit_all.sh runs them in order, ablate.sh
                                       queues the ablations
    tests/                             unit tests, and the pipeline on the synthetic example

## Tests

    uv run pytest
    uv run ruff check . && uv run ruff format --check .

The tests that need Ultralytics are skipped without the detect extra. The pipeline test runs on
the organizers' synthetic example, with the ground-truth boxes standing in for the detector, and
checks that the organizers' command-line scorers agree with the pipeline's own scores.

## Credits

Team members of the CDC 2026 entry this project comes from:

- Detection: Jalen Lum (YOLO, this repo) and Michael
- Tracking: Anson and Elijah
- Forecasting: Kanta and Christian

The release loader (src/cdc/data/release.py) was written together with Kanta for the team's
code. The tracker and forecast here are textbook baselines written for this project; they are
not the team's competition tracker or forecaster.

Built on [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics),
[ByteTrack](https://arxiv.org/abs/2110.06864) as implemented in
[supervision](https://github.com/roboflow/supervision), and the organizers'
[fish-tracking-coco-tools](https://github.com/Lukas-Moroz/fish-tracking-coco-tools) for the data
format and every official score.
