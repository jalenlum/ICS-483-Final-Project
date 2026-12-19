# ICS 483 Final Project: Detecting, Tracking and Forecasting Fish in Underwater Video

Jalen Lum, ICS 483 (Computer Vision) final project.

## Project overview

The goal is to follow every fish through short clips of 30 FPS underwater video in three steps:

1. **Detect** every fish in every frame (bounding boxes).
2. **Track** each fish across frames, giving it one identity for the whole clip.
3. **Forecast** where each fish will be: after watching 10 frames, predict its centre in each of
   the next 10 frames.

The data and the three scores come from the IEEE CDC 2026 Student Competition "Tracking Life
Underwater", which I also entered as part of a team (see Credits). This project is my own study
of the detection step, wrapped in a deliberately simple tracker and forecaster so the effect of
the detector can be measured end to end.

The questions this project answers:

- **How should a YOLO detector be trained on a small, hard dataset?** Model size, learning rate
  and image size, each measured with k-fold cross-validation over three seeds.
- **How much do seed ensembling and test-time augmentation add?** Weighted box fusion of three
  seeds, and of each seed with its mirror image.
- **How far does a better detector carry through a basic pipeline?** ByteTrack and a
  constant-velocity forecast on top of each detector, scored on all three tasks.
- **How much does a learned forecaster add over the straight line?** Our competition team's
  transformer forecaster on the same tracks of the best detector
  ([docs/forecaster.md](docs/forecaster.md)).

## Method

- **Detection:** YOLO26-X from COCO weights, fine-tuned at 960 px; three seeds, fused with
  weighted box fusion, plus horizontal-flip test-time augmentation.
- **Tracking:** ByteTrack, the stock implementation in `supervision`.
- **Forecasting:** a straight line, where each fish keeps the velocity of its last observed step.
  For comparison, the team's transformer forecaster (nine members averaged), which learns a
  correction to a constant-velocity guess; see [docs/forecaster.md](docs/forecaster.md).
- **Evaluation:** 3-fold cross-validation plus a held-out set over the labeled validation clips
  (see K-fold sets), scored with the organizers' official metrics.

## Main results

Best detector (three seeds and their mirrors, fused), with ByteTrack and the straight-line
forecast. S_D is detection F1 averaged over IoU 0.50 to 0.85, ID is tracking identity F1, and
S_P is the forecast score (1 is a perfect forecast).

| Chunks | S_D | ID | S_P |
|---|---|---|---|
| Tune (6 clips, cross-validated) | 0.925 | 0.928 | 0.582 |
| Held-out (2 clips) | 0.970 | 0.977 | 0.665 |

- Training at 960 px instead of 640 px was the largest single gain for detection (+0.012 tune,
  +0.018 held-out), and a larger model added 0.008 (M to L) and 0.016 (L to X).
- Fusing three seeds and their mirror images added another 0.011 over a single model.
- The forecast, not the detector, now limits the pipeline: 95 to 100% of fish are found in the
  last observed frame, yet S_P stays near 0.6, because a straight line from a single step
  amplifies box jitter and cannot follow turns.
- On the same tracks, the team's transformer forecaster raises held-out S_P from 0.665 to 0.767
  ([docs/forecaster.md](docs/forecaster.md)), more than four times the gain from all detector changes.

Every table, with seeds, folds and ablations, is in [docs/results.md](docs/results.md); every
number there comes from the commands below.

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

So every validate chunk is predicted by a model that never trained on it. The detector's
confidence cutoff for each set is chosen on the other folds only. ByteTrack's threshold is
chosen on the six tune chunks together, so the tune scores of the full pipeline are slightly
optimistic. The held-out chunks never choose anything.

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

Each ablation run then goes through the full pipeline, its threshold picked on its own tune S_P,
and the seeds are summarized in runs/pipeline_ablate/pipeline_seeds.csv:

    sbatch --array=0-23 slurm/pipeline_ablate.sbatch

## Layout

    configs/detect/y26x_kf_i960.yaml   the final training recipe, a template over set and seed
    configs/detect/ablate/             the ablations that chose it (model size, learning rate)
    configs/datasets.yaml              scored images and ground truth of each set
    src/cdc/data/                      release loader, COCO and YOLO converters, k-fold sets
    src/cdc/detect/                    training and prediction (run, yolo26), box fusion, flip TTA
    src/cdc/track/bytetrack.py         ByteTrack over saved detections
    src/cdc/forecast/straight.py       last-step straight-line forecast
    src/cdc/forecast/                  the team's transformer forecaster (model, data, train,
                                       evaluate, predict), and tracked.py to run it on tracks
    src/cdc/score/                     official detection score, k-fold scoring, error breakdown
    src/cdc/pipeline.py                detection, tracking and forecast scored end to end
    slurm/                             the Koa jobs: submit_all.sh runs them in order, ablate.sh
                                       queues the ablations, pipeline_ablate.sbatch scores them
                                       through the full pipeline, forecaster.sbatch runs the
                                       transformer forecaster
    tests/                             unit tests, and the pipeline on the synthetic example

## Tests

    uv run pytest
    uv run ruff check . && uv run ruff format --check .

The tests that need Ultralytics or torch (the forecaster) are skipped without the detect extra. The pipeline test runs on
the organizers' synthetic example, with the ground-truth boxes standing in for the detector, and
checks that the organizers' command-line scorers agree with the pipeline's own scores.

## Credits

The detection study, the pipeline and the ablations are my own work, done for ICS 483. They
grew out of my part of a team entry in the IEEE CDC 2026 Student Competition, where I worked on
YOLO detection. The team:

- Detection: Jalen Lum (YOLO) and Michael
- Tracking: Anson and Elijah
- Forecasting: Kanta and Christian

The release loader (src/cdc/data/release.py) was written together with Kanta. The tracker and
straight-line forecast are textbook baselines written for this project; they are not the team's
tracker. The transformer forecaster (src/cdc/forecast/ apart from straight.py and tracked.py) and
its nine trained checkpoints are the team's, built by Kanta and Christian, and are included
to explain and compare it; see [docs/forecaster.md](docs/forecaster.md).

Built on [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics),
[ByteTrack](https://arxiv.org/abs/2110.06864) as implemented in
[supervision](https://github.com/roboflow/supervision), and the organizers'
[fish-tracking-coco-tools](https://github.com/Lukas-Moroz/fish-tracking-coco-tools) for the data
format and every official score.
