# Results

All scores are the competition's official metrics, on the k-fold sets described in the README.
Every validate chunk is scored with predictions from the model that did not train on it, and
every setting is chosen on other folds or the tune chunks only.

- **S_D** (Document 04): detection F1 averaged over IoU thresholds 0.50 to 0.85.
- **ID score** (Document 04): identity F1 of the tracks at IoU 0.50.
- **S_P** (Document 05): mean of exp(-ADE / 25 px) over every ground-truth fish of every
  10-frame window, where ADE is the mean distance of the ten forecast centres. A fish with no
  matched track at frame 10 scores 0.

Tune is the 6 tune chunks pooled over the three folds; held-out is the 2 held-out chunks,
which never choose anything and hold only 162 window-fish, so differences there are noisy.

## Detection: YOLO26-X

YOLO26-X from COCO weights, trained at 960 px for 40 epochs (configs/detect/y26x_kf_i960.yaml),
scored with the one-to-many head and NMS (IoU 0.7). Each set's confidence cutoff is chosen on the
other folds (src/cdc/score/kfold.py). From `slurm/fuse.sbatch` and `slurm/tta.sbatch`.

### How the recipe was chosen

These ablations change one thing at a time, on the same k-fold sets. They all train at 640 px
from COCO weights for 40 epochs with SGD (configs/detect/ablate/, queued by `slurm/ablate.sh`)
and are graded with the NMS head.

**Model size.** Learning rate 0.002, three seeds each, mean (standard deviation):

| Model | Grading size | Tune S_D | Held-out S_D | Fold 0 | Fold 1 | Fold 2 |
|---|---|---|---|---|---|---|
| YOLO26-M | 640 | 0.879 (0.002) | 0.944 (0.007) | 0.861 | 0.832 | 0.931 |
| YOLO26-M | 960 | 0.871 (0.005) | 0.949 (0.002) | 0.841 | 0.840 | 0.925 |
| YOLO26-L | 640 | 0.887 (0.002) | 0.933 (0.007) | 0.883 | 0.822 | 0.936 |
| YOLO26-L | 960 | 0.889 (0.010) | 0.933 (0.000) | 0.862 | 0.858 | 0.939 |
| **YOLO26-X** | 640 | **0.903** (0.002) | 0.933 (0.009) | 0.897 | 0.856 | 0.943 |
| **YOLO26-X** | 960 | **0.903** (0.005) | 0.945 (0.006) | 0.885 | 0.873 | 0.943 |

On the tune chunks going from M to L adds 0.008 and from L to X adds 0.016, and every YOLO26-X seed beats every
YOLO26-L seed. The two held-out chunks do not rank the sizes the same way, which is why they are
never used to choose.

**Learning rate for YOLO26-X.** One seed (seed 0) each:

| Learning rate | Tune, 640 | Tune, 960 | Held-out, 640 | Held-out, 960 |
|---|---|---|---|---|
| 0.0005 | 0.899 | 0.890 | 0.931 | 0.956 |
| 0.001 | 0.907 | 0.901 | 0.927 | 0.950 |
| **0.002** | 0.901 | 0.902 | 0.942 | 0.950 |

0.001 and 0.002 are within seed noise of each other (the three seeds at 0.002 span 0.901 to
0.905 on tune at 640 px), and 0.0005 is lower on the tune chunks. The recipe keeps 0.002.

**Training size for YOLO26-X.** Three seeds each, mean (standard deviation):

| Training size | Grading size | Tune S_D | Held-out S_D | Fold 0 | Fold 1 | Fold 2 |
|---|---|---|---|---|---|---|
| 640 | 960 | 0.903 (0.005) | 0.945 (0.006) | 0.885 | 0.873 | 0.943 |
| **960** | **960** | **0.915** (0.008) | **0.963** (0.003) | 0.906 | 0.874 | 0.952 |
| 960 | 1280 | 0.900 (0.001) | 0.959 (0.002) | 0.886 | 0.855 | 0.946 |

Training at 960 px (batch 4 to fit a 16 GB GPU) adds 0.012 on tune and 0.018 on held-out and
improves every fold, as long as grading stays at 960 px. This is the final recipe,
configs/detect/y26x_kf_i960.yaml, used in everything below.

### Seeds, grading size and head of the final recipe

Three seeds, mean (standard deviation):

| Head, grading size | Tune S_D | Held-out S_D | Fold 0 | Fold 1 | Fold 2 |
|---|---|---|---|---|---|
| **NMS, 960** | **0.915 (0.008)** | **0.963 (0.003)** | 0.906 | 0.874 | 0.952 |
| NMS, 1280 | 0.900 (0.001) | 0.959 (0.002) | 0.886 | 0.855 | 0.946 |
| End-to-end, 960 | 0.903 (0.006) | 0.953 (0.012) | 0.891 | 0.865 | 0.943 |
| End-to-end, 1280 | 0.893 (0.004) | 0.952 (0.003) | 0.884 | 0.849 | 0.934 |

Grading at the training size beats grading larger, and the NMS head beats the end-to-end head.

### Fusing seeds and flip test-time augmentation

NMS head at 960 px. Weighted box fusion (WBF) averages overlapping boxes weighted by score and
lowers the score of a box fewer members found (src/cdc/detect/ensemble.py). Flip TTA adds a
prediction of the mirrored image, mapped back (src/cdc/detect/flip_tta.py).

| Detections | Models run per frame | Tune S_D | Held-out S_D |
|---|---|---|---|
| One seed, mean of three | 1 | 0.915 | 0.963 |
| One seed + its mirror, WBF, mean of three | 2 | 0.921 | 0.969 |
| Three seeds, pooled NMS | 3 | 0.914 | 0.967 |
| Three seeds, WBF | 3 | 0.919 | 0.969 |
| **Three seeds and their mirrors, WBF (6-way)** | 6 | **0.926** | **0.971** |

Fusion helps on both sets and every fold, and WBF beats pooled NMS. Mirroring one model is
about as good as fusing three seeds for the same cost, and fusing all six is best, at six
times the inference time of one model.

`slurm/fuse.sbatch` also writes an error breakdown (runs/detect/kfold_errors/) by fish size, by
chunk, and by kind of miss or false box.

## Full pipeline: ByteTrack and a straight-line forecast

The saved detections go through ByteTrack (supervision 0.30.6, detections of score 0.1 or more,
lost tracks kept 30 frames) and a straight-line forecast that continues each fish's last observed
step (src/cdc/pipeline.py). ByteTrack's activation threshold is swept from 0.20 to 0.70 and picked
by the best tune S_P. From `slurm/pipeline.sbatch`.

| Detections | Picked threshold | Tune S_D | Tune ID | Tune S_P | Held-out S_D | Held-out ID | Held-out S_P |
|---|---|---|---|---|---|---|---|
| One seed (seed 0) | 0.20 | 0.912 | 0.933 | 0.570 | 0.958 | 0.959 | 0.648 |
| Three seeds, WBF | 0.25 | 0.921 | 0.925 | 0.572 | 0.962 | 0.986 | 0.654 |
| **6-way flip TTA, WBF** | 0.30 | **0.925** | 0.928 | **0.582** | **0.970** | 0.977 | **0.665** |

Fish matched at frame 10 (IoU 0.5) out of all window-fish:

| Detections | Tune | Held-out |
|---|---|---|
| One seed | 1034 / 1110 (93.2%) | 159 / 162 |
| Three seeds, WBF | 1038 / 1110 (93.5%) | 160 / 162 |
| 6-way flip TTA, WBF | 1054 / 1110 (95.0%) | 162 / 162 |

For each run, the organizers' scorers reading back the written submission files give exactly the
pipeline's own scores over all 8 validate chunks (summary.json, `rescored_from_files`).

### What the pipeline shows

- Better detections carry through: the 6-way detector finds more fish at frame 10 and gives the
  best S_P on both sets, ahead of one seed by 0.012 (tune) and 0.017 (held-out).
- The forecast, not the detector, now limits S_P. Even with 95 to 100% of fish matched at frame
  10, S_P stays near 0.58 (tune) and 0.66 (held-out): a straight line from a single step
  amplifies one frame of box jitter ten times and cannot follow turns. This is where a learned
  motion model would gain the most.
- ByteTrack's threshold matters little for S_P (within 0.003 from 0.20 to 0.50 on tune), while
  the ID score prefers higher thresholds, so the picked threshold depends on which task counts.

### The ablations through the full pipeline

Every ablation run above also goes through the same ByteTrack and straight-line forecast, with
the threshold picked per run by its own tune S_P (`slurm/pipeline_ablate.sbatch`, summarized by
cdc.score.pipeline_seeds). S_D here is scored on the boxes ByteTrack keeps, so it differs a
little from the detector-only S_D above. Mean over seeds (standard deviation of S_P); the
learning-rate rows are one seed.

| Detector | Training / grading size | Tune S_D | Tune ID | Tune S_P | Held-out S_D | Held-out ID | Held-out S_P |
|---|---|---|---|---|---|---|---|
| YOLO26-M (baseline) | 640 / 640 | 0.880 | 0.910 | 0.547 (0.002) | 0.947 | 0.963 | 0.643 |
| YOLO26-M | 640 / 960 | 0.870 | 0.898 | 0.551 (0.003) | 0.952 | 0.968 | 0.619 |
| YOLO26-L | 640 / 640 | 0.887 | 0.927 | 0.552 (0.004) | 0.940 | 0.953 | 0.623 |
| YOLO26-L | 640 / 960 | 0.879 | 0.907 | 0.556 (0.004) | 0.914 | 0.927 | 0.632 |
| YOLO26-X | 640 / 640 | 0.905 | 0.922 | 0.560 (0.004) | 0.936 | 0.955 | 0.636 |
| YOLO26-X | 640 / 960 | 0.900 | 0.926 | 0.563 (0.002) | 0.924 | 0.931 | 0.639 |
| YOLO26-X, lr 0.001 | 640 / 640 | 0.909 | 0.919 | 0.556 | 0.924 | 0.935 | 0.631 |
| YOLO26-X, lr 0.001 | 640 / 960 | 0.898 | 0.942 | 0.558 | 0.954 | 0.985 | 0.640 |
| YOLO26-X, lr 0.0005 | 640 / 640 | 0.902 | 0.906 | 0.547 | 0.928 | 0.940 | 0.617 |
| YOLO26-X, lr 0.0005 | 640 / 960 | 0.886 | 0.916 | 0.550 | 0.958 | 0.988 | 0.631 |
| **YOLO26-X (final recipe)** | **960 / 960** | **0.914** | **0.933** | **0.570** (0.003) | **0.963** | **0.980** | **0.650** |

Every run's written submission files rescore to the pipeline's own numbers.

- The detector ranking carries through to the forecast: on tune, S_P rises from M to L to X and
  again with 960 px training, the same order as detection. From the baseline (YOLO26-M at 640 px)
  to the final single model, tune S_D gains 0.034 but S_P only 0.023, because the straight-line
  forecast caps what better boxes can add. Fusing seeds and flips (table above) adds 0.012 more.
- The learning rate makes no difference beyond seed noise once the forecast is scored.
- The two held-out clips (162 window-fish) do not rank M, L and X at 640 px the same way, as with
  detection alone; only the final recipe is best on both sets.
- The picked ByteTrack threshold ranges from 0.20 to 0.55 across runs, since S_P barely moves
  with it.

## Compute

Everything ran on the University of Hawaii's Koa cluster, one GPU per training job. Every
training run used 40 epochs on one Quadro RTX 5000 (16 GB) or one RTX A4000 (16 GB), whichever
was free. The training times below are Ultralytics' own (results.csv), so they leave out queue
time and the prediction step.

| Training runs | Size, batch | Runs | Mean time per run |
|---|---|---|---|
| YOLO26-M, lr 0.002, 3 seeds | 640, 16 | 12 | 50 min |
| YOLO26-L, lr 0.002, 3 seeds | 640, 16 | 12 | 58 min |
| YOLO26-X, lr 0.002, 3 seeds | 640, 8 | 12 | 55 min |
| YOLO26-X, lr 0.001 and 0.0005, 1 seed | 640, 8 | 8 | 74 min |
| **YOLO26-X final recipe, 3 seeds** | **960, 4** | 12 | **154 min** |

The 56 training runs (4 sets each, folds 0 to 2 and the held-out set) took 73.5 GPU-hours in
all: 33 on the RTX 5000 and 23 on the A4000. Training at 960 px costs about 2.8 times as much as
at 640 px. After training:

- Predicting all four sets of one run at both grading sizes took about 6 minutes on one GPU.
- Flip test-time augmentation of the three final seeds took 4 minutes on one RTX 5000.
- Weighted box fusion took 8 minutes on a CPU node.
- The full pipeline (threshold sweep, tracking, forecasts, official scoring and the rescored
  submission files) takes 2 to 7 minutes per detector on 2 CPU cores. All 24 ablation runs
  finished within 7 minutes as one array job.
