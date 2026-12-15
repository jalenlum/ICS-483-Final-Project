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

### Seeds, grading size and head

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
