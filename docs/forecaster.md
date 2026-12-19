# The team's transformer forecaster

The class pipeline forecasts each fish with a straight line (src/cdc/forecast/straight.py). Our
competition team also built a learned forecaster, which this repo includes so it can be
explained, rerun and compared with the straight line on the same tracks. Kanta and Christian
built and trained it as the team's forecasting pair. The code in src/cdc/forecast/ (except
straight.py and tracked.py) is copied unchanged from the team's competition repository, and the
nine trained checkpoints are theirs.

## Model

Each of the nine members is the same small transformer (src/cdc/forecast/model.py):

- **Input:** a fish's 10 observed boxes. Each box is expressed relative to the last observed box,
  with positions in body sizes and box size as a log ratio, so near and far fish look alike.
  Each frame's token also carries its step from the frame before and the fish's log size.
- **Body:** an encoder-only transformer, 4 layers, width 192, 4 heads, pre-norm, GELU, dropout
  0.1, about 1.9M parameters. Ten learned query tokens, one per future frame, sit after the ten
  observed tokens.
- **Output:** for each future frame, a constant-velocity guess plus a learned correction:
  `head(h) + const_vel(enc, k)`, where the guess continues the mean velocity of the last k
  observed steps. The head starts at zero, so an untrained model is exactly constant velocity
  and training only learns what to change.
- **Neighbours (one member type):** one extra token for each of the 4 nearest other fish at the
  last observed frame, built from that fish's observed path in this fish's body units.
- **Ensemble:** the forecast is the mean of the nine members' predicted centres.

The three member types, each trained with seeds 0, 1 and 2:

| Member | Base guess | What is different |
|---|---|---|
| `cvk9` | mean velocity over the last 9 steps | a steadier base guess |
| `flip` | last 3 steps | half of the training windows mirrored left to right |
| `nb4` | last 3 steps | attends to the 4 nearest other fish |

## Training

Training is two stages, both with src/cdc/forecast/train.py: AdamW (weight decay 0.05), linear
warm-up then cosine decay, gradient clipping at 1.0, 2.4 px of Gaussian noise on the observed
box corners, and batches of 1,024 windows of 10 observed and 10 future frames.

**Stage 1, pretraining (not runnable from this repo).** Tracks from four public fish datasets
(FishTrack23, BrackishMOT with its synthetic sequences, MFT25 and NOAA AFSC salmon tracking)
converted to the competition's release format, plus simulated fish tracks
(src/cdc/forecast/scenarios.py: cruising, turns, bursts, escapes, schools and crossings) as 10%
of each batch. Defaults of train.py: 20,000 steps, learning rate 3e-4, 500 warm-up steps, the
best FishTrack23 validate step kept. About 25 minutes per run on an RTX A4000. The conversion
scripts for the four datasets and the exact stage-1 commands are in Kanta's working folder, not
in either repository, so this stage is described here as the team's experiment log records it.

**Stage 2, fine-tuning.** Each member starts from its stage-1 checkpoint and fine-tunes on the
same public data with the official data mixed in at 5% of each batch (`off5`). These are the
exact arguments saved with each checkpoint (args.json):

| Argument | Value |
|---|---|
| steps, warm-up, evaluation | 3,000 steps, 100 warm-up steps, evaluated every 250 |
| learning rate | 1e-4 |
| loss | Euclidean centre distance in body units (`--euclid`) |
| official data | `--mix 0.05` of the train split and the six tune chunks of validate |
| simulated tracks | `--scenarios 0.1 20000` for `cvk9` and `flip`, none for `nb4` |
| member options | `flip`: `--flip 0.5`; `nb4`: `--neighbours 4` |
| checkpoint used | `last.pt`, the final step |

So one `flip` member, for example, was trained as

    uv run python -m cdc.forecast.train <public release roots> \
        --init <stage-1 flip checkpoint> --steps 3000 --lr 1e-4 --warmup 100 --eval-every 250 \
        --euclid --flip 0.5 --scenarios 0.1 20000 \
        --mix 0.05 data/wave_003/participants data/wave_003/participants@validate:0102,0304,0501,0503,0504,0506 \
        --val-roots <FishTrack23 release roots> --seed 0 --out runs/forecast/flip_seed_0

The two held-out chunks (0306 and 0507) were never in any member's training data, so they are
the only clean test of the forecaster. The six tune chunks were added to fine-tuning after a
3-fold check on them, so scores on them are training scores.

## Running it

The members are not in this repo (weights stay out of git). Put the nine run folders, each
with last.pt and args.json, under checkpoints/members/, check them against these SHA-256 sums,
and then run the job, which needs torch (`uv sync --extra detect`):

    sbatch slurm/forecaster.sbatch

or its steps by hand:

    uv run python -m cdc.forecast.evaluate data/wave_003/participants@0306,0507 --split validate --checkpoint checkpoints/members/tunecv_{cvk9,flip,nb4}_off5_final_seed_{0,1,2}/last.pt
    uv run python -m cdc.pipeline --run y26x_kf_i960_ens6tta --head nms --imgsz 960 --thresholds 0.30 --forecaster checkpoints/members/tunecv_{cvk9,flip,nb4}_off5_final_seed_{0,1,2}/last.pt --out runs/pipeline_forecaster

    b7cbd56f4decbc9664144848c3b5a6ea76bb858dcfc8d54829094e809dc31351  tunecv_cvk9_off5_final_seed_0/last.pt
    bb9f00ac10b721fe302115533d2afd5e219433883280a0c8bbdfc13b2137f9ca  tunecv_cvk9_off5_final_seed_1/last.pt
    d4d1a6a513825e30d4a61d0c863abb1bb14f87ff065d225b3fa0f90a642d1253  tunecv_cvk9_off5_final_seed_2/last.pt
    face86df2805aabe7237e2cb7820107cf9f4f7807971cef33015d153535e6a65  tunecv_flip_off5_final_seed_0/last.pt
    93952b62618fe4f8e98cc60391d9fbe423116c94e8ab47d157964af594c8b647  tunecv_flip_off5_final_seed_1/last.pt
    28fb2390ba76ed4cab2772f473240eef1f57e39ed6c7f79d09307a6fe67a12e6  tunecv_flip_off5_final_seed_2/last.pt
    51f856c7cc8bb1ddc78748106e8e652a8819eb02f1f02dd1f8c356f8a0f727c1  tunecv_nb4_off5_final_seed_0/last.pt
    6f5d93ecacefbde1b88af3525765ee1d37f6b3f097531c731fc7858c16c50cff  tunecv_nb4_off5_final_seed_1/last.pt
    9aaddf63e58dcc0df135b4163c390dcf2770f4419d4b6baba315fc1411fba73c  tunecv_nb4_off5_final_seed_2/last.pt

Inside the pipeline (src/cdc/forecast/tracked.py), each track's history is its box in the ten
observed frames of the window's fresh ByteTrack run. Gaps inside are filled on a straight line
and missing ends hold the nearest box, as in the competition pipeline. Every track of the window
is a candidate neighbour for `nb4`.

## Results

From `sbatch slurm/forecaster.sbatch` (KOA job 15906743, 43 minutes on 4 CPU cores). Errors are
in pixels. CV is constant velocity over the last three steps, and "line" is the repo's
straight-line forecast from the last step.

The held-out chunks 0306 and 0507 were never in any member's training data, so they are the clean
test. The members fine-tuned on the six tune chunks, so the tune rows are shown for reference
only.

| True tracks | Windows | ADE | FDE | ADE, hardest 10% | ADE, corrupted input |
|---|---|---|---|---|---|
| Held-out, forecaster | 162 | **8.39** | **15.23** | **29.40** | **10.94** |
| Held-out, CV | 162 | 10.15 | 19.68 | 35.75 | 14.66 |
| Tune, forecaster (trained on) | 1,110 | 6.10 | 9.73 | 11.59 | 8.87 |
| Tune, CV | 1,110 | 9.06 | 15.06 | 21.55 | 12.96 |

The hardest 10% are the windows with the largest CV final error in body lengths. In the corrupted
test, every window gets one of three faults: dropped frames, partial occlusion or an identity
switch.

Full pipeline on the best detector (three seeds and their mirrors, fused), ByteTrack at 0.30,
the same tracks for both forecasts:

| Chunks | Forecast | S_D | ID | S_P | FDE of matched fish |
|---|---|---|---|---|---|
| Held-out | line | 0.970 | 0.977 | 0.665 | 22.95 |
| Held-out | forecaster | 0.970 | 0.977 | **0.767** | **14.83** |
| Tune (trained on) | line | 0.925 | 0.928 | 0.582 | 24.15 |
| Tune (trained on) | forecaster | 0.925 | 0.928 | 0.738 | 10.90 |

Only the forecast changes, so S_D and ID are the same. On the held-out chunks the forecaster adds
0.102 to S_P, more than four times the 0.022 gained by every detector change together (YOLO26-M
baseline to the fused detector). The submission files written by the run rescore to the same
numbers with the organizers' scorers.

## Data and licences

The public datasets are credited with their licences in the team's competition repository
(CREDITS.md). BrackishMOT is CC BY-SA 4.0, so the members, trained partly on it, count as
derived from CC BY-SA 4.0 data wherever they are shared.
