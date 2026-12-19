"""The transformer forecaster on ByteTrack's tracks of one 10-frame window, for cdc.pipeline.

Each track's history is its box in the ten observed frames. Gaps inside are filled linearly
and missing ends hold the nearest real box, as the competition pipeline does
(src/cdc/submit/forecast.py there). Every track of the window is a candidate neighbour for the
members that attend to other fish, and the forecast is the members' mean future centres.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from cdc.forecast.model import Ensemble, Forecaster
from cdc.forecast.predict import load, predict_grid
from cdc.forecast.windows import OBSERVED


def load_ensemble(paths: Sequence[str | Path], device: str = "cpu") -> Forecaster | Ensemble:
    """One checkpoint as itself, several as an ensemble that averages their centres."""
    if not paths:
        raise ValueError("need at least one forecaster checkpoint")
    models = [load(p, device) for p in paths]
    return models[0] if len(models) == 1 else Ensemble(models).eval()


def histories(tracked: Sequence[np.ndarray]) -> dict[int, np.ndarray]:
    """Track id to (10, 4) x, y, width, height boxes over the observed frames.

    tracked holds one array of x1, y1, x2, y2, track_id rows per observed frame.
    """
    if len(tracked) != OBSERVED:
        raise ValueError(f"need {OBSERVED} observed frames, got {len(tracked)}")
    seen: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    for k, rows in enumerate(tracked):
        for x1, y1, x2, y2, tid in np.asarray(rows, float).reshape(-1, 5):
            seen[int(tid)][k] = np.array([x1, y1, x2 - x1, y2 - y1])
    steps = np.arange(OBSERVED)
    out = {}
    for tid, boxes in seen.items():
        when = sorted(boxes)
        b = np.stack([boxes[k] for k in when])
        out[tid] = np.stack([np.interp(steps, when, b[:, c]) for c in range(4)], -1)
    return out


@torch.no_grad()
def forecast_tracks(
    windows: Sequence[Sequence[np.ndarray]], model: Forecaster | Ensemble, batch: int = 8192
) -> list[dict[int, list[list[float]]]]:
    """Per window, track id to its 10 future centres for every track in the last frame."""
    hist = [histories(w) for w in windows]
    by_size: dict[int, list[int]] = defaultdict(list)
    for i, h in enumerate(hist):
        if h:
            by_size[len(h)].append(i)
    dev = next(model.parameters()).device
    out: list[dict[int, list[list[float]]]] = [{} for _ in windows]
    for idx in by_size.values():
        ids = [list(hist[i]) for i in idx]
        grid = np.stack([[hist[i][t] for t in t_ids] for i, t_ids in zip(idx, ids, strict=True)])
        pred = predict_grid(model, torch.as_tensor(grid, dtype=torch.float32, device=dev), batch)
        pred = pred.double().cpu().numpy()
        for i, t_ids, p in zip(idx, ids, pred, strict=True):
            last = {int(r[4]) for r in np.asarray(windows[i][-1], float).reshape(-1, 5)}
            out[i] = {t: p[j].round(3).tolist() for j, t in enumerate(t_ids) if t in last}
    return out
