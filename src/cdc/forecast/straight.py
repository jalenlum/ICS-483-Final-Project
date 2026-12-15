"""Straight-line forecast: each fish keeps moving at the velocity of its last observed step.

For a track whose box centre is c_t in the last observed frame and c_(t-1) in the frame before,
the forecast k frames ahead is c_t + k * (c_t - c_(t-1)). A track first seen in the last
observed frame has no velocity yet and is forecast to stay where it is.
"""

from __future__ import annotations

import numpy as np

STEPS = 10


def center(xyxy) -> np.ndarray:
    """Centre of an x1, y1, x2, y2 box."""
    x1, y1, x2, y2 = np.asarray(xyxy, float)[:4]
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2])


def last_step(last, previous=None, steps: int = STEPS) -> list[list[float]]:
    """Future centres from the last box and the box one frame earlier (None if not seen)."""
    now = center(last)
    velocity = np.zeros(2) if previous is None else now - center(previous)
    k = np.arange(1, steps + 1)[:, None]
    return (now + k * velocity).round(3).tolist()
