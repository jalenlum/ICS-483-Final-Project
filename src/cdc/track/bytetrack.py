"""ByteTrack over saved detections, with the tracker built into supervision 0.30.6.

Each call tracks one sequence of frames from a fresh tracker. A frame's detections are rows of
x1, y1, x2, y2, score in image pixels. Detections scoring under MIN_SCORE never reach the
tracker; ByteTrack's activation threshold decides which of the rest can start a new track.

The tracker returns the detector's own box for every detection it keeps (not a smoothed Kalman
box), with the id of the track it joined, as rows of x1, y1, x2, y2, track_id.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # supervision warns when OpenCV is not installed
    import supervision as sv

MIN_SCORE = 0.1
LOST_TRACK_BUFFER = 30  # frames a lost track is kept to be found again, one second at 30 FPS
MATCH_THRESHOLD = 0.8
FPS = 30


def track(
    frames: Sequence[np.ndarray],
    activation: float,
    min_score: float = MIN_SCORE,
    lost_track_buffer: int = LOST_TRACK_BUFFER,
    match_threshold: float = MATCH_THRESHOLD,
) -> list[np.ndarray]:
    """Track one sequence; returns per frame the kept boxes as x1, y1, x2, y2, track_id rows."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        tracker = sv.ByteTrack(
            track_activation_threshold=activation,
            lost_track_buffer=lost_track_buffer,
            minimum_matching_threshold=match_threshold,
            frame_rate=FPS,
        )
    out = []
    for dets in frames:
        dets = np.asarray(dets, float).reshape(-1, 5)
        dets = dets[dets[:, 4] >= min_score]
        detections = sv.Detections(
            xyxy=dets[:, :4].copy(), confidence=dets[:, 4].copy(), class_id=np.zeros(len(dets), int)
        )
        kept = tracker.update_with_detections(detections)
        ids = np.asarray(kept.tracker_id, float).reshape(-1, 1)
        out.append(np.hstack([np.asarray(kept.xyxy, float).reshape(-1, 4), ids]))
    return out
