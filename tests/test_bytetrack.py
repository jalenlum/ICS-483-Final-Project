"""Tests for ByteTrack over saved detections (cdc.track.bytetrack)."""
# pylint: disable=missing-function-docstring

import numpy as np

from cdc.track.bytetrack import track


def _moving(n=12, score=0.9):
    """Two boxes moving right in opposite rows, one frame per row of the output."""
    return [
        np.array(
            [[10 + 3 * t, 10, 40 + 3 * t, 30, score], [200 - 3 * t, 100, 230 - 3 * t, 120, score]]
        )
        for t in range(n)
    ]


def test_two_fish_keep_two_ids():
    out = track(_moving(), activation=0.5)
    ids = [tuple(sorted(int(i) for i in f[:, 4])) for f in out[1:]]
    assert len(set(ids)) == 1 and len(ids[0]) == 2


def test_kept_boxes_are_the_detectors_own_boxes():
    frames = _moving()
    out = track(frames, activation=0.5)
    for got, given in zip(out[1:], frames[1:], strict=True):
        got = got[np.argsort(got[:, 0])][:, :4]
        given = given[np.argsort(given[:, 0])][:, :4]
        np.testing.assert_allclose(got, given)


def test_detections_under_min_score_never_reach_the_tracker():
    out = track(_moving(score=0.05), activation=0.01)
    assert all(len(f) == 0 for f in out)


def test_activation_threshold_blocks_weak_new_tracks():
    out = track(_moving(score=0.3), activation=0.5)
    assert all(len(f) == 0 for f in out)


def test_empty_frames_are_fine():
    out = track([np.zeros((0, 5))] * 3, activation=0.5)
    assert [f.shape for f in out] == [(0, 5)] * 3
