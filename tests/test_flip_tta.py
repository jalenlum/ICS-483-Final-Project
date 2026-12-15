"""Tests for mapping boxes found on mirrored frames back to the original frame."""
# pylint: disable=missing-function-docstring

import numpy as np

from cdc.detect.flip_tta import unflip


def test_unflip_mirrors_corners_and_keeps_x1_left_of_x2():
    out = unflip(np.array([[10.0, 5.0, 30.0, 25.0]]), width=100)
    assert out.tolist() == [[70.0, 5.0, 90.0, 25.0]]


def test_unflip_twice_is_the_identity():
    boxes = np.array([[0.0, 0.0, 12.5, 8.0], [40.0, 3.0, 99.0, 50.0]])
    assert np.allclose(unflip(unflip(boxes, 100), 100), boxes)


def test_unflip_handles_no_boxes():
    assert unflip(np.zeros((0, 4)), 640).shape == (0, 4)
