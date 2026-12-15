"""Tests for the straight-line forecast (cdc.forecast.straight)."""
# pylint: disable=missing-function-docstring

import numpy as np

from cdc.forecast.straight import center, last_step


def test_center():
    np.testing.assert_allclose(center([0, 0, 10, 4]), [5, 2])


def test_keeps_the_last_step_velocity():
    out = last_step([12, 10, 22, 20], [10, 9, 20, 19])
    assert len(out) == 10
    np.testing.assert_allclose(out[0], [19, 16])
    np.testing.assert_allclose(out[-1], [37, 25])


def test_new_track_stays_put():
    assert last_step([0, 0, 10, 10], None, steps=3) == [[5.0, 5.0]] * 3
