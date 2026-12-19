"""Tests for the synthetic scenario generator."""
# pylint: disable=missing-function-docstring

import numpy as np
import pytest

from cdc.forecast.scenarios import FRAMES, generate, school, solo

torch = pytest.importorskip("torch")

# pylint: disable=wrong-import-position
from cdc.forecast.data import FishWindows  # noqa: E402


def _heading(boxes):
    centre = boxes[..., :2] + boxes[..., 2:] / 2
    step = np.diff(centre, axis=-2)
    return np.unwrap(np.arctan2(step[..., 1], step[..., 0]), axis=-1)


def test_generate_is_seeded_and_gives_valid_boxes():
    a, b = generate(50, seed=1), generate(50, seed=1)
    assert len(a) == 50 and all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    for c in a:
        assert c.shape[1:] == (FRAMES, 4) and c.dtype == np.float32
        assert np.isfinite(c).all() and (c[..., 2:] > 1).all()


def test_turn_scenario_turns_hard_and_cruise_does_not():
    rng = np.random.default_rng(0)
    turn = np.ptp(_heading(solo(rng, "turn", 200)), axis=1)
    cruise = np.ptp(_heading(solo(rng, "cruise", 200)), axis=1)
    assert np.median(turn) > np.radians(45) > np.median(cruise)


def test_school_leader_turns_before_the_others():
    rng = np.random.default_rng(0)
    first = []
    for _ in range(50):
        h = _heading(school(rng, 5))
        rate = np.abs(np.diff(h, axis=1))
        first.append(rate.argmax(1))
    first = np.array(first)
    assert (first[:, 0] <= first[:, 1:].min(1)).mean() > 0.7


def test_generated_chunks_make_windows_with_neighbours():
    data = FishWindows.from_tracks(generate(20, seed=0))
    assert len(data) == sum(len(c) for c in generate(20, seed=0)) * (FRAMES - 19)
    nb, mask = data.neighbours(torch.arange(len(data)), 4)
    assert nb.shape[1:] == (4, 10, 4) and mask.any()
