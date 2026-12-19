"""Tests for the transformer forecaster on ByteTrack tracks (cdc.forecast.tracked)."""
# pylint: disable=missing-function-docstring

import numpy as np
import pytest

torch = pytest.importorskip("torch")

# pylint: disable=wrong-import-position
from cdc.forecast.model import Forecaster  # noqa: E402
from cdc.forecast.tracked import forecast_tracks, histories, load_ensemble  # noqa: E402


def _row(x, y, tid, w=10.0, h=6.0):
    return [x, y, x + w, y + h, tid]


def _window(missing=()):
    """Fish 1 moves 2 px right per frame, fish 2 sits still and appears in frame 4."""
    frames = []
    for k in range(10):
        rows = [] if k in missing else [_row(2.0 * k, 0.0, 1)]
        if k >= 4:
            rows.append(_row(100.0, 50.0, 2))
        frames.append(np.array(rows, float).reshape(-1, 5))
    return frames


def test_histories_fill_gaps_and_hold_the_ends():
    h = histories(_window(missing=(3, 4)))
    assert set(h) == {1, 2}
    np.testing.assert_allclose(h[1][:, 0], 2.0 * np.arange(10))  # gap filled on the line
    np.testing.assert_allclose(h[2][:, :2], [[100.0, 50.0]] * 10)  # start held at first box
    np.testing.assert_allclose(h[1][:, 2:], [[10.0, 6.0]] * 10)


def test_histories_need_ten_frames():
    with pytest.raises(ValueError, match="10 observed frames"):
        histories(_window()[:9])


def test_untrained_forecaster_continues_the_line_for_tracks_in_the_last_frame():
    window = _window()
    window[-1] = window[-1][window[-1][:, 4] == 1]  # fish 2 lost in the last frame
    out = forecast_tracks([window, _window()], Forecaster())
    assert set(out[0]) == {1} and set(out[1]) == {1, 2}
    centres = np.array(out[1][1])
    np.testing.assert_allclose(centres[:, 0], 23.0 + 2.0 * np.arange(1, 11), atol=1e-3)
    np.testing.assert_allclose(centres[:, 1], 3.0, atol=1e-3)
    np.testing.assert_allclose(out[1][2], [[105.0, 53.0]] * 10, atol=1e-3)


def test_empty_windows_give_no_forecasts():
    assert forecast_tracks([[np.zeros((0, 5))] * 10], Forecaster()) == [{}]


def test_load_ensemble_averages_several_checkpoints(tmp_path):
    paths = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        m = Forecaster(d=32, heads=2, layers=1)
        torch.nn.init.normal_(m.head.weight, std=0.1)
        paths.append(tmp_path / f"m{seed}.pt")
        torch.save(m.state_dict(), paths[-1])
    one = forecast_tracks([_window()], load_ensemble(paths[:1]))[0][1]
    two = forecast_tracks([_window()], load_ensemble(paths[1:]))[0][1]
    both = forecast_tracks([_window()], load_ensemble(paths))[0][1]
    np.testing.assert_allclose(both, (np.array(one) + np.array(two)) / 2, atol=2e-3)
    with pytest.raises(ValueError, match="at least one"):
        load_ensemble([])
