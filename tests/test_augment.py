"""Tests for trajectory-space augmentation of forecaster windows."""
# pylint: disable=missing-function-docstring

import pytest

torch = pytest.importorskip("torch")

# pylint: disable=wrong-import-position
from cdc.forecast.augment import (  # noqa: E402
    corrupt,
    drop_frames,
    flip_x,
    occlude,
    swap_identity,
)


def _curved(n=256):
    """Windows of 10 boxes on curved paths with different sizes."""
    t = torch.arange(10, dtype=torch.float32)
    k = torch.arange(n, dtype=torch.float32)[:, None]
    x = 100 + k + 3 * t + 0.4 * t**2
    y = 200 - 2 * t + 0.1 * k * torch.sin(t)
    w = (20 + k % 30).expand(-1, 10)
    h = (10 + k % 7).expand(-1, 10)
    return torch.stack([x, y, w, h], -1)


def _gen():
    return torch.Generator().manual_seed(0)


def test_flip_mirrors_motion_and_twice_is_identity():
    past = _curved()
    fut = past + 30
    p1, f1, _ = flip_x(past, fut, 1.0, _gen())
    torch.testing.assert_close(p1[..., 2:], past[..., 2:])
    cx = past[..., 0] + past[..., 2] / 2
    torch.testing.assert_close(p1[..., 0] + p1[..., 2] / 2, -cx)
    p2, f2, _ = flip_x(p1, f1, 1.0, _gen())
    torch.testing.assert_close(p2, past)
    torch.testing.assert_close(f2, fut)
    p0, _, _ = flip_x(past, fut, 0.0, _gen())
    torch.testing.assert_close(p0, past)


def test_drop_frames_fills_one_inner_span_and_keeps_lines():
    past = _curved()
    out = drop_frames(past, _gen())
    changed = (out != past).any(-1)
    assert not changed[:, 0].any() and not changed[:, -1].any()
    for row in changed:
        idx = torch.nonzero(row).flatten()
        if len(idx):
            assert idx[-1] - idx[0] + 1 == len(idx) <= 3
    line = past.clone()
    line[..., 0] = 100 + 3 * torch.arange(10.0)
    line[..., 1] = 50 - 2 * torch.arange(10.0)
    torch.testing.assert_close(drop_frames(line, _gen()), line)


def test_occlude_shrinks_boxes_inside_the_original_box():
    past = _curved()
    out = occlude(past, _gen())
    changed = (out != past).any(-1)
    assert changed.any(-1).all()
    assert changed.sum(-1).min() >= 2 and changed.sum(-1).max() <= 5
    assert (out[..., 0] >= past[..., 0] - 1e-4).all() and (out[..., 1] >= past[..., 1] - 1e-4).all()
    right, bottom = out[..., 0] + out[..., 2], out[..., 1] + out[..., 3]
    assert (right <= past[..., 0] + past[..., 2] + 1e-4).all()
    assert (bottom <= past[..., 1] + past[..., 3] + 1e-4).all()
    area = out[..., 2] * out[..., 3]
    assert (area[changed] < (past[..., 2] * past[..., 3])[changed]).all()


def test_swap_identity_changes_only_the_first_frames():
    past = _curved()
    out = swap_identity(past, _gen())
    changed = (out != past).any(-1)
    assert not changed[:, 7:].any() and changed[:, 0].all()
    first_kept = (~changed).float().argmax(-1)
    assert ((first_kept >= 1) & (first_kept <= 7)).all()
    assert (changed.sum(-1) == first_kept).all()


def test_corrupt_rate():
    past = _curved(2000)
    torch.testing.assert_close(corrupt(past, 0.0, _gen()), past)
    share = (corrupt(past, 0.5, _gen()) != past).any(-1).any(-1).float().mean().item()
    assert 0.4 < share < 0.6
