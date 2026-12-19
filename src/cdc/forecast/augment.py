"""Trajectory-space synthetic training windows: mirror flips and tracker-like input corruption."""

import torch

from cdc.forecast.windows import OBSERVED


def _cs(b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Centers and sizes of x, y, width, height boxes."""
    return b[..., :2] + b[..., 2:] / 2, b[..., 2:]


def _xywh(c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Boxes from centers and sizes."""
    return torch.cat([c - s / 2, s], -1)


def flip_x(past: torch.Tensor, fut: torch.Tensor, p: float, gen: torch.Generator, nb=None):
    """Mirror a share p of windows left to right: past, future and (B, K, 10, 4) neighbours."""
    m = torch.rand(len(past), device=past.device, generator=gen) < p
    flip = torch.tensor([-1.0, 1.0, 1.0, 1.0], device=past.device)

    def mirrored(b):
        out = b * flip
        out[..., 0] -= b[..., 2]
        return torch.where(m.view(-1, *[1] * (b.dim() - 1)), out, b)

    return mirrored(past), mirrored(fut), None if nb is None else mirrored(nb)


def _span(n: int, lo: int, hi: int, last: int, gen: torch.Generator, dev) -> tuple:
    """Random span lengths in [lo, hi] and starts so each span ends at or before frame last."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    length = torch.randint(lo, hi + 1, (n,), device=dev, generator=gen)
    start = (torch.rand(n, device=dev, generator=gen) * (last + 2 - length)).long()
    return start, length


def drop_frames(past: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Replace 1 to 3 inner frames by the line between their neighbors, like a filled track gap."""
    n, dev = len(past), past.device
    start, length = _span(n, 1, 3, OBSERVED - 2, gen, dev)
    start = start.clamp(min=1)
    t = torch.arange(OBSERVED, device=dev)[None]
    left, right = start - 1, (start + length).clamp(max=OBSERVED - 1)
    a = past[torch.arange(n), left][:, None]
    b = past[torch.arange(n), right][:, None]
    w = ((t - left[:, None]) / (right - left)[:, None].clamp(min=1)).clamp(0, 1)[..., None]
    inside = ((t >= start[:, None]) & (t < right[:, None]))[..., None]
    return torch.where(inside, a + (b - a) * w, past)


def occlude(past: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Cut 15 to 40% off one side of the box over 2 to 5 frames, like a fish partly hidden."""
    # pylint: disable=too-many-locals
    n, dev = len(past), past.device
    start, length = _span(n, 2, 5, OBSERVED - 1, gen, dev)
    t = torch.arange(OBSERVED, device=dev)[None]
    inside = ((t >= start[:, None]) & (t < (start + length)[:, None]))[..., None]
    frac = 0.15 + 0.25 * torch.rand(n, 1, 1, device=dev, generator=gen)
    side = torch.randint(0, 4, (n, 1, 1), device=dev, generator=gen)
    axis = (side // 2).expand(-1, OBSERVED, 1)  # 0 cuts width, 1 cuts height
    size = past[..., 2:].gather(-1, axis)
    cut = frac * size
    moves_origin = (side % 2 == 0).float()  # left or top side: the origin moves in
    origin = past[..., :2].scatter_add(-1, axis, cut * moves_origin)
    sizes = past[..., 2:].scatter_add(-1, axis, -cut)
    return torch.where(inside, torch.cat([origin, sizes], -1), past)


def swap_identity(past: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Take the first 1 to 7 frames from another fish placed near this one, like an ID switch."""
    # pylint: disable=too-many-locals
    n, dev = len(past), past.device
    other = past[torch.randperm(n, device=dev, generator=gen)]
    s = torch.randint(1, 8, (n,), device=dev, generator=gen)
    idx = torch.arange(n, device=dev)
    c, size = _cs(past)
    oc, osize = _cs(other)
    ratio = size[idx, s, :1] / osize[idx, s - 1, :1].clamp(min=1e-3)
    ratio = ratio * torch.exp((torch.rand(n, 1, device=dev, generator=gen) - 0.5) * 0.45)
    offset = torch.randn(n, 2, device=dev, generator=gen) * 0.3 * size[idx, s]
    anchor = c[idx, s] + offset
    nc = anchor[:, None] + ratio[:, None] * (oc - oc[idx, s - 1][:, None])
    swapped = _xywh(nc, osize * ratio[:, None])
    before = (torch.arange(OBSERVED, device=dev)[None] < s[:, None])[..., None]
    return torch.where(before, swapped, past)


def corrupt(past: torch.Tensor, p: float, gen: torch.Generator) -> torch.Tensor:
    """Apply one of drop, occlude or swap to a share p of windows; the rest stay as they are."""
    n, dev = len(past), past.device
    pick = torch.rand(n, device=dev, generator=gen) < p
    kind = torch.randint(0, 3, (n,), device=dev, generator=gen)
    out = past
    for k, fn in enumerate((drop_frames, occlude, swap_identity)):
        m = (pick & (kind == k))[:, None, None]
        out = torch.where(m, fn(past, gen), out)
    return out
