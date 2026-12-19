"""Every 10-in 10-out window of every fish, with each fish's boxes stored once on the device."""

import numpy as np
import torch
import torch.nn.functional as F

from cdc.data.release import Chunk
from cdc.forecast.windows import FUTURE, OBSERVED, chunk_boxes


def real_mask(chunk: Chunk) -> np.ndarray:
    """(fish, frames) mask, False where a box was filled in by interpolation."""
    row = {t: i for i, t in enumerate(chunk.track_ids)}
    real = np.ones((len(row), chunk.frame_count), bool)
    for j, frame in enumerate(chunk.frames):
        for b in frame.boxes:
            real[row[b.track_id], j] = not b.interpolated
    return real


def nearest_in_frame(past: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """For (n, m, 10, 4) boxes of m fish in n windows, the (n * m, k, 10, 4) nearest others."""
    n, m = past.shape[:2]
    mid = past[:, :, -1, :2] + past[:, :, -1, 2:] / 2
    dist = torch.cdist(mid, mid) + torch.diag(torch.full((m,), float("inf"), device=past.device))
    if m < k:
        dist = F.pad(dist, (0, k - m), value=float("inf"))
        past = F.pad(past, (0, 0, 0, 0, 0, k - m))
    near, pick = dist.topk(k, dim=-1, largest=False)  # (n, m, k)
    nb = past[torch.arange(n, device=past.device)[:, None, None], pick]  # (n, m, k, 10, 4)
    mask = torch.isfinite(near)
    return nb.masked_fill(~mask[..., None, None], 0).flatten(0, 1), mask.flatten(0, 1)


class FishWindows:
    """All 20-frame windows of the given chunks, cut by index from each fish's boxes."""

    # pylint: disable=too-many-instance-attributes
    def __init__(self, chunks: list[Chunk], dev: str = "cpu", max_others: int = 128):
        tracks = [(chunk_boxes(c).astype(np.float32), real_mask(c)) for c in chunks]
        self._build(tracks, dev, max_others)

    @classmethod
    def from_tracks(cls, boxes: list[np.ndarray], dev: str = "cpu") -> "FishWindows":
        """Windows of (fish, frames, 4) box arrays, one per chunk, every box real."""
        out = cls.__new__(cls)
        out._build([(b, np.ones(b.shape[:2], bool)) for b in boxes], dev, 128)
        return out

    def _build(self, tracks: list, dev: str, max_others: int) -> None:
        """Store (fish, frames, 4) boxes and (fish, frames) real masks of each chunk."""
        # pylint: disable=too-many-locals
        span = OBSERVED + FUTURE
        box, real, start, fish, base, others, n = [], [], [], [], [], [], 0
        for chunk_box, chunk_real in tracks:
            frames = chunk_box.shape[1]
            bases = n + frames * np.arange(len(chunk_box))
            for i, (fish_box, fish_real) in enumerate(zip(chunk_box, chunk_real, strict=True)):
                count = max(0, frames - span + 1)
                start.append(n + np.arange(count))
                fish.append(np.full(count, len(box)))
                base.append(n)
                others.append(np.delete(bases, i)[:max_others])
                box.append(fish_box)
                real.append(fish_real)
                n += frames
        if not sum(len(s) for s in start):
            raise ValueError("no 10-in 10-out windows in these chunks")
        self.box = torch.from_numpy(np.concatenate(box)).to(dev)  # (all fish frames, 4)
        self.real = torch.from_numpy(np.concatenate(real)).to(dev)  # (all fish frames,)
        self.start = torch.from_numpy(np.concatenate(start)).to(dev)  # first frame of each window
        self.offset = torch.arange(span, device=dev)
        # window -> fish, fish -> its first frame and the first frames of the other fish (-1 pad)
        self.fish = torch.from_numpy(np.concatenate(fish)).to(dev)
        self.base = torch.as_tensor(base, device=dev)
        pad = np.full((len(others), max(1, max(len(o) for o in others))), -1)
        for i, o in enumerate(others):
            pad[i, : len(o)] = o
        self.others = torch.from_numpy(pad).to(dev)

    def __len__(self) -> int:
        return len(self.start)

    def batch(self, rows) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (B, 10, 4) observed boxes, (B, 10, 4) future boxes and (B, 10) real mask."""
        idx = self.start[torch.as_tensor(rows, device=self.start.device)][:, None] + self.offset
        w = self.box[idx]
        return w[:, :OBSERVED], w[:, OBSERVED:], self.real[idx[:, OBSERVED:]]

    def neighbours(self, rows, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Observed boxes (B, k, 10, 4) of the k other fish nearest at the last observed frame."""
        rows = torch.as_tensor(rows, device=self.start.device)
        first = self.start[rows]
        other = self.others[self.fish[rows]]  # (B, M)
        idx = (other.clamp(min=0) + (first - self.base[self.fish[rows]])[:, None])[..., None]
        nb = self.box[idx + self.offset[:OBSERVED]]  # (B, M, 10, 4)
        own = self.box[first + OBSERVED - 1]
        mid = nb[:, :, -1, :2] + nb[:, :, -1, 2:] / 2
        dist = (mid - (own[:, None, :2] + own[:, None, 2:] / 2)).norm(dim=-1)
        dist = dist.masked_fill(other < 0, float("inf"))
        if dist.shape[1] < k:
            dist = F.pad(dist, (0, k - dist.shape[1]), value=float("inf"))
            nb = F.pad(nb, (0, 0, 0, 0, 0, k - nb.shape[1]))
        near, pick = dist.topk(k, dim=1, largest=False)
        nb = nb.gather(1, pick[..., None, None].expand(-1, -1, OBSERVED, 4))
        mask = torch.isfinite(near)
        return nb.masked_fill(~mask[..., None, None], 0), mask
