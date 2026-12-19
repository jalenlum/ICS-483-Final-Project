"""Observed and future fish trajectory windows that match the organizers' PredictionDataset."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cdc.data.release import Chunk, load_release

OBSERVED, FUTURE = 10, 10


@dataclass
class Window:
    """One sample: observed and future centers and boxes per fish, in track_ids order."""

    chunk_id: str
    split: str
    track_ids: list[int]
    observed_frames: list[int]
    future_frames: list[int]
    input_images: list[Path]
    observed: np.ndarray  # (fish, observed, 2) center x, y in pixels
    future: np.ndarray  # (fish, future, 2)
    observed_boxes: np.ndarray  # (fish, observed, 4) x, y, width, height
    future_boxes: np.ndarray  # (fish, future, 4)


def chunk_boxes(chunk: Chunk) -> np.ndarray:
    """Boxes as a (fish, frames, 4) array of x, y, width, height, fish in track_ids order."""
    row = {t: i for i, t in enumerate(chunk.track_ids)}
    out = np.full((len(row), chunk.frame_count, 4), np.nan)
    for j, frame in enumerate(chunk.frames):
        for b in frame.boxes:
            out[row[b.track_id], j] = (b.x, b.y, b.w, b.h)
    if np.isnan(out).any():
        raise ValueError(f"chunk {chunk.chunk_id}: a fish is missing a box in some frame")
    return out


def centers(boxes: np.ndarray) -> np.ndarray:
    """Box midpoints, x + width / 2 and y + height / 2."""
    return boxes[..., :2] + boxes[..., 2:] / 2


def chunk_windows(
    chunk: Chunk, observed: int = OBSERVED, future: int = FUTURE, stride: int = 1
) -> Iterator[Window]:
    """Yield the max(0, N - observed - future + 1) windows of a chunk, stride apart."""
    span = observed + future
    if chunk.frame_count < span:
        return
    boxes = chunk_boxes(chunk)
    xy = centers(boxes)
    for k in range(0, chunk.frame_count - span + 1, stride):
        mid, end = k + observed, k + span
        yield Window(
            chunk_id=chunk.chunk_id,
            split=chunk.split,
            track_ids=list(chunk.track_ids),
            observed_frames=[f.number for f in chunk.frames[k:mid]],
            future_frames=[f.number for f in chunk.frames[mid:end]],
            input_images=[f.image for f in chunk.frames[k:mid]],
            observed=xy[:, k:mid].copy(),
            future=xy[:, mid:end].copy(),
            observed_boxes=boxes[:, k:mid].copy(),
            future_boxes=boxes[:, mid:end].copy(),
        )


def windows(
    chunks: list[Chunk], observed: int = OBSERVED, future: int = FUTURE, stride: int = 1
) -> list[Window]:
    """Windows of every chunk in the given order, never crossing chunks."""
    return [w for c in chunks for w in chunk_windows(c, observed, future, stride)]


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Count 10-in 10-out windows per split")
    parser.add_argument("roots", nargs="+", help="release root(s) holding manifest.json")
    args = parser.parse_args()
    chunks = load_release(args.roots)
    want: dict[str, int] = {}
    for root in map(Path, args.roots):
        m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        for split, n in m.get("split_counts", {}).items():
            want[split] = want.get(split, 0) + n["prediction_windows_10_10_stride_1"]
    for split in sorted({c.split for c in chunks}):
        got = len(windows([c for c in chunks if c.split == split]))
        check = "match" if want.get(split) == got else f"MISMATCH, manifest says {want.get(split)}"
        print(f"{split}: {got} windows ({check})")


if __name__ == "__main__":
    main()
