"""Loader for the official competition release: manifest.json plus per-chunk annotations.json."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

SPLITS = ("train", "validate", "test", "extra", "extra_test", "public")
CENTER_TOL = 1e-3


class DatasetError(ValueError):
    """Raised when a release does not match the documented format."""


@dataclass
class Box:
    """One fish box in pixels, top-left corner plus size."""

    track_id: int
    x: float
    y: float
    w: float
    h: float
    interpolated: bool = False

    @property
    def cx(self) -> float:
        """Box center x."""
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        """Box center y."""
        return self.y + self.h / 2


@dataclass
class Frame:
    """One image of a chunk with its size and boxes."""

    number: int
    image: Path
    source_number: int
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)


@dataclass
class Chunk:
    """Consecutive frames of one recording with a fixed set of fish."""

    chunk_id: str
    recording_id: str
    video_id: int
    chunk_number: int
    split: str
    wave: str
    track_ids: list[int]
    frames: list[Frame]
    id_prefix: str = ""  # digits put before output file names, to keep merged shards unique

    @property
    def frame_count(self) -> int:
        """Number of frames."""
        return len(self.frames)

    @property
    def n_windows(self) -> int:
        """Number of 10-in 10-out prediction windows at stride 1."""
        return max(0, self.frame_count - 19)


def _fail(chunk_id: str, msg: str, frame: int | None = None) -> None:
    where = f"chunk {chunk_id}" + (f" frame {frame}" if frame is not None else "")
    raise DatasetError(f"{where}: {msg}")


def _read_manifest(root: Path) -> dict:
    path = root / "manifest.json"
    if not path.is_file():
        raise DatasetError(f"{root}: no manifest.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 2 or manifest.get("fps") != 30:
        raise DatasetError(f"{path}: expected schema_version 2 and fps 30")
    if not isinstance(manifest.get("chunks"), list):
        raise DatasetError(f"{path}: no chunks list")
    return manifest


def _read_boxes(cid: str, ann_path: Path, check: bool) -> dict[str, list[Box]]:
    """Read annotations.json into boxes grouped by image filename."""
    if not ann_path.is_file():
        _fail(cid, f"missing {ann_path}")
    by_image: dict[str, list[Box]] = defaultdict(list)
    for r in json.loads(ann_path.read_text(encoding="utf-8")):
        b = r["bbox"]
        interpolated = r.get("interpolated", False)
        box = Box(int(r["track_id"]), b["x"], b["y"], b["width"], b["height"], interpolated)
        if check:
            c = r["center"]
            if abs(c["x"] - box.cx) > CENTER_TOL or abs(c["y"] - box.cy) > CENTER_TOL:
                _fail(cid, f"center of track {box.track_id} in {r['image']} does not match bbox")
        by_image[r["image"]].append(box)
    return by_image


def _read_frames(
    cid: str, folder: Path, entry: dict, by_image: dict[str, list[Box]], images: bool
) -> list[Frame]:
    """Build frames in manifest order, popping their boxes from by_image."""
    frames = []
    for f in entry["frames"]:
        path = folder / "images" / f["image"]
        width = height = 0
        if images:
            if not path.is_file():
                _fail(cid, f"missing image {path}", f["number"])
            with Image.open(path) as im:
                width, height = im.size
        boxes = by_image.pop(f["image"], [])
        image = path.resolve() if images else path
        frames.append(Frame(f["number"], image, f["source_number"], width, height, boxes))
    return frames


def _load_chunk(root: Path, entry: dict, check: bool, images: bool) -> Chunk:
    """Load and optionally validate one manifest chunk entry."""
    cid = entry["chunk_id"]
    folder = root / entry["path"]
    by_image = _read_boxes(cid, folder / "annotations.json", check)
    frames = _read_frames(cid, folder, entry, by_image, images)
    if check and by_image:
        _fail(cid, f"annotations for images not in the manifest: {sorted(by_image)[:3]}")
    if entry["frame_count"] != len(frames):
        _fail(cid, f"frame_count {entry['frame_count']} but {len(frames)} frames listed")
    chunk = Chunk(
        chunk_id=cid,
        recording_id=entry["recording_id"],
        video_id=entry["video_id"],
        chunk_number=entry["chunk_number"],
        split=entry["split"],
        wave=entry["wave"],
        track_ids=list(entry["track_ids"]),
        frames=frames,
    )
    if check:
        _check_chunk(chunk)
    return chunk


def _check_chunk(chunk: Chunk) -> None:
    """Check frame order, fish identities and box geometry."""
    cid = chunk.chunk_id
    if chunk.split not in SPLITS:
        _fail(cid, f"unknown split {chunk.split}")
    expected = sorted(chunk.track_ids)
    for i, frame in enumerate(chunk.frames, 1):
        if frame.number != i:
            _fail(cid, f"frames out of order, expected number {i}", frame.number)
        ids = sorted(b.track_id for b in frame.boxes)
        if ids != expected:
            _fail(cid, f"track_ids {ids} but the manifest lists {expected}", frame.number)
        for b in frame.boxes:
            if b.w <= 0 or b.h <= 0:
                _fail(cid, f"track {b.track_id} has an empty box", frame.number)
            outside = b.x < 0 or b.y < 0 or b.x + b.w > frame.width or b.y + b.h > frame.height
            if frame.width and outside:
                _fail(cid, f"track {b.track_id} box lies outside the image", frame.number)


def load_release(
    roots: str | Path | list[str | Path],
    split: str | None = None,
    check: bool = True,
    images: bool = True,
) -> list[Chunk]:
    """Load every chunk of one or more release roots (one per wave), optionally one split.

    Chunks in splits not listed in SPLITS are skipped with a note on stderr.
    images=False skips opening and resolving the images, so frame width and height are 0 and
    boxes are not checked against the image size. Use it when only the boxes are needed.
    """
    if isinstance(roots, (str, Path)):
        roots = [roots]
    chunks: dict[str, Chunk] = {}
    frames_seen: dict[tuple[str, int], str] = {}
    for root in map(Path, roots):
        skipped: Counter[str] = Counter()
        for entry in _read_manifest(root)["chunks"]:
            if entry["split"] not in SPLITS:
                skipped[entry["split"]] += 1
                continue
            if split is not None and entry["split"] != split:
                continue
            cid = entry["chunk_id"]
            if cid in chunks:
                raise DatasetError(f"chunk {cid}: appears in more than one release root")
            chunk = _load_chunk(root, entry, check, images)
            for f in chunk.frames:
                key = (chunk.recording_id, f.source_number)
                if key in frames_seen:
                    raise DatasetError(
                        f"chunk {cid}: source frame {f.source_number} of recording "
                        f"{chunk.recording_id} is also in chunk {frames_seen[key]}"
                    )
                frames_seen[key] = cid
            chunks[cid] = chunk
        if skipped:
            listed = ", ".join(f"{n} {s}" for s, n in sorted(skipped.items()))
            print(f"{root}: skipped chunks outside {'/'.join(SPLITS)}: {listed}", file=sys.stderr)
    return sorted(chunks.values(), key=lambda c: c.chunk_id)


def chunks_by_recording(chunks: list[Chunk]) -> dict[str, list[Chunk]]:
    """Group chunks by source recording, each list in time order."""
    groups: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        groups[c.recording_id].append(c)
    return {k: sorted(v, key=lambda c: c.frames[0].source_number) for k, v in groups.items()}


def select_chunks(
    chunks: Iterable[Chunk],
    splits: Iterable[str] = ("train", "validate"),
    waves: Iterable[str] | None = None,
    exclude: Iterable[str] = (),
) -> list[Chunk]:
    """Keep chunks in the given splits and waves, minus excluded chunk, recording or video ids."""
    splits, drop = set(splits), set(exclude)
    waves = None if waves is None else set(waves)
    return [
        c
        for c in chunks
        if c.split in splits
        and (waves is None or c.wave in waves)
        and not drop & {c.chunk_id, c.recording_id, str(c.video_id)}
    ]


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Print a one-line summary per chunk")
    parser.add_argument("roots", nargs="+", help="release root(s) holding manifest.json")
    parser.add_argument("--split", choices=SPLITS)
    args = parser.parse_args()
    chunks = load_release(args.roots, args.split)
    for c in chunks:
        f0 = c.frames[0]
        print(
            f"{c.chunk_id} {c.split:8s} wave={c.wave} frames={c.frame_count} "
            f"fish={len(c.track_ids)} size={f0.width}x{f0.height} windows={c.n_windows}"
        )
    print(f"{len(chunks)} chunks, {sum(c.frame_count for c in chunks)} frames")


if __name__ == "__main__":
    main()
