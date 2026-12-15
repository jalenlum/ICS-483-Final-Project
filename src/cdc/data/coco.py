"""Converter from the official release to COCO detection JSON, one file per split."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from cdc.data.release import SPLITS, Box, Chunk, Frame, load_release, select_chunks
from cdc.data.splits import hold_out, read_ids

CATEGORIES = [{"id": 1, "name": "fish", "supercategory": "none"}]


class ConvertError(ValueError):
    """Raised when the release cannot be written as COCO JSON."""


def image_id(frame: Frame, prefix: str = "") -> int:
    """Image id from the 8-digit VVCCSFFF filename stem, after any chunk id prefix."""
    stem = frame.image.stem
    if len(stem) != 8 or not stem.isdigit():
        raise ConvertError(f"{frame.image}: filename is not the 8-digit VVCCSFFF form")
    return int(prefix + stem)


def build_coco(chunks: Iterable[Chunk]) -> dict:
    """Build one COCO dict for the given chunks, sorted by image id then track id."""
    frames: dict[int, tuple[Chunk, Frame]] = {}
    for chunk in chunks:
        for frame in chunk.frames:
            iid = image_id(frame, chunk.id_prefix)
            if iid in frames:
                raise ConvertError(
                    f"image id {iid} of chunk {chunk.chunk_id} clashes with chunk "
                    f"{frames[iid][0].chunk_id}"
                )
            frames[iid] = (chunk, frame)
    images, annotations = [], []
    for iid in sorted(frames):
        chunk, frame = frames[iid]
        images.append(
            {
                "id": iid,
                "file_name": chunk.id_prefix + frame.image.name,
                "width": frame.width,
                "height": frame.height,
                "chunk_id": chunk.chunk_id,
                "frame": frame.number,
            }
        )
        for b in sorted(frame.boxes, key=lambda b: b.track_id):
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": iid,
                    "category_id": 1,
                    "bbox": [b.x, b.y, b.w, b.h],
                    "area": b.w * b.h,
                    "iscrowd": 0,
                    "track_id": b.track_id,
                }
            )
    return {
        "info": {"description": "CDC 2026 fish detection"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": CATEGORIES,
    }


def read_boxes(path: str | Path) -> dict[tuple[str, int], list[Box]]:
    """Read a COCO file written here back to pixel boxes keyed by (chunk_id, frame number)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    where = {im["id"]: (im["chunk_id"], im["frame"]) for im in data["images"]}
    out: dict[tuple[str, int], list[Box]] = defaultdict(list)
    for a in data["annotations"]:
        out[where[a["image_id"]]].append(Box(a["track_id"], *a["bbox"]))
    return dict(out)


def _targets(out: Path) -> list[Path]:
    return [out / f"{s}.json" for s in SPLITS]


def _prepare_out(out: Path, overwrite: bool) -> None:
    existing = [t for t in _targets(out) if t.exists() or t.is_symlink()]
    if existing and not overwrite:
        raise ConvertError(f"{out}: already holds a COCO dataset, pass --overwrite to replace it")
    for t in existing:
        t.unlink()
    out.mkdir(parents=True, exist_ok=True)


def _dump(data: dict, path: Path) -> None:
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")


def convert(chunks: Iterable[Chunk], out: str | Path, overwrite: bool = False) -> dict[str, Path]:
    """Write one COCO file per split under out."""
    out = Path(out)
    by_split: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        by_split[c.split].append(c)
    if not by_split:
        raise ConvertError("no chunks left to convert")
    _prepare_out(out, overwrite)
    written = {}
    for split in (s for s in SPLITS if s in by_split):
        path = out / f"{split}.json"
        _dump(build_coco(by_split[split]), path)
        written[split] = path
    return written


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Convert the release to COCO detection JSON")
    parser.add_argument("roots", nargs="+", help="release root(s) holding manifest.json")
    parser.add_argument("--out", required=True, help="output folder for the COCO files")
    parser.add_argument("--splits", nargs="+", default=["train", "validate"], choices=SPLITS)
    parser.add_argument("--waves", nargs="+", help="keep only these waves (default: all)")
    parser.add_argument(
        "--exclude", nargs="+", default=[], help="chunk, recording or video ids to leave out"
    )
    parser.add_argument(
        "--val-recordings",
        help="file of recording ids to hold out as validate (see cdc.data.splits)",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace an existing dataset")
    args = parser.parse_args()
    chunks = select_chunks(load_release(args.roots), args.splits, args.waves, args.exclude)
    if args.val_recordings:
        chunks = hold_out(chunks, read_ids(args.val_recordings))
    for split, path in convert(chunks, args.out, args.overwrite).items():
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"{split}: {len(data['images'])} images, {len(data['annotations'])} boxes -> {path}")


if __name__ == "__main__":
    main()
