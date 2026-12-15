"""Converter from the official release to an Ultralytics YOLO detection dataset."""

from __future__ import annotations

import argparse
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from cdc.data.release import Box, Chunk, Frame, load_release, select_chunks
from cdc.data.splits import hold_out, read_ids

YOLO_SPLIT = {"train": "train", "validate": "val", "test": "test"}
NAMES = {0: "fish"}
DIGITS = 8


class ConvertError(ValueError):
    """Raised when the release cannot be written as a YOLO dataset."""


@dataclass
class Summary:
    """Counts of what was written per YOLO split."""

    images: dict[str, int]
    boxes: dict[str, int]
    yaml: Path


def label_rows(frame: Frame) -> list[str]:
    """Format one frame's boxes as YOLO rows normalized by the frame's own size."""
    rows = []
    for b in frame.boxes:
        values = (b.cx / frame.width, b.cy / frame.height, b.w / frame.width, b.h / frame.height)
        if not all(0.0 <= v <= 1.0 for v in values):
            raise ConvertError(f"{frame.image}: track {b.track_id} normalizes outside [0, 1]")
        rows.append("0 " + " ".join(f"{v:.{DIGITS}f}" for v in values))
    return rows


def read_labels(path: str | Path, width: int, height: int) -> list[tuple[int, Box]]:
    """Read a YOLO label file back to (class, pixel box) pairs, track_id set to -1."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cls, cx, cy, w, h = line.split()
        w_px, h_px = float(w) * width, float(h) * height
        x = float(cx) * width - w_px / 2
        y = float(cy) * height - h_px / 2
        out.append((int(cls), Box(-1, x, y, w_px, h_px)))
    return out


def _place_image(src: Path, dst: Path, copy: bool) -> None:
    if copy:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src)


def _prepare_out(out: Path, overwrite: bool) -> None:
    targets = [out / "images", out / "labels", out / "dataset.yaml"]
    if any(t.exists() or t.is_symlink() for t in targets):
        if not overwrite:
            raise ConvertError(f"{out}: already holds a dataset, pass --overwrite to replace it")
        for t in targets:
            if t.is_dir() and not t.is_symlink():
                shutil.rmtree(t)
            elif t.exists() or t.is_symlink():
                t.unlink()
    out.mkdir(parents=True, exist_ok=True)


def write_yaml(out: Path, splits: Iterable[str]) -> Path:
    """Write dataset.yaml with an absolute path, one entry per split and the class names."""
    lines = [f"path: {out.resolve()}"]
    lines += [f"{YOLO_SPLIT[s]}: images/{YOLO_SPLIT[s]}" for s in splits]
    lines += ["names:"] + [f"  {k}: {v}" for k, v in NAMES.items()]
    path = out / "dataset.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def convert(
    chunks: Iterable[Chunk], out: str | Path, copy: bool = False, overwrite: bool = False
) -> Summary:
    """Write images, labels and dataset.yaml for the given chunks under out."""
    out = Path(out)
    chunks = list(chunks)
    if not chunks:
        raise ConvertError("no chunks left to convert")
    _prepare_out(out, overwrite)
    images: dict[str, int] = {}
    boxes: dict[str, int] = {}
    owner: dict[tuple[str, str], str] = {}
    for chunk in chunks:
        split = YOLO_SPLIT[chunk.split]
        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for frame in chunk.frames:
            name = chunk.id_prefix + frame.image.name
            stem = chunk.id_prefix + frame.image.stem
            if (split, stem) in owner:
                raise ConvertError(
                    f"image {name} of chunk {chunk.chunk_id} clashes with chunk "
                    f"{owner[split, stem]}"
                )
            owner[split, stem] = chunk.chunk_id
            rows = label_rows(frame)
            _place_image(frame.image, img_dir / name, copy)
            (lbl_dir / f"{stem}.txt").write_text("".join(r + "\n" for r in rows), encoding="utf-8")
            images[split] = images.get(split, 0) + 1
            boxes[split] = boxes.get(split, 0) + len(rows)
    splits = [s for s, name in YOLO_SPLIT.items() if name in images]
    return Summary(images, boxes, write_yaml(out, splits))


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Convert the release to a YOLO dataset")
    parser.add_argument("roots", nargs="+", help="release root(s) holding manifest.json")
    parser.add_argument("--out", required=True, help="output folder for the YOLO dataset")
    parser.add_argument(
        "--splits", nargs="+", default=["train", "validate"], choices=list(YOLO_SPLIT)
    )
    parser.add_argument("--waves", nargs="+", help="keep only these waves (default: all)")
    parser.add_argument(
        "--exclude", nargs="+", default=[], help="chunk, recording or video ids to leave out"
    )
    parser.add_argument(
        "--val-recordings",
        help="file of recording ids to hold out as validate (see cdc.data.splits)",
    )
    parser.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing dataset")
    args = parser.parse_args()
    chunks = select_chunks(load_release(args.roots), args.splits, args.waves, args.exclude)
    if args.val_recordings:
        chunks = hold_out(chunks, read_ids(args.val_recordings))
    summary = convert(chunks, args.out, args.copy, args.overwrite)
    for split, n in summary.images.items():
        print(f"{split}: {n} images, {summary.boxes[split]} boxes")
    print(f"wrote {summary.yaml}")


if __name__ == "__main__":
    main()
