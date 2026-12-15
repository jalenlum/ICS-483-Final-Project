"""YOLO datasets for the k-fold detector sets: three folds over the tune chunks, and a held-out set.

The 8 validate chunks are split into 6 tune chunks and 2 held-out chunks. Folds 0 to 2 each
score two tune chunks and train on the train split, the other four tune chunks and the
supplement. The held-out set scores the 2
held-out chunks and trains on the train split, all six tune chunks and the supplement.

The supplement is the organizers' standalone "detection_tracking supplement" package
(wave_003_supplemental), whose chunks are in a split named "public". The loader only knows
train, validate and test, so it is read through a small manifest copy with its chunks relabeled
as train, and without the per-chunk checks. Boxes are clipped to their image.

Per set, under --out:

    yolo/<set>/            YOLO dataset: train = training chunks, val = every 25th training
                           image (so no scored image steers training), test =
                           the scored chunks, to predict on
    coco/<set>.json        COCO ground truth of the scored chunks
    configs/datasets.yaml  registry entries kfold-<set> for predict and evaluate (--registry)

    python -m cdc.data.kfold data/wave_003/participants \
        --supplement data/wave_003_supplemental --out data/kfold
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from cdc.data import coco, yolo
from cdc.data.release import Chunk, load_release

TUNE = ("0102", "0501", "0304", "0503", "0504", "0506")
HELD_OUT = ("0306", "0507")
SUPPLEMENT_SPLIT = "public"
VALID_EVERY = 25


@dataclass(frozen=True)
class FoldSet:
    """Chunks a model is scored on, and the tune chunks it also trains on."""

    scored: tuple[str, ...]
    tune: tuple[str, ...]


SETS = {
    "fold0": FoldSet(("0102", "0501"), ("0304", "0503", "0504", "0506")),
    "fold1": FoldSet(("0304", "0503"), ("0102", "0501", "0504", "0506")),
    "fold2": FoldSet(("0504", "0506"), ("0102", "0501", "0304", "0503")),
    "heldout": FoldSet(HELD_OUT, TUNE),
}


class KFoldError(ValueError):
    """Raised when the release does not hold the expected chunks, or a set would leak."""


def load_supplement(root: str | Path) -> list[Chunk]:
    """The supplement's public chunks, relabeled train, loaded without per-chunk checks."""
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    entries = [
        {**e, "split": "train", "path": str(root / e["path"])}
        for e in manifest["chunks"]
        if e["split"] == SUPPLEMENT_SPLIT
    ]
    if not entries:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        copy = {**manifest, "chunks": entries}
        (Path(tmp) / "manifest.json").write_text(json.dumps(copy), encoding="utf-8")
        return load_release(tmp, check=False)


def set_chunks(
    name: str, official: list[Chunk], supplement: list[Chunk]
) -> tuple[list[Chunk], list[Chunk]]:
    """Training chunks (all labeled train) and scored chunks of one set; raises on any leak."""
    s = SETS[name]
    by_id = {c.chunk_id: c for c in official}
    missing = sorted(set(TUNE + HELD_OUT) - {c.chunk_id for c in official if c.split == "validate"})
    if missing:
        raise KFoldError(f"validate chunks {missing} are not in the release")
    train = [c for c in official if c.split == "train"]
    tune = [replace(by_id[i], split="train") for i in s.tune]
    scored = [by_id[i] for i in s.scored]
    training = train + tune + supplement
    train_images = {f.image for c in training for f in c.frames}
    leaked = [f.image for c in scored for f in c.frames if f.image in train_images]
    if leaked or set(s.scored) & {c.chunk_id for c in train + tune}:
        raise KFoldError(f"set {name}: scored images are in its training set")
    return training, scored


def every_nth(chunks: list[Chunk], n: int = VALID_EVERY) -> list[Chunk]:
    """Every nth image over all chunks in order, as validate chunks."""
    out, k = [], 0
    for c in chunks:
        picked = []
        for f in c.frames:
            if k % n == 0:
                picked.append(f)
            k += 1
        if picked:
            out.append(replace(c, split="validate", frames=picked))
    return out


def clip_boxes(chunks: list[Chunk]) -> tuple[list[Chunk], int]:
    """Clip boxes to their image and drop empty ones; return the chunks and boxes changed."""
    changed, out = 0, []
    for c in chunks:
        frames = []
        for f in c.frames:
            boxes = []
            for b in f.boxes:
                x1, y1 = max(b.x, 0.0), max(b.y, 0.0)
                x2, y2 = min(b.x + b.w, f.width), min(b.y + b.h, f.height)
                fixed = replace(b, x=x1, y=y1, w=x2 - x1, h=y2 - y1)
                changed += fixed != b
                if fixed.w > 0 and fixed.h > 0:
                    boxes.append(fixed)
            frames.append(replace(f, boxes=boxes))
        out.append(replace(c, frames=frames))
    return out, changed


def write_set(name: str, training: list[Chunk], scored: list[Chunk], out: Path) -> dict:
    """Write the YOLO dataset and the scored COCO ground truth of one set; return counts."""
    val = every_nth(training)
    test = [replace(c, split="test") for c in scored]
    summary = yolo.convert(training + val + test, out / "yolo" / name, overwrite=True)
    gt = out / "coco" / f"{name}.json"
    gt.parent.mkdir(parents=True, exist_ok=True)
    gt.write_text(json.dumps(coco.build_coco(scored), separators=(",", ":")), encoding="utf-8")
    return {"images": summary.images, "boxes": summary.boxes, "yaml": str(summary.yaml)}


def write_registry(out: Path, path: Path) -> Path:
    """Registry entries kfold-<set>: the scored images and their ground truth."""
    lines = ["# Scored chunks of the k-fold detector sets (cdc.data.kfold)."]
    for name in SETS:
        lines += [
            f"kfold-{name}:",
            f"  images: {out / 'yolo' / name / 'images' / 'test'}",
            f"  gt: {out / 'coco' / f'{name}.json'}",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="YOLO datasets for the k-fold detector sets")
    parser.add_argument("root", help="competition release root with train and validate splits")
    parser.add_argument("--supplement", help="detection_tracking supplement package root")
    parser.add_argument("--out", default="data/kfold")
    parser.add_argument("--registry", default="configs/datasets.yaml")
    args = parser.parse_args()
    # Load each split on its own: some loader versions refuse the release's other splits.
    official = load_release(args.root, "train") + load_release(args.root, "validate")
    supplement = load_supplement(args.supplement) if args.supplement else []
    if not supplement:
        print("WARNING: training without the supplement")
    supplement, clipped = clip_boxes(supplement)
    print(f"supplement boxes clipped to the image: {clipped}")
    print(
        f"official: {sum(c.split == 'train' for c in official)} train and "
        f"{sum(c.split == 'validate' for c in official)} validate chunks; supplement: "
        f"{len(supplement)} chunks, {sum(c.frame_count for c in supplement)} frames, "
        f"{sum(len(f.boxes) for c in supplement for f in c.frames)} boxes"
    )
    out = Path(args.out)
    for name in SETS:
        training, scored = set_chunks(name, official, supplement)
        counts = write_set(name, training, scored, out)
        print(f"{name}: scored {list(SETS[name].scored)} {counts['images']} {counts['boxes']}")
    print(f"wrote {write_registry(out, Path(args.registry))}")


if __name__ == "__main__":
    main()
