"""Check whether train and validate share recordings, and build video-level hold-outs."""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from cdc.data.release import Chunk, load_release

MIN_RECORDINGS = 5  # below this a video-level hold-out leaves too little on either side
DEFAULT_FRACTION = 0.2
CHUNK_DIVISOR = 10**4  # VVCCSFFF image ids: id // 10**4 is VVCC, the chunk id


class SplitError(ValueError):
    """Raised when a hold-out cannot be built from the given recordings."""


@dataclass
class Overlap:
    """Which recordings each split uses."""

    train: set[str]
    validate: set[str]

    @property
    def shared(self) -> set[str]:
        """Recordings present in both splits."""
        return self.train & self.validate

    @property
    def disjoint(self) -> bool:
        """True if no recording is in both splits."""
        return not self.shared


def overlap(chunks: Iterable[Chunk]) -> Overlap:
    """Group recording ids by train and validate."""
    groups: dict[str, set[str]] = defaultdict(set)
    for c in chunks:
        groups[c.split].add(c.recording_id)
    return Overlap(groups["train"], groups["validate"])


def read_ids(path: str | Path) -> set[str]:
    """Read one id per line, ignoring blank lines and # comments."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    ids = {line.split("#", 1)[0].strip() for line in lines}
    return ids - {""}


def write_ids(path: str | Path, ids: Iterable[str]) -> Path:
    """Write sorted ids, one per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{i}\n" for i in sorted(ids)), encoding="utf-8")
    return path


def choose_holdout(
    recordings: Iterable[str], fraction: float = DEFAULT_FRACTION, seed: int = 0
) -> set[str]:
    """Pick a seeded share of recordings, refusing when there are too few to hold out."""
    pool = sorted(set(recordings))
    if len(pool) < MIN_RECORDINGS:
        raise SplitError(
            f"only {len(pool)} recordings, need at least {MIN_RECORDINGS} for a video-level "
            "hold-out. Decide the validation policy by hand"
        )
    return set(random.Random(seed).sample(pool, max(1, round(len(pool) * fraction))))


def hold_out(chunks: Iterable[Chunk], recordings: set[str]) -> list[Chunk]:
    """Make every chunk of the given recordings validate; other chunks keep train only."""
    chunks = list(chunks)
    unknown = recordings - {c.recording_id for c in chunks}
    if unknown:
        raise SplitError(f"recordings not in the release: {sorted(unknown)[:3]}")
    out = []
    for c in chunks:
        if c.recording_id in recordings:
            out.append(replace(c, split="validate"))
        elif c.split == "train":
            out.append(c)
    return out


def chunk_of(image_id: int) -> str:
    """Chunk id (VVCC) of a VVCCSFFF image id."""
    return f"{image_id // CHUNK_DIVISOR:04d}"


def split_coco(gt: dict, chunks: set[str]) -> tuple[dict, dict]:
    """Split COCO ground truth into the images of the given chunks and all other images.

    Used to cut a split into two halves by chunk, for example comp-val into a tuning half and
    a report half, when there are too few recordings for a video-level hold-out.
    """
    present = {chunk_of(img["id"]) for img in gt["images"]}
    unknown = set(chunks) - present
    if unknown:
        raise SplitError(f"chunks not in the ground truth: {sorted(unknown)}")
    if set(chunks) == present:
        raise SplitError("every chunk was chosen, which leaves the other half empty")
    halves = []
    for keep in (True, False):
        images = [img for img in gt["images"] if (chunk_of(img["id"]) in chunks) is keep]
        ids = {img["id"] for img in images}
        anns = [a for a in gt["annotations"] if a["image_id"] in ids]
        halves.append({**gt, "images": images, "annotations": anns})
    return halves[0], halves[1]


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Check for recordings shared across splits")
    parser.add_argument("roots", nargs="+", help="release root(s) holding manifest.json")
    parser.add_argument("--write", help="choose a hold-out and write its recording ids here")
    parser.add_argument("--fraction", type=float, default=DEFAULT_FRACTION)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    chunks = load_release(args.roots)
    o = overlap(chunks)
    print(f"train recordings: {len(o.train)}, validate recordings: {len(o.validate)}")
    for split in ("train", "validate"):
        kept = [c for c in chunks if c.split == split]
        print(f"{split}: {len(kept)} chunks, {sum(c.frame_count for c in kept)} frames")
    if o.disjoint:
        print("disjoint: use the official validate split as comp-val")
    else:
        print(f"shared recordings: {sorted(o.shared)}")
    if args.write:
        chosen = choose_holdout(o.train | o.validate, args.fraction, args.seed)
        print(f"wrote {len(chosen)} recordings to {write_ids(args.write, chosen)}")


if __name__ == "__main__":
    main()
