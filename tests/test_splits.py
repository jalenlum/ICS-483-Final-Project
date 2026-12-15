"""Tests for the video-level hold-out on the organizers' synthetic example."""
# pylint: disable=missing-function-docstring

import json
from dataclasses import replace
from pathlib import Path

import pytest

from cdc.data import coco, yolo
from cdc.data.release import load_release, select_chunks
from cdc.data.splits import (
    MIN_RECORDINGS,
    SplitError,
    choose_holdout,
    hold_out,
    overlap,
    read_ids,
    write_ids,
)

DEMO = Path("data/demo_001/participants")

pytestmark = pytest.mark.skipif(
    not DEMO.is_dir(), reason="run scripts/build_synthetic.sh to build the synthetic example"
)


@pytest.fixture(name="chunks", scope="module")
def demo_chunks():
    return select_chunks(load_release(DEMO))


def test_overlap_finds_shared_recordings(chunks):
    train, val = chunks[0], chunks[1]
    same = overlap([replace(train, recording_id="a"), replace(val, recording_id="a")])
    assert same.shared == {"a"} and not same.disjoint
    apart = overlap([replace(train, recording_id="a"), replace(val, recording_id="b")])
    assert apart.disjoint


def test_hold_out_moves_recording_to_validate_and_drops_other_validate(chunks):
    train = next(c for c in chunks if c.split == "train")
    val = next(c for c in chunks if c.split == "validate")
    mixed = [
        replace(train, recording_id="keep"),
        replace(val, recording_id="keep"),
        replace(train, recording_id="held", chunk_id="9901"),
    ]
    out = hold_out(mixed, {"held"})
    assert [(c.recording_id, c.split) for c in out] == [("keep", "train"), ("held", "validate")]


def test_hold_out_rejects_unknown_recording(chunks):
    with pytest.raises(SplitError, match="not in the release"):
        hold_out(chunks, {"nope"})


def test_too_few_recordings_refuses():
    with pytest.raises(SplitError, match="at least"):
        choose_holdout([str(i) for i in range(MIN_RECORDINGS - 1)])


def test_holdout_choice_is_seeded_and_sized():
    pool = [str(i) for i in range(20)]
    assert choose_holdout(pool, 0.2, 1) == choose_holdout(pool, 0.2, 1)
    assert len(choose_holdout(pool, 0.2, 1)) == 4


def test_id_file_round_trip_ignores_comments(tmp_path):
    path = write_ids(tmp_path / "sub" / "ids.txt", {"b", "a"})
    assert path.read_text(encoding="utf-8") == "a\nb\n"
    path.write_text("# header\na  # note\n\nb\n", encoding="utf-8")
    assert read_ids(path) == {"a", "b"}


def test_converters_write_held_out_chunks_to_val(tmp_path, chunks):
    train = next(c for c in chunks if c.split == "train")
    moved = hold_out([replace(train, recording_id="held")], {"held"})
    summary = yolo.convert(moved, tmp_path / "y")
    assert set(summary.images) == {"val"}
    files = coco.convert(moved, tmp_path / "c")
    assert set(files) == {"validate"}
    assert json.loads(files["validate"].read_text())["images"]
