"""Tests for the COCO converter on the organizers' synthetic example."""
# pylint: disable=missing-function-docstring

import contextlib
import io
import json
from pathlib import Path

import pytest
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from cdc.data.coco import ConvertError, convert, image_id, read_boxes
from cdc.data.release import load_release, select_chunks

DEMO = Path("data/demo_001/participants")

pytestmark = pytest.mark.skipif(
    not DEMO.is_dir(), reason="run scripts/build_synthetic.sh to build the synthetic example"
)


@pytest.fixture(name="chunks", scope="module")
def demo_chunks():
    return load_release(DEMO)


@pytest.fixture(name="files")
def converted(tmp_path, chunks):
    return convert(select_chunks(chunks), tmp_path / "coco")


def _official(split):
    """Raw annotation records of one split, straight from annotations.json."""
    records = []
    for entry in json.loads((DEMO / "manifest.json").read_text())["chunks"]:
        if entry["split"] == split:
            records += json.loads((DEMO / entry["path"] / "annotations.json").read_text())
    return records


def _quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


def test_round_trip_is_exact(files, chunks):
    for split, path in files.items():
        back = read_boxes(path)
        frame_of = {f.image.name: (c.chunk_id, f.number) for c in chunks for f in c.frames}
        records = _official(split)
        assert sum(len(v) for v in back.values()) == len(records)
        for r in records:
            boxes = {b.track_id: b for b in back[frame_of[r["image"]]]}
            b, want = boxes[r["track_id"]], r["bbox"]
            assert (b.x, b.y, b.w, b.h) == (want["x"], want["y"], want["width"], want["height"])


def test_annotation_count_matches_records(files):
    for split, path in files.items():
        data = json.loads(path.read_text())
        assert len(data["annotations"]) == len(_official(split))
        assert [a["id"] for a in data["annotations"]] == list(
            range(1, len(data["annotations"]) + 1)
        )


def test_image_ids_come_from_filenames(files):
    for path in files.values():
        for im in json.loads(path.read_text())["images"]:
            assert im["id"] == int(Path(im["file_name"]).stem)
            assert {"chunk_id", "frame", "width", "height"} <= im.keys()


def test_ground_truth_scores_map_one(files):
    for path in files.values():
        gt = _quiet(COCO, str(path))
        dets = [
            {"image_id": a["image_id"], "category_id": 1, "bbox": a["bbox"], "score": 1.0}
            for a in gt.dataset["annotations"]
        ]
        ev = COCOeval(gt, _quiet(gt.loadRes, dets), "bbox")
        _quiet(ev.evaluate)
        _quiet(ev.accumulate)
        _quiet(ev.summarize)
        assert ev.stats[0] == pytest.approx(1.0)


def test_two_runs_are_byte_identical(tmp_path, chunks):
    a = convert(select_chunks(chunks), tmp_path / "a")
    b = convert(select_chunks(chunks), tmp_path / "b")
    for split, path in a.items():
        assert path.read_bytes() == b[split].read_bytes()


def test_exclude_chunk_drops_its_images(tmp_path, chunks):
    dropped = chunks[0]
    files = convert(select_chunks(chunks, exclude=[dropped.chunk_id]), tmp_path / "c")
    assert dropped.split not in files
    kept = {im["chunk_id"] for p in files.values() for im in json.loads(p.read_text())["images"]}
    assert dropped.chunk_id not in kept


def test_refuses_to_overwrite_without_flag(files, chunks):
    out = files["train"].parent
    with pytest.raises(ConvertError, match="--overwrite"):
        convert(select_chunks(chunks), out)
    convert(select_chunks(chunks, splits=["train"]), out, overwrite=True)
    assert sorted(p.name for p in out.iterdir()) == ["train.json"]


def test_bad_filename_is_rejected(chunks):
    frame = chunks[0].frames[0]
    bad = type(frame)(frame.number, frame.image.with_name("frame_1.png"), 1, 1, 1)
    with pytest.raises(ConvertError, match="VVCCSFFF"):
        image_id(bad)
