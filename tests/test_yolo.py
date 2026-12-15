"""Tests for the YOLO converter on the organizers' synthetic example."""
# pylint: disable=missing-function-docstring

import json
from collections import defaultdict
from pathlib import Path

import pytest
from PIL import Image

from cdc.data.release import load_release, select_chunks
from cdc.data.yolo import ConvertError, convert, read_labels

DEMO = Path("data/demo_001/participants")
TOL_PX = 0.01

pytestmark = pytest.mark.skipif(
    not DEMO.is_dir(), reason="run scripts/build_synthetic.sh to build the synthetic example"
)


@pytest.fixture(name="chunks", scope="module")
def demo_chunks():
    return load_release(DEMO)


@pytest.fixture(name="out")
def converted(tmp_path, chunks):
    out = tmp_path / "yolo"
    convert(select_chunks(chunks), out)
    return out


def _official_records():
    """Raw annotation records per (yolo split, image stem), straight from annotations.json."""
    split_name = {"train": "train", "validate": "val"}
    records = defaultdict(list)
    for entry in json.loads((DEMO / "manifest.json").read_text())["chunks"]:
        if entry["split"] not in split_name:
            continue
        for r in json.loads((DEMO / entry["path"] / "annotations.json").read_text()):
            records[split_name[entry["split"]], Path(r["image"]).stem].append(r)
    return records


def _labels(out):
    return sorted(out.glob("labels/*/*.txt"))


def test_round_trip_within_tolerance(out):
    for (split, stem), records in _official_records().items():
        image = next((out / "images" / split).glob(f"{stem}.*"))
        with Image.open(image) as im:
            width, height = im.size
        back = sorted(
            read_labels(out / "labels" / split / f"{stem}.txt", width, height),
            key=lambda p: (p[1].x, p[1].y),
        )
        want = sorted((r["bbox"] for r in records), key=lambda b: (b["x"], b["y"]))
        assert len(back) == len(want)
        for (cls, box), b in zip(back, want, strict=True):
            assert cls == 0
            assert box.x == pytest.approx(b["x"], abs=TOL_PX)
            assert box.y == pytest.approx(b["y"], abs=TOL_PX)
            assert box.w == pytest.approx(b["width"], abs=TOL_PX)
            assert box.h == pytest.approx(b["height"], abs=TOL_PX)


def test_one_label_per_image_with_one_row_per_record(out, chunks):
    records = _official_records()
    images = sorted(p for p in out.glob("images/*/*"))
    assert len(images) == sum(c.frame_count for c in chunks if c.split != "test")
    assert [p.stem for p in images] == [p.stem for p in _labels(out)]
    for label in _labels(out):
        rows = label.read_text().splitlines()
        assert len(rows) == len(records[label.parent.name, label.stem])


def test_normalized_values_in_unit_range(out):
    for label in _labels(out):
        for row in label.read_text().splitlines():
            assert all(0.0 <= float(v) <= 1.0 for v in row.split()[1:])


def test_images_are_symlinks_by_default(out):
    for image in out.glob("images/*/*"):
        assert image.is_symlink() and image.resolve().is_file()


def test_copy_flag_copies(tmp_path, chunks):
    out = tmp_path / "yolo"
    convert(select_chunks(chunks), out, copy=True)
    images = list(out.glob("images/*/*"))
    assert images and not any(p.is_symlink() for p in images)


def test_yaml_points_at_both_splits(out):
    text = (out / "dataset.yaml").read_text()
    assert f"path: {out.resolve()}" in text
    assert "train: images/train" in text and "val: images/val" in text
    assert "0: fish" in text


def test_exclude_chunk_removes_exactly_its_frames(tmp_path, chunks, out):
    dropped = chunks[0]
    rest = tmp_path / "rest"
    convert(select_chunks(chunks, exclude=[dropped.chunk_id]), rest)

    def files(root):
        return {p.relative_to(root) for p in root.glob("*/*/*")}

    removed = files(out) - files(rest)
    split = "train" if dropped.split == "train" else "val"
    stems = {f.image.stem for f in dropped.frames}
    assert files(rest) <= files(out)
    assert {p.stem for p in removed} == stems
    assert len(removed) == 2 * len(stems)
    assert all(p.parts[1] == split for p in removed)


def test_exclude_by_recording_and_video(chunks):
    c = chunks[0]
    for key in (c.recording_id, str(c.video_id)):
        assert c not in select_chunks(chunks, exclude=[key])


def test_filters_by_split_and_wave(chunks):
    assert all(c.split == "train" for c in select_chunks(chunks, splits=["train"]))
    assert select_chunks(chunks, waves=[chunks[0].wave]) == select_chunks(chunks)
    assert not select_chunks(chunks, waves=["no-such-wave"])


def test_refuses_to_overwrite_without_flag(out, chunks):
    with pytest.raises(ConvertError, match="--overwrite"):
        convert(select_chunks(chunks), out)
    convert(select_chunks(chunks, splits=["train"]), out, overwrite=True)
    assert not (out / "images" / "val").exists()
    assert "val:" not in (out / "dataset.yaml").read_text()


def test_empty_selection_fails(tmp_path, chunks):
    with pytest.raises(ConvertError, match="no chunks"):
        convert(select_chunks(chunks, exclude=[c.chunk_id for c in chunks]), tmp_path / "y")
