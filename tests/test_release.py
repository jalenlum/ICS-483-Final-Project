"""Tests for the release loader on the organizers' synthetic example."""
# pylint: disable=missing-function-docstring

import json
import shutil
import sys
from pathlib import Path

import pytest

from cdc.data.release import DatasetError, chunks_by_recording, load_release

DEMO = Path("data/demo_001/participants")
TOOLS = Path("data/fish-tracking-coco-tools")

pytestmark = pytest.mark.skipif(
    not DEMO.is_dir(), reason="run scripts/build_synthetic.sh to build the synthetic example"
)


@pytest.fixture(name="demo")
def demo_copy(tmp_path):
    """Writable copy of the synthetic release."""
    root = tmp_path / "participants"
    shutil.copytree(DEMO, root)
    return root


def _manifest(root):
    return json.loads((root / "manifest.json").read_text())


def _edit_annotations(root, edit):
    path = next(root.glob("train/*/annotations.json"))
    records = json.loads(path.read_text())
    edit(records)
    path.write_text(json.dumps(records))


def test_counts_match_manifest():
    counts = _manifest(DEMO)["split_counts"]
    for split, expected in counts.items():
        chunks = load_release(DEMO, split)
        assert len(chunks) == expected["chunks"]
        assert sum(c.frame_count for c in chunks) == expected["frames"]
        assert sum(c.n_windows for c in chunks) == expected["prediction_windows_10_10_stride_1"]


def test_every_fish_on_every_frame():
    for chunk in load_release(DEMO):
        for frame in chunk.frames:
            assert sorted(b.track_id for b in frame.boxes) == sorted(chunk.track_ids)


def test_frames_and_sizes():
    for chunk in load_release(DEMO):
        assert [f.number for f in chunk.frames] == list(range(1, chunk.frame_count + 1))
        for frame in chunk.frames:
            assert frame.image.is_file()
            assert frame.width > 0 and frame.height > 0


def test_boxes_match_annotation_centers():
    chunk = load_release(DEMO, "train")[0]
    records = json.loads((DEMO / "train" / chunk.chunk_id / "annotations.json").read_text())
    first = {r["track_id"]: r for r in records if r["image"] == chunk.frames[0].image.name}
    for box in chunk.frames[0].boxes:
        assert box.cx == pytest.approx(first[box.track_id]["center"]["x"])
        assert box.cy == pytest.approx(first[box.track_id]["center"]["y"])


def test_wrong_center_names_chunk_and_image(demo):
    def nudge(records):
        records[5]["center"]["x"] += 1

    _edit_annotations(demo, nudge)
    with pytest.raises(DatasetError, match=r"chunk 0101: center of track \d+ in 0101\d+\."):
        load_release(demo)


def test_missing_fish_names_chunk_and_frame(demo):
    def drop(records):
        del records[3]

    _edit_annotations(demo, drop)
    with pytest.raises(DatasetError, match=r"chunk 0101 frame 2: track_ids"):
        load_release(demo)


def test_box_outside_image(demo):
    def push(records):
        records[0]["bbox"]["x"] = -5
        records[0]["center"]["x"] = -5 + records[0]["bbox"]["width"] / 2

    _edit_annotations(demo, push)
    with pytest.raises(DatasetError, match="outside the image"):
        load_release(demo)


def test_missing_image(demo):
    next(demo.glob("validate/*/images/*")).unlink()
    with pytest.raises(DatasetError, match="missing image"):
        load_release(demo)


def test_check_off_skips_validation(demo):
    def nudge(records):
        records[5]["center"]["x"] += 1

    _edit_annotations(demo, nudge)
    assert len(load_release(demo, check=False)) == 2


def test_same_release_twice_is_a_duplicate(demo):
    with pytest.raises(DatasetError, match="more than one release root"):
        load_release([DEMO, demo])


def test_disjoint_waves_merge(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root, keep in ((a, "train"), (b, "validate")):
        shutil.copytree(DEMO, root)
        manifest = _manifest(root)
        manifest["chunks"] = [c for c in manifest["chunks"] if c["split"] == keep]
        (root / "manifest.json").write_text(json.dumps(manifest))
    assert [c.split for c in load_release([a, b])] == ["train", "validate"]


def test_unknown_split_without_folder_is_skipped(demo, capsys):
    manifest = _manifest(demo)
    extra = dict(manifest["chunks"][0], chunk_id="9999", split="bonus", path="bonus/9999")
    manifest["chunks"].append(extra)
    (demo / "manifest.json").write_text(json.dumps(manifest))
    assert [c.split for c in load_release(demo)] == ["train", "validate"]
    assert "1 bonus" in capsys.readouterr().err
    assert [c.split for c in load_release(demo, "train")] == ["train"]


def test_reused_source_frame(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        shutil.copytree(DEMO, root)
    manifest = _manifest(b)
    for c in manifest["chunks"]:
        new_id = "9" + c["chunk_id"][1:]
        (b / c["path"]).rename(b / c["split"] / new_id)
        c["chunk_id"], c["path"] = new_id, f"{c['split']}/{new_id}"
    (b / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(DatasetError, match="source frame"):
        load_release([a, b])


def test_chunks_by_recording_in_time_order():
    groups = chunks_by_recording(load_release(DEMO))
    for chunks in groups.values():
        starts = [c.frames[0].source_number for c in chunks]
        assert starts == sorted(starts)


@pytest.mark.skipif(not TOOLS.is_dir(), reason="organizer helper repo not cloned")
def test_agrees_with_organizer_loader():
    sys.path.insert(0, str(TOOLS))
    from prediction_loader import PredictionDataset  # pylint: disable=import-outside-toplevel

    for split in ("train", "validate"):
        ours = sum(c.n_windows for c in load_release(DEMO, split))
        assert len(PredictionDataset(str(DEMO), split)) == ours


def test_public_split_of_a_supplement_loads(demo):
    manifest = _manifest(demo)
    train = [c for c in manifest["chunks"] if c["split"] == "train"]
    for c in train:
        c["split"] = "public"
    (demo / "manifest.json").write_text(json.dumps(manifest))
    assert [c.chunk_id for c in load_release(demo, "public")] == [c["chunk_id"] for c in train]
