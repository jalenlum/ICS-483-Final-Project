"""End-to-end test of the basic pipeline on the organizers' synthetic example.

Ground-truth boxes stand in for the detector, so detection and tracking must score perfectly and
the organizers' command-line scorers must agree with the in-memory scores. Needs
scripts/build_synthetic.sh to have run.
"""
# pylint: disable=missing-function-docstring,redefined-outer-name

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from cdc import pipeline

PACKAGE = Path("data/demo_001/participants")
HELPER = Path(pipeline.HELPER)

pytestmark = pytest.mark.skipif(
    not (PACKAGE / "manifest.json").is_file() or not HELPER.is_dir(),
    reason="run scripts/build_synthetic.sh first",
)


@pytest.fixture(scope="module")
def setup():
    h = pipeline.helper(HELPER)
    full = h.prediction_loader.PredictionDataset(PACKAGE, "validate")
    dets = {}
    for chunk in full.chunks:
        for f in chunk["entry"]["frames"]:
            boxes = chunk["boxes"][f["image"]].values()
            dets[Path(f["image"]).stem] = np.array(
                [[b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"], 0.9] for b in boxes]
            )
    sizes = {c["entry"]["chunk_id"]: pipeline.image_size(full, c) for c in full.chunks}
    return h, full, dets, sizes


def test_ground_truth_boxes_score_perfectly(setup):
    h, full, dets, sizes = setup
    scores, _, _ = pipeline.run_threshold(h, {"all": full}, dets, 0.5, sizes)
    s = scores["all"]
    assert s["S_D"] == pytest.approx(1.0)
    assert s["ID_score"] == pytest.approx(1.0)
    assert s["frame10_matches"] == s["ground_truth_fish"]
    assert 0 < s["S_P"] <= 1


def test_command_line_scorers_agree(setup, tmp_path):
    h, full, dets, sizes = setup
    scores, tracks, windows = pipeline.run_threshold(h, {"all": full}, dets, 0.5, sizes)
    pipeline.write_submission(h, full, tracks, windows, tmp_path)
    files = pipeline.rescore_files(h, full, tmp_path)
    for key in ("S_D", "ID_score", "S_P"):
        assert files[key] == pytest.approx(scores["all"][key])
    data = json.loads((tmp_path / "predictions.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == 2 and len(data["predictions"]) == len(full)


def test_extra_chunks_are_left_out_of_the_manifest(setup, tmp_path):
    h, _, _, _ = setup
    manifest = json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))
    ghost = {**manifest["chunks"][0], "split": "extra", "chunk_id": "0999", "path": "extra/0999"}
    (tmp_path / "manifest.json").write_text(
        json.dumps({**manifest, "chunks": [*manifest["chunks"], ghost]}), encoding="utf-8"
    )
    for split in ("train", "validate"):
        shutil.copytree(PACKAGE / split, tmp_path / split)
    ds = pipeline.load_dataset(h, tmp_path)
    assert [c["entry"]["split"] for c in ds.chunks] == ["validate"]


def test_subset_keeps_only_its_chunks_windows(setup):
    _, full, _, _ = setup
    cid = full.chunks[0]["entry"]["chunk_id"]
    part = pipeline.subset(full, [cid])
    assert [c["entry"]["chunk_id"] for c in part.chunks] == [cid]
    assert len(part) == len(full) and all(c == 0 for c, _ in part.index)
    assert len(pipeline.subset(full, ["nope"])) == 0


def test_box_dict_clips_to_the_image():
    assert pipeline.box_dict([-5, 2, 30, 50], (20, 40)) == {
        "x": 0.0,
        "y": 2.0,
        "width": 20.0,
        "height": 38.0,
    }
    assert pipeline.box_dict([25, 2, 30, 50], (20, 40)) is None


def test_pick_uses_tune_and_breaks_ties_low():
    rows = [
        {"threshold": 0.3, "group": "tune", "S_P": 0.5},
        {"threshold": 0.4, "group": "tune", "S_P": 0.5},
        {"threshold": 0.5, "group": "heldout", "S_P": 0.9},
    ]
    assert pipeline.pick(rows) == 0.3


def test_untrained_forecaster_runs_through_the_pipeline(setup):
    torch = pytest.importorskip("torch")
    from cdc.forecast.model import Forecaster  # pylint: disable=import-outside-toplevel

    h, full, dets, sizes = setup
    torch.manual_seed(0)
    scores, _, windows = pipeline.run_threshold(
        h, {"all": full}, dets, 0.5, sizes, model=Forecaster()
    )
    s = scores["all"]
    assert s["frame10_matches"] == s["ground_truth_fish"] and 0 < s["S_P"] <= 1
    assert len(windows) == len(full)
    assert all(len(t["predicted_centers"]) == 10 for w in windows for t in w["tracks"])
