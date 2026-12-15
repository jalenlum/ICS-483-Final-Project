"""Tests for detection scoring on the organizers' synthetic example."""
# pylint: disable=missing-function-docstring

import contextlib
import csv
import io
import json
from pathlib import Path

import pytest
from pycocotools.cocoeval import COCOeval

from cdc.data.coco import convert
from cdc.data.release import load_release, select_chunks
from cdc.score.detection import (
    RESULT_COLUMNS,
    ScoreError,
    append_result,
    evaluate,
    load_gt,
    per_video,
)

DEMO = Path("data/demo_001/participants")

pytestmark = pytest.mark.skipif(
    not DEMO.is_dir(), reason="run scripts/build_synthetic.sh to build the synthetic example"
)


@pytest.fixture(name="gt", scope="module")
def ground_truth(tmp_path_factory):
    out = tmp_path_factory.mktemp("coco")
    return load_gt(convert(select_chunks(load_release(DEMO)), out)["validate"])


def _quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


def _perfect(gt):
    return [
        {"image_id": a["image_id"], "category_id": 1, "bbox": a["bbox"], "score": 0.9}
        for a in gt.dataset["annotations"]
    ]


def test_perfect_predictions_score_one(gt):
    s = evaluate(gt, _perfect(gt))
    assert s["AP"] == pytest.approx(1.0)
    assert s["AP50"] == pytest.approx(1.0)
    assert s["best_f1"] == pytest.approx(1.0)
    assert s["f1_conf"] == pytest.approx(0.9)


def test_empty_predictions_score_zero(gt):
    s = evaluate(gt, [])
    assert s["AP"] == 0.0
    assert s["best_f1"] == 0.0
    assert s["f1_conf"] is None


def test_shifted_boxes_drop_ap(gt):
    shifted = _perfect(gt)
    for d in shifted:
        x, y, w, h = d["bbox"]
        d["bbox"] = [x + w * 0.15, y, w, h]
    s = evaluate(gt, shifted)
    assert 0.0 < s["AP"] < 1.0
    assert s["AP"] < s["AP50"]


def test_half_the_boxes_lowers_recall_not_precision(gt):
    dets = _perfect(gt)[::2]
    s = evaluate(gt, dets)
    assert s["precision"] == pytest.approx(1.0)
    assert s["recall"] < 0.6


def test_threshold_keeps_true_boxes_and_cuts_false_ones(gt):
    false = [{**d, "bbox": [0, 0, 1, 1], "score": 0.1} for d in _perfect(gt)]
    s = evaluate(gt, _perfect(gt) + false)
    assert s["best_f1"] == pytest.approx(1.0)
    assert s["f1_conf"] == pytest.approx(0.9)


def test_empty_size_bucket_is_none(gt):
    filled = {
        name: any(lo <= a["area"] < hi for a in gt.dataset["annotations"])
        for name, (lo, hi) in {
            "APs": (0, 32**2),
            "APm": (32**2, 96**2),
            "APl": (96**2, 1e10),
        }.items()
    }
    s = evaluate(gt, _perfect(gt))
    for name, has_gt in filled.items():
        assert (s[name] is not None) == has_gt


def test_max_dets_is_the_limit_the_summary_reads(gt):
    decoys = [
        {"image_id": i, "category_id": 1, "bbox": [0, 0, 1, 1], "score": 0.99}
        for i in gt.getImgIds()
        for _ in range(100)
    ]
    dets = decoys + [{**d, "score": 0.5} for d in _perfect(gt)]
    assert evaluate(gt, dets, max_dets=100)["AP"] == 0.0
    assert evaluate(gt, dets, max_dets=200)["AP"] > 0.0


def test_scores_match_pycocotools_summary_at_the_default_limit(gt):
    shifted = _perfect(gt)
    for d in shifted:
        d["bbox"] = [d["bbox"][0] + d["bbox"][2] * 0.15, *d["bbox"][1:]]
    ev = COCOeval(gt, _quiet(gt.loadRes, shifted), "bbox")
    for step in (ev.evaluate, ev.accumulate, ev.summarize):
        _quiet(step)
    s = evaluate(gt, shifted)
    for i, name in enumerate(("AP", "AP50", "AP75", "APs", "APm", "APl")):
        want = None if ev.stats[i] < 0 else pytest.approx(ev.stats[i])
        assert s[name] == want


def test_small_max_dets_is_refused(gt):
    with pytest.raises(ScoreError, match="above 10"):
        evaluate(gt, _perfect(gt), max_dets=10)


def test_rejects_unknown_image_and_category(gt):
    good = _perfect(gt)[0]
    with pytest.raises(ScoreError, match="image_id"):
        evaluate(gt, [{**good, "image_id": -1}])
    with pytest.raises(ScoreError, match="category_id"):
        evaluate(gt, [{**good, "category_id": 0}])


def test_per_video_splits_by_video_id(gt):
    scores = per_video(gt, _perfect(gt))
    assert set(scores) == {i // 10**6 for i in gt.getImgIds()}
    assert all(s["AP"] == pytest.approx(1.0) for s in scores.values())


def test_results_csv_appends_blanks_and_guards_columns(tmp_path, gt):
    path = tmp_path / "runs" / "results.csv"
    row = {"run_id": "a", "head": "nms", **evaluate(gt, _perfect(gt)), "APs": None}
    append_result(path, row)
    append_result(path, {**row, "run_id": "b"})
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["run_id"] for r in rows] == ["a", "b"]
    assert tuple(rows[0]) == RESULT_COLUMNS
    assert rows[0]["APs"] == ""
    path.write_text("other,columns\n", encoding="utf-8")
    with pytest.raises(ScoreError, match="columns"):
        append_result(path, row)


def test_results_file_round_trip(tmp_path, gt):
    from cdc.score.detection import read_results

    path = tmp_path / "preds.json"
    path.write_text(json.dumps(_perfect(gt)), encoding="utf-8")
    assert evaluate(gt, read_results(path))["AP"] == pytest.approx(1.0)
