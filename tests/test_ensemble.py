"""Tests for merging several runs' predictions."""

import json

import numpy as np
import pytest

from cdc.detect.ensemble import ensemble_runs, merge, nms, wbf


def test_wbf_averages_overlapping_boxes_by_score():
    a = (np.array([[0.0, 0, 10, 10]]), np.array([0.9]))
    b = (np.array([[2.0, 0, 10, 10]]), np.array([0.3]))
    boxes, scores = wbf([a, b], n_members=2)
    assert boxes.shape == (1, 4)
    assert boxes[0, 0] == pytest.approx((0 * 0.9 + 2 * 0.3) / 1.2)
    assert scores[0] == pytest.approx(0.6)


def test_wbf_down_weights_a_box_only_one_member_found():
    a = (np.array([[0.0, 0, 10, 10], [50.0, 50, 10, 10]]), np.array([0.8, 0.8]))
    b = (np.array([[0.0, 0, 10, 10]]), np.array([0.8]))
    c = (np.zeros((0, 4)), np.zeros(0))
    boxes, scores = wbf([a, b, c], n_members=3)
    by_x = dict(zip(boxes[:, 0].round(), scores, strict=True))
    assert by_x[0.0] == pytest.approx(0.8 * 2 / 3)
    assert by_x[50.0] == pytest.approx(0.8 / 3)


def test_wbf_keeps_separate_fish_apart():
    a = (np.array([[0.0, 0, 10, 10], [11.0, 0, 10, 10]]), np.array([0.9, 0.8]))
    boxes, _ = wbf([a], n_members=1)
    assert len(boxes) == 2


def test_wbf_and_nms_handle_no_boxes():
    empty = (np.zeros((0, 4)), np.zeros(0))
    assert len(wbf([empty, empty], 2)[0]) == 0
    assert len(nms([empty, empty])[0]) == 0


def test_nms_keeps_the_highest_scoring_overlap():
    a = (np.array([[0.0, 0, 10, 10]]), np.array([0.5]))
    b = (np.array([[1.0, 0, 10, 10], [40.0, 0, 10, 10]]), np.array([0.9, 0.4]))
    boxes, scores = nms([a, b])
    assert list(scores) == [0.9, 0.4]
    assert boxes[0, 0] == 1.0


def test_merge_works_per_image():
    r1 = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9}]
    r2 = [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.7},
        {"image_id": 2, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.6},
    ]
    out = merge([r1, r2], "wbf", 0.55)
    assert [r["image_id"] for r in out] == [1, 2]
    assert out[0]["score"] == pytest.approx(0.8)
    assert out[1]["score"] == pytest.approx(0.3)


def test_ensemble_runs_writes_preds_and_meta(tmp_path):
    for m in ("a", "a_s1"):
        d = tmp_path / f"{m}_fold0"
        d.mkdir()
        preds = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.5}]
        (d / "preds_kfold-fold0_nms_960.json").write_text(json.dumps(preds))
        meta = {"run_id": f"{m}_fold0", "dataset_eval": "kfold-fold0", "head": "nms", "imgsz": 960}
        (d / "preds_kfold-fold0_nms_960.json.meta.json").write_text(json.dumps(meta))
    members = [str(tmp_path / "a"), str(tmp_path / "a_s1")]
    out = ensemble_runs(members, "a_ens", tmp_path, "wbf", 0.55, sets=("fold0",))
    assert out == [tmp_path / "a_ens_fold0" / "preds_kfold-fold0_nms_960.json"]
    meta = json.loads(
        (tmp_path / "a_ens_fold0" / "preds_kfold-fold0_nms_960.json.meta.json").read_text()
    )
    assert meta["run_id"] == "a_ens_fold0"
    assert meta["dataset_eval"] == "kfold-fold0"
    assert meta["ensemble"]["method"] == "wbf"
