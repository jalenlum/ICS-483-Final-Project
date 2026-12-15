"""Tests for the official detection score (mean F1 over IoU thresholds, Document 04 section 3)."""
# pylint: disable=missing-function-docstring

import json

import numpy as np
import pytest

from cdc.score.official import (
    THRESHOLDS,
    OfficialError,
    match_count,
    rescore,
    score,
    sweep,
)


def _gt(boxes_by_image):
    images = [
        {"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 100} for i in boxes_by_image
    ]
    anns = [
        {"id": n, "image_id": i, "category_id": 1, "bbox": b}
        for n, (i, b) in enumerate(((i, b) for i, bs in boxes_by_image.items() for b in bs), 1)
    ]
    return {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "fish"}]}


def _pred(image_id, bbox, s=1.0):
    return {"image_id": image_id, "category_id": 1, "bbox": bbox, "score": s}


def _team(ious):
    """Three fish, one per image; each prediction is a narrower box with the given IoU."""
    gt = _gt({1: [[0, 0, 10, 10]], 2: [[0, 0, 10, 10]], 3: [[0, 0, 10, 10]]})
    return gt, [_pred(i, [0, 0, 10 * v, 10]) for i, v in zip((1, 2, 3), ious, strict=True)]


def test_thresholds_are_the_eight_official_ones():
    assert THRESHOLDS == (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85)


def test_worked_example_from_the_handout():
    gt, team_a = _team([0.55, 0.65, 0.75])
    _, team_b = _team([0.75, 0.85, 0.95])
    a, b = score(gt, team_a), score(gt, team_b)
    assert a["S_D"] == pytest.approx(0.5)
    assert b["S_D"] == pytest.approx(11 / 12)
    assert a["F1"][0.5] == b["F1"][0.5] == pytest.approx(1.0)


def test_poorly_placed_box_is_both_false_positive_and_false_negative():
    gt = _gt({1: [[0, 0, 10, 10], [50, 0, 10, 10], [80, 0, 10, 10]]})
    preds = [_pred(1, [0, 0, 8, 10]), _pred(1, [50, 0, 6.5, 10]), _pred(1, [80, 0, 3, 10])]
    r = score(gt, preds)
    assert r["TP"][0.5] == 2
    assert r["F1"][0.5] == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))


def test_duplicate_box_counts_as_false_positive():
    gt = _gt({1: [[0, 0, 10, 10]]})
    r = score(gt, [_pred(1, [0, 0, 10, 10]), _pred(1, [0, 0, 10, 10], 0.9)])
    assert r["S_D"] == pytest.approx(2 / 3)


def test_matching_maximizes_the_number_of_matches_not_greedy():
    # p0 overlaps both fish (best with g0); p1 only overlaps g0. Greedy p0->g0 gives 1 match.
    ious = np.array([[0.9, 0.6], [0.7, 0.0]])
    assert match_count(ious, 0.5) == 2


def test_no_predictions_scores_zero_and_unknown_image_is_refused():
    gt = _gt({1: [[0, 0, 10, 10]]})
    assert score(gt, [])["S_D"] == 0.0
    with pytest.raises(OfficialError):
        score(gt, [_pred(99, [0, 0, 1, 1])])


def test_cutoff_drops_low_score_boxes():
    gt = _gt({1: [[0, 0, 10, 10]], 2: [[0, 0, 10, 10]]})
    preds = [_pred(1, [0, 0, 10, 10], 0.9), _pred(2, [0, 0, 10, 10], 0.8)]
    preds += [_pred(1, [60, 60, 10, 10], 0.2), _pred(2, [60, 60, 10, 10], 0.1)]
    assert score(gt, preds, conf=0.0)["S_D"] == pytest.approx(2 / 3)
    assert score(gt, preds, conf=0.5)["S_D"] == pytest.approx(1.0)
    best = sweep(gt, preds)
    assert best["S_D"] == pytest.approx(1.0)
    assert 0.2 < best["conf"] <= 0.8


def test_fast_sweep_matches_scoring_every_cutoff():
    rng = np.random.default_rng(0)
    boxes, preds = {}, []
    for i in range(30):
        boxes[i] = []
        for _ in range(rng.integers(0, 5)):
            x, y, w, h = (
                rng.uniform(0, 80),
                rng.uniform(0, 80),
                rng.uniform(5, 20),
                rng.uniform(5, 20),
            )
            boxes[i].append([x, y, w, h])
            jitter = rng.normal(0, 1.5, 2)
            preds.append(_pred(i, [x + jitter[0], y + jitter[1], w, h], float(rng.uniform(0.2, 1))))
        for _ in range(rng.integers(0, 8)):
            preds.append(
                _pred(i, [rng.uniform(0, 80), rng.uniform(0, 80), 10, 10], rng.uniform(0, 0.6))
            )
    gt = _gt(boxes)
    best = sweep(gt, preds, step=0.05)
    slow = max(
        (score(gt, preds, float(c)) for c in np.round(np.arange(0, 1.05, 0.05), 6)),
        key=lambda r: r["S_D"],
    )
    assert best["S_D"] == pytest.approx(slow["S_D"])


def test_predictions_without_scores_count_as_kept():
    gt = _gt({1: [[0, 0, 10, 10]]})
    pred = {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]}
    assert score(gt, [pred], conf=0.5)["S_D"] == pytest.approx(1.0)


def test_rescore_finds_ground_truth_through_the_registry(tmp_path):
    gt = _gt({1: [[0, 0, 10, 10]]})
    (tmp_path / "gt.json").write_text(json.dumps(gt))
    (tmp_path / "datasets.yaml").write_text(
        f"toy:\n  images: {tmp_path.as_posix()}\n  gt: {(tmp_path / 'gt.json').as_posix()}\n"
    )
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    preds = run / "preds_toy_nms.json"
    preds.write_text(json.dumps([_pred(1, [0, 0, 10, 10], 0.7)]))
    meta = {"run_id": "r1", "head": "nms", "dataset_eval": "toy", "imgsz": 640}
    (run / "preds_toy_nms.json.meta.json").write_text(json.dumps(meta))
    (rows,) = rescore(tmp_path / "runs", tmp_path / "datasets.yaml")
    assert rows["run_id"] == "r1"
    assert rows["S_D"] == pytest.approx(1.0)
