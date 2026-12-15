"""Tests for attributing official-score errors by size, chunk and kind."""
# pylint: disable=missing-function-docstring

import numpy as np
import pytest

from cdc.score.kfold_errors import BUCKETS, Tally, assign, bucket, tally_set
from cdc.score.official import score


def _gt(boxes_per_image, chunk="0304"):
    images, anns = [], []
    for i, boxes in enumerate(boxes_per_image):
        images.append({"id": i + 1, "chunk_id": chunk, "frame": i + 1, "width": 640, "height": 480})
        for b in boxes:
            anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": 1, "bbox": b})
    return {"images": images, "annotations": anns}


def _pred(image_id, box, score=0.9):
    return {"image_id": image_id, "category_id": 1, "bbox": box, "score": score}


def test_buckets_use_the_square_root_of_the_area():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 16, 16], [0, 0, 40, 40], [0, 0, 300, 100]], float)
    assert [BUCKETS[b] for b in bucket(boxes)] == ["<16", "16-32", "32-64", ">=128"]


def test_assign_prefers_more_pairs_over_a_larger_iou():
    ious = np.array([[0.9, 0.6], [0.7, 0.0]])
    r, c = assign(ious)
    assert sorted(zip(r.tolist(), c.tolist(), strict=True)) == [(0, 1), (1, 0)]


def test_kinds_of_misses_and_false_boxes():
    gt = _gt([[[10, 10, 20, 20], [100, 100, 20, 20], [300, 300, 20, 20], [400, 50, 40, 40]]])
    preds = [
        _pred(1, [10, 10, 20, 20]),  # found exactly
        _pred(1, [11, 10, 20, 20]),  # duplicate of the first fish
        _pred(1, [100, 100, 20, 20], score=0.2),  # under the cutoff
        _pred(1, [310, 310, 20, 20]),  # loose box on the third fish
        _pred(1, [500, 400, 30, 30]),  # background
    ]
    t = Tally()
    tally_set(gt, preds, conf=0.5, tally=t)
    small = BUCKETS.index("16-32")
    assert t.miss["under_cutoff"][small] == 1
    assert t.miss["loose_box"][small] == 1
    assert t.miss["nothing_near"][BUCKETS.index("32-64")] == 1
    assert t.false["duplicate"][small] == 1
    assert t.false["loose_box"][small] == 1
    assert t.false["background"][small] == 1


def test_attributed_and_chunk_scores_match_the_official_score_when_boxes_are_tight_or_absent():
    gt = _gt([[[10, 10, 20, 20], [100, 100, 40, 40]], [[200, 200, 30, 30]]])
    preds = [_pred(1, [10, 10, 20, 20]), _pred(2, [400, 400, 30, 30]), _pred(2, [200, 200, 30, 30])]
    t = Tally()
    tally_set(gt, preds, conf=0.5, tally=t)
    official = score(gt, preds, conf=0.5)["S_D"]
    assert t.s_d() == pytest.approx(official)
    (chunk,) = t.chunk_rows()
    assert chunk["S_D"] == pytest.approx(official)


def test_a_loose_pair_counts_as_found_only_below_its_iou():
    gt = _gt([[[0, 0, 100, 100]]])
    preds = [_pred(1, [0, 0, 100, 70])]  # IoU 0.70
    t = Tally()
    tally_set(gt, preds, conf=0.5, tally=t)
    b = BUCKETS.index("64-128")
    assert t.fn[:, b].tolist() == [0, 0, 0, 0, 0, 1, 1, 1]
    assert t.s_d() == pytest.approx(score(gt, preds)["S_D"])


def test_fixing_a_size_removes_only_its_errors():
    gt = _gt([[[0, 0, 10, 10], [100, 100, 100, 100]]])
    preds = [_pred(1, [100, 100, 100, 100])]
    t = Tally()
    tally_set(gt, preds, conf=0.5, tally=t)
    assert t.s_d(fixed=BUCKETS.index("<16")) == pytest.approx(1.0)
    assert t.s_d(fixed=BUCKETS.index(">=128")) == pytest.approx(t.s_d())
    rows = {r["size_px"]: r for r in t.size_rows()}
    assert rows["<16"]["error_share"] == pytest.approx(1.0)
