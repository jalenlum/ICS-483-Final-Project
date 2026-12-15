"""Tests for the k-fold detector sets (cdc.data.kfold) and their nested scoring."""
# pylint: disable=missing-function-docstring

from pathlib import Path

import numpy as np
import pytest

from cdc.data.kfold import HELD_OUT, SETS, TUNE, KFoldError, clip_boxes, every_nth, set_chunks
from cdc.data.release import Box, Chunk, Frame
from cdc.score.kfold import best_cutoff, nested
from cdc.score.official import Curve, grid_of


def _chunk(cid, split, n=3, box=(10, 10, 20, 20)):
    frames = [
        Frame(i + 1, Path(f"/img/{cid}/{i:03d}.jpg"), i, 100, 100, [Box(1, *box)]) for i in range(n)
    ]
    return Chunk(cid, f"rec{cid[:2]}", int(cid[:2]), int(cid[2:]), split, "w", [1], frames)


def _release():
    train = [_chunk(c, "train") for c in ("0101", "0201", "0301")]
    validate = [_chunk(c, "validate") for c in TUNE + HELD_OUT]
    return train + validate


def test_sets_match_pr57():
    assert set(TUNE) | set(HELD_OUT) == {
        "0102",
        "0304",
        "0306",
        "0501",
        "0503",
        "0504",
        "0506",
        "0507",
    }
    for name, s in SETS.items():
        assert not set(s.scored) & set(s.tune)
        if name != "heldout":
            assert not set(s.scored) & set(HELD_OUT)
            assert len(s.tune) == 4
    scored_by_folds = [c for n in ("fold0", "fold1", "fold2") for c in SETS[n].scored]
    assert sorted(scored_by_folds) == sorted(TUNE)


def test_set_chunks_trains_on_train_tune_and_supplement_only():
    supplement = [_chunk("0601", "train")]
    training, scored = set_chunks("fold1", _release(), supplement)
    ids = {c.chunk_id for c in training}
    assert ids == {"0101", "0201", "0301", "0102", "0501", "0504", "0506", "0601"}
    assert {c.chunk_id for c in scored} == {"0304", "0503"}
    assert all(c.split == "train" for c in training)


def test_heldout_set_trains_on_all_tune_chunks():
    training, scored = set_chunks("heldout", _release(), [])
    assert set(TUNE) <= {c.chunk_id for c in training}
    assert {c.chunk_id for c in scored} == set(HELD_OUT)


def test_leak_through_shared_images_is_refused():
    leak = _chunk("0304", "train")  # a supplement chunk reusing a scored chunk's images
    with pytest.raises(KFoldError):
        set_chunks("fold1", _release(), [leak])


def test_missing_validate_chunk_is_refused():
    release = [c for c in _release() if c.chunk_id != "0507"]
    with pytest.raises(KFoldError):
        set_chunks("fold0", release, [])


def test_every_nth_counts_across_chunks():
    chunks = [_chunk("0101", "train", n=4), _chunk("0201", "train", n=4)]
    picked = every_nth(chunks, n=3)
    assert [f.number for c in picked for f in c.frames] == [1, 4, 3]
    assert all(c.split == "validate" for c in picked)


def test_clip_boxes_keeps_boxes_inside_the_image():
    chunk = _chunk("0601", "train", n=1, box=(-5, 90, 20, 20))
    (clipped,), changed = clip_boxes([chunk])
    (b,) = clipped.frames[0].boxes
    assert changed == 1
    assert (b.x, b.y, b.w, b.h) == (0.0, 90, 15, 10)
    outside = _chunk("0602", "train", n=1, box=(120, 10, 5, 5))
    (dropped,), _ = clip_boxes([outside])
    assert dropped.frames[0].boxes == []


def _curve(peak_at: float, grid: np.ndarray) -> Curve:
    """S_D peaks at one cutoff: perfect there, one extra box below it, one missed above it."""
    n_gt = 10
    tp = np.where(grid <= peak_at + 1e-9, n_gt, n_gt - 1)
    n_pred = np.where(grid < peak_at - 1e-9, n_gt + 1, tp)
    return Curve(grid, np.tile(tp, (8, 1)), n_pred, n_gt)


def test_nested_cutoffs_never_use_the_set_itself():
    grid = grid_of(0.1)
    curves = {
        "fold0": _curve(0.2, grid),
        "fold1": _curve(0.5, grid),
        "fold2": _curve(0.5, grid),
        "heldout": _curve(0.5, grid),
    }
    r = nested(curves)
    folds = ("fold0", "fold1", "fold2")
    for f in folds:
        others = [curves[g] for g in folds if g != f]
        assert r[f"{f}_conf"] == pytest.approx(best_cutoff(others))
    assert r["fold0_conf"] == pytest.approx(0.5)  # folds 1 and 2 both peak at 0.5
    assert r["fold0_S_D"] < 1.0  # its own best was 0.2
    assert r["heldout_conf"] == pytest.approx(best_cutoff([curves[f] for f in folds]))
    assert r["tune_S_D_own_cutoffs"] == pytest.approx(1.0)
    assert r["tune_S_D"] < r["tune_S_D_own_cutoffs"]


def test_load_supplement_reads_the_public_split_as_train(tmp_path):
    import json

    from PIL import Image

    from cdc.data.kfold import load_supplement

    chunk = tmp_path / "public" / "0104"
    (chunk / "images").mkdir(parents=True)
    Image.new("RGB", (100, 80)).save(chunk / "images" / "01044001.jpg")
    box = {"x": 10, "y": 10, "width": 20, "height": 20}
    ann = [{"image": "01044001.jpg", "track_id": 104001, "bbox": box, "center": {"x": 20, "y": 20}}]
    (chunk / "annotations.json").write_text(json.dumps(ann))
    entry = {
        "chunk_id": "0104",
        "recording_id": "r",
        "video_id": 1,
        "chunk_number": 4,
        "split": "public",
        "wave": "w",
        "path": "public/0104",
        "frame_count": 1,
        "track_ids": [104001],
        "frames": [{"number": 1, "image": "01044001.jpg", "source_number": 1}],
    }
    manifest = {"schema_version": 2, "fps": 30, "chunks": [entry]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (c,) = load_supplement(tmp_path)
    assert c.split == "train"
    assert len(c.frames[0].boxes) == 1


def test_seed_summary_groups_seeds_of_one_setting():
    from cdc.score.kfold_seeds import setting, summarize

    def row(run, tune, held):
        folds = {f"fold{i}_S_D": tune for i in range(3)}
        return {
            "run": run,
            "head": "nms",
            "imgsz": "640",
            "tune_S_D": tune,
            "heldout_S_D": held,
            **folds,
        }

    rows = [
        row("y26m_kf_lr002", 0.88, 0.94),
        row("y26m_kf_lr002_s1", 0.86, 0.92),
        row("y26m_kf_lr002_s2", 0.87, 0.93),
        row("y26l_kf_lr002", 0.89, 0.93),
    ]
    assert setting("y26m_kf_lr002_s2") == "y26m_kf_lr002"
    by = {r["setting"]: r for r in summarize(rows)}
    assert by["y26m_kf_lr002"]["seeds"] == 3
    assert by["y26m_kf_lr002"]["tune_mean"] == pytest.approx(0.87)
    assert by["y26m_kf_lr002"]["tune_sd"] == pytest.approx(0.01)
    assert by["y26l_kf_lr002"]["seeds"] == 1
    assert by["y26l_kf_lr002"]["tune_sd"] is None
