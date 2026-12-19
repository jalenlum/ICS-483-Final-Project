"""Tests for the seed summary of full-pipeline ablation runs (cdc.score.pipeline_seeds)."""
# pylint: disable=missing-function-docstring

import csv
import json

import pytest

from cdc.score import pipeline_seeds


def _summary(run, imgsz, threshold, sp, rescored_sp=None):
    scores = {
        g: {
            "S_D": 0.9,
            "ID_score": 0.8,
            "S_P": sp,
            "frame10_matches": 9,
            "ground_truth_fish": 10,
        }
        for g in ("tune", "heldout")
    }
    both = {"S_D": 0.9, "ID_score": 0.8, "S_P": sp}
    files = {**both, "S_P": sp if rescored_sp is None else rescored_sp}
    return {
        "run": run,
        "imgsz": imgsz,
        "threshold": threshold,
        "scores": scores,
        "all_8_chunks": both,
        "rescored_from_files": files,
    }


def test_run_row_flags_files_that_disagree():
    assert pipeline_seeds.run_row(_summary("a", 640, 0.2, 0.5))["files_agree"]
    assert not pipeline_seeds.run_row(_summary("a", 640, 0.2, 0.5, 0.4))["files_agree"]
    assert pipeline_seeds.run_row(_summary("a", 640, 0.2, 0.5))["tune_matched"] == "9/10"


def test_summarize_groups_seeds_by_setting_and_size():
    rows = [
        pipeline_seeds.run_row(_summary(r, size, t, sp))
        for r, size, t, sp in [
            ("m", 640, 0.2, 0.50),
            ("m_s1", 640, 0.3, 0.52),
            ("m_s2", 640, 0.2, 0.54),
            ("m", 960, 0.4, 0.60),
        ]
    ]
    out = {(r["setting"], r["imgsz"]): r for r in pipeline_seeds.summarize(rows)}
    assert set(out) == {("m", 640), ("m", 960)}
    assert out[("m", 640)]["seeds"] == 3
    assert out[("m", 640)]["thresholds"] == "0.20/0.30/0.20"
    assert out[("m", 640)]["tune_S_P_mean"] == pytest.approx(0.52)
    assert out[("m", 640)]["tune_S_P_sd"] == pytest.approx(0.02)
    assert out[("m", 960)]["tune_S_P_sd"] is None


def test_main_writes_both_tables(tmp_path):
    for run, size in (("x", 640), ("x_s1", 640)):
        d = tmp_path / f"i{size}" / run
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps(_summary(run, size, 0.25, 0.5)))
    extra = tmp_path / "final.json"
    extra.write_text(json.dumps(_summary("y", 960, 0.2, 0.6)))
    pipeline_seeds.main(["--root", str(tmp_path), "--extra", str(extra)])
    with open(tmp_path / "pipeline_runs.csv", encoding="utf-8") as f:
        assert [r["run"] for r in csv.DictReader(f)] == ["x", "x_s1", "y"]
    with open(tmp_path / "pipeline_seeds.csv", encoding="utf-8") as f:
        seeds = list(csv.DictReader(f))
    assert [(r["setting"], r["seeds"]) for r in seeds] == [("x", "2"), ("y", "1")]
    assert seeds[1]["tune_S_P_sd"] == ""
