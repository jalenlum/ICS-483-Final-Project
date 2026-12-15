"""End-to-end smoke test: train one epoch, export both heads and score, on the synthetic example."""
# pylint: disable=missing-function-docstring

import csv
import json
from pathlib import Path

import pytest

from cdc.data import coco, yolo
from cdc.data.registry import Dataset
from cdc.data.release import load_release, select_chunks
from cdc.detect import yolo26
from cdc.detect.run import DONE_FILE, evaluate_run, export
from cdc.score.detection import evaluate, load_gt, read_meta, read_results

DEMO = Path("data/demo_001/participants")

pytest.importorskip("ultralytics")
pytestmark = [
    pytest.mark.detect,
    pytest.mark.skipif(
        not DEMO.is_dir(), reason="run scripts/build_synthetic.sh to build the synthetic example"
    ),
]


@pytest.fixture(name="workspace", scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("smoke")
    chunks = select_chunks(load_release(DEMO))
    summary = yolo.convert(chunks, root / "y")
    gt = coco.convert(chunks, root / "c")["validate"]
    cfg = {
        "run_id": "smoke",
        "parent_run": None,
        "backend": "yolo26",
        "model": "yolo26n",
        "init": "yolo26n.yaml",  # no weights to download
        "data": str(summary.yaml),
        "eval_splits": ["demo-val"],
        "train": {
            "optimizer": "SGD",
            "imgsz": 160,
            "batch": 4,
            "epochs": 1,
            "patience": 5,
            "seed": 0,
            "plots": False,
        },
    }
    runs = root / "runs"
    run_dir = yolo26.train(cfg, runs, device="cpu")
    dataset = Dataset("demo-val", root / "y" / "images" / "val", gt)
    return {"cfg": cfg, "runs": runs, "run_dir": run_dir, "dataset": dataset, "root": root}


def test_run_folder_records_the_run(workspace):
    run_dir = workspace["run_dir"]
    assert run_dir == workspace["runs"].resolve() / "smoke"
    assert (run_dir / "weights" / "best.pt").is_file()
    info = json.loads((run_dir / "run_info.json").read_text())
    assert info["selection_head"] == "nms" and info["git_commit"]
    done = json.loads((run_dir / DONE_FILE).read_text())
    assert done["epochs_trained"] == 1 and done["train_hours"] > 0


def test_finished_run_is_not_trained_again(workspace):
    before = (workspace["run_dir"] / "weights" / "best.pt").stat().st_mtime_ns
    yolo26.train(workspace["cfg"], workspace["runs"], device="cpu")
    assert (workspace["run_dir"] / "weights" / "best.pt").stat().st_mtime_ns == before


def test_run_killed_after_finishing_is_marked_complete(workspace, monkeypatch):
    done = workspace["run_dir"] / DONE_FILE
    done.unlink()
    monkeypatch.setattr(yolo26, "_resume", lambda *a: pytest.fail("finished run was resumed"))
    yolo26.train(workspace["cfg"], workspace["runs"], device="cpu")
    assert done.is_file()


@pytest.mark.parametrize("head", ["e2e", "nms"])
def test_both_heads_export_and_score(workspace, head):
    out = workspace["root"] / f"preds_{head}.json"
    weights = workspace["run_dir"] / "weights" / "best.pt"
    export("yolo26", weights, workspace["dataset"], out, head, imgsz=160, device="cpu", batch=4)
    results = read_results(out)
    gt = load_gt(workspace["dataset"].gt)
    assert all(r["category_id"] == 1 and r["image_id"] in gt.getImgIds() for r in results)
    assert all(r["bbox"][2] >= 0 and r["bbox"][3] >= 0 for r in results)
    scores = evaluate(gt, results)
    assert 0.0 <= scores["AP"] <= 1.0
    meta = read_meta(out)
    assert meta["head"] == head and meta["run_id"] == "smoke" and meta["ms_per_img"] > 0


def test_evaluate_run_writes_one_row_per_head_and_skips_repeats(workspace, tmp_path):
    registry = tmp_path / "datasets.yaml"
    d = workspace["dataset"]
    registry.write_text(f"demo-val:\n  images: {d.images}\n  gt: {d.gt}\n", encoding="utf-8")
    csv_path = tmp_path / "results.csv"
    run = (workspace["cfg"], workspace["runs"].resolve(), registry, "cpu", csv_path)
    assert len(evaluate_run(*run)) == 2
    assert not evaluate_run(*run)
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert sorted(r["head"] for r in rows) == ["e2e", "nms"]
    assert all(r["run_id"] == "smoke" and r["dataset_eval"] == "demo-val" for r in rows)
