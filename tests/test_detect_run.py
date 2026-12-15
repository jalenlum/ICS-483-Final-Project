"""Tests for the detector run logic that needs no GPU libraries."""
# pylint: disable=missing-function-docstring

from pathlib import Path

import numpy as np
import pytest
import yaml

from cdc.data.registry import RegistryError, get_dataset, load_datasets
from cdc.detect import yolo26
from cdc.detect.run import (
    DONE_FILE,
    ConfigError,
    eval_sizes,
    eval_weights,
    fill_template,
    load_config,
    preds_name,
    run_meta,
    write_json,
)

TEMPLATE = Path("configs/detect/y26x_kf_i960.yaml")
SETS = ("fold0", "fold1", "fold2", "heldout")


def _cfg(**train):
    options = {
        "optimizer": "SGD",
        "imgsz": 640,
        "batch": 16,
        "epochs": 100,
        "patience": 20,
        "seed": 0,
    }
    return {
        "run_id": "r",
        "backend": "yolo26",
        "model": "yolo26m",
        "init": "yolo26m.pt",
        "data": "data/yolo/comp/dataset.yaml",
        "train": {**options, **train},
    }


@pytest.mark.parametrize("name", SETS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_template_trains_and_scores_each_set_on_its_own(name, seed):
    known = load_datasets("configs/datasets.yaml")
    cfg = load_config(TEMPLATE, name, seed)
    tag = "" if seed == 0 else f"_s{seed}"
    assert cfg["run_id"] == f"y26x_kf_i960{tag}_{name}"
    assert cfg["data"] == f"data/kfold/yolo/{name}/dataset.yaml"
    assert cfg["eval_splits"] == [f"kfold-{name}"]
    assert set(cfg["eval_splits"]) <= set(known)
    assert cfg["train"] == {
        "imgsz": 960,
        "batch": 4,
        "epochs": 40,
        "optimizer": "SGD",
        "lr0": 0.002,
        "patience": 0,
        "seed": seed,
    }
    yolo26.check_train_options(cfg["train"])
    assert eval_sizes(cfg) == [960, 1280]
    assert eval_weights(cfg) == "last"


ABLATIONS = {  # name: model, batch, learning rate; all trained at 640 px
    "y26m_kf_lr002": ("yolo26m", 16, 0.002),
    "y26l_kf_lr002": ("yolo26l", 16, 0.002),
    "y26x_kf_lr002": ("yolo26x", 8, 0.002),
    "y26x_kf_lr001": ("yolo26x", 8, 0.001),
    "y26x_kf_lr0005": ("yolo26x", 8, 0.0005),
}


def test_ablation_configs_are_the_listed_ones():
    found = {p.stem for p in Path("configs/detect/ablate").glob("*.yaml")}
    assert found == set(ABLATIONS)


@pytest.mark.parametrize("ablation", sorted(ABLATIONS))
@pytest.mark.parametrize("name", SETS)
def test_ablation_templates_change_one_thing_from_the_recipe(ablation, name):
    model, batch, lr0 = ABLATIONS[ablation]
    cfg = load_config(Path("configs/detect/ablate") / f"{ablation}.yaml", name, 1)
    base = load_config(TEMPLATE, name, 1)
    assert cfg["run_id"] == f"{ablation}_s1_{name}"
    assert (cfg["model"], cfg["init"]) == (model, f"{model}.pt")
    assert cfg["data"] == base["data"] and cfg["eval_splits"] == base["eval_splits"]
    assert cfg["train"] == {**base["train"], "imgsz": 640, "batch": batch, "lr0": lr0}
    yolo26.check_train_options(cfg["train"])
    assert eval_sizes(cfg) == [640, 960]


def test_template_needs_set_and_seed():
    with pytest.raises(ConfigError, match="--set"):
        load_config(TEMPLATE, seed=0)
    with pytest.raises(ConfigError, match="--seed"):
        load_config(TEMPLATE, "fold0")


def test_fill_template_tags_only_extra_seeds():
    assert fill_template("a${tag}_${set} ${seed}", "fold1", 0) == "a_fold1 0"
    assert fill_template("a${tag}_${set} ${seed}", "fold1", 2) == "a_s2_fold1 2"
    assert fill_template("plain", None, None) == "plain"


def test_eval_weights():
    assert eval_weights({}) == "best"
    assert eval_weights({"eval_weights": "last"}) == "last"
    with pytest.raises(ConfigError, match="best or last"):
        eval_weights({"eval_weights": "epoch10"})


def test_eval_sizes():
    assert eval_sizes({}) == [None]
    assert eval_sizes({"eval_imgsz": 960}) == [960]
    assert eval_sizes({"eval_imgsz": [640, 960]}) == [640, 960]
    for bad in ([], [1000], ["960"]):
        with pytest.raises(ConfigError, match="multiples of 32"):
            eval_sizes({"eval_imgsz": bad})


def test_preds_name_adds_the_size_when_one_is_given():
    assert preds_name("kfold-fold0", "nms", None) == "preds_kfold-fold0_nms.json"
    assert preds_name("kfold-fold0", "e2e", 960) == "preds_kfold-fold0_e2e_960.json"


def test_unknown_split_fails():
    with pytest.raises(RegistryError, match="unknown split"):
        get_dataset("nope", "configs/datasets.yaml")


def test_config_missing_key_fails(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"run_id": "r"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="missing"):
        load_config(path)


def test_auto_optimizer_is_refused():
    with pytest.raises(ConfigError, match="optimizer"):
        yolo26.check_train_options(_cfg(optimizer="auto")["train"])


def test_wrapper_owned_options_are_refused():
    with pytest.raises(ConfigError, match="set by the wrapper"):
        yolo26.check_train_options(_cfg(project="x")["train"])


def test_train_args_use_an_absolute_project(tmp_path):
    args = yolo26.train_args(_cfg(), tmp_path / "runs", 4, None)
    assert Path(args["project"]).is_absolute()
    assert args["name"] == "r" and args["exist_ok"] and args["save_period"] == -1
    assert args["workers"] == 4 and "device" not in args


def test_workers_follow_slurm(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "3")
    assert yolo26.workers_from_env() == 3
    monkeypatch.delenv("SLURM_CPUS_PER_TASK")
    assert yolo26.workers_from_env() == yolo26.DEFAULT_WORKERS


def test_run_state(tmp_path):
    assert yolo26.run_state(tmp_path) == "new"
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "last.pt").write_bytes(b"x")
    assert yolo26.run_state(tmp_path) == "partial"
    write_json(tmp_path / DONE_FILE, {})
    assert yolo26.run_state(tmp_path) == "complete"


def test_changed_config_blocks_resume(tmp_path):
    (tmp_path / "run_config.yaml").write_text(yaml.safe_dump(_cfg()), encoding="utf-8")
    yolo26.check_same_config(tmp_path, _cfg())
    with pytest.raises(ConfigError, match="differs"):
        yolo26.check_same_config(tmp_path, _cfg(lr0=0.5))


def test_calibration_is_a_separate_one_epoch_run():
    cfg = _cfg()
    calib = yolo26.calibration_config(cfg)
    assert calib["run_id"] == "r_calib"
    assert calib["train"]["epochs"] == 1 and calib["train"]["close_mosaic"] == 0
    assert calib["full_epochs"] == 100 and cfg["train"]["epochs"] == 100


def test_calibration_times_with_a_stock_model_when_init_is_not_trained_yet():
    cfg = {**_cfg(), "init": "runs/detect/missing/weights/best.pt"}
    assert yolo26.calibration_config(cfg)["init"] == yolo26.CALIB_INIT


def test_training_time_adds_up_across_a_resume(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text("epoch,time\n1,3600\n2,7200\n3,1800\n", encoding="utf-8")
    assert yolo26.training_time(path) == (3, 2.5)
    assert yolo26.training_time(tmp_path / "none.csv") == (0, None)


def test_selection_head_follows_nms_option():
    assert yolo26.selection_head(_cfg()) == "nms"
    assert yolo26.selection_head(_cfg(nms=False)) == "e2e"


def test_result_rows_convert_corners_and_category():
    rows = yolo26.result_rows(1011001, np.array([[10.0, 20.0, 15.0, 27.0]]), np.array([0.5]))
    assert rows == [{"image_id": 1011001, "category_id": 1, "bbox": [10, 20, 5, 7], "score": 0.5}]


def test_result_rows_drop_boxes_without_area():
    xyxy = np.array([[5.0, 5.0, 5.0, 9.0], [10.0, 20.0, 12.0, 15.0], [0.0, 0.0, 2.0, 2.0]])
    rows = yolo26.result_rows(1, xyxy, np.array([0.9, 0.8, 0.7]))
    assert [r["score"] for r in rows] == [0.7]


def test_head_options():
    assert yolo26.head_options("e2e", 0.7) == {"nms": False}
    assert yolo26.head_options("nms", 0.6) == {"iou": 0.6}


def test_run_meta_without_run_files():
    assert run_meta("somewhere/weights/best.pt")["run_id"] == "best"
