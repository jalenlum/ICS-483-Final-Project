"""YOLO26 backend: a thin wrapper around Ultralytics training and prediction."""

from __future__ import annotations

import copy
import csv
import json
import os
import shutil
from pathlib import Path

import yaml

from cdc.data.coco import CATEGORIES
from cdc.detect.run import (
    CONFIG_FILE,
    DONE_FILE,
    INFO_FILE,
    ConfigError,
    git_commit,
    write_json,
)

MANAGED = ("data", "model", "project", "name", "exist_ok", "save_period", "workers", "resume")
REQUIRED_TRAIN = ("optimizer", "imgsz", "batch", "epochs", "patience", "seed")
DEFAULT_WORKERS = 8
FALLBACK_IMGSZ = 640
CALIB_SUFFIX = "_calib"
CALIB_INIT = "yolo26m.pt"


def workers_from_env() -> int:
    """Data loader workers: the CPUs Slurm gave this job, else a default."""
    return int(os.environ.get("SLURM_CPUS_PER_TASK", DEFAULT_WORKERS))


def check_train_options(train: dict) -> None:
    """Refuse configs that leave out recipe values or set values this wrapper owns."""
    missing = [k for k in REQUIRED_TRAIN if k not in train]
    if missing:
        raise ConfigError(f"train options missing {missing}")
    if str(train["optimizer"]).lower() == "auto":
        raise ConfigError("set optimizer explicitly, optimizer=auto ignores lr0")
    managed = [k for k in MANAGED if k in train]
    if managed:
        raise ConfigError(f"train options {managed} are set by the wrapper")


def train_args(cfg: dict, runs_root: Path, workers: int, device: str | None) -> dict:
    """Arguments for YOLO.train; project must be absolute or Ultralytics nests it."""
    check_train_options(cfg["train"])
    args = {
        **cfg["train"],
        "data": str(Path(cfg["data"]).resolve()),
        "project": str(Path(runs_root).resolve()),
        "name": cfg["run_id"],
        "exist_ok": True,
        "save_period": -1,  # last.pt is written every epoch regardless
        "workers": workers,
    }
    if device is not None:
        args["device"] = device
    return args


def calibration_config(cfg: dict) -> dict:
    """One-epoch copy of a run under its own name, keeping mosaic on as in a normal epoch."""
    out = copy.deepcopy(cfg)
    out["run_id"] += CALIB_SUFFIX
    out["train"].update(epochs=1, close_mosaic=0)
    out["full_epochs"] = cfg["train"]["epochs"]
    if not Path(out["init"]).exists() and out["init"].endswith("best.pt"):
        print(f"{out['init']} does not exist yet, timing with {CALIB_INIT}")
        out["init"] = CALIB_INIT
    return out


def run_state(run_dir: Path) -> str:
    """Return complete, partial (last.pt can be resumed) or new."""
    if (run_dir / DONE_FILE).is_file():
        return "complete"
    return "partial" if (run_dir / "weights" / "last.pt").is_file() else "new"


def check_same_config(run_dir: Path, cfg: dict) -> None:
    """Refuse to resume under a changed config, since Ultralytics would ignore most changes."""
    path = run_dir / CONFIG_FILE
    if path.is_file() and yaml.safe_load(path.read_text(encoding="utf-8")) != cfg:
        raise ConfigError(f"{run_dir}: config differs from the saved run, use a new run_id")


def training_time(path: Path) -> tuple[int, float | None]:
    """Epochs and hours from results.csv; its time column restarts at zero after a resume."""
    if not path.is_file():
        return 0, None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    total, last = 0.0, 0.0
    for row in rows:
        now = float(row["time"])
        if now < last:
            total += last
        last = now
    return len(rows), round((total + last) / 3600, 4)


def selection_head(cfg: dict) -> str:
    """Head that in-training validation uses, which picks best.pt."""
    return "e2e" if cfg["train"].get("nms") is False else "nms"


def _gpu_name() -> str:
    import torch  # pylint: disable=import-outside-toplevel

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def _write_run_files(run_dir: Path, cfg: dict, args: dict) -> None:
    import ultralytics  # pylint: disable=import-outside-toplevel

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / CONFIG_FILE).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    write_json(
        run_dir / INFO_FILE,
        {
            "run_id": cfg["run_id"],
            "parent_run": cfg.get("parent_run"),
            "backend": cfg["backend"],
            "model": cfg["model"],
            "selection_head": selection_head(cfg),
            "git_commit": git_commit(),
            "gpu": _gpu_name(),
            "ultralytics": ultralytics.__version__,
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "train_args": args,
        },
    )


def _already_stripped(last: Path) -> bool:
    """True if training ended and Ultralytics stripped last.pt, leaving nothing to resume.

    Resuming such a file makes Ultralytics fall back to its sample dataset and download it,
    which would fail on a compute node without internet.
    """
    import torch  # pylint: disable=import-outside-toplevel

    return torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1) < 0


def _resume(run_dir: Path, workers: int, device: str | None):
    from ultralytics import YOLO  # pylint: disable=import-outside-toplevel

    model = YOLO(str(run_dir / "weights" / "last.pt"))
    extra = {} if device is None else {"device": device}
    try:
        model.train(resume=True, workers=workers, **extra)
    except AssertionError as e:  # finished but killed before complete.json was written
        if "nothing to resume" not in str(e):
            raise
    return model


def train(cfg: dict, runs_root: Path, device: str | None = None, calibrate: bool = False) -> Path:
    """Train, resume or skip a run according to what its folder holds."""
    from ultralytics import YOLO  # pylint: disable=import-outside-toplevel

    if calibrate:
        cfg = calibration_config(cfg)
        shutil.rmtree(Path(runs_root) / cfg["run_id"], ignore_errors=True)
    run_dir = Path(runs_root).resolve() / cfg["run_id"]
    state = run_state(run_dir)
    if state == "complete":
        print(f"{run_dir}: already complete")
        return run_dir
    workers = workers_from_env()
    if state == "partial":
        check_same_config(run_dir, cfg)
        finished = _already_stripped(run_dir / "weights" / "last.pt")
        model = None if finished else _resume(run_dir, workers, device)
    else:
        args = train_args(cfg, runs_root, workers, device)
        _write_run_files(run_dir, cfg, args)
        model = YOLO(cfg["init"])
        model.train(**args)
    epochs, hours = training_time(run_dir / "results.csv")
    write_json(run_dir / DONE_FILE, {"epochs_trained": epochs, "train_hours": hours})
    if calibrate:
        print(calibration_report(model, hours, cfg["full_epochs"]))
    return run_dir


def calibration_report(model, hours: float | None, full_epochs: int) -> str:
    """Images per second over the timed epoch and the projected full run."""
    if not hours:
        return "calibration: no timing found in results.csv"
    images = len(model.trainer.train_loader.dataset)
    speed = images / (hours * 3600)
    return (
        f"calibration: {images} train images, {speed:.1f} images/s including validation, "
        f"projected {hours * full_epochs:.1f} h for {full_epochs} epochs"
    )


def result_rows(image_id: int, xyxy, scores, category_id: int = CATEGORIES[0]["id"]) -> list[dict]:
    """COCO result records from corner boxes in original-image pixels.

    Boxes with no area are dropped: an undertrained head can emit them, and they would only
    count as false positives in scoring and upset box fusion.
    """
    return [
        {
            "image_id": image_id,
            "category_id": category_id,
            "bbox": [round(float(v), 3) for v in (x1, y1, x2 - x1, y2 - y1)],
            "score": round(float(score), 5),
        }
        for (x1, y1, x2, y2), score in zip(xyxy, scores, strict=True)
        if x2 > x1 and y2 > y1
    ]


def head_options(head: str, iou: float) -> dict:
    """nms=False selects the one-to-one head; leaving nms unset selects one-to-many + NMS."""
    return {"nms": False} if head == "e2e" else {"iou": iou}


def trained_imgsz(model) -> int:
    """Training image size stored in a checkpoint."""
    return (getattr(model, "ckpt", None) or {}).get("train_args", {}).get("imgsz", FALLBACK_IMGSZ)


def predict(
    weights: str | Path,
    images: str | Path,
    out: str | Path,
    head: str,
    conf: float,
    max_det: int,
    iou: float,
    imgsz: int | None,
    batch: int,
    device: str | None,
) -> dict:
    """Stream over a folder of images and write COCO results.

    The head is fixed when the model loads, because fusion removes the other branch, so this
    builds a new YOLO object per call.
    """
    from ultralytics import YOLO  # pylint: disable=import-outside-toplevel

    model = YOLO(str(weights))
    imgsz = imgsz or trained_imgsz(model)
    options = {"device": device} if device is not None else {}
    stream = model.predict(
        source=str(images),
        stream=True,
        conf=conf,
        max_det=max_det,
        imgsz=imgsz,
        batch=batch,
        verbose=False,
        **head_options(head, iou),
        **options,
    )
    rows: list[dict] = []
    total_ms, n = 0.0, 0
    for r in stream:
        boxes = r.boxes.cpu().numpy()
        rows += result_rows(int(Path(r.path).stem), boxes.xyxy, boxes.conf)
        total_ms += sum(v for v in r.speed.values() if v is not None)
        n += 1
    out = Path(out)
    tmp = out.with_name(out.name + ".part")
    tmp.write_text(json.dumps(rows, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(out)
    return {"imgsz": imgsz, "ms_per_img": round(total_ms / n, 2) if n else None}
