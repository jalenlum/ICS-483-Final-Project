"""Model-agnostic entry points for training, prediction and evaluation of detector runs.

A backend is a module with these functions, listed in BACKENDS:

    train(cfg, runs_root, device=None, calibrate=False) -> Path
    predict(weights, images, out, head, conf, max_det, iou, imgsz, batch, device) -> dict

predict writes a COCO results JSON to out and returns its details (imgsz, ms_per_img).

A config can be a template for several runs: ${set}, ${seed} and ${tag} in its text are filled
from --set and --seed (${tag} is empty for seed 0 and _s<seed> otherwise), so one file
describes every fold and seed of a recipe.
"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path
from string import Template

import yaml

from cdc.data.registry import DEFAULT, Dataset, get_dataset

BACKENDS = {"yolo26": "cdc.detect.yolo26"}
RUNS_ROOT = "runs/detect"
HEADS = ("e2e", "nms")
INFO_FILE, DONE_FILE, CONFIG_FILE = "run_info.json", "complete.json", "run_config.yaml"
REQUIRED = ("run_id", "backend", "model", "init", "data", "train")
CONF, MAX_DET, IOU, BATCH = 0.01, 300, 0.7, 16


class ConfigError(ValueError):
    """Raised when a run config is incomplete or unsafe."""


def fill_template(text: str, set_name: str | None = None, seed: int | None = None) -> str:
    """Fill ${set}, ${seed} and ${tag} of a config template; refuse a template left unfilled."""
    values = {}
    if set_name is not None:
        values["set"] = set_name
    if seed is not None:
        values.update(seed=str(seed), tag="" if seed == 0 else f"_s{seed}")
    try:
        return Template(text).substitute(values)
    except KeyError as e:
        raise ConfigError(f"config template needs --{e.args[0].replace('tag', 'seed')}") from None


def load_config(path: str | Path, set_name: str | None = None, seed: int | None = None) -> dict:
    """Read and check one run's YAML config, filling a template's set and seed."""
    text = fill_template(Path(path).read_text(encoding="utf-8"), set_name, seed)
    cfg = yaml.safe_load(text)
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ConfigError(f"{path}: missing {missing}")
    if cfg["backend"] not in BACKENDS:
        raise ConfigError(f"{path}: unknown backend {cfg['backend']}, expected {sorted(BACKENDS)}")
    return cfg


def backend(name: str):
    """Import a backend module by name, which keeps GPU libraries out of the light install."""
    if name not in BACKENDS:
        raise ConfigError(f"unknown backend {name}, expected {sorted(BACKENDS)}")
    return importlib.import_module(BACKENDS[name])


def git_commit() -> str:
    """Current commit hash, with +dirty when tracked files have changed, or unknown."""
    try:
        run = ["git", "rev-parse", "HEAD"], ["git", "status", "--porcelain", "--untracked-files=no"]
        commit = subprocess.run(run[0], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(run[1], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("+dirty" if dirty else "")


def read_json(path: Path) -> dict:
    """Read a JSON file, or nothing if it does not exist."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write_json(path: Path, data: dict) -> None:
    """Write JSON through a temporary file, so a killed job leaves no half-written file."""
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_meta(weights: str | Path) -> dict:
    """Details of the run that produced a weights file in <run>/weights/."""
    run_dir = Path(weights).resolve().parent.parent
    info, done = read_json(run_dir / INFO_FILE), read_json(run_dir / DONE_FILE)
    return {
        "run_id": info.get("run_id", Path(weights).stem),
        "parent_run": info.get("parent_run"),
        "model": info.get("model"),
        "gpu": info.get("gpu"),
        "epochs_trained": done.get("epochs_trained"),
        "train_hours": done.get("train_hours"),
    }


def export(
    backend_name: str,
    weights: str | Path,
    dataset: Dataset,
    out: str | Path,
    head: str,
    conf: float = CONF,
    max_det: int = MAX_DET,
    iou: float = IOU,
    imgsz: int | None = None,
    batch: int = BATCH,
    device: str | None = None,
    notes: str | None = None,
) -> Path:
    """Write predictions for one split and head, with their run details in <out>.meta.json."""
    if head not in HEADS:
        raise ConfigError(f"unknown head {head}, expected {HEADS}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    details = backend(backend_name).predict(
        weights, dataset.images, out, head, conf, max_det, iou, imgsz, batch, device
    )
    note = "; ".join(n for n in (f"iou={iou}" if head == "nms" else None, notes) if n) or None
    meta = {
        **run_meta(weights),
        **details,
        "head": head,
        "dataset_eval": dataset.name,
        "notes": note,
    }
    write_json(Path(f"{out}.meta.json"), meta)
    return out


def train_main() -> None:
    """Train the run described by a config; auto-resumes if the run was interrupted."""
    parser = argparse.ArgumentParser(description=train_main.__doc__)
    parser.add_argument("--config", required=True, help="run config YAML")
    parser.add_argument("--device", help="for example 0 or cpu (default: automatic)")
    parser.add_argument("--runs-root", default=RUNS_ROOT)
    parser.add_argument("--calibrate", action="store_true", help="time one epoch and project hours")
    parser.add_argument("--set", help="fills ${set} of a config template, for example fold0")
    parser.add_argument("--seed", type=int, help="fills ${seed} and ${tag} of a config template")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set, args.seed)
    root = Path(args.runs_root).resolve()
    print(f"run folder: {backend(cfg['backend']).train(cfg, root, args.device, args.calibrate)}")


def predict_main() -> None:
    """Write COCO results for one split and head."""
    parser = argparse.ArgumentParser(description=predict_main.__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--split", required=True, help="name in the dataset registry")
    parser.add_argument("--head", required=True, choices=HEADS)
    parser.add_argument("--out", help="default: <run>/preds_<split>_<head>.json")
    parser.add_argument("--backend", default="yolo26", choices=sorted(BACKENDS))
    parser.add_argument("--datasets", default=DEFAULT)
    parser.add_argument("--conf", type=float, default=CONF)
    parser.add_argument("--max-det", type=int, default=MAX_DET)
    parser.add_argument("--iou", type=float, default=IOU, help="NMS threshold, for --head nms")
    parser.add_argument("--imgsz", type=int, help="default: the training size")
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--device")
    parser.add_argument("--notes")
    args = parser.parse_args()
    run_dir = Path(args.weights).resolve().parent.parent
    out = args.out or run_dir / f"preds_{args.split}_{args.head}.json"
    path = export(
        args.backend,
        args.weights,
        get_dataset(args.split, args.datasets),
        out,
        args.head,
        args.conf,
        args.max_det,
        args.iou,
        args.imgsz,
        args.batch,
        args.device,
        args.notes,
    )
    print(f"wrote {path}")


def evaluate_run(
    cfg: dict,
    runs_root: Path,
    datasets: str | Path = DEFAULT,
    device: str | None = None,
    results_csv: str | Path | None = None,
    force: bool = False,
) -> list[Path]:
    """Export and score a run's weights on every eval split, size and head, once each.

    ``eval_imgsz`` in the config lists the inference sizes; unset scores at the training size
    only. A listed size is added to the file name: preds_<split>_<head>_<imgsz>.json.
    ``eval_weights`` picks best.pt (default) or last.pt, the end of a fixed schedule.
    """
    from cdc.score import detection  # pylint: disable=import-outside-toplevel

    run_dir = runs_root / cfg["run_id"]
    weights = run_dir / "weights" / f"{eval_weights(cfg)}.pt"
    if not weights.is_file():
        raise ConfigError(f"{weights}: no trained weights to evaluate")
    csv_path = results_csv or runs_root / "results.csv"
    written = []
    for split in cfg.get("eval_splits", []):
        dataset = get_dataset(split, datasets)
        for imgsz in eval_sizes(cfg):
            for head in HEADS:
                out = run_dir / preds_name(split, head, imgsz)
                if out.is_file() and not force:
                    print(f"already scored: {out}")
                    continue
                export(cfg["backend"], weights, dataset, out, head, imgsz=imgsz, device=device)
                gt, results = detection.load_gt(dataset.gt), detection.read_results(out)
                scores = detection.evaluate(gt, results)
                detection.append_result(csv_path, {**detection.read_meta(out), **scores})
                size = "" if imgsz is None else f" @{imgsz}"
                print(
                    f"{cfg['run_id']} {split} {head}{size}: AP={scores['AP']:.4f} "
                    f"AP50={scores['AP50']:.4f} F1={scores['best_f1']:.4f} "
                    f"S_D={scores['S_D']:.4f}@{scores['S_D_conf']}"
                )
                written.append(out)
    return written


def eval_weights(cfg: dict) -> str:
    """best (the epoch Ultralytics chose on the val split) or last (the end of training)."""
    name = cfg.get("eval_weights", "best")
    if name not in ("best", "last"):
        raise ConfigError(f"eval_weights must be best or last, got {name!r}")
    return name


def eval_sizes(cfg: dict) -> list[int | None]:
    """Inference sizes to score a run at; None means the training size."""
    sizes = cfg.get("eval_imgsz")
    if sizes is None:
        return [None]
    sizes = sizes if isinstance(sizes, list) else [sizes]
    if not sizes or not all(isinstance(s, int) and s > 0 and s % 32 == 0 for s in sizes):
        raise ConfigError(f"eval_imgsz must be multiples of 32, got {sizes}")
    return sizes


def preds_name(split: str, head: str, imgsz: int | None) -> str:
    """File name for one split, head and inference size."""
    return f"preds_{split}_{head}{'' if imgsz is None else f'_{imgsz}'}.json"


def evaluate_main() -> None:
    """Score a finished run on its eval splits with both heads and append to results.csv."""
    parser = argparse.ArgumentParser(description=evaluate_main.__doc__)
    parser.add_argument("--config", required=True, help="run config YAML")
    parser.add_argument("--device")
    parser.add_argument("--runs-root", default=RUNS_ROOT)
    parser.add_argument("--datasets", default=DEFAULT)
    parser.add_argument("--force", action="store_true", help="redo finished splits and heads")
    parser.add_argument("--set", help="fills ${set} of a config template, for example fold0")
    parser.add_argument("--seed", type=int, help="fills ${seed} and ${tag} of a config template")
    args = parser.parse_args()
    root = Path(args.runs_root).resolve()
    cfg = load_config(args.config, args.set, args.seed)
    evaluate_run(cfg, root, args.datasets, args.device, force=args.force)


COMMANDS = {"train": train_main, "predict": predict_main, "evaluate": evaluate_main}


def main() -> None:
    """python -m cdc.detect.run train|predict|evaluate [options]."""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(f"usage: python -m cdc.detect.run {{{','.join(COMMANDS)}}} [options]")
    command = sys.argv.pop(1)
    sys.argv[0] = f"{sys.argv[0]} {command}"
    COMMANDS[command]()


if __name__ == "__main__":
    main()
