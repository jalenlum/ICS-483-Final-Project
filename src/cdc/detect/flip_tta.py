"""Predictions of mirrored frames, mapped back, for flip test-time augmentation.

For each run and set this predicts every image flipped left to right, flips the boxes back into
the original frame, and writes them as a run of their own, <run>_flip_<set>, next to the
original. Its file and meta follow the original's, so cdc.detect.ensemble can fuse original and
flipped boxes with WBF and cdc.score.kfold scores the result like any run.

    python -m cdc.detect.flip_tta --runs y26x_kf_i960 y26x_kf_i960_s1 --head nms --imgsz 960
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cdc.detect.run import BATCH, CONF, IOU, MAX_DET
from cdc.detect.yolo26 import head_options, result_rows

SETS = ("fold0", "fold1", "fold2", "heldout")
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def unflip(xyxy: np.ndarray, width: float) -> np.ndarray:
    """Corner boxes found on a left-right mirrored image, in the original image's pixels."""
    out = np.asarray(xyxy, float).reshape(-1, 4).copy()
    out[:, [0, 2]] = width - out[:, [2, 0]]
    return out


def predict_flipped(
    weights: str | Path,
    images: str | Path,
    head: str,
    imgsz: int,
    conf: float = CONF,
    iou: float = IOU,
    max_det: int = MAX_DET,
    batch: int = BATCH,
) -> list[dict]:
    """COCO results of every image of a folder, predicted mirrored and mapped back."""
    import cv2  # pylint: disable=import-outside-toplevel
    from ultralytics import YOLO  # pylint: disable=import-outside-toplevel

    model = YOLO(str(weights))
    paths = sorted(p for p in Path(images).iterdir() if p.suffix.lower() in SUFFIXES)
    rows: list[dict] = []
    for a in range(0, len(paths), batch):
        part = paths[a : a + batch]
        frames = [cv2.imread(str(p))[:, ::-1].copy() for p in part]
        results = model.predict(
            source=frames,
            conf=conf,
            max_det=max_det,
            imgsz=imgsz,
            verbose=False,
            **head_options(head, iou),
        )
        for p, frame, r in zip(part, frames, results, strict=True):
            boxes = r.boxes.cpu().numpy()
            rows += result_rows(int(p.stem), unflip(boxes.xyxy, frame.shape[1]), boxes.conf)
    return rows


def flip_run(
    run: str, s: str, head: str, imgsz: int, runs_root: Path, datasets: str, weights: str = "last"
) -> Path:
    """Write <run>_flip_<s>/preds_kfold-<s>_<head>_<imgsz>.json and its meta."""
    from cdc.data.registry import get_dataset  # pylint: disable=import-outside-toplevel

    name = f"preds_kfold-{s}_{head}_{imgsz}.json"
    src = runs_root / f"{run}_{s}"
    meta = json.loads(Path(f"{src / name}.meta.json").read_text(encoding="utf-8"))
    rows = predict_flipped(
        src / "weights" / f"{weights}.pt", get_dataset(f"kfold-{s}", datasets).images, head, imgsz
    )
    out_dir = runs_root / f"{run}_flip_{s}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / name
    out.write_text(json.dumps(rows, separators=(",", ":")) + "\n", encoding="utf-8")
    meta.update(
        run_id=f"{run}_flip_{s}", notes="; ".join(filter(None, [meta.get("notes"), "flip"]))
    )
    Path(f"{out}.meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return out


def main() -> None:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, help="run names without the _<set> suffix")
    ap.add_argument("--head", default="nms")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--runs-root", default="runs/detect")
    ap.add_argument("--datasets", default="configs/datasets.yaml")
    args = ap.parse_args()
    for run in args.runs:
        for s in SETS:
            out = flip_run(run, s, args.head, args.imgsz, Path(args.runs_root), args.datasets)
            n = len(json.loads(out.read_text(encoding="utf-8")))
            print(f"{out}: {n} boxes", flush=True)


if __name__ == "__main__":
    main()
