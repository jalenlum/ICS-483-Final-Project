"""COCO-style detection scoring for any model's COCO results JSON."""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from cdc.score.official import best_official

MAX_DETS = 100
VIDEO_DIVISOR = 10**6  # VVCCSFFF ids: id // 10**6 is VV, with any shard prefix kept in front
AP_NAMES = ("AP", "AP50", "AP75", "APs", "APm", "APl")
RESULT_COLUMNS = (
    "run_id",
    "parent_run",
    "model",
    "head",
    "dataset_eval",
    *AP_NAMES,
    "best_f1",
    "f1_conf",
    "imgsz",
    "ms_per_img",
    "epochs_trained",
    "train_hours",
    "gpu",
    "notes",
)
META_FIELDS = (
    "run_id",
    "parent_run",
    "model",
    "head",
    "dataset_eval",
    "imgsz",
    "ms_per_img",
    "epochs_trained",
    "train_hours",
    "gpu",
    "notes",
)


class ScoreError(ValueError):
    """Raised when predictions cannot be scored against the ground truth."""


def _quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


def load_gt(path: str | Path) -> COCO:
    """Load a COCO ground truth file without its progress prints."""
    return _quiet(COCO, str(path))


def read_results(path: str | Path) -> list[dict]:
    """Read a COCO results JSON: a list of image_id, category_id, bbox and score records."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ScoreError(f"{path}: expected a JSON list of detections")
    return data


def _check(gt: COCO, results: list[dict]) -> None:
    images, categories = set(gt.getImgIds()), set(gt.getCatIds())
    for r in results:
        missing = {"image_id", "category_id", "bbox", "score"} - r.keys()
        if missing:
            raise ScoreError(f"detection is missing {sorted(missing)}: {r}")
        if r["image_id"] not in images:
            raise ScoreError(f"image_id {r['image_id']} is not in the ground truth")
        if r["category_id"] not in categories:
            raise ScoreError(f"category_id {r['category_id']} is not in the ground truth")


def _load_dets(gt: COCO, results: list[dict]) -> COCO:
    """Build the detection side of COCOeval; loadRes cannot take an empty list."""
    if results:
        return _quiet(gt.loadRes, results)
    dets = COCO()
    dets.dataset = {
        "images": gt.dataset["images"],
        "categories": gt.dataset["categories"],
        "annotations": [],
    }
    _quiet(dets.createIndex)
    return dets


def _mean_ap(ev: COCOeval, iou: float | None = None, area: str = "all") -> float | None:
    """Mean precision at the largest maxDets, or None if nothing has ground truth.

    Read directly from the accumulated array: COCOeval.summarize() looks up a hardcoded 100 for
    its headline AP and returns -1 for any other limit.
    """
    precision = ev.eval["precision"][:, :, :, ev.params.areaRngLbl.index(area), -1]
    if iou is not None:
        precision = precision[np.isclose(ev.params.iouThrs, iou)]
    valid = precision[precision > -1]
    return float(valid.mean()) if valid.size else None


def best_f1(ev: COCOeval) -> dict[str, float | None]:
    """Best F1 over every score threshold at IoU 0.5, from COCOeval's per-image matches."""
    area = ev.params.areaRng[0]
    scores, hits, n_gt = [], [], 0
    for e in ev.evalImgs:
        if e is None or e["aRng"] != area:
            continue
        keep = ~e["dtIgnore"][0]
        scores.append(np.asarray(e["dtScores"])[keep])
        hits.append(e["dtMatches"][0][keep] > 0)
        n_gt += int(np.count_nonzero(~np.asarray(e["gtIgnore"], dtype=bool)))
    all_scores = np.concatenate(scores) if scores else np.empty(0)
    if all_scores.size == 0 or n_gt == 0:
        return {"best_f1": 0.0, "f1_conf": None, "precision": 0.0, "recall": 0.0}
    order = np.argsort(-all_scores, kind="mergesort")
    ranked = all_scores[order]
    tp = np.cumsum(np.concatenate(hits)[order])
    # A threshold keeps every tied score, so only the last box of each tie is a valid cut.
    cuts = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    precision, recall = tp[cuts] / (cuts + 1), tp[cuts] / n_gt
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.nan_to_num(2 * precision * recall / (precision + recall))
    i = int(np.argmax(f1))
    return {
        "best_f1": float(f1[i]),
        "f1_conf": float(ranked[cuts[i]]),
        "precision": float(precision[i]),
        "recall": float(recall[i]),
    }


def evaluate(
    gt: COCO, results: list[dict], max_dets: int = MAX_DETS, image_ids: list[int] | None = None
) -> dict[str, float | None]:
    """Score detections with COCOeval; a size bucket without ground truth scores None."""
    if max_dets <= 10:
        raise ScoreError("max_dets must be above 10, COCOeval also uses limits of 1 and 10")
    _check(gt, results)
    ev = COCOeval(gt, _load_dets(gt, results), "bbox")
    ev.params.maxDets = [1, 10, max_dets]
    if image_ids is not None:
        ev.params.imgIds = sorted(image_ids)
    for step in (ev.evaluate, ev.accumulate):
        _quiet(step)
    out = {
        "AP": _mean_ap(ev),
        "AP50": _mean_ap(ev, iou=0.5),
        "AP75": _mean_ap(ev, iou=0.75),
        "APs": _mean_ap(ev, area="small"),
        "APm": _mean_ap(ev, area="medium"),
        "APl": _mean_ap(ev, area="large"),
    }
    official = best_official(gt, results, image_ids=image_ids)
    return {**out, **best_f1(ev), "S_D": official["S_D"], "S_D_conf": official["conf"]}


def per_video(
    gt: COCO, results: list[dict], max_dets: int = MAX_DETS
) -> dict[int, dict[str, float | None]]:
    """Score each source video on its own, keyed by the id prefix above the chunk digits."""
    images: dict[int, list[int]] = defaultdict(list)
    dets: dict[int, list[dict]] = defaultdict(list)
    for iid in gt.getImgIds():
        images[iid // VIDEO_DIVISOR].append(iid)
    for r in results:
        dets[r["image_id"] // VIDEO_DIVISOR].append(r)
    return {v: evaluate(gt, dets[v], max_dets, images[v]) for v in sorted(images)}


def append_result(path: str | Path, row: dict) -> None:
    """Append one row to the results CSV; None is written as a blank cell."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size:
        with open(path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f))
        if tuple(header) != RESULT_COLUMNS:
            raise ScoreError(f"{path}: columns differ from {RESULT_COLUMNS}")
        write_header = False
    else:
        write_header = True
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, RESULT_COLUMNS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow({k: ("" if row.get(k) is None else row[k]) for k in RESULT_COLUMNS})


def read_meta(preds: str | Path) -> dict:
    """Read the run details saved next to a predictions file, or nothing if there are none."""
    path = Path(f"{preds}.meta.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.4f}"


def _table(scores: dict[str, float | None]) -> str:
    names = ["S_D", "S_D_conf", *AP_NAMES, "best_f1", "f1_conf"]
    return "  ".join(f"{n}={_fmt(scores[n])}" for n in names)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Score COCO results against COCO ground truth")
    parser.add_argument("--gt", required=True, help="COCO ground truth JSON")
    parser.add_argument("--preds", required=True, help="COCO results JSON")
    parser.add_argument("--max-dets", type=int, default=MAX_DETS, help="last COCOeval maxDets")
    parser.add_argument("--per-video", action="store_true", help="also print mAP per video")
    parser.add_argument("--results-csv", default="runs/detect/results.csv")
    parser.add_argument("--no-append", action="store_true", help="do not write to the CSV")
    for field in META_FIELDS:
        parser.add_argument(
            f"--{field.replace('_', '-')}", help="overrides the value in <preds>.meta.json"
        )
    args = parser.parse_args()
    gt, results = load_gt(args.gt), read_results(args.preds)
    scores = evaluate(gt, results, args.max_dets)
    print(_table(scores))
    if args.per_video:
        for video, s in per_video(gt, results, args.max_dets).items():
            print(f"video {video}: {_table(s)}")
    if not args.no_append:
        given = {k: getattr(args, k) for k in META_FIELDS if getattr(args, k) is not None}
        append_result(args.results_csv, {**read_meta(args.preds), **given, **scores})
        print(f"appended to {args.results_csv}")


if __name__ == "__main__":
    main()
