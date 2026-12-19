"""Basic full pipeline: YOLO detections, ByteTrack, a straight-line forecast, official scores.

The detections are the saved predictions of one k-fold run (cdc.detect.run, cdc.detect.ensemble
or cdc.detect.flip_tta write them). Every validate chunk is predicted by the one model that did
not train on it: folds 0 to 2 cover the 6 tune chunks, the held-out set the other 2.

For every ByteTrack activation threshold in the grid, three tasks are scored with the
organizers' own scorers (fish-tracking-coco-tools, fetched by scripts/build_synthetic.sh):

- detection (Document 04 S_D): the boxes ByteTrack keeps, frame by frame;
- tracking (Document 04 ID score): the same boxes with their track ids, one tracker per chunk;
- prediction (Document 05 S_P, lambda 25 px): per 10-frame window, a fresh tracker runs over the
  ten observed frames, and every track in frame 10 hands in its frame-10 box and the next ten
  centres from cdc.forecast.straight, or with --forecaster from the transformer forecaster
  (cdc.forecast.tracked) on the same tracks.

The competition package's manifest also lists the "extra" chunks the organizers ship separately as
the supplement, which the organizers' loader would try to read. load_dataset hands it the manifest
without them; the train and validate entries are used as they are.

The threshold is picked by the best tune S_P (ties go to the lower one) and the held-out chunks
are reported at that threshold, so the held-out numbers never choose anything. The files of the
picked threshold are written in the organizers' submission layout, then read back and rescored
with the organizers' file-level scorers (the ones behind their command-line tools), which must
give the same numbers over all 8 validate chunks:

    <out>/<run>/sweep.csv          every threshold and chunk group
    <out>/<run>/summary.json       the picked threshold, its scores, and the rescored files
    <out>/<run>/detection/         <chunk>/<image stem>.json, all 8 validate chunks
    <out>/<run>/tracking/          <chunk>.json
    <out>/<run>/predictions.json   standardized prediction submission

    python -m cdc.pipeline --run y26x_kf_i960_ens3wbf --head nms --imgsz 960
"""

from __future__ import annotations

import argparse
import copy
import csv
import importlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from cdc.data.kfold import HELD_OUT, TUNE
from cdc.forecast.straight import last_step
from cdc.score.kfold import SETS, preds_path
from cdc.track.bytetrack import track

HELPER = "data/fish-tracking-coco-tools"
PACKAGE = "data/wave_003/participants"
THRESHOLDS = tuple(round(0.20 + 0.05 * k, 2) for k in range(11))  # 0.20 ... 0.70
LAMBDA = 25.0
GROUPS = {"tune": TUNE, "heldout": HELD_OUT}
COLUMNS = (
    "threshold",
    "group",
    "S_D",
    "ID_score",
    "S_P",
    "frame10_matches",
    "ground_truth_fish",
    "mean_valid_fde",
)


def helper(path: str | Path):
    """The organizers' scoring modules, imported from their repo checkout."""
    path = Path(path).resolve()
    if not (path / "prediction_evaluate.py").is_file():
        raise FileNotFoundError(f"{path}: no organizers' helper, run scripts/build_synthetic.sh")
    sys.path.insert(0, str(path))
    names = ("prediction_loader", "prediction_evaluate", "prediction_format")
    mods = {n: importlib.import_module(n) for n in (*names, "detection_tracking_evaluate")}
    return argparse.Namespace(**mods)


def load_dataset(h, package: str | Path, split: str = "validate"):
    """The organizers' PredictionDataset of one split, its manifest without the extra chunks."""
    pl = h.prediction_loader
    read = pl.load_json

    def without_extra(path):
        data = read(path)
        if Path(path).name == "manifest.json" and isinstance(data, dict):
            data = {**data, "chunks": [c for c in data["chunks"] if c["split"] != "extra"]}
        return data

    pl.load_json = without_extra
    try:
        return pl.PredictionDataset(package, split)
    finally:
        pl.load_json = read


def load_detections(files: list[Path]) -> dict[str, np.ndarray]:
    """COCO results of several files as x1, y1, x2, y2, score rows by image stem (VVCCSFFF)."""
    rows: dict[str, list] = defaultdict(list)
    for path in files:
        for r in json.loads(Path(path).read_text(encoding="utf-8")):
            x, y, w, h = r["bbox"]
            rows[f"{r['image_id']:08d}"].append((x, y, x + w, y + h, r["score"]))
    return {k: np.array(v, float) for k, v in rows.items()}


def subset(dataset, chunk_ids):
    """A copy of a PredictionDataset that keeps only the given chunks and their windows."""
    keep = [i for i, c in enumerate(dataset.chunks) if c["entry"]["chunk_id"] in set(chunk_ids)]
    new = {old: k for k, old in enumerate(keep)}
    out = copy.copy(dataset)
    out.chunks = [dataset.chunks[i] for i in keep]
    out.index = [(new[c], start) for c, start in dataset.index if c in new]
    return out


def image_size(dataset, chunk) -> tuple[int, int]:
    """Width and height of a chunk's first image."""
    entry = chunk["entry"]
    with Image.open(dataset.root / entry["path"] / "images" / entry["frames"][0]["image"]) as im:
        return im.size


def box_dict(xyxy, size) -> dict | None:
    """An x1, y1, x2, y2 box clipped to the image, as the organizers' x, y, width, height dict."""
    x1, y1 = max(float(xyxy[0]), 0.0), max(float(xyxy[1]), 0.0)
    x2, y2 = min(float(xyxy[2]), size[0]), min(float(xyxy[3]), size[1])
    if x2 <= x1 or y2 <= y1:
        return None
    return {
        "x": round(x1, 3),
        "y": round(y1, 3),
        "width": round(x2 - x1, 3),
        "height": round(y2 - y1, 3),
    }


def stem(frame: dict) -> str:
    """Image file name without its extension."""
    return Path(frame["image"]).stem


def frame_detections(dets: dict[str, np.ndarray], frames: list[dict]) -> list[np.ndarray]:
    """Detections of each frame in order, empty where the detector found nothing."""
    return [dets.get(stem(f), np.zeros((0, 5))) for f in frames]


def track_chunks(dataset, dets, activation: float, sizes) -> dict[str, list[dict]]:
    """Tracking records (image, track_id, bbox) of every chunk, one tracker per chunk."""
    out = {}
    for chunk in dataset.chunks:
        frames, size = chunk["entry"]["frames"], sizes[chunk["entry"]["chunk_id"]]
        records = []
        for f, rows in zip(frames, track(frame_detections(dets, frames), activation), strict=True):
            for x1, y1, x2, y2, tid in rows:
                box = box_dict((x1, y1, x2, y2), size)
                if box is not None:
                    records.append({"image": f["image"], "track_id": int(tid), "bbox": box})
        out[chunk["entry"]["chunk_id"]] = records
    return out


def forecast_windows(dataset, dets, activation: float, sizes, model=None) -> list[dict]:
    """One prediction record per window: tracks in frame 10 with their forecast futures.

    The forecast is the straight line, or the transformer forecaster (cdc.forecast.tracked) on
    the window's tracks when a model is given.
    """
    tracked, sized = [], []
    for c, start in dataset.index:
        entry = dataset.chunks[c]["entry"]
        frames = entry["frames"][start : start + 10]
        tracked.append(track(frame_detections(dets, frames), activation))
        sized.append(sizes[entry["chunk_id"]])
    learned = None
    if model is not None:
        from cdc.forecast.tracked import forecast_tracks  # needs torch: --extra detect

        learned = forecast_tracks(tracked, model)
    records = []
    for i, (window, size) in enumerate(zip(tracked, sized, strict=True)):
        before = {int(r[4]): r[:4] for r in window[-2]}
        tracks = []
        for row in window[-1]:
            box = box_dict(row[:4], size)
            if box is None:
                continue
            tid = int(row[4])
            if learned is None:
                centers = last_step(row[:4], before.get(tid))
            else:
                centers = learned[i][tid]
            tracks.append({"track_id": tid, "frame10_bbox": box, "predicted_centers": centers})
        records.append({**dataset.window_metadata(i), "tracks": tracks})
    return records


def score_group(h, dataset, tracks, windows, sizes, lam: float = LAMBDA) -> dict:
    """Official detection, tracking and prediction scores of one group of chunks."""
    dte = h.detection_tracking_evaluate

    def frames(with_ids: bool):
        for chunk in dataset.chunks:
            cid = chunk["entry"]["chunk_id"]
            by_image = defaultdict(list)
            for r in tracks[cid]:
                by_image[r["image"]].append(r if with_ids else r["bbox"])
            yield (
                (chunk["boxes"][f["image"]], by_image[f["image"]], sizes[cid])
                for f in chunk["entry"]["frames"]
            )

    det = dte.evaluate_detection(f for seq in frames(False) for f in seq)
    ids = dte.evaluate_tracking(frames(True))
    pred = h.prediction_evaluate.evaluate_predictions(windows, dataset, lam)
    return {
        "S_D": det["score"],
        "ID_score": ids["score"],
        "S_P": pred["score"],
        "frame10_matches": pred["frame10_matches"],
        "ground_truth_fish": pred["ground_truth_fish"],
        "mean_valid_fde": pred["mean_valid_fde"],
    }


def run_threshold(h, groups, dets, activation, sizes, lam=LAMBDA, model=None):
    """Scores of every group at one threshold, with the tracks and windows behind them."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    scores, tracks, windows = {}, {}, []
    for name, ds in groups.items():
        t = track_chunks(ds, dets, activation, sizes)
        w = forecast_windows(ds, dets, activation, sizes, model)
        scores[name] = score_group(h, ds, t, w, sizes, lam)
        tracks.update(t)
        windows += w
    return scores, tracks, windows


def pick(rows: list[dict]) -> float:
    """Threshold with the best tune S_P; ties go to the lower threshold."""
    tune = sorted((r for r in rows if r["group"] == "tune"), key=lambda r: r["threshold"])
    return max(tune, key=lambda r: (r["S_P"], -r["threshold"]))["threshold"]


def write_submission(h, full, tracks, windows, out: Path) -> None:
    """The picked threshold's files in the organizers' layout, for their command-line scorers."""
    for chunk in full.chunks:
        cid = chunk["entry"]["chunk_id"]
        folder = out / "detection" / cid
        folder.mkdir(parents=True, exist_ok=True)
        by_image = defaultdict(list)
        for r in tracks[cid]:
            by_image[r["image"]].append(r["bbox"])
        for f in chunk["entry"]["frames"]:
            (folder / f"{stem(f)}.json").write_text(json.dumps(by_image[f["image"]]), "utf-8")
    (out / "tracking").mkdir(exist_ok=True)
    for cid, records in tracks.items():
        (out / "tracking" / f"{cid}.json").write_text(json.dumps(records), "utf-8")
    submission = h.prediction_format.standardize_predictions(windows, full)
    (out / "predictions.json").write_text(json.dumps(submission), "utf-8")


def rescore_files(h, full, out: Path, lam: float = LAMBDA) -> dict:
    """Scores of the written files over every chunk of full, read back by the organizers' code."""
    dte = h.detection_tracking_evaluate
    det = dte.evaluate_directory("detection", out / "detection", full, dte._image_size)
    ids = dte.evaluate_directory("tracking", out / "tracking", full, dte._image_size)
    data = json.loads((out / "predictions.json").read_text(encoding="utf-8"))
    pred = h.prediction_evaluate.evaluate_predictions(data, full, lam)
    return {"S_D": det["score"], "ID_score": ids["score"], "S_P": pred["score"]}


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--run", required=True, help="run id without its _<set> suffix")
    ap.add_argument("--head", default="nms")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--runs-root", default="runs/detect")
    ap.add_argument("--package", default=PACKAGE, help="competition package with validate")
    ap.add_argument("--helper", default=HELPER, help="organizers' fish-tracking-coco-tools")
    ap.add_argument("--out", default="runs/pipeline")
    ap.add_argument("--thresholds", type=float, nargs="+", default=list(THRESHOLDS))
    ap.add_argument("--lambda-pixels", type=float, default=LAMBDA)
    ap.add_argument(
        "--forecaster",
        nargs="+",
        help="transformer forecaster checkpoint(s), averaged, instead of the straight line",
    )
    args = ap.parse_args(argv)
    model = None
    if args.forecaster:
        from cdc.forecast.tracked import load_ensemble  # needs torch: --extra detect

        model = load_ensemble(args.forecaster)

    h = helper(args.helper)
    root = Path(args.runs_root)
    files = [preds_path(root, args.run, s, args.head, args.imgsz) for s in SETS]
    dets = load_detections(files)
    full = load_dataset(h, args.package)
    groups = {name: subset(full, ids) for name, ids in GROUPS.items()}
    sizes = {c["entry"]["chunk_id"]: image_size(full, c) for c in full.chunks}

    rows, kept = [], {}
    for t in args.thresholds:
        scores, tracks, windows = run_threshold(
            h, groups, dets, t, sizes, args.lambda_pixels, model
        )
        kept[t] = (tracks, windows)
        for name, s in scores.items():
            rows.append({"threshold": t, "group": name, **s})
            print(
                f"threshold {t:.2f} {name:7}: S_D {s['S_D']:.4f}  ID {s['ID_score']:.4f}  "
                f"S_P {s['S_P']:.4f}  matched {s['frame10_matches']}/{s['ground_truth_fish']}",
                flush=True,
            )
    best = pick(rows)
    out = Path(args.out) / args.run
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    write_submission(h, full, *kept[best], out)
    both = run_threshold(h, {"all": full}, dets, best, sizes, args.lambda_pixels, model)
    both = both[0]["all"]
    files = rescore_files(h, full, out, args.lambda_pixels)
    summary = {
        "run": args.run,
        "head": args.head,
        "imgsz": args.imgsz,
        "threshold": best,
        "lambda_pixels": args.lambda_pixels,
        "forecaster": [str(p) for p in args.forecaster or []] or "straight line",
        "scores": {r["group"]: r for r in rows if r["threshold"] == best},
        "all_8_chunks": {k: both[k] for k in ("S_D", "ID_score", "S_P")},
        "rescored_from_files": files,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", "utf-8")
    for name in GROUPS:
        s = summary["scores"][name]
        print(
            f"picked {best:.2f} on tune S_P; {name}: S_D {s['S_D']:.4f} ID {s['ID_score']:.4f} "
            f"S_P {s['S_P']:.4f}"
        )
    print(f"all 8 chunks {summary['all_8_chunks']}; rescored from the files {files}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
