"""Merge the saved predictions of several runs (for example seeds of one recipe) into one file.

Two ways to merge the boxes of one image:

- ``wbf``, weighted box fusion: boxes from all members are clustered by IoU, highest score first,
  and each cluster becomes one box whose corners are the score-weighted mean of its members. Its
  score is the mean member score times the share of members that found it, so a box only one of
  three seeds found is down-weighted.
- ``nms``: all members' boxes are pooled and ordinary non-maximum suppression keeps the best.

The output is a preds_*.json with a .meta.json naming a new run id, so cdc.score.kfold scores it
like any other run.

    python -m cdc.detect.ensemble --name y26x_kf_i960_ens3 --method wbf \
        --members runs/detect/y26x_kf_i960 runs/detect/y26x_kf_i960_s1 runs/detect/y26x_kf_i960_s2
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SETS = ("fold0", "fold1", "fold2", "heldout")


def _xyxy(boxes: np.ndarray) -> np.ndarray:
    """COCO x, y, w, h rows to x1, y1, x2, y2."""
    out = boxes.copy()
    out[:, 2:] += out[:, :2]
    return out


def _iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one x1, y1, x2, y2 box against rows of boxes in the same form."""
    iw = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    ih = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = iw * ih
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area + areas - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def wbf(
    members: list[tuple[np.ndarray, np.ndarray]], n_members: int, iou_thr: float = 0.55
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted box fusion of one image's boxes (x, y, w, h) and scores from each member.

    A member's box joins the first fused box it overlaps by at least iou_thr, so each member adds
    at most its own boxes to a cluster but may add more than one; the score uses the cluster size
    capped at n_members, as the reference implementation does.
    """
    boxes = [b for b, _ in members if len(b)]
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0)
    allb = _xyxy(np.concatenate(boxes).astype(float))
    alls = np.concatenate([s for b, s in members if len(b)]).astype(float)
    order = np.argsort(-alls, kind="stable")
    fused: list[np.ndarray] = []  # weighted corner sums
    weights: list[float] = []  # score sums
    counts: list[int] = []
    current = np.zeros((0, 4))  # fused boxes so far, for matching
    for i in order:
        b, s = allb[i], alls[i]
        j = -1
        if len(current):
            ious = _iou_one(b, current)
            k = int(np.argmax(ious))
            if ious[k] >= iou_thr:
                j = k
        if j < 0:
            fused.append(b * s)
            weights.append(s)
            counts.append(1)
            current = np.vstack([current, b])
        else:
            fused[j] = fused[j] + b * s
            weights[j] += s
            counts[j] += 1
            current[j] = fused[j] / weights[j]
    if not fused:
        return np.zeros((0, 4)), np.zeros(0)
    w = np.array(weights)
    n = np.array(counts)
    scores = w / n * np.minimum(n, n_members) / n_members
    out = current.copy()
    out[:, 2:] -= out[:, :2]
    return out, scores


def nms(
    members: list[tuple[np.ndarray, np.ndarray]], iou_thr: float = 0.6
) -> tuple[np.ndarray, np.ndarray]:
    """Pool every member's boxes (x, y, w, h) and keep the best of each overlapping group."""
    boxes = [b for b, _ in members if len(b)]
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0)
    xywh = np.concatenate(boxes).astype(float)
    scores = np.concatenate([s for b, s in members if len(b)]).astype(float)
    allb = _xyxy(xywh)
    order = list(np.argsort(-scores, kind="stable"))
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        if order:
            ious = _iou_one(allb[i], allb[order])
            order = [o for o, v in zip(order, ious, strict=True) if v < iou_thr]
    return xywh[keep], scores[keep]


def merge(results: list[list[dict]], method: str, iou_thr: float) -> list[dict]:
    """Merge several COCO results lists for the same images into one."""
    per_image: dict[int, list[list[dict]]] = defaultdict(lambda: [[] for _ in results])
    for m, res in enumerate(results):
        for r in res:
            per_image[r["image_id"]][m].append(r)
    out = []
    for iid in sorted(per_image):
        cats = {r["category_id"] for rs in per_image[iid] for r in rs}
        for cat in sorted(cats):
            members = []
            for rs in per_image[iid]:
                rs = [r for r in rs if r["category_id"] == cat]
                b = np.array([r["bbox"] for r in rs], dtype=float).reshape(-1, 4)
                s = np.array([r["score"] for r in rs], dtype=float)
                members.append((b, s))
            if method == "wbf":
                boxes, scores = wbf(members, len(results), iou_thr)
            else:
                boxes, scores = nms(members, iou_thr)
            for b, s in zip(boxes, scores, strict=True):
                if b[2] > 0 and b[3] > 0:
                    out.append(
                        {
                            "image_id": iid,
                            "category_id": cat,
                            "bbox": [round(float(v), 3) for v in b],
                            "score": round(float(s), 5),
                        }
                    )
    return out


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def ensemble_runs(
    members: list[str],
    name: str,
    out_root: Path,
    method: str,
    iou_thr: float,
    sets: tuple[str, ...] = SETS,
) -> list[Path]:
    """Merge every preds file the members share, per set, into <out_root>/<name>_<set>/."""
    written = []
    for s in sets:
        dirs = [Path(f"{m}_{s}") for m in members]
        names = [
            {p.name for p in d.glob("preds_*.json") if not p.name.endswith(".meta.json")}
            for d in dirs
        ]
        shared = set.intersection(*names)
        for fname in sorted(shared):
            results = [_load(d / fname) for d in dirs]
            merged = merge(results, method, iou_thr)
            run_id = f"{name}_{s}"
            out_dir = out_root / run_id
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / fname
            out.write_text(json.dumps(merged), encoding="utf-8")
            meta = _load(Path(f"{dirs[0] / fname}.meta.json"))
            meta.update(
                run_id=run_id,
                ensemble={"method": method, "iou_thr": iou_thr, "members": [str(d) for d in dirs]},
            )
            Path(f"{out}.meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
            written.append(out)
            print(f"{out}: {len(merged)} boxes from {[len(r) for r in results]}", flush=True)
    return written


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--members", nargs="+", required=True, help="run paths without _<set>")
    parser.add_argument("--name", required=True, help="run id prefix for the merged run")
    parser.add_argument("--method", choices=("wbf", "nms"), default="wbf")
    parser.add_argument("--iou", type=float, help="default: 0.55 for wbf, 0.6 for nms")
    parser.add_argument("--out-root", default="runs/detect")
    args = parser.parse_args()
    iou = args.iou if args.iou is not None else (0.55 if args.method == "wbf" else 0.6)
    ensemble_runs(args.members, args.name, Path(args.out_root), args.method, iou)


if __name__ == "__main__":
    main()
