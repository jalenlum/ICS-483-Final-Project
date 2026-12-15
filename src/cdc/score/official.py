"""The competition's official detection score: F1 averaged over eight IoU thresholds.

From the organizers' Document 04, section 3:

- At each threshold tau in {0.50, 0.55, ..., 0.85}, predicted and ground-truth boxes are
  matched one to one, a pair being valid when IoU >= tau. The matching first maximizes the
  number of matches, then the sum of their IoU values.
- TP, FP and FN are summed over all test frames, then F1(tau) = 2TP / (2TP + FP + FN).
- The score is S_D = mean of F1(tau) over the eight thresholds.

Submissions carry no confidence scores, so the boxes handed in are the ones above a cutoff
chosen by us. sweep() finds the cutoff with the best S_D. Picking it on the split being scored
is optimistic: choose it on a tuning split, then report S_D at that fixed cutoff elsewhere.

    python -m cdc.score.official score --gt data/coco/comp/validate.json --preds preds.json
    python -m cdc.score.official score --gt ... --preds ... --conf 0.3
    python -m cdc.score.official rescore --runs-root runs/detect
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

THRESHOLDS = tuple(round(0.50 + 0.05 * i, 2) for i in range(8))  # 0.50 ... 0.85
SWEEP_STEP = 0.01
OFFICIAL_CSV = "official.csv"
COLUMNS = (
    "run_id",
    "head",
    "dataset_eval",
    "imgsz",
    "conf",
    "S_D",
    "F1_50",
    "F1_75",
    "F1_85",
    "precision_50",
    "recall_50",
    "boxes",
    "gt_boxes",
    "preds_file",
)


class OfficialError(ValueError):
    """Raised when inputs cannot be scored."""


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every xywh box in a against every xywh box in b."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0])
    ih = np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match_count(ious: np.ndarray, tau: float) -> int:
    """Matches at one threshold: most pairs with IoU >= tau, ties broken by the largest IoU sum.

    Each valid pair weighs big + IoU, with big larger than any possible IoU sum, so a maximum
    weight assignment first maximizes the number of valid pairs, then their IoU sum.
    """
    valid = ious >= tau
    if not valid.any():
        return 0
    rows, cols = np.flatnonzero(valid.any(1)), np.flatnonzero(valid.any(0))
    sub, ok = ious[np.ix_(rows, cols)], valid[np.ix_(rows, cols)]
    big = min(sub.shape) + 1.0
    r, c = linear_sum_assignment(np.where(ok, big + sub, 0.0), maximize=True)
    return int(ok[r, c].sum())


@dataclass
class Frame:
    """One image: predicted boxes sorted by descending score, with their IoU to ground truth."""

    scores: np.ndarray
    ious: np.ndarray  # predictions x ground truth
    n_gt: int


def prepare(gt: dict, results: list[dict]) -> list[Frame]:
    """Group boxes by image and compute IoUs once. Predictions without a score count as 1.0."""
    known = {im["id"] for im in gt["images"]}
    gt_boxes: dict[int, list] = defaultdict(list)
    for a in gt["annotations"]:
        gt_boxes[a["image_id"]].append(a["bbox"])
    preds: dict[int, list[dict]] = defaultdict(list)
    for r in results:
        if r["image_id"] not in known:
            raise OfficialError(f"image_id {r['image_id']} is not in the ground truth")
        preds[r["image_id"]].append(r)
    frames = []
    for iid in sorted(known):
        ps = sorted(preds.get(iid, []), key=lambda r: -r.get("score", 1.0))
        p = np.asarray([r["bbox"] for r in ps], dtype=float).reshape(-1, 4)
        g = np.asarray(gt_boxes.get(iid, []), dtype=float).reshape(-1, 4)
        scores = np.asarray([r.get("score", 1.0) for r in ps], dtype=float)
        frames.append(Frame(scores, iou_matrix(p, g), len(g)))
    return frames


def f1(tp: int, fp: int, fn: int) -> float:
    """F1 = 2TP / (2TP + FP + FN); 1.0 when there is nothing to find and nothing predicted."""
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 1.0


def score_frames(frames: list[Frame], conf: float = 0.0) -> dict:
    """S_D and its parts, keeping predictions with score >= conf."""
    tp = dict.fromkeys(THRESHOLDS, 0)
    n_pred = n_gt = 0
    for fr in frames:
        keep = int(np.count_nonzero(fr.scores >= conf))
        ious = fr.ious[:keep]
        n_pred += keep
        n_gt += fr.n_gt
        for tau in THRESHOLDS:
            tp[tau] += match_count(ious, tau)
    f1s = {tau: f1(tp[tau], n_pred - tp[tau], n_gt - tp[tau]) for tau in THRESHOLDS}
    t50 = tp[0.5]
    return {
        "conf": conf,
        "S_D": float(np.mean(list(f1s.values()))),
        "F1": f1s,
        "TP": tp,
        "precision_50": t50 / n_pred if n_pred else None,
        "recall_50": t50 / n_gt if n_gt else None,
        "boxes": n_pred,
        "gt_boxes": n_gt,
    }


def score(gt: dict, results: list[dict], conf: float = 0.0) -> dict:
    """Official score of predictions at a fixed confidence cutoff."""
    return score_frames(prepare(gt, results), conf)


def _sweep_tp(fr: Frame, tau: float, kept: np.ndarray) -> np.ndarray:
    """Matches at one threshold for each prefix length in kept, solving each distinct case once.

    Rows without any IoU >= tau never match, so the match count only depends on how many of the
    rows that can match fall inside the prefix. There are few such rows, so this solves at most
    a handful of assignments per frame instead of one per cutoff.
    """
    rows = np.flatnonzero((fr.ious >= tau).any(1))
    if len(rows) == 0:
        return np.zeros(len(kept), dtype=int)
    counts = np.array([match_count(fr.ious[rows[:j]], tau) for j in range(len(rows) + 1)])
    return counts[np.searchsorted(rows, kept, side="left")]


@dataclass
class Curve:
    """Pooled counts at every cutoff of a grid: tp has one row per IoU threshold."""

    grid: np.ndarray
    tp: np.ndarray  # (thresholds, cutoffs)
    n_pred: np.ndarray  # (cutoffs,)
    n_gt: int

    def __add__(self, other: Curve) -> Curve:
        """Pool counts. One-cutoff curves from at() pool whatever cutoff each was taken at."""
        if not np.array_equal(self.grid, other.grid, equal_nan=True):
            raise OfficialError("curves use different cutoff grids")
        return Curve(
            self.grid, self.tp + other.tp, self.n_pred + other.n_pred, self.n_gt + other.n_gt
        )

    def s_d(self) -> np.ndarray:
        """S_D at every cutoff."""
        fp, fn = self.n_pred - self.tp, self.n_gt - self.tp
        denom = 2 * self.tp + fp + fn
        f1s = np.where(denom > 0, 2 * self.tp / np.maximum(denom, 1), 1.0)
        return f1s.mean(axis=0)

    def at(self, conf: float) -> Curve:
        """The counts at one cutoff of the grid, as a one-column curve that pools with others."""
        i = int(np.argmin(np.abs(self.grid - conf)))
        return Curve(np.array([np.nan]), self.tp[:, i : i + 1], self.n_pred[i : i + 1], self.n_gt)


def grid_of(step: float = SWEEP_STEP, top: float = 1.0) -> np.ndarray:
    """Cutoffs 0, step, 2 step, ... up to top."""
    return np.round(np.arange(0.0, top + step, step), 6)


def curve(gt: dict, results: list[dict], grid: np.ndarray) -> Curve:
    """Pooled TP per IoU threshold and boxes kept, at every cutoff of the grid."""
    frames = prepare(gt, results)
    tp = np.zeros((len(THRESHOLDS), len(grid)), dtype=int)
    n_pred = np.zeros(len(grid), dtype=int)
    n_gt = 0
    for fr in frames:
        kept = np.searchsorted(-fr.scores, -grid, side="right")  # boxes with score >= cutoff
        n_pred += kept
        n_gt += fr.n_gt
        for t, tau in enumerate(THRESHOLDS):
            tp[t] += _sweep_tp(fr, tau, kept)
    return Curve(grid, tp, n_pred, n_gt)


def sweep(gt: dict, results: list[dict], step: float = SWEEP_STEP) -> dict:
    """Official score at the cutoff (on a grid of step) that maximizes S_D; ties keep the lower."""
    frames = prepare(gt, results)
    top = max((float(fr.scores.max()) for fr in frames if len(fr.scores)), default=0.0)
    c = curve(gt, results, grid_of(step, top))
    best = int(np.argmax(c.s_d()))
    return score_frames(frames, float(c.grid[best]))


def _load(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _row(result: dict, meta: dict, preds: Path) -> dict:
    f1s = result["F1"]
    return {
        "run_id": meta.get("run_id"),
        "head": meta.get("head"),
        "dataset_eval": meta.get("dataset_eval"),
        "imgsz": meta.get("imgsz"),
        "conf": round(result["conf"], 4),
        "S_D": round(result["S_D"], 4),
        "F1_50": round(f1s[0.5], 4),
        "F1_75": round(f1s[0.75], 4),
        "F1_85": round(f1s[0.85], 4),
        "precision_50": None
        if result["precision_50"] is None
        else round(result["precision_50"], 4),
        "recall_50": None if result["recall_50"] is None else round(result["recall_50"], 4),
        "boxes": result["boxes"],
        "gt_boxes": result["gt_boxes"],
        "preds_file": str(preds),
    }


def write_rows(path: str | Path, rows: list[dict]) -> Path:
    """Write the rows to a CSV, replacing the file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row[k]) for k in COLUMNS})
    return path


def rescore(
    runs_root: str | Path,
    datasets: str | Path,
    step: float = SWEEP_STEP,
    splits: list[str] | None = None,
) -> list[dict]:
    """Sweep every saved predictions file under runs_root, finding its ground truth by name.

    Each preds_*.json needs a .meta.json next to it naming its dataset_eval.
    """
    from cdc.data.registry import get_dataset  # pylint: disable=import-outside-toplevel

    rows, cache = [], {}
    for preds in sorted(Path(runs_root).glob("*/preds_*.json")):
        meta_path = Path(f"{preds}.meta.json")
        if not meta_path.is_file():
            print(f"skipping {preds}: no {meta_path.name}")
            continue
        meta = _load(meta_path)
        split = meta.get("dataset_eval")
        if splits is not None and split not in splits:
            continue
        if split not in cache:
            cache[split] = _load(get_dataset(split, datasets).gt)
        best = sweep(cache[split], _load(preds), step)
        row = _row(best, meta, preds)
        print(
            f"{row['run_id']} {row['head']} {split} @{row['imgsz']}: "
            f"S_D={row['S_D']:.4f} conf={row['conf']} F1@.5={row['F1_50']:.4f}"
        )
        rows.append(row)
    return rows


def best_official(gt, results: list[dict], image_ids=None) -> dict:
    """S_D at the cutoff that maximizes it, as cdc.score.detection.evaluate expects.

    gt is a pycocotools COCO object or its dataset dict; image_ids limits the frames scored.
    """
    data = getattr(gt, "dataset", gt)
    if image_ids is not None:
        keep = set(image_ids)
        data = {
            **data,
            "images": [im for im in data["images"] if im["id"] in keep],
            "annotations": [a for a in data["annotations"] if a["image_id"] in keep],
        }
        results = [r for r in results if r["image_id"] in keep]
    best = sweep(data, results)
    return {"S_D": best["S_D"], "conf": best["conf"], "F1": best["F1"]}


def _print(result: dict) -> None:
    print(f"S_D = {result['S_D']:.4f}   (cutoff {result['conf']:.3f}, {result['boxes']} boxes)")
    for tau, v in result["F1"].items():
        print(f"  F1@{tau:.2f} = {v:.4f}   TP={result['TP'][tau]}")


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Official detection score (mean F1 over IoU)")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score", help="score one predictions file")
    s.add_argument("--gt", required=True, help="COCO ground truth JSON")
    s.add_argument("--preds", required=True, help="COCO results JSON")
    s.add_argument("--conf", type=float, help="fixed cutoff (default: sweep for the best)")
    s.add_argument("--step", type=float, default=SWEEP_STEP)
    r = sub.add_parser("rescore", help="sweep every saved preds_*.json under the runs folder")
    r.add_argument("--runs-root", default="runs/detect")
    r.add_argument("--datasets", default="configs/datasets.yaml")
    r.add_argument("--out", help=f"CSV to write (default: <runs-root>/{OFFICIAL_CSV})")
    r.add_argument("--step", type=float, default=SWEEP_STEP)
    r.add_argument("--splits", nargs="+", help="only these dataset_eval names (default: all)")
    args = parser.parse_args()
    if args.command == "score":
        gt, results = _load(args.gt), _load(args.preds)
        if args.conf is None:
            _print(sweep(gt, results, args.step))
        else:
            _print(score(gt, results, args.conf))
    else:
        rows = rescore(args.runs_root, args.datasets, args.step, args.splits)
        out = write_rows(args.out or Path(args.runs_root) / OFFICIAL_CSV, rows)
        print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
