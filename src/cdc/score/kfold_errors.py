"""Where a detector loses official score on the k-fold sets: by fish size, by chunk, by kind.

Each set is scored at its nested cutoff (as cdc.score.kfold chooses it). The tune rows pool
the three folds, each at its own cutoff, and the held-out rows score the held-out set.

Errors are attributed with one one-to-one matching at IoU 0.5 (most pairs, then the largest
IoU sum, as the official matching does at 0.5). A matched pair with IoU below a threshold
counts as a miss and a false box at that threshold, so a true box contributes
FN = (share of the eight thresholds above its IoU, or 1 when unmatched), and a predicted box
FP the same way. The official score rematches at every threshold, so these counts can differ
from it slightly; the per-chunk S_D column is the exact official score.

For each size bucket (square root of the box area, in pixels) the report gives:

- error_share: the bucket's share of all FN + FP, averaged over the thresholds.
- S_D_if_perfect: S_D if every true box of that size were found tightly and every false box of
  that size removed, the most that work on that size alone can add.
- why true boxes were missed: a box over IoU 0.5 existed but under the cutoff, a box overlapped
  it only loosely (IoU 0.1 to 0.5), it lost its box to a neighbour, or nothing was near it.
- what false boxes were: a duplicate of a found fish, a loose box on a fish, or background.

    python -m cdc.score.kfold_errors --runs y26x_kf_i960 y26x_kf_i960_ens3wbf --head nms --imgsz 960
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from cdc.score.kfold import FOLDS, HELD, SETS, nested, preds_path
from cdc.score.official import THRESHOLDS, curve, grid_of, iou_matrix, match_count

EDGES = (0.0, 16.0, 32.0, 64.0, 128.0, np.inf)
BUCKETS = ("<16", "16-32", "32-64", "64-128", ">=128")
TAUS = np.array(THRESHOLDS)


def bucket(boxes: np.ndarray) -> np.ndarray:
    """Size bucket index of (N, 4) xywh boxes by the square root of their area."""
    side = np.sqrt(np.clip(boxes[:, 2] * boxes[:, 3], 0, None))
    return np.searchsorted(EDGES, side, side="right") - 1


def assign(ious: np.ndarray, tau: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one pairs with IoU >= tau: the most pairs, then the largest IoU sum."""
    ok = ious >= tau
    if not ok.any():
        return np.zeros(0, int), np.zeros(0, int)
    big = min(ious.shape) + 1.0
    r, c = linear_sum_assignment(np.where(ok, big + ious, 0.0), maximize=True)
    keep = ok[r, c]
    return r[keep], c[keep]


class Tally:
    """Error counts per size bucket, and exact official counts per chunk."""

    def __init__(self) -> None:
        nb = len(BUCKETS)
        self.n_gt = np.zeros(nb)
        self.n_pred = np.zeros(nb)
        self.fn = np.zeros((len(TAUS), nb))  # per threshold, by true box size
        self.fp = np.zeros((len(TAUS), nb))  # per threshold, by predicted box size
        self.iou_sum = np.zeros(nb)
        self.matched = np.zeros(nb)
        self.miss = defaultdict(lambda: np.zeros(nb))
        self.false = defaultdict(lambda: np.zeros(nb))
        self.chunk = defaultdict(lambda: {"tp": np.zeros(len(TAUS)), "n_pred": 0, "n_gt": 0})

    def add_image(self, chunk: str, gt: np.ndarray, pred: np.ndarray, below: np.ndarray) -> None:
        """One image: true boxes, kept boxes, and boxes under the cutoff (all xywh)."""
        gb, pb = bucket(gt), bucket(pred)
        np.add.at(self.n_gt, gb, 1)
        np.add.at(self.n_pred, pb, 1)
        ious = iou_matrix(pred, gt)
        c = self.chunk[chunk]
        c["n_pred"] += len(pred)
        c["n_gt"] += len(gt)
        c["tp"] += [match_count(ious, t) for t in TAUS]
        r, g = assign(ious)
        pair = ious[r, g]
        hit = pair[None, :] >= TAUS[:, None]  # (thresholds, pairs)
        for k in range(len(TAUS)):
            np.add.at(self.fn[k], gb[g[~hit[k]]], 1)
            np.add.at(self.fp[k], pb[r[~hit[k]]], 1)
        np.add.at(self.iou_sum, gb[g], pair)
        np.add.at(self.matched, gb[g], 1)
        lost_g = np.setdiff1d(np.arange(len(gt)), g)
        lost_p = np.setdiff1d(np.arange(len(pred)), r)
        for k in range(len(TAUS)):
            np.add.at(self.fn[k], gb[lost_g], 1)
            np.add.at(self.fp[k], pb[lost_p], 1)
        under = iou_matrix(below, gt).max(0) if len(below) else np.zeros(len(gt))
        near = ious.max(0) if len(pred) else np.zeros(len(gt))
        for j in lost_g:
            if near[j] >= 0.5:
                kind = "taken_by_neighbour"
            elif under[j] >= 0.5:
                kind = "under_cutoff"
            elif near[j] >= 0.1:
                kind = "loose_box"
            else:
                kind = "nothing_near"
            self.miss[kind][gb[j]] += 1
        best_g = ious.max(1) if len(gt) else np.zeros(len(pred))
        for i in lost_p:
            if best_g[i] >= 0.5:
                kind = "duplicate"
            elif best_g[i] >= 0.1:
                kind = "loose_box"
            else:
                kind = "background"
            self.false[kind][pb[i]] += 1

    def s_d(self, fixed: int | None = None) -> float:
        """Attributed S_D, or S_D with every error of one bucket removed."""
        fn, fp = self.fn.sum(1), self.fp.sum(1)
        if fixed is not None:
            fn = fn - self.fn[:, fixed]
            fp = fp - self.fp[:, fixed]
        tp = self.n_gt.sum() - fn
        return float(np.mean(2 * tp / (2 * tp + fp + fn)))

    def size_rows(self) -> list[dict]:
        """One row per size bucket."""
        errors = self.fn.mean(0) + self.fp.mean(0)
        total = errors.sum()
        rows = []
        for b, name in enumerate(BUCKETS):
            row = {
                "size_px": name,
                "true_boxes": int(self.n_gt[b]),
                "true_share": self.n_gt[b] / max(self.n_gt.sum(), 1),
                "error_share": errors[b] / total if total else 0.0,
                "S_D_if_perfect": self.s_d(fixed=b),
                "recall_50": self.matched[b] / self.n_gt[b] if self.n_gt[b] else np.nan,
                "mean_iou_found": self.iou_sum[b] / self.matched[b] if self.matched[b] else np.nan,
                "fn_mean": self.fn[:, b].mean(),
                "fp_mean": self.fp[:, b].mean(),
            }
            for kind in ("under_cutoff", "loose_box", "taken_by_neighbour", "nothing_near"):
                row[f"miss_{kind}"] = int(self.miss[kind][b])
            for kind in ("duplicate", "loose_box", "background"):
                row[f"false_{kind}"] = int(self.false[kind][b])
            rows.append(row)
        return rows

    def chunk_rows(self) -> list[dict]:
        """Exact official score per chunk."""
        rows = []
        for chunk, c in sorted(self.chunk.items()):
            tp, n_pred, n_gt = c["tp"], c["n_pred"], c["n_gt"]
            f1 = 2 * tp / np.maximum(2 * tp + (n_pred - tp) + (n_gt - tp), 1)
            rows.append(
                {
                    "chunk": chunk,
                    "true_boxes": n_gt,
                    "boxes": n_pred,
                    "S_D": float(f1.mean()),
                    "F1_50": float(f1[0]),
                    "F1_85": float(f1[-1]),
                    "recall_50": tp[0] / n_gt if n_gt else np.nan,
                    "precision_50": tp[0] / n_pred if n_pred else np.nan,
                }
            )
        return rows


def tally_set(gt: dict, preds: list[dict], conf: float, tally: Tally) -> None:
    """Add one set's images at a cutoff to the tally."""
    chunk = {im["id"]: str(im.get("chunk_id", "?")) for im in gt["images"]}
    true: dict[int, list] = defaultdict(list)
    for a in gt["annotations"]:
        true[a["image_id"]].append(a["bbox"])
    kept: dict[int, list] = defaultdict(list)
    below: dict[int, list] = defaultdict(list)
    for p in preds:
        (kept if p["score"] >= conf else below)[p["image_id"]].append(p["bbox"])
    for iid in sorted(chunk):
        boxes = [np.asarray(d.get(iid, []), float).reshape(-1, 4) for d in (true, kept, below)]
        tally.add_image(chunk[iid], *boxes)


def frame_sizes(gt: dict) -> dict[str, int]:
    """How many images of each width x height."""
    out: dict[str, int] = defaultdict(int)
    for im in gt["images"]:
        out[f"{im['width']}x{im['height']}"] += 1
    return dict(out)


def analyse(gts: dict, preds: dict, step: float = 0.01) -> dict:
    """Tune and held-out tallies at the nested cutoffs."""
    grid = grid_of(step)
    cut = nested({s: curve(gts[s], preds[s], grid) for s in SETS})
    tune, held = Tally(), Tally()
    for f in FOLDS:
        tally_set(gts[f], preds[f], cut[f"{f}_conf"], tune)
    tally_set(gts[HELD], preds[HELD], cut[f"{HELD}_conf"], held)
    return {"cutoffs": {s: cut[f"{s}_conf"] for s in SETS}, "tune": tune, "heldout": held}


def _fmt(v):
    return round(v, 4) if isinstance(v, float) else v


def write(path: Path, rows: list[dict]) -> None:
    """CSV of rows with floats rounded."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({k: _fmt(v) for k, v in r.items()} for r in rows)


def main() -> None:
    """Command line entry point."""
    from cdc.data.registry import get_dataset  # pylint: disable=import-outside-toplevel

    ap = argparse.ArgumentParser(description="Where a detector loses official score, nested")
    ap.add_argument("--runs", nargs="+", required=True, help="run names without the _<set> suffix")
    ap.add_argument("--head", default="nms")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--runs-root", default="runs/detect")
    ap.add_argument("--datasets", default="configs/datasets.yaml")
    ap.add_argument("--out", default="runs/detect/kfold_errors")
    args = ap.parse_args()
    root, out = Path(args.runs_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gts = {
        s: json.loads(Path(get_dataset(f"kfold-{s}", args.datasets).gt).read_text()) for s in SETS
    }
    for s in SETS:
        print(f"{s} frame sizes: {frame_sizes(gts[s])}")
    sizes, chunks = [], []
    for run in args.runs:
        preds = {
            s: json.loads(preds_path(root, run, s, args.head, args.imgsz).read_text()) for s in SETS
        }
        res = analyse(gts, preds)
        print(f"\n{run} {args.head}@{args.imgsz} cutoffs {res['cutoffs']}")
        for scope in ("tune", "heldout"):
            t = res[scope]
            print(f"  {scope}: attributed S_D {t.s_d():.4f}")
            for r in t.size_rows():
                sizes.append({"run": run, "scope": scope, **r})
                print(
                    f"    {r['size_px']:>7} px: {r['true_share']:6.1%} of fish, "
                    f"{r['error_share']:6.1%} of errors, S_D if perfect {r['S_D_if_perfect']:.4f}, "
                    f"recall@0.5 {r['recall_50']:.3f}, mean IoU {r['mean_iou_found']:.3f}"
                )
            for r in t.chunk_rows():
                chunks.append({"run": run, "scope": scope, **r})
                print(
                    f"    chunk {r['chunk']}: S_D {r['S_D']:.4f} F1@0.5 {r['F1_50']:.3f} "
                    f"F1@0.85 {r['F1_85']:.3f} recall {r['recall_50']:.3f} "
                    f"precision {r['precision_50']:.3f}"
                )
    write(out / "by_size.csv", sizes)
    write(out / "by_chunk.csv", chunks)
    print(f"\nwrote {out / 'by_size.csv'} and {out / 'by_chunk.csv'}")


if __name__ == "__main__":
    main()
