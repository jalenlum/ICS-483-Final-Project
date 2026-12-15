"""Official score of a detector on the k-fold sets, with the cutoff chosen on other folds only.

Each fold's cutoff is the one with the best mean S_D over the other two folds, and the held-out
set's cutoff the best mean over all three, so no set picks its own cutoff. The tune score pools
the counts of the three folds at their cutoffs.

Run folders are found by their predictions: every preds_*.json whose .meta.json names a
kfold-<set> split. A run is one group of four run ids ending in _fold0, _fold1, _fold2 and
_heldout, per head and image size.

    python -m cdc.score.kfold --runs-root runs/detect --datasets configs/datasets.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cdc.score.official import SWEEP_STEP, Curve, curve, grid_of

FOLDS = ("fold0", "fold1", "fold2")
HELD = "heldout"
SETS = (*FOLDS, HELD)
COLUMNS = (
    "run",
    "head",
    "imgsz",
    "tune_S_D",
    "heldout_S_D",
    "fold0_S_D",
    "fold1_S_D",
    "fold2_S_D",
    "fold0_conf",
    "fold1_conf",
    "fold2_conf",
    "heldout_conf",
    "tune_S_D_own_cutoffs",
)


def _load(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def best_cutoff(curves: list[Curve]) -> float:
    """Cutoff with the best mean S_D over the curves; ties keep the lower."""
    mean = np.mean([c.s_d() for c in curves], axis=0)
    return float(curves[0].grid[int(np.argmax(mean))])


def nested(curves: dict[str, Curve]) -> dict:
    """Scores with each set's cutoff chosen on other folds only."""
    cut = {f: best_cutoff([curves[g] for g in FOLDS if g != f]) for f in FOLDS}
    cut[HELD] = best_cutoff([curves[f] for f in FOLDS])
    at = {s: curves[s].at(cut[s]) for s in SETS}
    tune = at["fold0"] + at["fold1"] + at["fold2"]
    own = [curves[f].at(best_cutoff([curves[f]])) for f in FOLDS]
    return {
        "tune_S_D": float(tune.s_d()[0]),
        "heldout_S_D": float(at[HELD].s_d()[0]),
        **{f"{f}_S_D": float(at[f].s_d()[0]) for f in FOLDS},
        **{f"{s}_conf": cut[s] for s in SETS},
        "tune_S_D_own_cutoffs": float((own[0] + own[1] + own[2]).s_d()[0]),
    }


def find_runs(runs_root: Path) -> dict[tuple, dict[str, Path]]:
    """Predictions per (run, head, imgsz) and set, from the kfold-<set> meta files."""
    groups: dict[tuple, dict[str, Path]] = defaultdict(dict)
    for preds in sorted(Path(runs_root).glob("*/preds_*.json")):
        meta_path = Path(f"{preds}.meta.json")
        if not meta_path.is_file():
            continue
        meta = _load(meta_path)
        split, run_id = meta.get("dataset_eval") or "", meta.get("run_id") or ""
        name = split.removeprefix("kfold-")
        if not split.startswith("kfold-") or not run_id.endswith(f"_{name}"):
            continue
        key = (run_id.removesuffix(f"_{name}"), meta.get("head"), meta.get("imgsz"))
        groups[key][name] = preds
    return groups


def report(runs_root: Path, datasets: Path, step: float = SWEEP_STEP) -> list[dict]:
    """One row per complete run group."""
    from cdc.data.registry import get_dataset  # pylint: disable=import-outside-toplevel

    grid = grid_of(step)
    gts = {s: _load(get_dataset(f"kfold-{s}", datasets).gt) for s in SETS}
    rows = []
    for (run, head, imgsz), files in sorted(find_runs(runs_root).items()):
        missing = [s for s in SETS if s not in files]
        if missing:
            print(f"skipping {run} {head} @{imgsz}: no predictions for {missing}")
            continue
        curves = {s: curve(gts[s], _load(files[s]), grid) for s in SETS}
        rows.append({"run": run, "head": head, "imgsz": imgsz, **nested(curves)})
    return rows


def preds_path(runs_root: Path, run: str, s: str, head: str, imgsz: int) -> Path:
    """Predictions file of one set, as cdc.detect.run writes it with eval_imgsz."""
    folder = runs_root / f"{run}_{s}"
    for name in (f"preds_kfold-{s}_{head}_{imgsz}.json", f"preds_kfold-{s}_{head}.json"):
        if (folder / name).is_file():
            return folder / name
    raise FileNotFoundError(f"{folder}: no {head} predictions at {imgsz}")


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Nested official score on the k-fold sets")
    parser.add_argument("--runs-root", default="runs/detect")
    parser.add_argument("--datasets", default="configs/datasets.yaml")
    parser.add_argument("--out", help="CSV to write (default: <runs-root>/kfold.csv)")
    parser.add_argument("--step", type=float, default=SWEEP_STEP)
    args = parser.parse_args()
    rows = report(Path(args.runs_root), Path(args.datasets), args.step)
    for r in rows:
        print(
            f"{r['run']} {r['head']} @{r['imgsz']}: tune S_D={r['tune_S_D']:.4f} "
            f"held-out S_D={r['heldout_S_D']:.4f} (cutoffs "
            f"{r['fold0_conf']}/{r['fold1_conf']}/{r['fold2_conf']}/{r['heldout_conf']}; "
            f"own-cutoff tune {r['tune_S_D_own_cutoffs']:.4f})"
        )
    out = Path(args.out or Path(args.runs_root) / "kfold.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows
        )
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
