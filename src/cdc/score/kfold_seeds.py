"""Mean and spread over seeds of the nested fold scores in kfold.csv (from cdc.score.kfold).

Runs that differ only by a trailing _s<N> are seeds of one setting; a run without it is seed 0.
Per setting, head and grading size it reports the seed count, then mean, standard deviation,
min and max of the pooled tune S_D and the held-out S_D, and the mean S_D of each fold.

    python -m cdc.score.kfold_seeds --csv runs/detect/kfold.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

FOLDS = ("fold0", "fold1", "fold2")
SEED = re.compile(r"_s\d+$")
COLUMNS = (
    "setting",
    "head",
    "imgsz",
    "seeds",
    "tune_mean",
    "tune_sd",
    "tune_min",
    "tune_max",
    "heldout_mean",
    "heldout_sd",
    "heldout_min",
    "heldout_max",
    *(f"{f}_mean" for f in FOLDS),
)


def setting(run: str) -> str:
    """Run name without its seed suffix."""
    return SEED.sub("", run)


def spread(values: list[float]) -> dict[str, float | None]:
    """Mean, sample standard deviation (None for one value), min and max."""
    return {
        "mean": st.mean(values),
        "sd": st.stdev(values) if len(values) > 1 else None,
        "min": min(values),
        "max": max(values),
    }


def summarize(rows: list[dict]) -> list[dict]:
    """One row per setting, head and grading size."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(setting(r["run"]), r["head"], r["imgsz"])].append(r)
    out = []
    for (name, head, imgsz), rs in sorted(groups.items()):
        tune = spread([float(r["tune_S_D"]) for r in rs])
        held = spread([float(r["heldout_S_D"]) for r in rs])
        row = {"setting": name, "head": head, "imgsz": imgsz, "seeds": len(rs)}
        row |= {f"tune_{k}": v for k, v in tune.items()}
        row |= {f"heldout_{k}": v for k, v in held.items()}
        row |= {f"{f}_mean": st.mean(float(r[f"{f}_S_D"]) for r in rs) for f in FOLDS}
        out.append(row)
    return out


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Seed mean and spread of the nested fold scores")
    parser.add_argument("--csv", default="runs/detect/kfold.csv", help="written by cdc.score.kfold")
    parser.add_argument("--out", help="default: kfold_seeds.csv next to --csv")
    args = parser.parse_args()
    src = Path(args.csv)
    with open(src, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    summary = summarize(rows)
    print(
        f"{'setting':20} {'head':4} {'img':5} {'n':>2}  tune mean (sd) [min-max]       "
        f"held-out mean (sd) [min-max]     fold0  fold1  fold2"
    )
    for r in summary:
        print(
            f"{r['setting']:20} {r['head']:4} {r['imgsz']:5} {r['seeds']:>2}  "
            f"{_fmt(r['tune_mean'])} ({_fmt(r['tune_sd'])}) "
            f"[{_fmt(r['tune_min'])}-{_fmt(r['tune_max'])}]  "
            f"{_fmt(r['heldout_mean'])} ({_fmt(r['heldout_sd'])}) "
            f"[{_fmt(r['heldout_min'])}-{_fmt(r['heldout_max'])}]  "
            + "  ".join(_fmt(r[f"{f}_mean"])[:6] for f in FOLDS)
        )
    out = Path(args.out or src.with_name("kfold_seeds.csv"))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(
            {
                k: ("" if v is None else round(v, 4) if isinstance(v, float) else v)
                for k, v in r.items()
            }
            for r in summary
        )
    print(f"wrote {len(summary)} rows to {out}")


if __name__ == "__main__":
    main()
