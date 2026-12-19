"""Full-pipeline scores of every ablation run, and their mean and spread over seeds.

Reads the summary.json that cdc.pipeline writes for each run (slurm/pipeline_ablate.sbatch puts
them under runs/pipeline_ablate/i<grading size>/<run>/), plus any other summaries given with
--extra, such as the final recipe's seed 0 in runs/pipeline/. Runs that differ only by a trailing
_s<N> are seeds of one setting. Writes two tables next to --root:

    pipeline_runs.csv    one row per run and grading size: picked threshold, tune and held-out
                         S_D, ID score, S_P and frame-10 matches, and whether the written files
                         rescore to the pipeline's own numbers
    pipeline_seeds.csv   one row per setting and grading size: seed count, picked thresholds, and
                         the mean and standard deviation of each score

    python -m cdc.score.pipeline_seeds --extra runs/pipeline/y26x_kf_i960/summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from cdc.score.kfold_seeds import setting

GROUPS = ("tune", "heldout")
SCORES = ("S_D", "ID_score", "S_P")
RUN_COLUMNS = (
    "run",
    "imgsz",
    "threshold",
    *(f"{g}_{s}" for g in GROUPS for s in (*SCORES, "matched")),
    "files_agree",
)
SEED_COLUMNS = (
    "setting",
    "imgsz",
    "seeds",
    "thresholds",
    *(f"{g}_{s}_{k}" for g in GROUPS for s in SCORES for k in ("mean", "sd")),
)


def run_row(summary: dict) -> dict:
    """One run's picked threshold and scores from its summary.json."""
    row = {"run": summary["run"], "imgsz": summary["imgsz"], "threshold": summary["threshold"]}
    for g in GROUPS:
        s = summary["scores"][g]
        row |= {f"{g}_{k}": s[k] for k in SCORES}
        row[f"{g}_matched"] = f"{s['frame10_matches']}/{s['ground_truth_fish']}"
    both, files = summary["all_8_chunks"], summary["rescored_from_files"]
    row["files_agree"] = all(abs(both[k] - files[k]) < 1e-9 for k in SCORES)
    return row


def summarize(rows: list[dict]) -> list[dict]:
    """One row per setting and grading size: mean and spread of every score over seeds."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(setting(r["run"]), int(r["imgsz"]))].append(r)
    out = []
    for (name, imgsz), rs in sorted(groups.items()):
        row = {
            "setting": name,
            "imgsz": imgsz,
            "seeds": len(rs),
            "thresholds": "/".join(f"{r['threshold']:.2f}" for r in rs),
        }
        for g in GROUPS:
            for s in SCORES:
                v = [r[f"{g}_{s}"] for r in rs]
                row[f"{g}_{s}_mean"] = st.mean(v)
                row[f"{g}_{s}_sd"] = st.stdev(v) if len(v) > 1 else None
        out.append(row)
    return out


def _write(path: Path, columns, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows(
            {
                k: ("" if v is None else round(v, 4) if isinstance(v, float) else v)
                for k, v in r.items()
            }
            for r in rows
        )


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--root", default="runs/pipeline_ablate", help="i<size>/<run>/summary.json")
    ap.add_argument("--extra", nargs="*", default=[], help="more summary.json files")
    args = ap.parse_args(argv)
    root = Path(args.root)
    paths = sorted(root.glob("i*/*/summary.json")) + [Path(p) for p in args.extra]
    if not paths:
        raise SystemExit(f"no summary.json under {root}")
    rows = [run_row(json.loads(p.read_text(encoding="utf-8"))) for p in paths]
    summary = summarize(rows)
    print(f"{'setting':16} {'img':>4} {'n':>2}  tune S_D  tune ID  tune S_P   held S_P")
    for r in summary:
        sd = r["tune_S_P_sd"]
        print(
            f"{r['setting']:16} {r['imgsz']:>4} {r['seeds']:>2}  {r['tune_S_D_mean']:.3f}    "
            f"{r['tune_ID_score_mean']:.3f}    {r['tune_S_P_mean']:.3f}"
            f"{'' if sd is None else f' ({sd:.3f})':8}  {r['heldout_S_P_mean']:.3f}"
        )
    bad = [r["run"] for r in rows if not r["files_agree"]]
    if bad:
        print(f"written files do not rescore to the pipeline's numbers: {bad}")
    _write(root / "pipeline_runs.csv", RUN_COLUMNS, rows)
    _write(root / "pipeline_seeds.csv", SEED_COLUMNS, summary)
    print(f"wrote {len(rows)} runs and {len(summary)} settings to {root}")


if __name__ == "__main__":
    main()
