"""Write oracle forecast records for every 10-in 10-out window of release-format tracks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cdc.data.release import Chunk, load_release
from cdc.forecast.data import nearest_in_frame
from cdc.forecast.model import Ensemble, Forecaster
from cdc.forecast.windows import FUTURE, OBSERVED, chunk_boxes


def load(checkpoint: str | Path, dev: str = "cpu") -> Forecaster:
    """Load a trained forecaster."""
    state = torch.load(checkpoint, map_location=dev, weights_only=True)
    if len(state.pop("basis", ())) or float(state.pop("heading", 0.0)):
        raise ValueError(f"{checkpoint} uses the removed PCA head or heading frame")
    d, heads, layers = state.setdefault("arch", torch.tensor([192, 4, 4])).tolist()
    state.setdefault("cv_k", torch.tensor(3))  # checkpoints from before the base option
    model = Forecaster(d, heads, layers).to(dev)
    if "neighbours" not in state:  # checkpoints from before neighbour tokens
        state |= {k: v for k, v in model.state_dict().items() if k.startswith(("nb_", "neigh"))}
    model.load_state_dict(state)
    return model.eval()


def predict_grid(
    model: Forecaster | Ensemble, grid: torch.Tensor, batch: int = 8192
) -> torch.Tensor:
    """(n, m, 10, 2) future centers for (n, m, 10, 4) boxes of m fish in n windows."""
    n, m = grid.shape[:2]
    parts = [grid.reshape(n * m, OBSERVED, 4).split(batch)]
    if k := int(model.neighbours):
        parts += [t.split(batch) for t in nearest_in_frame(grid, k)]
    pred = torch.cat([model.predict(*p) for p in zip(*parts, strict=True)])
    return pred.reshape(n, m, FUTURE, 2)


def chunk_records(
    model: Forecaster | Ensemble, chunk: Chunk, dev: str, batch: int = 8192
) -> list[dict]:
    """One prediction record per window of a chunk, fish in track_ids order."""
    numbers = [f.number for f in chunk.frames]
    starts = range(chunk.frame_count - OBSERVED - FUTURE + 1)
    if not starts or not chunk.track_ids:
        return []
    boxes = chunk_boxes(chunk)
    past = np.stack([boxes[:, k : k + OBSERVED] for k in starts])  # (windows, fish, 10, 4)
    grid = torch.as_tensor(past, dtype=torch.float32, device=dev)
    centers = predict_grid(model, grid, batch).double().cpu().numpy()
    return [
        {
            "chunk_id": chunk.chunk_id,
            "observed_frames": numbers[k : k + OBSERVED],
            "future_frames": numbers[k + OBSERVED : k + OBSERVED + FUTURE],
            "track_ids": list(chunk.track_ids),
            "predicted_centers": centers[i].tolist(),
        }
        for i, k in enumerate(starts)
    ]


def main() -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", nargs="+", help="release roots holding manifest.json")
    p.add_argument("--split", required=True)
    p.add_argument("--checkpoint", required=True, nargs="+", help="several are averaged")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = [load(c, dev) for c in a.checkpoint]
    model = models[0] if len(models) == 1 else Ensemble(models)
    chunks = load_release(a.roots, a.split, images=False)
    records = [r for c in chunks for r in chunk_records(model, c, dev)]
    a.out.write_text(json.dumps(records, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} windows to {a.out}")


if __name__ == "__main__":
    main()
