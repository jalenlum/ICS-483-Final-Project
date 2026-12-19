"""Print ADE and FDE in px of a checkpoint or ensemble and of constant velocity on one split."""

import argparse
import json

import torch

from cdc.forecast.augment import corrupt
from cdc.forecast.data import FishWindows
from cdc.forecast.model import (
    Ensemble,
    Forecaster,
    center_size,
    const_vel,
    decode_centers,
    encode,
)
from cdc.forecast.predict import load
from cdc.forecast.train import draw, load_windows


def _summary(prefix: str, ade: torch.Tensor, last: torch.Tensor, length: torch.Tensor) -> dict:
    """Mean ADE, FDE, FDE quantiles and FDE in body lengths under one key prefix."""
    return {
        f"{prefix}ade": ade.mean().item(),
        f"{prefix}fde": last.mean().item(),
        f"{prefix}fde_med": last.median().item(),
        f"{prefix}fde_p90": last.quantile(0.9).item(),
        f"{prefix}fde_bl": (last / length).mean().item(),
    }


@torch.no_grad()
def errors(model: Forecaster | Ensemble, data: FishWindows, batch: int = 8192) -> dict:
    """Model and constant velocity errors: all windows, the hardest 10% and noisy inputs."""
    # hard: top 10% constant-velocity FDE in body lengths; noisy: every history corrupted, seed 0
    # pylint: disable=too-many-locals
    gen = torch.Generator().manual_seed(0)  # CPU draws: same corruption on every device
    keys = ("", "cv_", "noisy_", "noisy_cv_")
    ade, fde, body = {k: [] for k in keys}, {k: [] for k in keys}, []
    for a in range(0, len(data), batch):
        past, fut, _, *ctx = draw(model, data, torch.arange(a, min(a + batch, len(data))))
        true = center_size(fut)[..., :2]
        noisy = corrupt(past.cpu(), 1.0, gen).to(past.device)
        preds = {}
        for tag, inp in (("", past), ("noisy_", noisy)):
            preds[tag] = model.predict(inp, *ctx)
            preds[f"{tag}cv_"] = decode_centers(const_vel(encode(inp, inp[:, -1])), inp[:, -1])
        for k in keys:
            err = (preds[k] - true).norm(dim=-1).double().cpu()
            ade[k].append(err.mean(1))
            fde[k].append(err[:, -1])
        body.append(center_size(past[:, -1])[:, 2:].amax(-1).double().cpu())
    length = torch.cat(body)
    cv_bl = torch.cat(fde["cv_"]) / length
    hard = cv_bl >= cv_bl.quantile(0.9)
    out = {}
    for k in keys:
        a_k, f_k = torch.cat(ade[k]), torch.cat(fde[k])
        out |= _summary(k, a_k, f_k, length)
        if not k.startswith("noisy"):
            out |= _summary(f"{k}hard_", a_k[hard], f_k[hard], length[hard])
    return out | {"n": len(data)}


def main() -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", nargs="+", help="release roots, ROOT@ID,ID keeps, ROOT@-ID,ID drops")
    p.add_argument("--split", required=True)
    p.add_argument("--checkpoint", required=True, nargs="+", help="several are averaged")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = [load(c, dev) for c in a.checkpoint]
    model = models[0] if len(models) == 1 else Ensemble(models)
    print(json.dumps(errors(model, load_windows(a.roots, a.split, dev))))


if __name__ == "__main__":
    main()
