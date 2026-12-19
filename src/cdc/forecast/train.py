"""Train the forecaster on release-format tracks, keeping the best validate checkpoint."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from cdc.data.release import Chunk, load_release
from cdc.forecast.augment import corrupt, flip_x
from cdc.forecast.data import FishWindows
from cdc.forecast.model import Forecaster, center_size, const_vel, encode
from cdc.forecast.predict import load
from cdc.forecast.scenarios import generate


def parse_root(spec: str | Path) -> tuple[str, str | None, set[str], bool]:
    """Split ROOT[@[SPLIT:][-]ID,ID] into root, split override, ids and keep flag."""
    root, _, rest = str(spec).partition("@")
    split, colon, ids = rest.partition(":")
    if not colon:
        split, ids = None, rest
    elif not split.isalpha():
        raise ValueError(f"bad split {split!r} in {spec}")
    keep = not ids.startswith("-")
    return root, split, {i for i in ids.lstrip("-").split(",") if i}, keep


def load_chunks(roots: list[str], split: str) -> list[Chunk]:
    """Chunks of one or more release roots, read without opening images.

    Each root reads split unless its spec names another, as in ROOT@validate:ID,ID.
    """
    # one root at a time: FishTrack23 chunk ids restart in every shard
    chunks = []
    for spec in roots:
        root, own, ids, keep = parse_root(spec)
        got = load_release(root, own or split, images=False)
        if ids:
            if missing := ids - {c.chunk_id for c in got}:
                raise ValueError(f"{root} {own or split}: no chunks {sorted(missing)}")
            got = [c for c in got if (c.chunk_id in ids) == keep]
        chunks += got
    if not chunks:
        raise ValueError(f"no chunks in {roots} ({split} unless named)")
    return chunks


def load_windows(roots: list[str], split: str, dev: str) -> FishWindows:
    """Windows of one split of one or more release roots."""
    return FishWindows(load_chunks(roots, split), dev)


def split_chunks(chunks: list[Chunk], holdout: float, frac: float) -> tuple[list, list]:
    """Hold out chunks with about a holdout share of windows, then keep about frac of the rest."""
    # one fixed order: held-out chunks never change and kept sets nest
    order = torch.randperm(len(chunks), generator=torch.Generator().manual_seed(0)).tolist()

    def take(idx: list[int], share: float) -> list[int]:
        goal, got, out = share * sum(chunks[i].n_windows for i in idx), 0, []
        for i in idx:
            if got >= goal:
                break
            if chunks[i].n_windows:
                out.append(i)
                got += chunks[i].n_windows
        return out

    held = take(order, holdout)
    pool = [i for i in order if i not in set(held)]
    return [chunks[i] for i in take(pool, frac)], [chunks[i] for i in held]


@torch.no_grad()
def hard_weights(data: FishWindows, top: float, boost: float, batch: int = 65536) -> torch.Tensor:
    """Sampling weight per window: boost for the top share where constant velocity misses most."""
    errs = []
    for a in range(0, len(data), batch):
        past, fut, _ = data.batch(torch.arange(a, min(a + batch, len(data))))
        cv = const_vel(encode(past, past[:, -1]))[:, -1, :2]
        errs.append((cv - encode(fut, past[:, -1])[:, -1, :2]).norm(dim=-1))
    err = torch.cat(errs)
    cut = err.float().cpu().kthvalue(max(1, int(len(err) * (1 - top)))).values.item()
    return torch.where(err >= cut, boost, 1.0).float()


def loss_fn(
    model: Forecaster, batch: tuple, jitter: float = 0.0, euclid: bool = False
) -> torch.Tensor:
    """Smooth L1 or Euclidean loss on future centers of a (past, fut, real) batch."""
    past, fut, real, *ctx = batch
    corners = torch.cat([past[..., :2], past[..., :2] + past[..., 2:]], -1)
    corners = corners + torch.randn_like(corners) * jitter
    past = torch.cat([corners[..., :2], corners[..., 2:] - corners[..., :2]], -1)
    pred, true = model(past, *ctx), encode(fut, past[:, -1])
    if euclid:
        # isotropic body units, so the loss is a scaled px distance
        size = center_size(past[:, -1])[:, None, 2:]
        diff = (pred[..., :2] - true[..., :2]) * size / size.prod(-1, keepdim=True).sqrt()
        err = (diff.square().sum(-1) + 1e-6).sqrt()
    else:
        err = F.smooth_l1_loss(pred, true, beta=0.05, reduction="none")[..., :2].sum(-1)
    w = real.float()
    return (err * w).sum() / w.sum().clamp(min=1)


def draw(model: Forecaster, data: FishWindows, rows) -> tuple:
    """(past, fut, real) of the rows, plus neighbours and their mask when the model uses them."""
    k = int(model.neighbours)
    return data.batch(rows) + (data.neighbours(rows, k) if k else ())


@torch.no_grad()
def fde(model: Forecaster, data: FishWindows, batch: int = 8192) -> float:
    """Mean last-frame center error in px."""
    errs = []
    for a in range(0, len(data), batch):
        past, fut, _, *ctx = draw(model, data, torch.arange(a, min(a + batch, len(data))))
        true = center_size(fut[:, -1])[:, :2]
        errs.append((model.predict(past, *ctx)[:, -1] - true).norm(dim=-1).cpu())
    model.train()
    return torch.cat(errs).mean().item()


def schedule(opt: torch.optim.Optimizer, warmup: int, steps: int):
    """Linear warmup, then cosine decay to 0."""

    def lr_at(s: int) -> float:
        if s < warmup:
            return (s + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup)))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_at)


def main() -> None:
    """Command line entry point."""
    # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", nargs="+", help="release roots holding manifest.json")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--jitter", type=float, default=2.4, help="px noise on observed box corners")
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--euclid", action="store_true", help="Euclidean center loss instead of smooth L1"
    )
    p.add_argument("--neighbours", type=int, default=0, help="nearest other fish to attend to")
    p.add_argument("--width", type=int, default=192, help="transformer width")
    p.add_argument("--heads", type=int, default=4, help="attention heads")
    p.add_argument("--layers", type=int, default=4, help="encoder layers")
    p.add_argument("--cv-k", type=int, default=3, help="velocity steps of the base, new models")
    p.add_argument("--init", help="checkpoint to fine-tune from")
    p.add_argument("--frac", type=float, default=1.0, help="share of train chunks to use")
    p.add_argument("--val-roots", nargs="+", help="roots whose validate split picks the best step")
    p.add_argument(
        "--mix-roots", nargs="+", help="roots whose train split fills --mix-share of a batch"
    )
    p.add_argument(
        "--mix-share", type=float, default=0.0, help="share of each batch from --mix-roots"
    )
    p.add_argument(
        "--mix",
        nargs="+",
        action="append",
        default=[],
        metavar="SHARE ROOT",
        help="SHARE ROOT [ROOT ...]: these train splits fill that share of a batch, repeatable",
    )
    p.add_argument(
        "--scenarios",
        nargs=2,
        metavar=("SHARE", "CHUNKS"),
        help="generate CHUNKS synthetic scenario chunks and fill SHARE of each batch from them",
    )
    p.add_argument("--monitor-roots", nargs="+", help="validate splits only printed at each eval")
    p.add_argument("--flip", type=float, default=0.0, help="share of windows mirrored left-right")
    p.add_argument(
        "--corrupt", type=float, default=0.0, help="share of histories made tracker-like"
    )
    p.add_argument("--hard-top", type=float, default=0.0, help="share of hardest windows to boost")
    p.add_argument("--hard-boost", type=float, default=3.0, help="sampling weight of hard windows")
    p.add_argument(
        "--holdout",
        type=float,
        default=0.0,
        help="share of train chunks kept out to pick the best step, instead of the validate split",
    )
    a = p.parse_args()

    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(dev).manual_seed(a.seed)
    chunks, held = split_chunks(load_chunks(a.roots, "train"), a.holdout, a.frac)
    train = FishWindows(chunks, dev)
    if a.holdout:
        val = FishWindows(held, dev)
    else:
        val = load_windows(a.val_roots or a.roots, "validate", dev)
    print(f"train {len(chunks)} chunks {len(train)} windows, select on {len(val)} windows")
    sources = [(float(m[0]), m[1:]) for m in a.mix]
    if a.mix_roots:
        sources.append((a.mix_share, a.mix_roots))
    mixes = [(load_windows(roots, "train", dev), share) for share, roots in sources]
    if a.scenarios:
        made = FishWindows.from_tracks(generate(int(a.scenarios[1]), seed=a.seed), dev)
        mixes.append((made, float(a.scenarios[0])))
    mixes = [(data, round(a.batch * share)) for data, share in mixes]
    for data, n in mixes:
        print(f"mix {len(data)} windows, {n} of {a.batch} per batch")
    n_mix = sum(n for _, n in mixes)
    if n_mix >= a.batch:
        raise ValueError("mix shares fill the whole batch")
    watch = load_windows(a.monitor_roots, "validate", dev) if a.monitor_roots else None
    weights = hard_weights(train, a.hard_top, a.hard_boost) if a.hard_top else None
    if a.init:
        model = load(a.init, dev).train()
    else:
        model = Forecaster(a.width, a.heads, a.layers, cv_k=a.cv_k).to(dev)
    if a.neighbours:
        model.neighbours.fill_(a.neighbours)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)

    sched = schedule(opt, a.warmup, a.steps)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1), encoding="utf-8")
    best = fde(model, val) if a.init else float("inf")
    if a.init:
        print(f"step 0 val FDE {best:.2f} px", flush=True)
        torch.save(model.state_dict(), out / "best.pt")
    for step in range(1, a.steps + 1):
        if weights is None:
            rows = torch.randint(len(train), (a.batch - n_mix,), device=dev, generator=gen)
        else:
            rows = torch.multinomial(weights, a.batch - n_mix, replacement=True, generator=gen)
        batch = draw(model, train, rows)
        for data, n in mixes:
            extra = draw(model, data, torch.randint(len(data), (n,), device=dev, generator=gen))
            batch = tuple(torch.cat(pair) for pair in zip(batch, extra, strict=True))
        past, fut, real, *ctx = batch
        if a.flip:
            past, fut, nb = flip_x(past, fut, a.flip, gen, ctx[0] if ctx else None)
            ctx = [nb, *ctx[1:]] if ctx else ctx
        if a.corrupt:
            past = corrupt(past, a.corrupt, gen)
        loss = loss_fn(model, (past, fut, real, *ctx), a.jitter, a.euclid)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            err = fde(model, val)
            seen = f" monitor FDE {fde(model, watch):.2f} px" if watch else ""
            print(f"step {step} loss {loss.item():.4f} val FDE {err:.2f} px{seen}", flush=True)
            if err < best:
                best = err
                torch.save(model.state_dict(), out / "best.pt")
    torch.save(model.state_dict(), out / "last.pt")
    print(f"best val FDE {best:.2f} px", flush=True)


if __name__ == "__main__":
    main()
