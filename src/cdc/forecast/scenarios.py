"""Synthetic fish tracks for targeted scenarios: turns, bursts, escapes, schools, crossings."""

import numpy as np

FRAMES = 40
# scenario -> share of generated chunks
MIX = {"cruise": 0.15, "turn": 0.2, "burst": 0.1, "escape": 0.1, "school": 0.35, "cross": 0.1}


def _boxes(pos: np.ndarray, theta: np.ndarray, length: np.ndarray, aspect: np.ndarray):
    """(.., T, 4) x, y, w, h boxes around a fish of the given length and heading."""
    c, s = np.abs(np.cos(theta)), np.abs(np.sin(theta))
    w = length * (c + aspect * s)
    h = length * (s + aspect * c)
    return np.stack([pos[..., 0] - w / 2, pos[..., 1] - h / 2, w, h], -1)


def _ou(rng, shape, rho: float, sigma: float) -> np.ndarray:
    """Ornstein-Uhlenbeck noise along the last axis, stationary std sigma."""
    out = np.zeros(shape)
    eps = rng.normal(0.0, sigma * np.sqrt(1 - rho**2), shape)
    out[..., 0] = rng.normal(0.0, sigma, shape[:-1])
    for t in range(1, shape[-1]):
        out[..., t] = rho * out[..., t - 1] + eps[..., t]
    return out


def _event(rng, n: int, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
    """Per fish an event start frame and length, so it can fall in either half of a window."""
    length = rng.integers(lo, hi + 1, n)
    start = rng.integers(5, FRAMES - length - 2)
    return start, length


def _ramp(start: np.ndarray, length: np.ndarray) -> np.ndarray:
    """(n, FRAMES) weights spreading 1 evenly over each fish's event frames."""
    t = np.arange(FRAMES)[None]
    inside = (t >= start[:, None]) & (t < (start + length)[:, None])
    return inside / length[:, None]


def _fish(rng, n: int, moving: bool) -> dict:
    """Per fish length (px), aspect, base speed (body/frame) and heading."""
    # body lengths per frame at 30 FPS: cruising 0.3-1.8 body lengths per second
    lo, hi = (0.01, 0.06) if moving else (0.002, 0.03)
    return {
        "length": np.exp(rng.uniform(np.log(16), np.log(200), n)),
        "aspect": rng.uniform(0.25, 0.5, n),
        "speed": np.exp(rng.uniform(np.log(lo), np.log(hi), n)),
        "theta": rng.uniform(-np.pi, np.pi, n),
    }


def _integrate(rng, fish: dict, turn: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Roll heading and speed forward from per-frame turn (rad) and speed gain, return boxes."""
    n = len(fish["length"])
    theta = fish["theta"][:, None] + np.cumsum(turn, 1)
    speed = fish["speed"][:, None] * gain * np.exp(_ou(rng, (n, FRAMES), 0.95, 0.15))
    length = fish["length"][:, None] * np.exp(np.cumsum(_ou(rng, (n, FRAMES), 0.9, 0.01), 1))
    step = (speed * length)[..., None] * np.stack([np.cos(theta), np.sin(theta)], -1)
    pos = rng.uniform(300, 1500, (n, 1, 2)) + np.cumsum(step, 1)
    return _boxes(pos, theta, length, fish["aspect"][:, None])


def solo(rng, kind: str, n: int) -> np.ndarray:
    """(n, FRAMES, 4) boxes of independent fish in one scenario."""
    fish = _fish(rng, n, moving=kind != "cruise")
    turn = _ou(rng, (n, FRAMES), 0.9, np.radians(2.0))
    gain = np.ones((n, FRAMES))
    sign = rng.choice([-1.0, 1.0], n)[:, None]
    if kind in ("turn", "escape"):
        lo, hi, deg = (3, 10, (45, 160)) if kind == "turn" else (2, 4, (90, 180))
        start, length = _event(rng, n, lo, hi)
        turn += sign * np.radians(rng.uniform(*deg, n))[:, None] * _ramp(start, length)
    if kind in ("burst", "escape"):
        start, length = _event(rng, n, 2, 4) if kind == "burst" else (start, length)
        after = np.arange(FRAMES)[None] - start[:, None]
        peak = rng.uniform(2, 4, n)[:, None]
        gain += np.where(after >= 0, (peak - 1) * np.exp(-np.maximum(after, 0) / 6), 0)
    return _integrate(rng, fish, turn, gain)


def school(rng, n: int) -> np.ndarray:
    """(n, FRAMES, 4) boxes of one school: shared heading drift and a veer the leader starts."""
    fish = _fish(rng, n, moving=True)
    fish["theta"] = rng.uniform(-np.pi, np.pi) + rng.normal(0, 0.2, n)
    fish["speed"] = np.exp(rng.uniform(np.log(0.01), np.log(0.06))) * rng.uniform(0.85, 1.15, n)
    shared = _ou(rng, (1, FRAMES), 0.9, np.radians(1.5))
    turn = shared + _ou(rng, (n, FRAMES), 0.8, np.radians(1.0))
    # leader veers first, the others follow with a lag that grows with their rank
    lag = np.concatenate([[0], np.sort(rng.integers(1, 5, n - 1))])
    start = rng.integers(5, FRAMES - 16) + lag
    length = np.full(n, rng.integers(3, 9))
    turn += rng.choice([-1.0, 1.0]) * np.radians(rng.uniform(40, 120)) * _ramp(start, length)
    boxes = _integrate(rng, fish, turn, np.ones((n, FRAMES)))
    # place fish in a loose cluster around the leader's path
    spread = fish["length"].mean() * rng.uniform(1.0, 3.0)
    offset = rng.normal(0, spread, (n, 1, 2))
    centre = boxes[:, :, :2] + boxes[:, :, 2:] / 2
    shift = centre[:1] - centre[:, :1] + offset  # every path starts near the leader's start
    boxes[..., :2] += shift
    return boxes


def cross(rng) -> np.ndarray:
    """(2, FRAMES, 4) boxes of two fish whose straight paths cross mid-chunk."""
    fish = _fish(rng, 2, moving=True)
    turn = _ou(rng, (2, FRAMES), 0.9, np.radians(1.0))
    boxes = _integrate(rng, fish, turn, np.ones((2, FRAMES)))
    centre = boxes[:, :, :2] + boxes[:, :, 2:] / 2
    mid = FRAMES // 2 + rng.integers(-5, 6)
    boxes[1, :, :2] += centre[0, mid] - centre[1, mid]
    return boxes


def generate(n_chunks: int, seed: int = 0, mix: dict | None = None) -> list[np.ndarray]:
    """n_chunks (fish, FRAMES, 4) box arrays drawn from the scenario mix."""
    rng = np.random.default_rng(seed)
    mix = mix or MIX
    kinds = rng.choice(list(mix), n_chunks, p=np.array(list(mix.values())) / sum(mix.values()))
    out = []
    for kind in kinds:
        if kind == "school":
            out.append(school(rng, int(rng.integers(3, 11))))
        elif kind == "cross":
            out.append(cross(rng))
        else:
            out.append(solo(rng, kind, int(rng.integers(1, 4))))
    return [b.astype(np.float32) for b in out]
