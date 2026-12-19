"""Transformer that corrects a constant velocity guess of a fish's next 10 boxes."""

import torch
import torch.nn.functional as F
from torch import nn

from cdc.forecast.windows import FUTURE, OBSERVED

SIZE_REF = 100.0  # px, centers the log-size input


def center_size(b: torch.Tensor) -> torch.Tensor:
    """Turn (..., 4) x, y, width, height boxes into center and size, sizes at least 1 px."""
    return torch.cat([b[..., :2] + b[..., 2:] / 2, b[..., 2:].clamp(min=1.0)], -1)


def encode(boxes: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Express (..., T, 4) boxes relative to (..., 4) reference boxes, in body sizes."""
    s, r = center_size(boxes), center_size(ref)[..., None, :]
    shift = (s[..., :2] - r[..., :2]) / r[..., 2:]
    return torch.cat([shift, torch.log(s[..., 2:] / r[..., 2:])], -1)


def decode_centers(enc: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Turn (..., T, 4) encodings back into (..., T, 2) centers in px."""
    r = center_size(ref)[..., None, :]
    return r[..., :2] + enc[..., :2] * r[..., 2:]


def const_vel(enc: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Extrapolate (N, 10, 4) encodings at the mean velocity of the last k steps."""
    v = (enc[:, -1] - enc[:, -1 - k]) / k
    steps = torch.arange(1, FUTURE + 1, device=enc.device, dtype=enc.dtype)
    return enc[:, -1:] + steps[None, :, None] * v[:, None]


class Forecaster(nn.Module):
    """Encoder-only transformer over 10 observed, 10 query and optional neighbour tokens."""

    def __init__(
        self, d: int = 192, heads: int = 4, layers: int = 4, dropout: float = 0.1, cv_k: int = 3
    ):
        # pylint: disable=too-many-arguments,too-many-positional-arguments
        super().__init__()
        self.register_buffer("arch", torch.tensor([d, heads, layers]))  # width, heads, layers
        self.register_buffer("cv_k", torch.tensor(cv_k))  # velocity steps of the base guess
        self.inp = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(OBSERVED + FUTURE, d) * 0.02)
        self.query = nn.Parameter(torch.randn(FUTURE, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d, heads, 4 * d, dropout, "gelu", batch_first=True, norm_first=True
        )
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 4)
        nn.init.zeros_(self.head.weight)  # untrained model = constant velocity
        nn.init.zeros_(self.head.bias)
        # one token per neighbour fish from its observed path in this fish's body units
        self.register_buffer("neighbours", torch.tensor(0))  # how many nearest fish to attend to
        self.nb_inp = nn.Sequential(nn.Linear(OBSERVED * 8, d), nn.GELU(), nn.Linear(d, d))
        self.nb_type = nn.Parameter(torch.randn(d) * 0.02)

    def forward(self, past: torch.Tensor, nb=None, nb_mask=None) -> torch.Tensor:
        """Map (N, 10, 4) observed boxes and optional (N, K, 10, 4) neighbours to encodings."""
        enc = encode(past, past[:, -1])
        delta = torch.diff(enc, dim=1, prepend=enc[:, :1])
        size = torch.log(center_size(past[:, -1])[:, None, 2:] / SIZE_REF).expand(-1, OBSERVED, -1)
        x = self.inp(torch.cat([enc, delta, size], -1))
        x = torch.cat([x, self.query.expand(len(x), -1, -1)], 1) + self.pos
        pad = None
        if nb is not None:
            x = torch.cat([x, self.neighbour_tokens(past, nb)], 1)
            pad = F.pad(~nb_mask, (OBSERVED + FUTURE, 0))  # True = ignore
        h = self.norm(self.body(x, src_key_padding_mask=pad)[:, OBSERVED : OBSERVED + FUTURE])
        return self.head(h) + const_vel(enc, int(self.cv_k))

    def neighbour_tokens(self, past: torch.Tensor, nb: torch.Tensor) -> torch.Tensor:
        """(N, K, d) tokens from neighbour paths relative to each fish's last box."""
        rel = encode(nb, past[:, -1:])  # (N, K, 10, 4)
        step = torch.diff(rel, dim=2, prepend=rel[:, :, :1])
        return self.nb_inp(torch.cat([torch.asinh(rel), step], -1).flatten(2)) + self.nb_type

    @torch.no_grad()
    def predict(self, past: torch.Tensor, nb=None, nb_mask=None) -> torch.Tensor:
        """Return (N, 10, 2) future centers in px from (N, 10, 4) observed boxes."""
        self.eval()
        return decode_centers(self(past, nb, nb_mask), past[:, -1])


class Ensemble(nn.Module):
    """Average the predicted centers of several forecasters, each with its own neighbour count."""

    def __init__(self, models: list[Forecaster]):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.neighbours = max(int(m.neighbours) for m in models)

    def forward(self, past: torch.Tensor, nb=None, nb_mask=None) -> torch.Tensor:
        """Return the (N, 10, 2) mean of the members' predicted centers in px."""
        out = []
        for m in self.models:
            k = int(m.neighbours)
            out.append(m.predict(past, nb[:, :k], nb_mask[:, :k]) if k else m.predict(past))
        return torch.stack(out).mean(0)

    def predict(self, past: torch.Tensor, nb=None, nb_mask=None) -> torch.Tensor:
        """Return the (N, 10, 2) averaged future centers in px."""
        return self(past, nb, nb_mask)
