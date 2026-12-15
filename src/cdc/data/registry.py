"""Named detection datasets: an image folder plus its COCO ground truth."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT = "configs/datasets.yaml"


class RegistryError(ValueError):
    """Raised when a dataset name is unknown."""


@dataclass
class Dataset:
    """One split ready for prediction and scoring."""

    name: str
    images: Path
    gt: Path


def load_datasets(path: str | Path = DEFAULT) -> dict[str, Dataset]:
    """Read the name to images and ground truth mapping."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {k: Dataset(k, Path(v["images"]), Path(v["gt"])) for k, v in raw.items()}


def get_dataset(name: str, path: str | Path = DEFAULT) -> Dataset:
    """Look up one dataset by name."""
    datasets = load_datasets(path)
    if name not in datasets:
        raise RegistryError(f"unknown split {name}, expected one of {sorted(datasets)}")
    return datasets[name]
