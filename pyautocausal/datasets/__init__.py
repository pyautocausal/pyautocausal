"""Lazy loaders for PyAutoCausal example datasets.

Datasets are read from disk on demand rather than at module import time.
Prefer the explicit ``load_*()`` functions; module-level dataset attributes
(e.g. ``datasets.minimum_wage``) remain available lazily via PEP 562
``__getattr__``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

_DATA_DIR = Path(__file__).parent

_DATASET_SPECS: Dict[str, Tuple[str, Dict[str, str]]] = {
    "minimum_wage": ("minimum_wage.csv", {}),
    "california_prop99": ("california_prop99.csv", {}),
    "lalonde": ("lalonde.csv", {}),
    "mpdta": ("mpdta.csv", {}),
    "PENN": ("PENN.csv", {"sep": ";"}),
}


def list_datasets() -> Tuple[str, ...]:
    """Return the names of all bundled example datasets."""
    return tuple(_DATASET_SPECS.keys())


def load_dataset(name: str) -> pd.DataFrame:
    """Load a bundled example dataset by name, returning a fresh DataFrame."""
    if name not in _DATASET_SPECS:
        raise ValueError(
            f"Unknown dataset '{name}'. Available datasets: {sorted(_DATASET_SPECS)}"
        )
    filename, read_kwargs = _DATASET_SPECS[name]
    return pd.read_csv(_DATA_DIR / filename, **read_kwargs)


def load_minimum_wage() -> pd.DataFrame:
    return load_dataset("minimum_wage")


def load_california_prop99() -> pd.DataFrame:
    return load_dataset("california_prop99")


def load_lalonde() -> pd.DataFrame:
    return load_dataset("lalonde")


def load_mpdta() -> pd.DataFrame:
    return load_dataset("mpdta")


def load_penn() -> pd.DataFrame:
    return load_dataset("PENN")


def __getattr__(name: str) -> pd.DataFrame:
    if name in _DATASET_SPECS:
        return load_dataset(name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_DATASET_SPECS))


__all__ = [
    "list_datasets",
    "load_california_prop99",
    "load_dataset",
    "load_lalonde",
    "load_minimum_wage",
    "load_mpdta",
    "load_penn",
]
