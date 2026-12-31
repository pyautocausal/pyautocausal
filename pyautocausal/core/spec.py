"""Immutable causal specification carrying data, schema, and design options."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from .schema import DatasetSchema


def sanitize_provenance(value: Any) -> Any:
    """Convert ``value`` into a compact, strict-JSON-safe representation.

    Drops raw DataFrames, Series, and arrays (summarizing array shapes/lengths)
    and replaces non-finite floats (NaN/Inf) with ``None``.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, Enum):
        return sanitize_provenance(value.value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return {"type": type(value).__name__, "shape": list(value.shape)}
    if isinstance(value, np.ndarray):
        return {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, Mapping):
        return {str(k): sanitize_provenance(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [sanitize_provenance(v) for v in value]
    if hasattr(value, "isoformat") and callable(value.isoformat):
        return value.isoformat()
    return str(value)


@dataclass(frozen=True)
class CausalSpec:
    """Immutable specification passed to weighters, diagnostics, and estimators.

    Unlike mutable per-method spec dataclasses, ``CausalSpec`` uses one
    canonical structure parameterized by ``schema``, ``design``, and an
    immutable ``options`` mapping so shared specs can safely fan out across
    graph branches without cross-branch mutation.
    """

    data: pd.DataFrame
    schema: DatasetSchema
    design: str = "cross_sectional"
    formula: Optional[str] = None
    options: Mapping[str, Any] = field(default_factory=dict)
    weights: Optional[pd.Series] = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.data, pd.DataFrame):
            raise TypeError("CausalSpec.data must be a pandas DataFrame")
        if not isinstance(self.schema, DatasetSchema):
            raise TypeError("CausalSpec.schema must be a DatasetSchema")
        object.__setattr__(self, "options", MappingProxyType(dict(self.options)))
        object.__setattr__(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))

    @property
    def outcome_col(self) -> str:
        return self.schema.outcome

    @property
    def treatment_cols(self) -> tuple[str, ...]:
        return self.schema.treatment_cols

    @property
    def control_cols(self) -> tuple[str, ...]:
        return self.schema.infer_controls(self.data)

    @property
    def unit_col(self) -> Optional[str]:
        return self.schema.unit

    @property
    def time_col(self) -> Optional[str]:
        return self.schema.time

    def with_data(self, data: pd.DataFrame) -> CausalSpec:
        """Return a new spec with replaced DataFrame."""
        return replace(self, data=data)

    def with_formula(self, formula: str) -> CausalSpec:
        """Return a new spec with an updated formula."""
        return replace(self, formula=formula)

    def with_weights(self, weights: pd.Series) -> CausalSpec:
        """Return a new spec with attached observation weights."""
        return replace(self, weights=weights)

    def with_options(self, **kwargs: Any) -> CausalSpec:
        """Return a new spec with merged design options."""
        merged = dict(self.options)
        merged.update(kwargs)
        return replace(self, options=merged)

    def with_diagnostics(self, **kwargs: Any) -> CausalSpec:
        """Return a new spec with merged diagnostic metadata."""
        merged = dict(self.diagnostics)
        merged.update(kwargs)
        return replace(self, diagnostics=merged)

    def to_provenance(self) -> dict[str, Any]:
        """Return a compact, JSON-safe provenance dict without raw datasets."""
        provenance: dict[str, Any] = {
            "design": self.design,
            "schema": self.schema.to_provenance(),
            "rows": len(self.data),
            "columns": list(self.data.columns),
            "has_weights": self.weights is not None,
        }
        if self.formula is not None:
            provenance["formula"] = self.formula
        if self.schema.unit is not None and self.schema.unit in self.data.columns:
            provenance["units"] = int(self.data[self.schema.unit].nunique())
        if self.data.attrs:
            provenance["transformations"] = sanitize_provenance(dict(self.data.attrs))
        if self.diagnostics:
            provenance["diagnostics"] = sanitize_provenance(dict(self.diagnostics))
        # Include scalar/JSON-friendly options while excluding raw arrays/DataFrames.
        safe_options = {
            key: sanitize_provenance(value)
            for key, value in self.options.items()
            if not isinstance(value, (pd.DataFrame, pd.Series, np.ndarray))
            and not (hasattr(value, "ndim") and getattr(value, "ndim", 0) >= 1)
        }
        if safe_options:
            provenance["options"] = safe_options
        return provenance
