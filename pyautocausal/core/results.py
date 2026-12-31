"""Canonical estimation result types shared across all causal estimators."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from .spec import CausalSpec, sanitize_provenance


class InferenceStatus(str, Enum):
    """Explicit classification of statistical inference validity."""

    VALID = "valid"
    ASYMPTOTIC = "asymptotic"
    PARTIAL = "partial"
    EXPERIMENTAL = "experimental"
    UNAVAILABLE = "unavailable"
    DEGENERATE = "degenerate"


@dataclass(frozen=True)
class EffectEstimate:
    """Single estimated causal effect with uncertainty and inference metadata."""

    estimand: str
    estimate: float
    se: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    p_value: Optional[float] = None
    t_stat: Optional[float] = None
    ci_level: float = 0.95
    inference_status: InferenceStatus = InferenceStatus.VALID
    inference_method: Optional[str] = None
    label: Optional[str] = None
    notes: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.inference_status, str) and not isinstance(
            self.inference_status, InferenceStatus
        ):
            object.__setattr__(self, "inference_status", InferenceStatus(self.inference_status))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "estimand": self.estimand,
            "estimate": self.estimate,
            "se": self.se,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "p_value": self.p_value,
            "t_stat": self.t_stat,
            "ci_level": self.ci_level,
            "inference_status": self.inference_status.value,
            "inference_method": self.inference_method,
        }
        if self.label is not None:
            payload["label"] = self.label
        if self.notes is not None:
            payload["notes"] = self.notes
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class EstimationResult:
    """Canonical output returned by every ``Estimator.fit(spec)`` implementation.

    Downstream reporting, plotting, and provenance code inspect ``primary_effect``,
    ``effects``, ``cate``, ``diagnostics``, and ``capabilities`` rather than
    branching on estimator-specific model types. ``raw_model`` remains available
    as an explicit escape hatch for backend-specific inspection.
    """

    method: str
    spec: CausalSpec
    primary_effect: Optional[EffectEstimate] = None
    effects: tuple[EffectEstimate, ...] = ()
    cate: Optional[pd.Series] = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    capabilities: frozenset[str] = frozenset()
    raw_model: Any = None
    summary_text: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.effects, tuple):
            object.__setattr__(self, "effects", tuple(self.effects))
        if not isinstance(self.capabilities, frozenset):
            object.__setattr__(self, "capabilities", frozenset(self.capabilities))
        object.__setattr__(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))

    def has_capability(self, capability: str) -> bool:
        """Return True if this result exposes the named reporting/plotting capability."""
        return capability in self.capabilities

    def effects_frame(self, *, include_primary: bool = True) -> pd.DataFrame:
        """Return estimates as a tidy DataFrame.

        Parameters
        ----------
        include_primary:
            When ``True`` (default), prepend ``primary_effect`` if present and
            not already in ``effects``. When ``False``, return only ``effects``.
        """
        rows: list[dict[str, Any]] = []
        items: list[EffectEstimate] = []
        if include_primary and self.primary_effect is not None and self.primary_effect not in self.effects:
            items.append(self.primary_effect)
        items.extend(self.effects)
        for item in items:
            row = item.to_dict()
            meta = row.pop("metadata", {})
            for key, val in meta.items():
                if key not in row:
                    row[key] = val
            rows.append(row)
        return pd.DataFrame(rows)

    def to_provenance(self) -> dict[str, Any]:
        """Return compact, strict-JSON-safe provenance excluding raw datasets and models."""
        provenance = self.spec.to_provenance()
        provenance["method"] = self.method
        provenance["capabilities"] = sorted(self.capabilities)
        if self.primary_effect is not None:
            provenance["primary_effect"] = sanitize_provenance(self.primary_effect.to_dict())
        if self.effects:
            provenance["effects"] = [sanitize_provenance(effect.to_dict()) for effect in self.effects]
        if self.cate is not None and len(self.cate) > 0:
            provenance["cate_summary"] = sanitize_provenance(
                {
                    "count": int(len(self.cate)),
                    "mean": float(self.cate.mean()),
                    "std": float(self.cate.std()),
                    "min": float(self.cate.min()),
                    "max": float(self.cate.max()),
                }
            )
        if self.diagnostics:
            merged_diag = dict(provenance.get("diagnostics", {}))
            merged_diag.update(sanitize_provenance(dict(self.diagnostics)))
            provenance["diagnostics"] = merged_diag
        return provenance
