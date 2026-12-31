"""Structural protocols defining extension seams for pyautocausal."""

from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable

from .results import EstimationResult
from .spec import CausalSpec


@runtime_checkable
class ProvenanceProvider(Protocol):
    """Any node output that can describe itself for execution_report.json."""

    def to_provenance(self) -> dict[str, Any]: ...


@runtime_checkable
class Estimator(Protocol):
    """Protocol implemented by all causal estimators (built-in and third-party)."""

    name: str

    def fit(self, spec: CausalSpec) -> EstimationResult: ...


@runtime_checkable
class Weighter(Protocol):
    """Protocol for pre-estimation weighting or balancing transformations."""

    name: str

    def compute_weights(self, spec: CausalSpec) -> CausalSpec: ...


@runtime_checkable
class Diagnostic(Protocol):
    """Protocol for diagnostics evaluated on specs or fitted results."""

    name: str

    def evaluate(self, target: CausalSpec | EstimationResult) -> Mapping[str, Any]: ...
