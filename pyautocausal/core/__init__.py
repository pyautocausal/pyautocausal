"""Core domain contracts and plugin registries for pyautocausal."""

from .protocols import Diagnostic, Estimator, ProvenanceProvider, Weighter
from .registry import (
    ESTIMATOR_REGISTRY,
    PIPELINE_REGISTRY,
    SINK_REGISTRY,
    WEIGHTER_REGISTRY,
    PluginRegistry,
)
from .results import EffectEstimate, EstimationResult, InferenceStatus
from .schema import DatasetSchema, TreatmentKind
from .spec import CausalSpec

__all__ = [
    "CausalSpec",
    "DatasetSchema",
    "Diagnostic",
    "ESTIMATOR_REGISTRY",
    "EffectEstimate",
    "EstimationResult",
    "Estimator",
    "InferenceStatus",
    "PIPELINE_REGISTRY",
    "PluginRegistry",
    "ProvenanceProvider",
    "SINK_REGISTRY",
    "TreatmentKind",
    "WEIGHTER_REGISTRY",
    "Weighter",
]
