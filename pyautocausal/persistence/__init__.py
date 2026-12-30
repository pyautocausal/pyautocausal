"""Persistence contracts, sinks, execution hooks, and report exporters."""

from .export import export_outputs, setup_output_directories
from .hooks import ArtifactPersistenceHook
from .output_config import OutputConfig
from .output_types import OutputType
from .sinks import (
    ArtifactSink,
    CompositeSink,
    LocalFileSink,
    MemorySink,
    UnsupportedOutputTypeError,
    validate_artifact,
)

__all__ = [
    "ArtifactPersistenceHook",
    "ArtifactSink",
    "CompositeSink",
    "LocalFileSink",
    "MemorySink",
    "OutputConfig",
    "OutputType",
    "UnsupportedOutputTypeError",
    "export_outputs",
    "setup_output_directories",
    "validate_artifact",
]
