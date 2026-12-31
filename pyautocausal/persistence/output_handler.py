"""Compatibility shim re-exporting ``ArtifactSink`` as ``OutputHandler``."""

from .sinks import ArtifactSink, UnsupportedOutputTypeError, validate_artifact

OutputHandler = ArtifactSink

__all__ = [
    "ArtifactSink",
    "OutputHandler",
    "UnsupportedOutputTypeError",
    "validate_artifact",
]
