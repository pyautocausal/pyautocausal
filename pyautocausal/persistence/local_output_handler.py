"""Compatibility shim re-exporting ``LocalFileSink`` as ``LocalOutputHandler``."""

from .sinks import LocalFileSink

LocalOutputHandler = LocalFileSink

__all__ = ["LocalFileSink", "LocalOutputHandler"]
