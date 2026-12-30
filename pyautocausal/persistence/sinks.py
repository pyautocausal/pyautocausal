"""Open artifact sink protocol and built-in sinks for pipeline outputs."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, runtime_checkable

import pandas as pd
from matplotlib.figure import Figure

from .output_types import OutputType
from .serialization import jsonify


class UnsupportedOutputTypeError(Exception):
    """Raised when attempting to save an unsupported output type."""


@runtime_checkable
class ArtifactSink(Protocol):
    """Protocol for persisting named pipeline artifacts.

    Custom sinks (for example cloud object storage, data warehouses, or
    experiment trackers) only need to implement ``save(name, data, output_type)``.
    """

    def save(self, name: str, data: Any, output_type: OutputType) -> Any: ...


def validate_artifact(data: Any, output_type: OutputType) -> None:
    """Validate that ``data`` matches the expected runtime type for ``output_type``."""
    if not isinstance(output_type, OutputType):
        raise UnsupportedOutputTypeError(
            f"Output type {output_type} is not supported. "
            f"Supported types are: {', '.join(OutputType.get_supported_extensions())}"
        )

    if output_type == OutputType.CSV:
        if not isinstance(data, (pd.DataFrame, pd.Series)):
            raise TypeError("Data must be DataFrame or Series for CSV output")
    elif output_type == OutputType.PARQUET:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Data must be DataFrame for Parquet output")
    elif output_type == OutputType.TEXT:
        if not isinstance(data, str):
            raise TypeError("Data must be string for text output")
    elif output_type == OutputType.BINARY:
        if not isinstance(data, bytes):
            raise TypeError("Data must be in bytes format")
    elif output_type == OutputType.PNG:
        if not isinstance(data, Figure):
            raise TypeError("Data must be a matplotlib Figure for PNG output")
    elif output_type == OutputType.JSON:
        json.dumps(jsonify(data), allow_nan=False)


WriterFunc = Callable[[Path, Any], None]


def _write_csv(path: Path, data: Any) -> None:
    data.to_csv(path)


def _write_parquet(path: Path, data: Any) -> None:
    data.to_parquet(path)


def _write_json(path: Path, data: Any) -> None:
    payload = json.dumps(jsonify(data), allow_nan=False)
    path.write_text(payload, encoding="utf-8")


def _write_pickle(path: Path, data: Any) -> None:
    payload = pickle.dumps(data)
    path.write_bytes(payload)


def _write_text(path: Path, data: Any) -> None:
    path.write_text(data, encoding="utf-8")


def _write_png(path: Path, data: Any) -> None:
    data.savefig(path, format="png")


def _write_bytes(path: Path, data: Any) -> None:
    path.write_bytes(data)


_DEFAULT_WRITERS: dict[OutputType, tuple[str, WriterFunc]] = {
    OutputType.CSV: (".csv", _write_csv),
    OutputType.PARQUET: (".parquet", _write_parquet),
    OutputType.JSON: (".json", _write_json),
    OutputType.PICKLE: (".pkl", _write_pickle),
    OutputType.TEXT: (".txt", _write_text),
    OutputType.PNG: (".png", _write_png),
    OutputType.BINARY: (".bytes", _write_bytes),
}


class LocalFileSink:
    """Persist pipeline artifacts to a local directory with extensible format writers."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        writers: dict[OutputType, tuple[str, WriterFunc]] | None = None,
    ):
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._writers: dict[OutputType, tuple[str, WriterFunc]] = dict(_DEFAULT_WRITERS)
        if writers:
            for output_type, (ext, writer) in writers.items():
                self.register_writer(output_type, ext, writer)

    def register_writer(self, output_type: OutputType, extension: str, writer: WriterFunc) -> None:
        """Register or override a writer for ``output_type``."""
        if not extension.startswith("."):
            extension = f".{extension}"
        self._writers[output_type] = (extension, writer)

    def _get_output_path(self, name: str, extension: str) -> Path:
        if Path(name).is_absolute():
            raise ValueError(f"Artifact name must be relative to output_dir, got {name!r}")
        output_path = (self.output_dir / f"{name}{extension}").resolve()
        try:
            output_path.relative_to(self.output_dir)
        except ValueError as exc:
            raise ValueError(
                f"Artifact name {name!r} escapes output directory {self.output_dir}"
            ) from exc
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return output_path

    def save(self, name: str, data: Any, output_type: OutputType) -> Path:
        if output_type != OutputType.JSON:
            validate_artifact(data, output_type)
        if output_type not in self._writers:
            raise UnsupportedOutputTypeError(f"No writer registered for output type {output_type}")
        extension, writer = self._writers[output_type]
        if output_type == OutputType.JSON and writer is _write_json:
            payload = json.dumps(jsonify(data), allow_nan=False)
            output_path = self._get_output_path(name, extension)
            try:
                output_path.write_text(payload, encoding="utf-8")
            except Exception as exc:
                raise RuntimeError(f"Failed to save {name}: {exc}") from exc
            return output_path
        if output_type == OutputType.JSON:
            validate_artifact(data, output_type)
        output_path = self._get_output_path(name, extension)
        try:
            writer(output_path, data)
        except Exception as exc:
            raise RuntimeError(f"Failed to save {name}: {exc}") from exc
        return output_path

    # Convenience methods retained for direct callers
    def save_csv(self, name: str, data: Any) -> Path:
        return self.save(name, data, OutputType.CSV)

    def save_parquet(self, name: str, data: Any) -> Path:
        return self.save(name, data, OutputType.PARQUET)

    def save_json(self, name: str, data: Any) -> Path:
        return self.save(name, data, OutputType.JSON)

    def save_pickle(self, name: str, data: Any) -> Path:
        return self.save(name, data, OutputType.PICKLE)

    def save_text(self, name: str, data: Any) -> Path:
        return self.save(name, data, OutputType.TEXT)

    def save_png(self, name: str, data: Any) -> Path:
        return self.save(name, data, OutputType.PNG)

    def save_bytes(self, name: str, data: Any) -> Path:
        return self.save(name, data, OutputType.BINARY)


class MemorySink:
    """In-memory ``ArtifactSink`` useful for headless execution and tests."""

    def __init__(self, *, validate: bool = True):
        self.validate = validate
        self.artifacts: dict[tuple[str, OutputType], Any] = {}

    def save(self, name: str, data: Any, output_type: OutputType) -> None:
        if self.validate:
            validate_artifact(data, output_type)
        self.artifacts[(name, output_type)] = data

    def get(self, name: str, output_type: OutputType) -> Any:
        return self.artifacts[(name, output_type)]


class CompositeSink:
    """Fan-out ``ArtifactSink`` forwarding every artifact to multiple child sinks."""

    def __init__(self, sinks: Iterable[ArtifactSink]):
        self.sinks: list[ArtifactSink] = list(sinks)

    def add_sink(self, sink: ArtifactSink) -> None:
        self.sinks.append(sink)

    def save(self, name: str, data: Any, output_type: OutputType) -> list[Any]:
        return [sink.save(name, data, output_type) for sink in self.sinks]


def _register_builtin_sinks() -> None:
    from ..core.registry import SINK_REGISTRY

    for sink_name, sink_cls in (
        ("local", LocalFileSink),
        ("memory", MemorySink),
        ("composite", CompositeSink),
    ):
        if sink_name not in SINK_REGISTRY._items:
            SINK_REGISTRY.register(sink_name, sink_cls)


_register_builtin_sinks()
