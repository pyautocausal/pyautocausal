"""Run-scoped configuration and metadata context for graph execution."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Dict


@dataclass
class RunContext:
    """Base class for holding run-specific configuration and metadata.

    Supports both dynamic key-value entries via ``metadata`` (or arbitrary
    attribute assignment) and typed ``@dataclass`` subclasses with declared
    fields.
    """

    metadata: Dict[str, Any] = field(default_factory=dict)

    def __getattr__(self, name: str) -> Any:
        """Allow accessing dynamic metadata values as attributes."""
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        try:
            metadata = object.__getattribute__(self, "metadata")
            if name in metadata:
                return metadata[name]
        except AttributeError:
            pass
        raise AttributeError(f"'{self.__class__.__name__}' has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        """Store declared dataclass fields and property descriptors on the instance; extras go to ``metadata``."""
        declared_names = {f.name for f in fields(type(self))}
        descriptor = getattr(type(self), name, None)
        if (
            name == "metadata"
            or name in declared_names
            or name.startswith("_")
            or (descriptor is not None and hasattr(descriptor, "__set__"))
        ):
            super().__setattr__(name, value)
            return
        try:
            metadata = object.__getattribute__(self, "metadata")
        except AttributeError:
            super().__setattr__("metadata", {})
            metadata = object.__getattribute__(self, "metadata")
        metadata[name] = value

    def as_dict(self) -> Dict[str, Any]:
        """Return a combined view of dynamic metadata and declared dataclass fields."""
        combined = dict(self.metadata)
        for dc_field in fields(self):
            if dc_field.name != "metadata":
                combined[dc_field.name] = object.__getattribute__(self, dc_field.name)
        return combined

    def get(self, key: str, default: Any = None) -> Any:
        """Safely retrieve a context value from declared fields or metadata."""
        return self.as_dict().get(key, default)

    def __contains__(self, key: str) -> bool:
        return key in self.as_dict()
