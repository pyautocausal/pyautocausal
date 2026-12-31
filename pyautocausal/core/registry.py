"""Lightweight plugin registry with lazy ``importlib.metadata.entry_points`` discovery."""

from __future__ import annotations

import logging
from importlib.metadata import entry_points
from typing import Any, Callable, Generic, Iterator, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


class PluginRegistry(Generic[T]):
    """Named registry supporting explicit registration and Python entry points.

    Downstream packages can expose estimators, weighters, sinks, or pipelines
    without modifying ``pyautocausal`` by declaring standard ``[project.entry-points]``
    groups in their own ``pyproject.toml``.
    """

    def __init__(self, entry_point_group: str):
        self.entry_point_group = entry_point_group
        self._items: dict[str, T] = {}
        self._entry_points_loaded = False

    def _load_entry_points(self) -> None:
        if self._entry_points_loaded:
            return
        self._entry_points_loaded = True
        for ep in entry_points(group=self.entry_point_group):
            if ep.name not in self._items:
                try:
                    self._items[ep.name] = ep.load()
                except Exception as exc:
                    logger.warning(
                        "Failed to load entry point '%s' in '%s': %s",
                        ep.name,
                        self.entry_point_group,
                        exc,
                    )

    def register(
        self,
        name: str,
        obj: T | None = None,
        *,
        overwrite: bool = False,
    ) -> T | Callable[[T], T]:
        """Register ``obj`` under ``name``, or use as a decorator when ``obj`` is omitted."""
        if not name or not isinstance(name, str):
            raise ValueError("Plugin name must be a non-empty string")

        def _attach(target: T) -> T:
            if not overwrite and name in self._items:
                raise ValueError(
                    f"Plugin '{name}' is already registered in '{self.entry_point_group}'"
                )
            self._items[name] = target
            return target

        if obj is not None:
            return _attach(obj)
        return _attach

    def unregister(self, name: str) -> None:
        """Remove a registered plugin by name."""
        self._items.pop(name, None)

    def get(self, name: str) -> T:
        """Retrieve a plugin by name, discovering entry points lazily if needed."""
        if name not in self._items:
            self._load_entry_points()
        if name not in self._items:
            available = ", ".join(sorted(self._items)) or "<none>"
            raise KeyError(
                f"Unknown plugin '{name}' in '{self.entry_point_group}'. Available: {available}"
            )
        return self._items[name]

    def list(self) -> list[str]:
        """Return sorted names of all registered and entry-point plugins."""
        self._load_entry_points()
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        if name in self._items:
            return True
        self._load_entry_points()
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self.list())

    def __len__(self) -> int:
        return len(self.list())


ESTIMATOR_REGISTRY: PluginRegistry[Any] = PluginRegistry("pyautocausal.estimators")
WEIGHTER_REGISTRY: PluginRegistry[Any] = PluginRegistry("pyautocausal.weighters")
SINK_REGISTRY: PluginRegistry[Any] = PluginRegistry("pyautocausal.sinks")
PIPELINE_REGISTRY: PluginRegistry[Any] = PluginRegistry("pyautocausal.pipelines")
