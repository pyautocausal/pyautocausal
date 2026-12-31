"""Lifecycle execution hooks decoupling orchestration from persistence and telemetry."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from .graph import ExecutableGraph
    from .nodes import Node
    from .run_result import RunResult


@runtime_checkable
class ExecutionHook(Protocol):
    """Protocol for observing or reacting to graph and node lifecycle events."""

    def on_graph_start(self, graph: "ExecutableGraph") -> None: ...

    def on_node_start(self, graph: "ExecutableGraph", node: "Node") -> None: ...

    def on_node_complete(
        self, graph: "ExecutableGraph", node: "Node", output: Any
    ) -> None: ...

    def on_node_retry(
        self,
        graph: "ExecutableGraph",
        node: "Node",
        attempt: int,
        error: Exception,
        delay: float,
    ) -> None: ...

    def on_node_error(
        self, graph: "ExecutableGraph", node: "Node", error: Exception
    ) -> None: ...

    def on_graph_complete(
        self, graph: "ExecutableGraph", run_result: "RunResult"
    ) -> None: ...

    def on_graph_error(
        self, graph: "ExecutableGraph", error: Exception
    ) -> None: ...


class BaseExecutionHook:
    """Convenience base class implementing no-op defaults for :class:`ExecutionHook`."""

    def on_graph_start(self, graph: "ExecutableGraph") -> None:
        return None

    def on_node_start(self, graph: "ExecutableGraph", node: "Node") -> None:
        return None

    def on_node_complete(
        self, graph: "ExecutableGraph", node: "Node", output: Any
    ) -> None:
        return None

    def on_node_retry(
        self,
        graph: "ExecutableGraph",
        node: "Node",
        attempt: int,
        error: Exception,
        delay: float,
    ) -> None:
        return None

    def on_node_error(
        self, graph: "ExecutableGraph", node: "Node", error: Exception
    ) -> None:
        return None

    def on_graph_complete(
        self, graph: "ExecutableGraph", run_result: "RunResult"
    ) -> None:
        return None

    def on_graph_error(
        self, graph: "ExecutableGraph", error: Exception
    ) -> None:
        return None
