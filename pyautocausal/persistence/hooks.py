"""Persistence execution hook connecting ExecutableGraph to ArtifactSink."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from ..orchestration.hooks import BaseExecutionHook
from .output_config import OutputConfig
from .output_types import OutputType
from .provenance import graph_execution_report
from .serialization import prepare_output_for_saving
from .sinks import ArtifactSink
from .type_inference import infer_output_type

if TYPE_CHECKING:
    from ..orchestration.graph import ExecutableGraph
    from ..orchestration.nodes import Node
    from ..orchestration.run_result import RunResult

logger = logging.getLogger(__name__)


class ArtifactPersistenceHook(BaseExecutionHook):
    """Saves configured node outputs and execution reports to an :class:`ArtifactSink`."""

    def __init__(self, sink: ArtifactSink, *, save_report: bool = True):
        self.sink = sink
        self.save_report = save_report

    def on_node_complete(
        self, graph: "ExecutableGraph", node: "Node", output: Any
    ) -> None:
        from ..orchestration.nodes import InputNode

        if isinstance(node, InputNode) or not getattr(node, "save_node", False):
            return

        output_config = node.output_config
        if output_config is None:
            return_annotation = node._get_return_annotation(node.action_function)
            output_type = infer_output_type(return_annotation)
            output_config = OutputConfig(
                output_type=output_type,
                output_filename=node.name,
            )
            node.output_config = output_config
        elif output_config.output_type is None:
            return_annotation = node._get_return_annotation(node.action_function)
            output_config.output_type = infer_output_type(return_annotation)

        if output_config.output_type is None:
            raise ValueError(f"Output type is not set for node {node.name}")

        prepared = prepare_output_for_saving(output, output_config.output_type)
        node.output_to_save = prepared
        output_filename = output_config.output_filename or node.name
        self.sink.save(output_filename, prepared, output_config.output_type)

    def on_graph_complete(
        self, graph: "ExecutableGraph", run_result: "RunResult"
    ) -> None:
        if self.save_report:
            self.sink.save("execution_report", graph_execution_report(graph), OutputType.JSON)

    def on_graph_error(
        self, graph: "ExecutableGraph", error: Exception
    ) -> None:
        if not self.save_report:
            return
        try:
            self.sink.save("execution_report", graph_execution_report(graph), OutputType.JSON)
        except Exception:
            logger.exception("Could not save diagnostics for the failed run")
