"""Immutable-style snapshot of a single ExecutableGraph execution."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ..core.results import EstimationResult
from .node_state import NodeState
from .run_context import RunContext

if TYPE_CHECKING:
    from .graph import ExecutableGraph


@dataclass
class RunResult:
    """Captures outputs, states, routing decisions, and errors from one graph run."""

    node_states: Dict[str, NodeState] = field(default_factory=dict)
    outputs: Dict[str, Any] = field(default_factory=dict)
    errors: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    decisions: Dict[str, Any] = field(default_factory=dict)
    execution_order: List[str] = field(default_factory=list)
    run_context: Optional[RunContext] = None
    graph: Optional["ExecutableGraph"] = field(default=None, repr=False)
    _report_snapshot: Optional[Dict[str, Any]] = field(default=None, repr=False)

    def get(self, name: str) -> Any:
        """Return the output value of a completed node by name."""
        if name not in self.outputs:
            state = self.node_states.get(name)
            if state is None:
                raise KeyError(f"No node named '{name}' in run result")
            if state == NodeState.COMPLETED:
                raise KeyError(
                    f"Node '{name}' completed with retain_result=False; its output was released"
                )
            raise KeyError(f"Node '{name}' did not complete (state={state.value})")
        return self.outputs[name]

    def state(self, name: str) -> NodeState:
        """Return the terminal state of a node."""
        if name not in self.node_states:
            raise KeyError(f"No node named '{name}' in run result")
        return self.node_states[name]

    def completed_nodes(self) -> List[str]:
        return [name for name, state in self.node_states.items() if state == NodeState.COMPLETED]

    def passed_nodes(self) -> List[str]:
        return [name for name, state in self.node_states.items() if state == NodeState.PASSED]

    def failed_nodes(self) -> List[str]:
        return [name for name, state in self.node_states.items() if state == NodeState.FAILED]

    def estimation_results(self) -> Dict[str, EstimationResult]:
        """Return all completed node outputs that are canonical EstimationResult objects."""
        return {
            name: value
            for name, value in self.outputs.items()
            if isinstance(value, EstimationResult)
        }

    def to_report(self) -> Dict[str, Any]:
        """Return a serializable execution report snapshot for this run."""
        if self._report_snapshot is not None:
            return copy.deepcopy(self._report_snapshot)
        if self.graph is not None:
            return self.graph.execution_report()
        return {
            "run_context": self.run_context.as_dict() if self.run_context else {},
            "execution_order": list(self.execution_order),
            "nodes": {
                name: {
                    "state": state.value,
                    **({"error": self.errors[name]} if name in self.errors else {}),
                    **({"decision_result": self.decisions[name]} if name in self.decisions else {}),
                }
                for name, state in self.node_states.items()
            },
        }
