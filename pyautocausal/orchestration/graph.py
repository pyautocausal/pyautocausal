"""DAG orchestration engine composing NetworkX without inheriting from nx.DiGraph."""

from __future__ import annotations

import copy
import functools
import inspect
import logging
import warnings
from inspect import Parameter, Signature
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Hashable,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Union,
)

import networkx as nx

from .base import Node as BaseNode
from .hooks import ExecutionHook
from .node_state import NodeState
from .result import Result
from .retry import RetryPolicy
from .run_context import RunContext
from .run_result import RunResult

if TYPE_CHECKING:
    from .nodes import DecisionNode, InputNode, Node, RouterNode

logger = logging.getLogger(__name__)
_UNSET = object()


class IncompleteExecutionError(RuntimeError):
    """Execution stalled or encountered previously failed nodes."""


class ExecutableGraph:
    """Directed acyclic execution graph composing an internal ``nx.DiGraph``.

    Runtime concerns (artifact persistence, telemetry, run context) are injected
    via :meth:`configure_runtime` and :class:`ExecutionHook` instances so the
    graph blueprint stays decoupled from persistence backends.
    """

    def __init__(self) -> None:
        self._graph: nx.DiGraph = nx.DiGraph()
        self.logger = logger
        self._input_nodes: Dict[str, "InputNode"] = {}
        self._nodes_by_name: Dict[str, "Node"] = {}

        # Runtime configuration
        self.run_context: Optional[RunContext] = None
        self.output_handler: Optional[Any] = None
        self.save_node_outputs: bool = False
        self._hooks: List[ExecutionHook] = []
        self._persistence_hook: Optional[ExecutionHook] = None
        self.last_run: Optional[RunResult] = None

    # ------------------------------------------------------------------
    # Composed DiGraph read facade
    # ------------------------------------------------------------------

    @property
    def networkx_graph(self) -> nx.DiGraph:
        """Read-oriented access to the underlying NetworkX DiGraph."""
        return self._graph

    @property
    def nodes(self):
        return self._graph.nodes

    @property
    def edges(self):
        return self._graph.edges

    def predecessors(self, node: Any):
        return self._graph.predecessors(node)

    def successors(self, node: Any):
        return self._graph.successors(node)

    def __len__(self) -> int:
        return len(self._graph)

    def __contains__(self, node: Any) -> bool:
        return node in self._graph

    def __iter__(self) -> Iterator[Any]:
        return iter(self._graph)

    def is_dag(self) -> bool:
        return nx.is_directed_acyclic_graph(self._graph)

    def topological_order(self) -> List[Any]:
        return list(nx.topological_sort(self._graph))

    # ------------------------------------------------------------------
    # Runtime & hook configuration
    # ------------------------------------------------------------------

    def add_hook(self, hook: ExecutionHook) -> "ExecutableGraph":
        """Register an execution lifecycle hook."""
        self._hooks.append(hook)
        return self

    def configure_runtime(
        self,
        output_handler: Optional[Any] = None,
        output_path: Optional[Union[Path, str]] = None,
        run_context: Optional[RunContext] = None,
        *,
        sink: Optional[Any] = None,
        hooks: Optional[Sequence[ExecutionHook]] = None,
    ) -> "ExecutableGraph":
        """Configure runtime settings and hooks for graph execution."""
        provided = sum(x is not None for x in (output_handler, output_path, sink))
        if provided > 1:
            raise ValueError("Provide at most one of output_handler, sink, or output_path")

        self.run_context = run_context or RunContext()
        self.save_node_outputs = False

        # Detach any previously auto-attached persistence hook before reconfiguring
        if self._persistence_hook is not None and self._persistence_hook in self._hooks:
            self._hooks.remove(self._persistence_hook)
            self._persistence_hook = None

        chosen_sink = sink if sink is not None else output_handler
        if chosen_sink is not None:
            self.output_handler = chosen_sink
            self.save_node_outputs = True
        elif output_path is not None:
            from ..persistence.sinks import LocalFileSink

            if isinstance(output_path, str):
                output_path = Path(output_path)
            self.output_handler = LocalFileSink(output_path)
            self.save_node_outputs = True
            self.logger.info(f"Local artifact sink created with path {output_path}")
        else:
            self.output_handler = None
            self.logger.warning("No output handler provided, node outputs will not be saved")

        if self.save_node_outputs and self.output_handler is not None:
            from ..persistence.hooks import ArtifactPersistenceHook

            self._persistence_hook = ArtifactPersistenceHook(self.output_handler)
            self._hooks.append(self._persistence_hook)

        if hooks:
            for hook in hooks:
                self.add_hook(hook)

        return self

    @property
    def input_nodes(self) -> Dict[str, "InputNode"]:
        return self._input_nodes

    def get_ready_nodes(self) -> Set[BaseNode]:
        return {
            node
            for node in self.nodes()
            if isinstance(node, BaseNode) and self.is_node_ready(node)
        }

    def get_running_nodes(self) -> Set[BaseNode]:
        return {
            node
            for node in self.nodes()
            if isinstance(node, BaseNode) and node.is_running()
        }

    def is_execution_finished(self) -> bool:
        return self.get_incomplete_nodes() == set()

    def get_incomplete_nodes(self) -> Set[BaseNode]:
        return {
            node
            for node in self.nodes()
            if isinstance(node, BaseNode) and not node.state.is_terminal()
        }

    def save_node_output(self, node: "Node") -> None:
        """Manually save a node output via the configured persistence hook/sink."""
        if self._persistence_hook is not None:
            self._persistence_hook.on_node_complete(self, node, node.get_result_value())
        elif self.save_node_outputs and self.output_handler is not None:
            from ..persistence.hooks import ArtifactPersistenceHook

            ArtifactPersistenceHook(self.output_handler, save_report=False).on_node_complete(
                self, node, node.get_result_value()
            )

    # ------------------------------------------------------------------
    # Execution & Blueprint / RunResult lifecycle
    # ------------------------------------------------------------------

    def reset(self) -> "ExecutableGraph":
        """Clear results and inputs before reusing a graph in-place."""
        from .nodes import DecisionNode, InputNode, RouterNode

        if self.get_running_nodes():
            raise RuntimeError("Cannot reset a graph while nodes are running")
        for node in self.nodes:
            node.state = NodeState.PENDING
            node.output = Result()
            node.output_to_save = None
            node.execution_count = 0
            node.retry_count = 0
            node.result_released = False
            node.error = None
            if hasattr(node, "_evict_forwarded"):
                node._evict_forwarded = False
            if isinstance(node, InputNode):
                node.input_set = False
                node.action_function = lambda: None
            if isinstance(node, DecisionNode):
                node.decision_result = None
            if isinstance(node, RouterNode):
                node.route_result = None
        for _, _, edge in self.edges(data=True):
            edge["traversable"] = True
        self.last_run = None
        return self

    def clone(self) -> "ExecutableGraph":
        """Return a fresh PENDING copy of this graph blueprint and runtime settings."""
        from .nodes import DecisionNode, InputNode, Node as NodeObject, RouterNode

        cloned = ExecutableGraph()
        node_mapping: Dict[Any, Any] = {}

        for node in self.nodes():
            if isinstance(node, InputNode):
                new_node = InputNode(
                    name=node.name,
                    input_dtype=node.input_dtype,
                    retain_result=node.retain_result,
                )
                cloned.add_node_to_graph(new_node)
                cloned._input_nodes[node.name] = new_node
            elif isinstance(node, DecisionNode):
                new_node = DecisionNode(
                    name=node.name,
                    condition=node.condition,
                    node_description=node.node_description,
                    retry_policy=node.retry_policy,
                    retain_result=node.retain_result,
                )
                cloned.add_node_to_graph(new_node)
            elif isinstance(node, RouterNode):
                new_node = RouterNode(
                    name=node.name,
                    selector=node.selector,
                    node_description=node.node_description,
                    retry_policy=node.retry_policy,
                    retain_result=node.retain_result,
                )
                cloned.add_node_to_graph(new_node)
            else:
                new_node = NodeObject(
                    name=node.name,
                    action_function=node.action_function,
                    output_config=copy.deepcopy(node.output_config),
                    save_node=node.save_node,
                    node_description=node.node_description,
                    display_function=node.display_function,
                    retry_policy=node.retry_policy,
                    retain_result=node.retain_result,
                )
                cloned.add_node_to_graph(new_node)
            node_mapping[node] = new_node

        for old_node, new_node in node_mapping.items():
            if isinstance(old_node, DecisionNode):
                new_node._ewt_nodes = {node_mapping[n] for n in old_node._ewt_nodes}
                new_node._ewf_nodes = {node_mapping[n] for n in old_node._ewf_nodes}
            elif isinstance(old_node, RouterNode):
                new_node._route_nodes = {
                    key: {node_mapping[n] for n in targets}
                    for key, targets in old_node._route_nodes.items()
                }

        for u, v, data in self.edges(data=True):
            edge_data = copy.deepcopy(data)
            edge_data["traversable"] = True
            cloned.add_edge(node_mapping[u], node_mapping[v], **edge_data)

        # Preserve runtime configuration on the clone
        cloned.run_context = copy.deepcopy(self.run_context) if self.run_context is not None else None
        cloned.output_handler = self.output_handler
        cloned.save_node_outputs = self.save_node_outputs
        cloned._hooks = []
        cloned._persistence_hook = None
        for hook in self._hooks:
            if hook is self._persistence_hook and self.output_handler is not None:
                from ..persistence.hooks import ArtifactPersistenceHook

                fresh_hook = ArtifactPersistenceHook(
                    self.output_handler,
                    save_report=getattr(hook, "save_report", True),
                )
                cloned._persistence_hook = fresh_hook
                cloned._hooks.append(fresh_hook)
            else:
                cloned._hooks.append(hook)
        return cloned

    def _build_run_result(self, execution_order: List[str]) -> RunResult:
        from .nodes import DecisionNode, RouterNode

        node_states: Dict[str, NodeState] = {}
        outputs: Dict[str, Any] = {}
        errors: Dict[str, Dict[str, Any]] = {}
        decisions: Dict[str, Any] = {}

        for node in self.nodes():
            node_states[node.name] = node.state
            if node.is_completed() and not getattr(node, "result_released", False):
                outputs[node.name] = node.get_result_value()
            if node.error is not None:
                errors[node.name] = dict(node.error)
            if isinstance(node, DecisionNode) and node.decision_result is not None:
                decisions[node.name] = node.decision_result
            elif isinstance(node, RouterNode) and node.route_result is not None:
                decisions[node.name] = node.route_result

        try:
            report_snapshot = self.execution_report()
        except Exception:
            report_snapshot = None

        return RunResult(
            node_states=node_states,
            outputs=outputs,
            errors=errors,
            decisions=decisions,
            execution_order=list(execution_order),
            run_context=copy.deepcopy(self.run_context) if self.run_context is not None else None,
            graph=self,
            _report_snapshot=report_snapshot,
        )

    def _release_consumed_results(self) -> None:
        """Evict in-memory outputs for completed nodes whose consumers have all settled."""
        for node in self.nodes():
            if not node.is_completed() or getattr(node, "result_released", False):
                continue
            retain = getattr(node, "retain_result", True)
            evict_forwarded = getattr(node, "_evict_forwarded", False)
            if retain and not evict_forwarded:
                continue
            if all(
                succ.state.is_terminal()
                or not self.edges[node, succ].get("traversable", True)
                for succ in self.successors(node)
            ):
                if not retain:
                    node.release_result()
                else:
                    node.output = Result()
                    node.output_to_save = None
                    node._evict_forwarded = False

    def _dispatch_node_retry(
        self,
        node: "Node",
        attempt: int,
        retry_error: Exception,
        delay: float,
    ) -> None:
        """Notify registered hooks that ``node`` is about to be retried."""
        for hook in self._hooks:
            hook_fn = getattr(hook, "on_node_retry", None)
            if hook_fn is not None:
                try:
                    hook_fn(self, node, attempt, retry_error, delay)
                except Exception:
                    self.logger.exception("ExecutionHook.on_node_retry failed")

    def execute_graph(self) -> "ExecutableGraph":
        """Execute ready nodes deterministically until every node is terminal."""
        from .nodes import _BranchingNode

        if not self.is_dag():
            raise IncompleteExecutionError("Cannot execute a graph containing a cycle")
        self.validate_node_graph_consistency()

        execution_order: List[str] = []
        for hook in self._hooks:
            hook.on_graph_start(self)

        while True:
            ready = next((node for node in self.nodes if self.is_node_ready(node)), None)
            if ready is None:
                break
            try:
                for hook in self._hooks:
                    hook.on_node_start(self, ready)

                ready.execute(on_retry=functools.partial(self._dispatch_node_retry, ready))
                if isinstance(ready, _BranchingNode):
                    ready._evict_forwarded = any(
                        pred.is_completed()
                        and self.edges[pred, ready].get("traversable", True)
                        and (
                            not getattr(pred, "retain_result", True)
                            or getattr(pred, "_evict_forwarded", False)
                        )
                        for pred in self.predecessors(ready)
                    )
                execution_order.append(ready.name)
                output_value = ready.get_result_value()
                for hook in self._hooks:
                    hook.on_node_complete(self, ready, output_value)
                output_value = None
                self._release_consumed_results()
            except Exception as error:
                if ready.is_completed():
                    ready.mark_failed()
                    ready.error = {
                        "type": type(error).__name__,
                        "message": str(error),
                        "phase": "saving_output",
                    }
                for hook in self._hooks:
                    try:
                        hook.on_node_error(self, ready, error)
                    except Exception:
                        self.logger.exception("ExecutionHook.on_node_error failed")
                for hook in self._hooks:
                    try:
                        hook.on_graph_error(self, error)
                    except Exception:
                        self.logger.exception("ExecutionHook.on_graph_error failed")
                raise

        run_result = self._build_run_result(execution_order)
        self.last_run = run_result

        incomplete = self.get_incomplete_nodes()
        failed = [node.name for node in self.nodes if node.state == NodeState.FAILED]
        if incomplete or failed:
            blocked = {
                node.name: [
                    pred.name
                    for pred in self.predecessors(node)
                    if not (pred.is_completed() or pred.is_passed())
                    or not self.edges[pred, node].get("traversable", True)
                ]
                for node in sorted(incomplete, key=lambda n: n.name)
            }
            err = IncompleteExecutionError(
                f"Graph execution did not finish. Failed nodes: {failed}; "
                f"blocked nodes and prerequisites: {blocked}. "
                "Correct the graph or inputs and call reset() before retrying a failed run."
            )
            for hook in self._hooks:
                try:
                    hook.on_graph_error(self, err)
                except Exception:
                    self.logger.exception("ExecutionHook.on_graph_error failed")
            raise err

        for hook in self._hooks:
            hook.on_graph_complete(self, run_result)
        return self

    def execution_report(self) -> Dict[str, Any]:
        """Return serializable execution diagnostics and analysis provenance."""
        from ..persistence.provenance import graph_execution_report

        return graph_execution_report(self)

    def _bind_external_inputs(self, kwargs: Dict[str, Any]) -> None:
        external_inputs = {
            name: node
            for name, node in self.input_nodes.items()
            if not list(self.predecessors(node))
        }
        missing_inputs = set(external_inputs.keys()) - set(kwargs.keys())
        if missing_inputs:
            raise ValueError(f"Missing values for input nodes: {missing_inputs}")
        extra_inputs = set(kwargs.keys()) - set(external_inputs.keys())
        if extra_inputs:
            raise ValueError(f"Received values for non-existent input nodes: {extra_inputs}")
        for name, value in kwargs.items():
            external_inputs[name].set_input(value)

    def fit(self, **kwargs: Any) -> "ExecutableGraph":
        """Bind external inputs and execute this graph in-place, returning ``self``."""
        self._bind_external_inputs(kwargs)
        self.execute_graph()
        return self

    def run(self, **kwargs: Any) -> RunResult:
        """Execute a fresh clone of this graph blueprint and return a :class:`RunResult`.

        The blueprint graph itself remains untouched in PENDING state so it can
        be reused across multiple runs without calling :meth:`reset`.
        """
        instance = self.clone()
        instance._bind_external_inputs(kwargs)
        instance.execute_graph()
        assert instance.last_run is not None
        return instance.last_run

    # ------------------------------------------------------------------
    # Graph construction, replacement, and subgraph composition
    # ------------------------------------------------------------------

    def get(self, name: str) -> "Node":
        node = self._nodes_by_name.get(name)
        if node is None:
            raise ValueError(f"No node found with name '{name}'")
        return node

    def create_node(
        self,
        name: str,
        action_function: Callable,
        predecessors: Optional[Union[List[str], Dict[str, Union[str, List[str]]]]] = None,
        output_config: Optional[Any] = None,
        save_node: bool = False,
        node_description: str | None = None,
        display_function: Optional[Callable] = None,
        retry_policy: Optional[RetryPolicy] = None,
        retain_result: bool = True,
    ) -> "ExecutableGraph":
        from .nodes import Node as NodeObject

        node = NodeObject(
            name=name,
            action_function=action_function,
            output_config=output_config,
            save_node=save_node,
            display_function=display_function,
            node_description=node_description,
            retry_policy=retry_policy,
            retain_result=retain_result,
        )
        return self.add_node_with_predecessors(node, predecessors)

    def replace_node(
        self,
        name: str,
        action_function: Callable,
        *,
        output_config: Any = _UNSET,
        save_node: Any = _UNSET,
        node_description: Any = _UNSET,
        display_function: Any = _UNSET,
        retry_policy: Any = _UNSET,
        retain_result: Any = _UNSET,
    ) -> "ExecutableGraph":
        """Replace an existing Node's callable in-place while preserving all edges and branches."""
        from .nodes import DecisionNode, InputNode, RouterNode

        node = self.get(name)
        if isinstance(node, (InputNode, DecisionNode, RouterNode)):
            raise TypeError(
                f"Cannot replace {type(node).__name__} '{name}' with replace_node(); "
                "only standard action nodes can be swapped in-place."
            )
        if node.state != NodeState.PENDING:
            raise ValueError(
                f"Cannot replace node '{name}' while in state {node.state.value}; call reset() first."
            )

        if retry_policy is not _UNSET and retry_policy is not None and not isinstance(retry_policy, RetryPolicy):
            raise TypeError(
                f"Node {name}: retry_policy must be a RetryPolicy or None, "
                f"got {type(retry_policy).__name__}"
            )

        new_save = node.save_node if save_node is _UNSET else bool(save_node)
        if output_config is _UNSET:
            new_output_config = None if not new_save else node.output_config
        else:
            new_output_config = output_config
        return_annotation = node._get_return_annotation(action_function)
        node._validate_save_configuration(new_save, return_annotation, new_output_config)
        node.validate_action_function_static(name, action_function)

        node.action_function = action_function
        node.save_node = new_save
        node.output_config = new_output_config
        if node_description is not _UNSET:
            node.node_description = node_description
        else:
            node.node_description = inspect.getdoc(getattr(action_function, "func", action_function))
        if display_function is not _UNSET:
            node.display_function = display_function
        if retry_policy is not _UNSET:
            node.retry_policy = retry_policy
        if retain_result is not _UNSET:
            node.retain_result = bool(retain_result)
        return self

    def add_node_to_graph(self, node: Any, **attr: Any) -> None:
        if not hasattr(node, "name"):
            raise ValueError(f"Node must have a name, got {type(node)}")
        if node.name in self._nodes_by_name:
            raise ValueError(
                f"Cannot add node: a node with name '{node.name}' already exists in the graph"
            )
        if hasattr(node, "graph") and node.graph is not None and node.graph != self:
            raise ValueError(
                f"Cannot add node '{node.name}': node is already part of a different graph"
            )
        node._set_graph_reference(self)
        self._nodes_by_name[node.name] = node
        self._graph.add_node(node, **attr)

    def add_node(self, node: Any, **attr: Any) -> None:
        if hasattr(node, "_set_graph_reference"):
            return self.add_node_to_graph(node, **attr)
        raise ValueError(f"Node must be a Node or subclass, got {type(node)}")

    def create_input_node(
        self,
        name: str,
        input_dtype: type = Any,
        *,
        retain_result: bool = True,
    ) -> "ExecutableGraph":
        from .nodes import InputNode as InputNodeObject

        input_node = InputNodeObject(
            name=name,
            input_dtype=input_dtype,
            retain_result=retain_result,
        )
        self.add_node_to_graph(input_node)
        self._input_nodes[name] = input_node
        return self

    def attach_subgraph(
        self, subgraph: "ExecutableGraph", *wirings: Any
    ) -> "ExecutableGraph":
        """Compose a reusable subgraph into this graph via explicit ``>>`` wirings."""
        return self.merge_with(subgraph, *wirings)

    def merge_with(self, other: "ExecutableGraph", *wirings: Any) -> "ExecutableGraph":
        """Merge another graph into this one with explicit ``source >> target`` wirings."""
        from .nodes import DecisionNode, InputNode, Node as NodeObject, RouterNode

        non_pending_self = [
            node.name
            for node in self.nodes()
            if hasattr(node, "state") and node.state != NodeState.PENDING
        ]
        non_pending_other = [
            node.name
            for node in other.nodes()
            if hasattr(node, "state") and node.state != NodeState.PENDING
        ]
        if non_pending_self:
            raise ValueError(
                "Cannot merge graphs: the following nodes in the source graph "
                f"are not in PENDING state: {non_pending_self}"
            )
        if non_pending_other:
            raise ValueError(
                "Cannot merge graphs: the following nodes in the target graph "
                f"are not in PENDING state: {non_pending_other}"
            )
        if not wirings:
            raise ValueError(
                "At least one wiring (e.g., node1 >> input_node2) must be provided "
                "to ensure graphs are connected"
            )

        targets: Dict[Any, Any] = {}
        for wiring in wirings:
            source, target = wiring
            if source.graph is not self or target.graph is not other:
                raise ValueError(
                    f"Invalid wiring: {source.name} >> {target.name}. "
                    "Source must be from the left graph and target from the right graph"
                )
            if not isinstance(target, InputNode):
                raise ValueError(
                    f"Invalid wiring: {source.name} >> {target.name}. "
                    "Target must be an InputNode"
                )
            if target in targets:
                raise ValueError(
                    f"Cannot add wiring: {source.name} >> {target.name}. "
                    "Target node already has a wiring"
                )
            targets[target] = source

        node_mapping: Dict[Any, Any] = {}
        for node in other.nodes():
            new_name = node.name
            counter = 1
            while new_name in self._nodes_by_name:
                new_name = f"{node.name}_{counter}"
                counter += 1

            if new_name != node.name:
                self.logger.info(
                    f"Renaming node '{node.name}' to '{new_name}' during merge to avoid name conflict"
                )

            if isinstance(node, InputNode):
                if node in targets:
                    def make_pass_function(dtype: Any, param_name: str):
                        def pass_input(**kwargs):
                            return kwargs[param_name]

                        pass_input.__signature__ = Signature(
                            [Parameter(param_name, Parameter.KEYWORD_ONLY, annotation=dtype)]
                        )
                        pass_input.__annotations__ = {param_name: dtype, "return": dtype}
                        pass_input._notebook_passthrough = True
                        return pass_input

                    new_node = NodeObject(
                        name=new_name,
                        action_function=make_pass_function(node.input_dtype, targets[node].name),
                        retain_result=node.retain_result,
                    )
                    self.add_node_to_graph(new_node)
                else:
                    self.create_input_node(
                        new_name,
                        node.input_dtype,
                        retain_result=node.retain_result,
                    )
                node_mapping[node] = self.get(new_name)
            elif isinstance(node, DecisionNode):
                new_node = DecisionNode(
                    name=new_name,
                    condition=node.condition,
                    node_description=node.node_description,
                    retry_policy=node.retry_policy,
                    retain_result=node.retain_result,
                )
                self.add_node_to_graph(new_node)
                node_mapping[node] = new_node
            elif isinstance(node, RouterNode):
                new_node = RouterNode(
                    name=new_name,
                    selector=node.selector,
                    node_description=node.node_description,
                    retry_policy=node.retry_policy,
                    retain_result=node.retain_result,
                )
                self.add_node_to_graph(new_node)
                node_mapping[node] = new_node
            elif isinstance(node, BaseNode):
                new_node = NodeObject(
                    name=new_name,
                    action_function=node.action_function,
                    output_config=copy.deepcopy(node.output_config),
                    save_node=node.save_node,
                    node_description=node.node_description,
                    display_function=node.display_function,
                    retry_policy=node.retry_policy,
                    retain_result=node.retain_result,
                )
                self.add_node_to_graph(new_node)
                node_mapping[node] = new_node
            else:
                raise ValueError(f"Invalid node type: {type(node)}")

        for old_node, new_node in node_mapping.items():
            if isinstance(old_node, DecisionNode):
                new_node._ewt_nodes = {node_mapping[n] for n in old_node._ewt_nodes}
                new_node._ewf_nodes = {node_mapping[n] for n in old_node._ewf_nodes}
            elif isinstance(old_node, RouterNode):
                new_node._route_nodes = {
                    key: {node_mapping[n] for n in target_nodes}
                    for key, target_nodes in old_node._route_nodes.items()
                }

        from .nodes import _BranchingNode

        for u, v, data in other.edges(data=True):
            if u in node_mapping and v in node_mapping:
                new_u = node_mapping[u]
                new_v = node_mapping[v]
                edge_data = copy.deepcopy(data)
                if not isinstance(u, _BranchingNode):
                    original_argument = edge_data.get("output_aliases", {}).get(u.name, u.name)
                    edge_data["output_aliases"] = {new_u.name: original_argument}
                self.add_edge(new_u, new_v, **edge_data)

        for source, target in wirings:
            self.add_edge(source, node_mapping[target])

        return self

    def to_text(self) -> str:
        """Generate a readable text representation of the graph structure."""
        from .nodes import DecisionNode, InputNode, RouterNode

        output = ["Graph Structure:", "=" * 50, "\nNodes:", "-" * 20]
        for node in sorted(self._nodes_by_name.values(), key=lambda n: n.name):
            if isinstance(node, InputNode):
                node_type = "InputNode"
            elif isinstance(node, DecisionNode):
                node_type = "DecisionNode"
            elif isinstance(node, RouterNode):
                node_type = "RouterNode"
            else:
                node_type = "Node"
            state = f"[{node.state.value}]" if hasattr(node, "state") else ""
            output.append(f"{node.name} ({node_type}) {state}")

        output.extend(["\nConnections:", "-" * 20])
        for u, v, data in sorted(self.edges(data=True), key=lambda x: (x[0].name, x[1].name)):
            arg_names = data.get("argument_names")
            arg_name = f" as {arg_names}" if arg_names else ""
            output.append(f"{u.name} -> {v.name}{arg_name}")

        output.extend(["\nExternal Inputs:", "-" * 20])
        for name, node in sorted(self.input_nodes.items()):
            if not list(self.predecessors(node)):
                dtype = getattr(node, "input_dtype", Any)
                dtype_name = getattr(dtype, "__name__", str(dtype))
                output.append(f"{name} (expects {dtype_name})")

        return "\n".join(output)

    def print_graph(self) -> None:
        print(self.to_text())

    def get_node_predecessors(self, node: Any) -> set:
        return set(self.predecessors(node))

    def get_node_successors(self, node: Any) -> set:
        return set(self.successors(node))

    def get_node_explicit_argument_names(self, node: Any) -> set:
        """Return explicit bindings, including names forwarded by branching nodes."""
        from .nodes import _BranchingNode

        names: set[str] = set()
        for predecessor in self.predecessors(node):
            edge = self.edges[predecessor, node]
            bindings = edge.get("argument_names")
            if bindings:
                names.update(bindings)
            elif isinstance(predecessor, _BranchingNode):
                aliases = edge.get("output_aliases", {})
                names.update(
                    aliases.get(name, name)
                    for name in self.get_node_explicit_argument_names(predecessor)
                )
        return names

    def get_node_predecessor_outputs(self, node: Any) -> dict:
        """Collect outputs from completed, traversable immediate predecessors."""
        all_outputs: Dict[str, Any] = {}
        providers: Dict[str, str] = {}
        for predecessor in self.predecessors(node):
            edge = self.edges[predecessor, node]
            if predecessor.is_passed() or not edge.get("traversable", True):
                continue
            if not predecessor.is_completed():
                raise ValueError(
                    f"Predecessor {predecessor.name} is not completed or passed"
                )
            bindings = edge.get("argument_names")
            if bindings:
                value = predecessor.output.get_only_item()
                outputs = {name: value for name in bindings}
            else:
                aliases = edge.get("output_aliases", {})
                outputs = {
                    aliases.get(key, key): value
                    for key, value in predecessor.output.result_dict.items()
                }
            for name, value in outputs.items():
                if name in all_outputs and (bindings or all_outputs[name] is not value):
                    raise ValueError(
                        f"Ambiguous argument '{name}' for node '{node.name}': "
                        f"both '{providers[name]}' and '{predecessor.name}' completed. "
                        "Alternative predecessors must select exactly one value."
                    )
                all_outputs[name] = value
                providers[name] = predecessor.name
        return all_outputs

    def is_node_ready(self, node: Any) -> bool:
        """Check whether a PENDING node has all predecessors settled and an active path."""
        from .nodes import _BranchingNode

        if node.state != NodeState.PENDING:
            return False

        preds = list(self.predecessors(node))
        if not preds:
            return True

        branch_preds = [pred for pred in preds if isinstance(pred, _BranchingNode)]
        has_active_edge = False
        has_active_branch = False
        for pred in preds:
            edge = self.edges[pred, node]
            if not edge.get("traversable", True):
                continue
            if not (pred.is_completed() or pred.is_passed()):
                return False
            if pred.is_completed():
                has_active_edge = True
                if isinstance(pred, _BranchingNode):
                    has_active_branch = True

        if branch_preds and not has_active_branch:
            return False
        return has_active_edge

    def validate_node_graph_consistency(self) -> bool:
        inconsistent = [
            node.name
            for node in self.nodes()
            if hasattr(node, "graph") and node.graph != self
        ]
        if inconsistent:
            raise ValueError(
                "Graph inconsistency detected: the following nodes do not reference this graph: "
                f"{inconsistent}"
            )
        return True

    def can_wire_nodes(self, source: "Node", target: "Node") -> bool:
        import types
        from typing import get_args, get_origin
        from .nodes import InputNode

        if not isinstance(target, InputNode):
            raise ValueError(f"Target node must be an input node, got {type(target)}")

        return_annotation = source._get_return_annotation(source.action_function)
        input_type = target.input_dtype

        if return_annotation is inspect.Parameter.empty or return_annotation is Any:
            warnings.warn(
                f"Cannot validate connection: {source.name} -> {target.name}. "
                f"Node {source.name}'s action function lacks return type annotation."
            )
            return True
        if input_type is Any:
            warnings.warn(
                f"Cannot validate connection: {source.name} -> {target.name}. "
                f"Input node {target.name} accepts Any type."
            )
            return True
        if not isinstance(input_type, type):
            return True

        origin = get_origin(return_annotation)
        if origin is Union or origin is types.UnionType:
            union_args = [arg for arg in get_args(return_annotation) if arg is not type(None)]
            if union_args and all(
                isinstance(get_origin(arg) or arg, type)
                and issubclass(get_origin(arg) or arg, input_type)
                for arg in union_args
            ):
                return True
            if union_args and any(
                isinstance(get_origin(arg) or arg, type)
                and not issubclass(get_origin(arg) or arg, input_type)
                for arg in union_args
            ):
                raise TypeError(
                    f"Type mismatch in connection {source.name} -> {target.name}: "
                    f"Node outputs {return_annotation}, "
                    f"but input node expects {input_type.__name__}"
                )
            return True

        candidate = origin if isinstance(origin, type) else return_annotation
        if not isinstance(candidate, type):
            warnings.warn(
                f"Cannot validate connection: {source.name} -> {target.name}. "
                f"Unresolved return type annotation: {return_annotation!r}."
            )
            return True

        if not issubclass(candidate, input_type):
            raise TypeError(
                f"Type mismatch in connection {source.name} -> {target.name}: "
                f"Node outputs {candidate.__name__}, "
                f"but input node expects {input_type.__name__}"
            )
        return True

    def add_node_with_predecessors(
        self, node: Any, predecessors: Optional[Any]
    ) -> "ExecutableGraph":
        predecessors = predecessors or []
        edges: Dict[str, List[str]] = {}
        if isinstance(predecessors, dict):
            for argument, sources in predecessors.items():
                if isinstance(sources, str):
                    sources = [sources]
                if not sources:
                    raise ValueError(f"No predecessors specified for argument '{argument}'")
                for source in sources:
                    edges.setdefault(source, []).append(argument)
        else:
            edges = {source: [] for source in predecessors}
        for source in edges:
            if source not in self._nodes_by_name:
                raise ValueError(f"Predecessor node {source} not found in graph")
        self.add_node_to_graph(node)
        for source, arguments in edges.items():
            attrs = {"argument_names": arguments} if arguments else {}
            self.add_edge(self.get(source), node, **attrs)
        return self

    def add_edge(self, u: Any, v: Any, **attr: Any) -> None:
        if u not in self or v not in self:
            raise ValueError(
                "Both nodes must be added to this graph before connecting them"
            )
        if u is v or nx.has_path(self._graph, v, u):
            raise ValueError("Adding this dependency would create a cycle")
        attr.setdefault("traversable", True)
        self._graph.add_edge(u, v, **attr)

    def create_decision_node(
        self,
        name: str,
        condition: Callable,
        predecessors: Optional[Union[List[str], Dict[str, Union[str, List[str]]]]] = None,
        save_node: bool = False,
        node_description: Optional[str] = None,
        retry_policy: Optional[RetryPolicy] = None,
        retain_result: bool = True,
    ) -> "ExecutableGraph":
        from .nodes import DecisionNode

        node = DecisionNode(
            name=name,
            condition=condition,
            node_description=node_description,
            retry_policy=retry_policy,
            retain_result=retain_result,
        )
        return self.add_node_with_predecessors(node, predecessors)

    def create_router_node(
        self,
        name: str,
        selector: Callable[..., Hashable],
        predecessors: Optional[Union[List[str], Dict[str, Union[str, List[str]]]]] = None,
        node_description: Optional[str] = None,
        retry_policy: Optional[RetryPolicy] = None,
        retain_result: bool = True,
    ) -> "ExecutableGraph":
        from .nodes import RouterNode

        node = RouterNode(
            name=name,
            selector=selector,
            node_description=node_description,
            retry_policy=retry_policy,
            retain_result=retain_result,
        )
        return self.add_node_with_predecessors(node, predecessors)

    def when_true(self, decision_node_name: str, ewt_node_name: str) -> "ExecutableGraph":
        from .nodes import DecisionNode

        decision_node = self.get(decision_node_name)
        if not isinstance(decision_node, DecisionNode):
            raise ValueError(f"Node '{decision_node_name}' is not a DecisionNode")
        decision_node.add_execute_when_true(self.get(ewt_node_name))
        return self

    def when_false(self, decision_node_name: str, ewf_node_name: str) -> "ExecutableGraph":
        from .nodes import DecisionNode

        decision_node = self.get(decision_node_name)
        if not isinstance(decision_node, DecisionNode):
            raise ValueError(f"Node '{decision_node_name}' is not a DecisionNode")
        decision_node.add_execute_when_false(self.get(ewf_node_name))
        return self

    def when_route(
        self,
        router_node_name: str,
        route_key: Hashable,
        target_node_name: str,
    ) -> "ExecutableGraph":
        from .nodes import RouterNode

        router_node = self.get(router_node_name)
        if not isinstance(router_node, RouterNode):
            raise ValueError(f"Node '{router_node_name}' is not a RouterNode")
        router_node.add_route(route_key, self.get(target_node_name))
        return self

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["run_context"] = None
        state["output_handler"] = None
        state["save_node_outputs"] = False
        state["_hooks"] = []
        state["_persistence_hook"] = None
        state["last_run"] = None
        state.pop("logger", None)
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.logger = logger
