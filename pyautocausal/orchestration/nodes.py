"""Node abstractions for ExecutableGraph orchestration.

This module intentionally has zero imports from ``pyautocausal.persistence`` or
``pyautocausal.data`` so the DAG engine stays cleanly decoupled.
"""

from __future__ import annotations

import functools
import inspect
import logging
import types
import warnings
from typing import TYPE_CHECKING, Any, Callable, Dict, Hashable, Optional, Set, get_type_hints

import numpy as np

from .node_state import NodeState
from .result import Result
from .retry import RetryPolicy

if TYPE_CHECKING:
    from .graph import ExecutableGraph

logger = logging.getLogger(__name__)


class NodeExecutionError(Exception):
    """Generic wrapper for node execution failures."""

    def __init__(self, message: str, node_name: str, original_exception: Exception):
        super().__init__(message)
        self.node_name = node_name
        self.original_exception = original_exception
        self.original_exception_type = type(original_exception).__name__

    def __str__(self) -> str:
        return (
            f"Error in node '{self.node_name}' "
            f"({self.original_exception_type}): {self.original_exception}"
        )


def is_lambda(func: Any) -> bool:
    """Reliably detect if a callable is a lambda function."""
    return isinstance(func, types.LambdaType) and func.__name__ == "<lambda>"


class Node:
    """Executable unit inside an :class:`ExecutableGraph`."""

    def __init__(
        self,
        name: str,
        action_function: Callable,
        output_config: Optional[Any] = None,
        save_node: bool = False,
        node_description: str | None = None,
        display_function: Optional[Callable] = None,
        retry_policy: Optional[RetryPolicy] = None,
        retain_result: bool = True,
    ):
        self.name = name
        self.graph: Optional[ExecutableGraph] = None
        self.logger = logger

        if retry_policy is not None and not isinstance(retry_policy, RetryPolicy):
            raise TypeError(
                f"Node {name}: retry_policy must be a RetryPolicy or None, "
                f"got {type(retry_policy).__name__}"
            )

        # Validate output configuration without coupling to persistence internals
        return_annotation = self._get_return_annotation(action_function)
        self._validate_save_configuration(save_node, return_annotation, output_config)
        self.save_node = save_node
        self.output_config = output_config
        self.retry_policy = retry_policy
        self.retain_result = bool(retain_result)

        # Ensure action_function is not an unbound instance/class method
        self.validate_action_function_static(name, action_function)

        # Initialize node state and runtime attributes
        self.state = NodeState.PENDING
        self.output = Result()
        self.output_to_save: Any = None
        self.action_function = action_function
        self.execution_count = 0
        self.retry_count = 0
        self.result_released = False
        self.error: Optional[Dict[str, Any]] = None
        self.node_description = (
            node_description
            if node_description is not None
            else inspect.getdoc(getattr(action_function, "func", action_function))
        )
        self.display_function = display_function

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"

    def _set_graph_reference(self, graph: ExecutableGraph) -> None:
        """Set the owning graph reference. Should only be called by ExecutableGraph."""
        if self.graph is not None and self.graph != graph:
            raise ValueError(f"Node {self.name} is already part of a different graph")
        self.graph = graph

    def validate_action_function_static(self, name: str, action_function: Callable) -> None:
        sig = inspect.signature(action_function)
        params = list(sig.parameters.values())
        if params and params[0].name in ("self", "cls"):
            raise ValueError(
                f"Node {name}: action_function must be a static function "
                "(not a method with 'self' or 'cls' as the first argument)."
            )

    def _get_return_annotation(self, action_function: Callable) -> Any:
        target = action_function.func if isinstance(action_function, functools.partial) else action_function
        try:
            hints = get_type_hints(target)
            if "return" in hints:
                return hints["return"]
        except Exception:
            pass
        signature = inspect.signature(action_function)
        return signature.return_annotation

    def __rshift__(self, other: "Node") -> tuple["Node", "Node"]:
        """Wire this node's output into another graph's InputNode via ``>>``."""
        if self.graph is None:
            raise ValueError("Node must be added to a graph before wiring")
        self.graph.can_wire_nodes(self, other)
        return (self, other)

    def _validate_save_configuration(
        self,
        save_node: bool,
        return_annotation: Any,
        output_config: Optional[Any],
    ) -> None:
        if save_node and return_annotation == inspect.Parameter.empty:
            if output_config is None or getattr(output_config, "output_type", None) is None:
                raise ValueError(
                    f"Node {self.name}: When save_node=True, the action function must have a "
                    "return type annotation or you must specify an output_config with an "
                    "explicit output_type.\n\n"
                    "1. Add a return type hint to your function, e.g.:\n"
                    "   def my_function() -> pd.DataFrame:\n"
                    "       return pd.DataFrame(...)\n\n"
                    "2. Or specify an output_config with an output_type, e.g.:\n"
                    "   output_config=OutputConfig(output_type=OutputType.PARQUET)"
                )

        if output_config is not None and not save_node:
            raise ValueError(
                f"Node {self.name}: Cannot specify output_config when save_node is False"
            )

    def _resolve_function_arguments(self, func: Callable, available_args: dict) -> dict:
        """Bind named predecessors first, then legacy single inputs and context.

        An explicit binding is never reassigned to a different parameter. The
        single-input shorthand remains available for unbound edges.
        """
        signature = inspect.signature(func)
        parameters = {
            name: parameter
            for name, parameter in signature.parameters.items()
            if parameter.kind
            not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
        }
        required = {
            name
            for name, parameter in parameters.items()
            if parameter.default is inspect.Parameter.empty
        }
        has_varkeyword = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        explicit = (
            self.graph.get_node_explicit_argument_names(self)
            if self.graph is not None
            else set()
        )
        unknown_explicit = (set(available_args) & explicit) - set(parameters)
        if unknown_explicit and not has_varkeyword:
            raise ValueError(
                f"Explicit bindings do not match parameters in node {self.name}: "
                f"{sorted(unknown_explicit)}"
            )

        arguments = {
            name: value for name, value in available_args.items() if name in parameters
        }
        unused = {
            name: value for name, value in available_args.items() if name not in parameters
        }

        if len(available_args) == 1 and len(unused) == 1:
            source = next(iter(unused))
            target = None
            if source not in explicit:
                if len(required) == 1:
                    target = next(iter(required))
                elif is_lambda(func) and len(parameters) == 1:
                    target = next(iter(parameters))
            if target is not None:
                arguments[target] = unused.pop(source)

        if has_varkeyword:
            arguments.update(unused)

        context = getattr(self.graph, "run_context", None)
        if context is not None:
            as_dict_method = getattr(type(context), "as_dict", None)
            if callable(as_dict_method):
                context_values = as_dict_method(context)
                for name in parameters.keys() - arguments.keys():
                    if name in context_values:
                        arguments[name] = context_values[name]
            else:
                context_values = getattr(context, "__dict__", {}).get("metadata")
                for name in parameters.keys() - arguments.keys():
                    if isinstance(context_values, dict):
                        if name in context_values:
                            arguments[name] = context_values[name]
                    elif hasattr(context, name):
                        value = getattr(context, name)
                        if not callable(value):
                            arguments[name] = value

        missing_required = required - arguments.keys()
        if missing_required:
            function_name = getattr(func, "__name__", type(func).__name__)
            raise ValueError(
                f"Missing required parameters for {function_name} in node {self.name}: "
                f"{missing_required}. Not found in available arguments or run context."
            )
        return arguments

    def _try_recreate_exception_with_node_context(
        self, original_exception: Exception
    ) -> Optional[Exception]:
        """Attempt to recreate the original exception with node context added."""
        try:
            # Duck-typed protocol for domain exceptions (e.g. DataValidationError)
            if hasattr(original_exception, "with_node_context") and callable(
                original_exception.with_node_context
            ):
                return original_exception.with_node_context(self.name).with_traceback(
                    original_exception.__traceback__
                )

            exception_type = type(original_exception)
            sig = inspect.signature(exception_type.__init__)
            params = list(sig.parameters.keys())[1:]
            if len(params) == 1 and params[0] in ("message", "msg", "args"):
                enhanced_message = f"Error in node '{self.name}': {original_exception}"
                return exception_type(enhanced_message).with_traceback(
                    original_exception.__traceback__
                )
            return None
        except Exception:
            return None

    def _unwrap_retry_exception(self, error: Exception) -> Exception:
        """Return the exception evaluated by RetryPolicy and passed to on_node_retry."""
        return error

    def execute(
        self,
        on_retry: Optional[Callable[[int, Exception, float], None]] = None,
    ) -> None:
        """Execute the node's action function, honoring any configured RetryPolicy."""
        policy = self.retry_policy
        attempt = 0
        while True:
            attempt += 1
            self.execution_count += 1
            self.error = None
            self.result_released = False
            try:
                self.mark_running()
                self._execute()
                self.mark_completed()
                return
            except Exception as e:
                should_retry = False
                delay = 0.0
                retry_error = self._unwrap_retry_exception(e)
                if policy is not None:
                    try:
                        should_retry = policy.should_retry(retry_error, attempt)
                        if should_retry:
                            delay = policy.delay_for_attempt(attempt)
                    except Exception as policy_err:
                        self.mark_failed()
                        self.error = {
                            "type": type(policy_err).__name__,
                            "message": str(policy_err),
                            "phase": "retry_policy",
                        }
                        raise

                if should_retry:
                    self.retry_count += 1
                    if on_retry is not None:
                        on_retry(attempt, retry_error, delay)
                    if delay > 0:
                        try:
                            policy.sleep_fn(delay)
                        except BaseException as sleep_err:
                            self.mark_failed()
                            self.error = {
                                "type": type(sleep_err).__name__,
                                "message": str(sleep_err),
                                "phase": "retry_sleep",
                            }
                            raise
                    continue

                self.mark_failed()
                self.error = {"type": type(e).__name__, "message": str(e)}
                for key in ("cleaning_metadata", "cleaning_history"):
                    if hasattr(e, key):
                        self.error[key] = getattr(e, key)

                enhanced_exception = self._try_recreate_exception_with_node_context(e)
                if enhanced_exception is not None:
                    raise enhanced_exception from e
                raise NodeExecutionError(
                    f"Error in node '{self.name}': {e}",
                    self.name,
                    e,
                ).with_traceback(e.__traceback__) from e

    def release_result(self) -> None:
        """Drop this node's in-memory output references once consumers have settled."""
        self.output = Result()
        self.output_to_save = None
        self.result_released = True

    def mark_running(self) -> None:
        self.state = NodeState.RUNNING

    def mark_completed(self) -> None:
        self.state = NodeState.COMPLETED

    def mark_failed(self) -> None:
        self.state = NodeState.FAILED

    def mark_passed(self) -> None:
        """Mark this node as passed (skipped due to control-flow branching)."""
        if self.state == NodeState.PENDING:
            self.state = NodeState.PASSED
            self.logger.info(
                f"Node {self.name} marked as PASSED (skipped due to decision branching)"
            )

    def is_completed(self) -> bool:
        return self.state == NodeState.COMPLETED

    def is_running(self) -> bool:
        return self.state == NodeState.RUNNING

    def is_passed(self) -> bool:
        return self.state == NodeState.PASSED

    def get_result_value(self) -> Any:
        """Return this node's output value from its Result container."""
        if self.output is None or self.output.result_dict is None:
            return None
        return self.output.result_dict.get(self.name)

    def _execute_action_function(self) -> Any:
        predecessor_outputs = self.graph.get_node_predecessor_outputs(self)
        arguments = self._resolve_function_arguments(
            self.action_function, predecessor_outputs
        )
        return self.action_function(**arguments) if arguments else self.action_function()

    def _execute(self) -> None:
        output = self._execute_action_function()
        self.output.update({self.name: output})


class _BranchingNode(Node):
    """Shared base class for control-flow branching nodes (DecisionNode, RouterNode)."""

    def __init__(
        self,
        name: str,
        node_description: str | None = None,
        retry_policy: Optional[RetryPolicy] = None,
        retain_result: bool = True,
    ):
        def passthrough_function(**kwargs):
            return dict(kwargs)

        super().__init__(
            name=name,
            action_function=passthrough_function,
            output_config=None,
            save_node=False,
            node_description=node_description,
            retry_policy=retry_policy,
            retain_result=retain_result,
        )
        self._evict_forwarded = False

    def _unwrap_retry_exception(self, error: Exception) -> Exception:
        """Expose the raw condition/selector exception to RetryPolicy and on_node_retry."""
        if isinstance(error, ValueError) and isinstance(error.__cause__, Exception):
            return error.__cause__
        return error

    def _is_node_unreachable(self, node: Node) -> bool:
        preds = list(self.graph.predecessors(node))
        if not preds:
            return False
        branch_preds = [pred for pred in preds if isinstance(pred, _BranchingNode)]
        if branch_preds and all(
            pred.is_passed()
            or not self.graph.edges[pred, node].get("traversable", True)
            for pred in branch_preds
        ):
            return True
        return all(
            pred.is_passed()
            or not self.graph.edges[pred, node].get("traversable", True)
            for pred in preds
        )

    def mark_unreachable_nodes_as_passed(self) -> None:
        """Propagate non-traversable branches without prematurely skipping multi-predecessor joins."""
        for successor in self.graph.successors(self):
            if successor.state != NodeState.PENDING:
                continue
            if self._is_node_unreachable(successor):
                successor.mark_passed()
                self._mark_downstream_as_passed(successor)

    def _mark_downstream_as_passed(self, node: Node) -> None:
        for successor in self.graph.successors(node):
            if successor.state != NodeState.PENDING:
                continue
            if self._is_node_unreachable(successor):
                successor.mark_passed()
                self._mark_downstream_as_passed(successor)


class DecisionNode(_BranchingNode):
    """Binary control-flow node routing successors to True (EWT) or False (EWF) branches."""

    def __init__(
        self,
        name: str,
        condition: Callable,
        node_description: str | None = None,
        retry_policy: Optional[RetryPolicy] = None,
        retain_result: bool = True,
    ):
        super().__init__(
            name=name,
            node_description=(
                node_description
                if node_description is not None
                else inspect.getdoc(getattr(condition, "func", condition))
            ),
            retry_policy=retry_policy,
            retain_result=retain_result,
        )
        self.condition = condition
        if not callable(condition):
            raise ValueError(
                f"Condition for decision node {self.name} is not a callable function"
            )
        self.condition_signature = inspect.signature(condition)

        if self.condition_signature.return_annotation is inspect.Parameter.empty:
            warnings.warn(
                f"Condition for decision node {self.name} does not have a return type annotation"
            )
        elif self.condition_signature.return_annotation not in (bool, "bool"):
            warnings.warn(
                f"Condition for decision node {self.name} returns a non-boolean value: "
                f"{self.condition_signature.return_annotation}"
            )

        self.decision_result: Optional[bool] = None
        self._ewt_nodes: Set[Node] = set()
        self._ewf_nodes: Set[Node] = set()

    def add_execute_when_true(self, node: Node) -> "DecisionNode":
        self._ewt_nodes.add(node)
        return self

    def add_execute_when_false(self, node: Node) -> "DecisionNode":
        self._ewf_nodes.add(node)
        return self

    def validate_branches(self) -> None:
        if not hasattr(self, "graph") or self.graph is None:
            return

        all_successors = set(self.graph.successors(self))

        overlap = self._ewt_nodes.intersection(self._ewf_nodes)
        if overlap:
            raise ValueError(
                f"Decision node '{self.name}' has successors that are classified as both "
                f"execute_when_true and execute_when_false: {[n.name for n in overlap]}"
            )

        all_classified = self._ewt_nodes.union(self._ewf_nodes)
        missing = all_successors - all_classified
        if missing:
            raise ValueError(
                f"Decision node '{self.name}' has successor nodes that are not classified as "
                f"execute_when_true or execute_when_false: {[n.name for n in missing]}"
            )

        extra = all_classified - all_successors
        if extra:
            raise ValueError(
                f"Decision node '{self.name}' has nodes classified as execute_when_true or "
                f"execute_when_false that are not successors: {[n.name for n in extra]}"
            )

    def condition_satisfied(self) -> bool:
        predecessor_outputs = self.graph.get_node_predecessor_outputs(self)
        try:
            arguments = self._resolve_function_arguments(
                self.condition, predecessor_outputs
            )
            condition_result = self.condition(**arguments)
        except Exception as e:
            raise ValueError(
                f"Error evaluating condition for node {self.name}: {e}"
            ) from e
        if not isinstance(condition_result, (bool, np.bool_)):
            raise ValueError(
                f"Condition for node {self.name} returned a non-boolean value: "
                f"{condition_result}"
            )
        return bool(condition_result)

    def get_result_value(self) -> Any:
        """Return the boolean decision outcome for this DecisionNode."""
        return self.decision_result

    def _execute(self) -> None:
        self.validate_branches()
        forwarded = super()._execute_action_function()
        condition_result = self.condition_satisfied()
        self.output = Result(forwarded)
        self.decision_result = condition_result
        self.logger.info(
            f"Decision node '{self.name}': condition evaluated to {condition_result}"
        )

        active_set = self._ewt_nodes if condition_result else self._ewf_nodes
        for successor in self.graph.successors(self):
            edge = self.graph.edges[self, successor]
            edge["traversable"] = successor in active_set

        self.mark_unreachable_nodes_as_passed()


class RouterNode(_BranchingNode):
    """Multi-way control-flow node routing successors by discrete route keys."""

    def __init__(
        self,
        name: str,
        selector: Callable[..., Hashable],
        node_description: str | None = None,
        retry_policy: Optional[RetryPolicy] = None,
        retain_result: bool = True,
    ):
        super().__init__(
            name=name,
            node_description=(
                node_description
                if node_description is not None
                else inspect.getdoc(getattr(selector, "func", selector))
            ),
            retry_policy=retry_policy,
            retain_result=retain_result,
        )
        if not callable(selector):
            raise ValueError(
                f"Selector for router node {self.name} is not a callable function"
            )
        self.selector = selector
        self.route_result: Optional[Hashable] = None
        self._route_nodes: Dict[Hashable, Set[Node]] = {}

    @property
    def decision_result(self) -> Optional[Hashable]:
        """Alias exposing the selected route key alongside DecisionNode results."""
        return self.route_result

    @decision_result.setter
    def decision_result(self, value: Optional[Hashable]) -> None:
        self.route_result = value

    def add_route(self, route_key: Hashable, node: Node) -> "RouterNode":
        self._route_nodes.setdefault(route_key, set()).add(node)
        return self

    def routes_for(self, node: Node) -> list[Hashable]:
        return [key for key, nodes in self._route_nodes.items() if node in nodes]

    def validate_branches(self) -> None:
        if not hasattr(self, "graph") or self.graph is None:
            return
        all_successors = set(self.graph.successors(self))
        all_classified: Set[Node] = set().union(*self._route_nodes.values()) if self._route_nodes else set()

        missing = all_successors - all_classified
        if missing:
            raise ValueError(
                f"Router node '{self.name}' has unclassified successor nodes: "
                f"{[n.name for n in missing]}"
            )
        extra = all_classified - all_successors
        if extra:
            raise ValueError(
                f"Router node '{self.name}' has route targets that are not successors: "
                f"{[n.name for n in extra]}"
            )

    def select_route(self) -> Hashable:
        predecessor_outputs = self.graph.get_node_predecessor_outputs(self)
        try:
            arguments = self._resolve_function_arguments(
                self.selector, predecessor_outputs
            )
            selected = self.selector(**arguments)
        except Exception as e:
            raise ValueError(
                f"Error evaluating selector for router node {self.name}: {e}"
            ) from e
        if selected not in self._route_nodes:
            raise ValueError(
                f"Router node '{self.name}' selected unknown route {selected!r}; "
                f"registered routes are {sorted(self._route_nodes.keys(), key=repr)}"
            )
        return selected

    def get_result_value(self) -> Any:
        """Return the selected route key for this RouterNode."""
        return self.route_result

    def _execute(self) -> None:
        self.validate_branches()
        forwarded = super()._execute_action_function()
        selected_route = self.select_route()
        self.output = Result(forwarded)
        self.route_result = selected_route
        self.logger.info(
            f"Router node '{self.name}': selected route {selected_route!r}"
        )

        active_set = self._route_nodes[selected_route]
        for successor in self.graph.successors(self):
            edge = self.graph.edges[self, successor]
            edge["traversable"] = successor in active_set

        self.mark_unreachable_nodes_as_passed()


class InputNode(Node):
    """A node that accepts external input and passes it to its successors."""

    def __init__(
        self,
        name: str,
        input_dtype: type = Any,
        *,
        retain_result: bool = True,
    ):
        self.input_dtype = input_dtype
        super().__init__(name, action_function=lambda: None, retain_result=retain_result)
        self.input_set = False

    def set_input(self, value: Any) -> None:
        if self.input_set:
            raise ValueError(f"Input value for node '{self.name}' has already been set")

        if self.input_dtype is not Any and not isinstance(value, self.input_dtype):
            raise TypeError(
                f"Input value for node '{self.name}' must be of type "
                f"{self.input_dtype.__name__}, got {type(value).__name__}"
            )

        self.action_function = lambda: value
        self.input_set = True

    def release_result(self) -> None:
        super().release_result()
        self.action_function = lambda: None

    def _execute(self) -> None:
        if not self.input_set:
            raise ValueError(f"Input value for node '{self.name}' has not been set")
        super()._execute()
