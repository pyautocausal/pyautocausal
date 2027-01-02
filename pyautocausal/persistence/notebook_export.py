"""Jupyter notebook exporter for executed PyAutoCausal graphs.

``nbformat`` is an optional dependency installed with ``pyautocausal[notebooks]``.
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
from enum import Enum
import functools
import importlib
import importlib.util
import inspect
import json
import logging
from pathlib import Path
import textwrap
from types import MappingProxyType
from collections.abc import Mapping
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from ..core.results import (
    EffectEstimate,
    EstimationResult,
    _ci_header_and_cell,
    _escape_md,
    _fmt_number,
    _uniform_ci_pct,
)
from ..orchestration.graph import ExecutableGraph
from ..orchestration.nodes import DecisionNode, InputNode, Node, RouterNode, _BranchingNode
from ..orchestration.run_result import RunResult
from .notebook_runner import convert_notebook_to_html, run_notebook_and_create_html
from .visualizer import visualize_graph

logger = logging.getLogger(__name__)

_EVENT_STUDY_CAPABILITIES = frozenset({"event_study", "group_time"})
_EVENT_STUDY_ESTIMAND_TOKENS = ("dynamic", "event_time", "event_study", "group_time", "cohort")
_EXEC_SUMMARY_MAX_ROWS_PER_NODE = 15


def _is_event_study_effect(eff: EffectEstimate) -> bool:
    estimand = (eff.estimand or "").lower()
    return any(token in estimand for token in _EVENT_STUDY_ESTIMAND_TOKENS)


def _select_executive_summary_effects(
    result: EstimationResult,
    *,
    max_rows: int = _EXEC_SUMMARY_MAX_ROWS_PER_NODE,
) -> Tuple[List[EffectEstimate], int, int]:
    """Select concise Executive Summary effects for an ``EstimationResult``.

    Returns ``(displayed_effects, overflow_count, omitted_dynamic_count)``.
    Event-study / group-time results stay concise (displaying ``primary_effect``
    with a count of dynamic/group effects), while multi-arm / multi-comparison
    results surface all non-event-study effects up to ``max_rows``.
    """
    has_event_cap = bool(result.capabilities & _EVENT_STUDY_CAPABILITIES)
    if has_event_cap:
        if result.primary_effect is not None:
            extra = (
                len(result.effects) - 1
                if result.primary_effect in result.effects
                else len(result.effects)
            )
            return [result.primary_effect], 0, max(0, extra)
        return [], 0, len(result.effects)

    non_event_effects = [eff for eff in result.effects if not _is_event_study_effect(eff)]
    event_effects = [eff for eff in result.effects if _is_event_study_effect(eff)]

    candidates: List[EffectEstimate] = []
    if result.primary_effect is not None and result.primary_effect not in non_event_effects:
        candidates.append(result.primary_effect)
    candidates.extend(non_event_effects)

    overflow = max(0, len(candidates) - max_rows)
    return candidates[:max_rows], overflow, len(event_effects)


def _require_nbformat():
    try:
        import nbformat
        from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
    except ImportError as exc:
        raise ImportError(
            "Notebook export requires nbformat. "
            "Install with: pip install 'pyautocausal[notebooks]'"
        ) from exc
    return nbformat, new_notebook, new_code_cell, new_markdown_cell


class NotebookExporter:
    """Exports an executed graph to a linear, replayable Jupyter notebook."""

    def __init__(
        self,
        graph: Union[ExecutableGraph, RunResult],
        *,
        portable_packages: Sequence[str] = ("pyautocausal",),
    ):
        if isinstance(graph, RunResult):
            if graph.graph is None:
                raise ValueError("RunResult is not attached to an ExecutableGraph")
            graph = graph.graph
        self.graph = graph
        self.portable_packages = tuple(portable_packages)
        self.nb = None
        self._var_names: Dict[str, str] = {}
        self._imported_symbols: Dict[str, str] = {}
        self.needed_imports: set[str] = set()
        self.compact = False

    def _register_portable_import(self, module: str, name: str, *, fallback_suffix: str = "") -> str:
        """Import ``name`` from ``module``, using a clean name unless it collides."""
        target = f"{module}.{name}"
        existing = self._imported_symbols.get(name)
        if existing is None:
            self._imported_symbols[name] = target
            self.needed_imports.add(f"from {module} import {name}")
            return name
        if existing == target:
            return name
        alias = f"_{fallback_suffix}_{name}" if fallback_suffix else f"_{module.replace('.', '_')}_{name}"
        self._imported_symbols[alias] = target
        self.needed_imports.add(f"from {module} import {name} as {alias}")
        return alias

    @staticmethod
    def _unwrap_partial(func: Callable) -> Tuple[Callable, Tuple[Any, ...], Dict[str, Any]]:
        """Unwrap single or nested ``functools.partial`` callables."""
        args_parts: List[Tuple[Any, ...]] = []
        kwargs: Dict[str, Any] = {}
        base = func
        while isinstance(base, functools.partial):
            if base.args:
                args_parts.append(base.args)
            if base.keywords:
                for k, v in base.keywords.items():
                    kwargs.setdefault(k, v)
            base = base.func
        bound_args: Tuple[Any, ...] = ()
        for part in reversed(args_parts):
            bound_args = bound_args + part
        return base, bound_args, kwargs

    def _create_executive_summary(self, new_markdown_cell) -> None:
        """Add a concise executive summary table of estimation results and warnings."""
        effect_entries: List[Tuple[str, str, EffectEstimate]] = []
        summary_notes: List[str] = []
        warnings_seen: List[str] = []
        seen_warn_set: set[str] = set()

        for node in self._get_topological_order():
            if not node.is_completed() or getattr(node, "result_released", False):
                continue
            value = node.get_result_value()
            if isinstance(value, EstimationResult):
                displayed, overflow, omitted_dynamic = _select_executive_summary_effects(value)
                for eff in displayed:
                    effect_entries.append((node.name, value.method, eff))
                if overflow > 0:
                    summary_notes.append(
                        f"... and {overflow} more effect(s) in `{_escape_md(node.name)}` "
                        "(see node output below)."
                    )
                if omitted_dynamic > 0:
                    verb = "also contains" if displayed else "contains"
                    summary_notes.append(
                        f"`{_escape_md(node.name)}` {verb} {omitted_dynamic} "
                        "dynamic/group effect(s) (see node output below)."
                    )
                node_warnings = value.diagnostics.get("warnings")
                if isinstance(node_warnings, Sequence) and not isinstance(node_warnings, (str, bytes)):
                    for w in node_warnings:
                        ws = str(w)
                        if ws not in seen_warn_set:
                            seen_warn_set.add(ws)
                            warnings_seen.append(f"`{_escape_md(node.name)}`: {_escape_md(ws)}")
            elif isinstance(value, Mapping):
                node_warnings = value.get("warnings")
                if isinstance(node_warnings, Sequence) and not isinstance(node_warnings, (str, bytes)):
                    for w in node_warnings:
                        ws = str(w)
                        if ws not in seen_warn_set:
                            seen_warn_set.add(ws)
                            warnings_seen.append(f"`{_escape_md(node.name)}`: {_escape_md(ws)}")

        ctx_lines: List[str] = []
        if self.graph.run_context is not None:
            raw_ctx = (
                self.graph.run_context.as_dict()
                if hasattr(self.graph.run_context, "as_dict")
                else getattr(self.graph.run_context, "metadata", {})
            )
            if isinstance(raw_ctx, Mapping):
                for key in (
                    "workflow",
                    "outcome_col",
                    "treatment_col",
                    "unit_col",
                    "time_col",
                    "method",
                    "estimand",
                    "control_arm",
                    "denominator_col",
                    "cluster_col",
                ):
                    val = raw_ctx.get(key)
                    if val is not None and val != "" and val != ():
                        ctx_lines.append(f"`{_escape_md(key)}`={_escape_md(repr(val))}")

        if not effect_entries and not summary_notes and not ctx_lines and not warnings_seen:
            return

        lines = ["## Executive Summary", ""]
        if ctx_lines:
            lines.append("**Configuration:** " + " · ".join(ctx_lines))
            lines.append("")
        if effect_entries:
            uniform_pct = _uniform_ci_pct([eff for _, _, eff in effect_entries])
            ci_header = f"{uniform_pct}% CI" if uniform_pct is not None else "CI"
            lines.append(
                f"| Node | Method | Estimand | Estimate | SE | {ci_header} | p-value | Status |"
            )
            lines.append("|---|---|---|---:|---:|---|---:|---|")
            for node_name, method_name, eff in effect_entries:
                label = eff.label or eff.estimand
                if eff.label and eff.label != eff.estimand:
                    label = f"{eff.label} ({eff.estimand})"
                ci_cell = _ci_header_and_cell(eff, uniform_ci_pct=uniform_pct)
                lines.append(
                    f"| `{_escape_md(node_name)}` | `{_escape_md(method_name)}` | {_escape_md(label)} "
                    f"| {_fmt_number(eff.estimate)} | {_fmt_number(eff.se)} "
                    f"| {ci_cell} | {_fmt_number(eff.p_value, is_pvalue=True)} "
                    f"| `{_escape_md(eff.inference_status.value)}` |"
                )
            lines.append("")
        if summary_notes:
            for note in summary_notes:
                lines.append(f"*{note}*")
            lines.append("")
        if warnings_seen:
            lines.append("**Diagnostic Warnings:**")
            for w in warnings_seen:
                lines.append(f"- {w}")
            lines.append("")

        self.nb.cells.append(new_markdown_cell("\n".join(lines).rstrip()))

    def _get_topological_order(self) -> List[Node]:
        """Get a valid sequential order of nodes for the notebook."""
        return self.graph.topological_order()

    def _create_header(self, new_markdown_cell) -> None:
        header = "# Causal Analysis Pipeline\n\n"
        header += "This notebook was automatically generated from a PyAutoCausal pipeline execution.\n\n"

        counts: Dict[str, int] = {}
        for node in self.graph.nodes:
            counts[node.state.value] = counts.get(node.state.value, 0) + 1
        header += (
            "Original execution: "
            + ", ".join(f"{count} {state}" for state, count in sorted(counts.items()))
            + ".\n\n"
        )
        header += (
            "Execution diagnostics, settings, sample information and package versions appear at the end.\n"
        )
        self.nb.cells.append(new_markdown_cell(header))

    def _create_imports_cell(self, cell_index: int, new_code_cell) -> None:
        all_imports = "\n".join(sorted(self.needed_imports))
        self.nb.cells.insert(cell_index, new_code_cell(all_imports))

    def _get_function_imports(self, func: Callable) -> None:
        """Extract import statements needed for a given function."""
        try:
            module = inspect.getmodule(func)
            import_mapping: Dict[str, str] = {}

            try:
                module_source = inspect.getsource(module)
                module_tree = ast.parse(module_source)

                for node in ast.walk(module_tree):
                    if isinstance(node, ast.ImportFrom):
                        module_name = node.module or ""
                        if node.level > 0:
                            pkg = getattr(module, "__package__", None)
                            if pkg:
                                try:
                                    module_name = importlib.util.resolve_name(
                                        "." * node.level + module_name, pkg
                                    )
                                except ValueError:
                                    continue
                            else:
                                continue
                        if not module_name:
                            continue
                        for alias in node.names:
                            name = alias.name
                            asname = alias.asname or name
                            if alias.asname:
                                import_mapping[asname] = f"from {module_name} import {name} as {asname}"
                            else:
                                import_mapping[name] = f"from {module_name} import {name}"
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            name = alias.name
                            asname = alias.asname or name
                            if alias.asname:
                                import_mapping[asname] = f"import {name} as {asname}"
                            else:
                                import_mapping[name] = f"import {name}"
            except Exception:
                pass

            source = textwrap.dedent(inspect.getsource(func))
            tree = ast.parse(source)
            bound_names: set[str] = set()
            used_names: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    bound_names.add(node.name)
                    all_args = [
                        *node.args.posonlyargs,
                        *node.args.args,
                        *node.args.kwonlyargs,
                    ]
                    if node.args.vararg is not None:
                        all_args.append(node.args.vararg)
                    if node.args.kwarg is not None:
                        all_args.append(node.args.kwarg)
                    for arg in all_args:
                        bound_names.add(arg.arg)
                elif isinstance(node, ast.Lambda):
                    all_args = [
                        *node.args.posonlyargs,
                        *node.args.args,
                        *node.args.kwonlyargs,
                    ]
                    if node.args.vararg is not None:
                        all_args.append(node.args.vararg)
                    if node.args.kwarg is not None:
                        all_args.append(node.args.kwarg)
                    for arg in all_args:
                        bound_names.add(arg.arg)
                elif isinstance(node, ast.Name):
                    if isinstance(node.ctx, (ast.Store, ast.Del)):
                        bound_names.add(node.id)
                    elif isinstance(node.ctx, ast.Load):
                        used_names.add(node.id)
                elif isinstance(node, ast.ExceptHandler) and node.name:
                    bound_names.add(node.name)
                elif isinstance(node, ast.alias):
                    bound_names.add(node.asname or node.name.split(".")[0])
                elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    used_names.add(node.value.id)

            builtin_names = set(dir(builtins))
            module_name = getattr(module, "__name__", None) if module is not None else None
            for name in used_names - bound_names:
                if name in ("self", "cls") or name in builtin_names:
                    continue
                if name in import_mapping:
                    self.needed_imports.add(import_mapping[name])
                    continue
                if module is not None and hasattr(module, name):
                    obj = getattr(module, name)
                    if inspect.ismodule(obj):
                        if obj.__name__ != "__main__":
                            self.needed_imports.add(f"import {obj.__name__}")
                    elif hasattr(obj, "__module__") and obj.__module__:
                        obj_module = obj.__module__
                        if obj_module in ("builtins", "__main__"):
                            continue
                        try:
                            if inspect.isclass(obj) or inspect.isfunction(obj) or callable(obj):
                                self.needed_imports.add(f"from {obj_module} import {name}")
                            elif module_name and module_name != "__main__":
                                self.needed_imports.add(f"from {module_name} import {name}")
                        except Exception:
                            self.needed_imports.add(f"import {obj_module}")
                    elif module_name and module_name != "__main__":
                        # Import module-level constants/globals from importable modules
                        self.needed_imports.add(f"from {module_name} import {name}")
        except Exception as e:
            self.needed_imports.add(f"# Import analysis failed: {str(e)}")

    def _portable_callable_name(self, func: Callable, node_name: str) -> Optional[str]:
        """Return imported symbol name if ``func`` lives in a configured portable package."""
        base_func, _, _ = self._unwrap_partial(func)
        module = getattr(base_func, "__module__", "")
        name = getattr(base_func, "__name__", "")
        if not module or not name or not name.isidentifier() or not self._is_portable_module(module):
            return None
        try:
            resolved = getattr(importlib.import_module(module), name, None)
        except Exception:
            return None
        if resolved is base_func:
            alias = f"_{node_name}_implementation"
            self.needed_imports.add(f"from {module} import {name} as {alias}")
            return alias
        return None

    def _format_function_definition(self, node: Node) -> str:
        """Format the function definition for a node (empty string for direct portable imports)."""
        if isinstance(node, InputNode):
            return ""

        if isinstance(node, DecisionNode):
            func = node.condition
        elif isinstance(node, RouterNode):
            func = node.selector
        else:
            func = node.action_function

        if getattr(func, "_notebook_passthrough", False):
            return f"def {node.name}_function(**kwargs):\n    return next(iter(kwargs.values()))"

        if self._portable_callable_name(func, node.name) is not None:
            return ""

        base_func, _, _ = self._unwrap_partial(func)
        self._get_function_imports(base_func)

        source = textwrap.dedent(inspect.getsource(base_func))
        if getattr(base_func, "__name__", None) == "<lambda>":
            candidates = [
                item for item in ast.walk(ast.parse(source)) if isinstance(item, ast.Lambda)
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"Cannot unambiguously export lambda in node '{node.name}'; use a named function"
                )
            expression = ast.unparse(candidates[0])
            return (
                f"def {node.name}_function(*args, **kwargs):\n"
                f"    return ({expression})(*args, **kwargs)"
            )

        return source.strip()

    def _is_portable_module(self, module: str) -> bool:
        if not module:
            return False
        return any(
            module == pkg or module.startswith(f"{pkg}.")
            for pkg in self.portable_packages
        )

    def _get_function_name_from_string(self, function_string: str) -> str:
        try:
            tree = ast.parse(function_string)
            for stmt in tree.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    return stmt.name
        except SyntaxError:
            pass
        return function_string.split("def")[1].split("(")[0].strip()

    def _predecessor_output_expressions(self, node: Node) -> Dict[str, str]:
        """Resolve forwarded values and edge bindings as execution does."""
        available: Dict[str, str] = {}
        for predecessor in self.graph.predecessors(node):
            edge = self.graph.edges[predecessor, node]
            if not predecessor.is_completed() or not edge.get("traversable", True):
                continue
            if isinstance(predecessor, _BranchingNode):
                outputs = self._predecessor_output_expressions(predecessor)
            else:
                outputs = {predecessor.name: f"{predecessor.name}_output"}
            bindings = edge.get("argument_names")
            if bindings:
                if len(outputs) != 1:
                    raise ValueError(
                        f"Bound predecessor '{predecessor.name}' must provide exactly one value"
                    )
                expression = next(iter(outputs.values()))
                outputs = {argument: expression for argument in bindings}
            else:
                aliases = edge.get("output_aliases", {})
                outputs = {
                    aliases.get(name, name): expression
                    for name, expression in outputs.items()
                }
            available.update(outputs)
        return available

    def _context_value_expression(
        self, value: Any, *, _seen: frozenset[int] = frozenset()
    ) -> str:
        """Create a typed literal expression for run-context values without pickling."""
        import datetime
        import math
        from zoneinfo import ZoneInfo

        import numpy as np
        import pandas as pd

        if value is None or type(value) in (str, bytes, bool, int):
            return repr(value)
        if type(value) in (float, complex):
            components = (value.real, value.imag) if isinstance(value, complex) else (value,)
            if not all(math.isfinite(component) for component in components):
                raise ValueError("Non-finite run-context numbers are not supported")
            return repr(value)
        if value is pd.NA or value is pd.NaT:
            self.needed_imports.add("import pandas as _pac_pandas")
            return "_pac_pandas.NA" if value is pd.NA else "_pac_pandas.NaT"
        if isinstance(value, (pd.Timestamp, pd.Timedelta)):
            self.needed_imports.add("import pandas as _pac_pandas")
            if isinstance(value, pd.Timestamp):
                timezone = self._context_value_expression(value.tz)
                ticks = int(value.asm8.view("i8"))
                unit = np.datetime_data(value.asm8.dtype)[0]
                return f"_pac_pandas.Timestamp({ticks}, unit={unit!r}, tz={timezone})"
            ticks = int(value.asm8.view("i8"))
            unit = np.datetime_data(value.asm8.dtype)[0]
            return f"_pac_pandas.Timedelta({ticks}, unit={unit!r})"
        if isinstance(value, ZoneInfo):
            self.needed_imports.add("import zoneinfo as _pac_zoneinfo")
            return f"_pac_zoneinfo.ZoneInfo({value.key!r})"
        if isinstance(value, datetime.timezone):
            self.needed_imports.add("import datetime as _pac_datetime")
            offset = self._context_value_expression(value.utcoffset(None))
            return f"_pac_datetime.timezone({offset}, {value.tzname(None)!r})"
        if isinstance(value, datetime.tzinfo) and type(value).__module__.startswith("pytz"):
            self.needed_imports.add("import pytz as _pac_pytz")
            if getattr(value, "zone", None) is None:
                raise TypeError(f"Unsupported run-context timezone: {type(value).__name__}")
            return f"_pac_pytz.timezone({value.zone!r})"
        if type(value) is datetime.datetime:
            self.needed_imports.add("import datetime as _pac_datetime")
            timezone = self._context_value_expression(value.tzinfo)
            if value.tzinfo is not None and value.utcoffset() is not None:
                utc = value.astimezone(datetime.timezone.utc)
                round_trip = utc.astimezone(value.tzinfo)
                if (
                    round_trip.replace(tzinfo=None) != value.replace(tzinfo=None)
                    or round_trip.utcoffset() != value.utcoffset()
                ):
                    raise ValueError(
                        "Nonexistent or inconsistent local datetime cannot be replayed; "
                        "normalize it through UTC before using it as run context"
                    )
                parts = (
                    utc.year,
                    utc.month,
                    utc.day,
                    utc.hour,
                    utc.minute,
                    utc.second,
                    utc.microsecond,
                )
                return (
                    f"_pac_datetime.datetime({', '.join(map(str, parts))}, "
                    f"tzinfo=_pac_datetime.timezone.utc).astimezone({timezone})"
                    f".replace(fold={value.fold})"
                )
            parts = (
                value.year,
                value.month,
                value.day,
                value.hour,
                value.minute,
                value.second,
                value.microsecond,
            )
            return (
                f"_pac_datetime.datetime({', '.join(map(str, parts))}, "
                f"tzinfo={timezone}, fold={value.fold})"
            )
        if type(value) is datetime.date:
            self.needed_imports.add("import datetime as _pac_datetime")
            return f"_pac_datetime.date({value.year}, {value.month}, {value.day})"
        if type(value) is datetime.timedelta:
            self.needed_imports.add("import datetime as _pac_datetime")
            return (
                f"_pac_datetime.timedelta(days={value.days}, seconds={value.seconds}, "
                f"microseconds={value.microseconds})"
            )
        if type(value) is np.ndarray or isinstance(value, np.generic):
            array = np.asarray(value)
            if (
                array.dtype.hasobject
                or array.dtype.fields is not None
                or (array.dtype.kind == "f" and array.dtype.itemsize > 8)
                or (array.dtype.kind == "c" and array.dtype.itemsize > 16)
            ):
                raise TypeError(f"Unsupported run-context NumPy dtype: {array.dtype}")
            self.needed_imports.add("import numpy as _pac_numpy")
            values = (
                array.astype("int64") if array.dtype.kind in "mM" else array
            ).ravel().tolist()
            contents = self._context_value_expression(values)
            expression = (
                f"_pac_numpy.array({contents}, dtype={array.dtype.str!r})"
                f".reshape({array.shape!r})"
            )
            return expression + "[()]" if isinstance(value, np.generic) else expression
        if type(value) is tuple:
            if id(value) in _seen:
                raise ValueError("Circular reference detected while exporting tuple")
            next_seen = _seen | {id(value)}
            contents = ", ".join(
                self._context_value_expression(item, _seen=next_seen) for item in value
            )
            return "(" + contents + ("," if len(value) == 1 else "") + ")"
        if type(value) is list:
            if id(value) in _seen:
                raise ValueError("Circular reference detected while exporting list")
            next_seen = _seen | {id(value)}
            return (
                "["
                + ", ".join(self._context_value_expression(item, _seen=next_seen) for item in value)
                + "]"
            )
        if type(value) in (dict, MappingProxyType):
            if id(value) in _seen:
                raise ValueError(
                    f"Circular reference detected while exporting {type(value).__name__}"
                )
            next_seen = _seen | {id(value)}
            return (
                "{"
                + ", ".join(
                    f"{self._context_value_expression(key, _seen=next_seen)}: "
                    f"{self._context_value_expression(item, _seen=next_seen)}"
                    for key, item in value.items()
                )
                + "}"
            )
        if type(value) is set:
            if not value:
                return "set()"
            if id(value) in _seen:
                raise ValueError("Circular reference detected while exporting set")
            next_seen = _seen | {id(value)}
            items = [self._context_value_expression(item, _seen=next_seen) for item in value]
            return "{" + ", ".join(sorted(items)) + "}"
        if type(value) is frozenset:
            if id(value) in _seen:
                raise ValueError("Circular reference detected while exporting frozenset")
            next_seen = _seen | {id(value)}
            items = [self._context_value_expression(item, _seen=next_seen) for item in value]
            return "frozenset([" + ", ".join(sorted(items)) + "])"
        if isinstance(value, Path):
            path_cls = self._register_portable_import("pathlib", "Path")
            return f"{path_cls}({str(value)!r})"
        if isinstance(value, Enum):
            cls = type(value)
            if self._is_portable_module(cls.__module__):
                try:
                    resolved = getattr(importlib.import_module(cls.__module__), cls.__name__, None)
                except Exception:
                    resolved = None
                if resolved is cls:
                    enum_name = self._register_portable_import(cls.__module__, cls.__name__)
                    if value.name and value.name.isidentifier():
                        return f"{enum_name}.{value.name}"
                    return f"{enum_name}({self._context_value_expression(value.value, _seen=_seen)})"
            return self._context_value_expression(value.value, _seen=_seen)
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            if id(value) in _seen:
                raise ValueError(
                    f"Circular reference detected while exporting {type(value).__name__}"
                )
            cls = type(value)
            if self._is_portable_module(cls.__module__):
                try:
                    resolved = getattr(importlib.import_module(cls.__module__), cls.__name__, None)
                except Exception:
                    resolved = None
                if resolved is cls:
                    next_seen = _seen | {id(value)}
                    cls_name = self._register_portable_import(cls.__module__, cls.__name__)
                    field_parts: List[str] = []
                    for f in dataclasses.fields(value):
                        if not f.init:
                            continue
                        field_val = getattr(value, f.name)
                        skip = False
                        try:
                            if f.default is not dataclasses.MISSING:
                                default_val = f.default
                                has_default = True
                            elif f.default_factory is not dataclasses.MISSING:
                                default_val = f.default_factory()
                                has_default = True
                            else:
                                default_val = None
                                has_default = False
                            if has_default and type(field_val) is type(default_val):
                                if (
                                    isinstance(field_val, float)
                                    and isinstance(default_val, float)
                                    and math.isnan(field_val)
                                    and math.isnan(default_val)
                                ):
                                    skip = True
                                elif isinstance(field_val, np.ndarray) and isinstance(
                                    default_val, np.ndarray
                                ):
                                    skip = (
                                        field_val.dtype == default_val.dtype
                                        and np.array_equal(field_val, default_val, equal_nan=True)
                                    )
                                else:
                                    eq = field_val == default_val
                                    skip = bool(eq)
                        except Exception:
                            skip = False
                        if skip:
                            continue
                        expr = self._context_value_expression(field_val, _seen=next_seen)
                        field_parts.append(f"{f.name}={expr}")
                    return f"{cls_name}({', '.join(field_parts)})"
        raise TypeError(
            f"Unsupported run-context type: {type(value).__name__}; "
            "supply this value as a notebook input"
        )

    def _resolve_function_arguments(self, node: Node, func: Callable) -> Dict[str, str]:
        """Mirror runtime argument binding for the executed path and context."""
        available = self._predecessor_output_expressions(node)
        original_context = self.graph.run_context
        exporter = self

        class _LazyContextDict(Mapping):
            def __init__(self, raw: Dict[str, Any]):
                self._raw = raw

            def __getitem__(self, key: str) -> str:
                value = self._raw[key]
                try:
                    return exporter._context_value_expression(value)
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Cannot export run-context value '{key}': {error}"
                    ) from error

            def __iter__(self):
                return iter(self._raw)

            def __len__(self) -> int:
                return len(self._raw)

        class ContextExpressions:
            def as_dict(self) -> Mapping[str, str]:
                raw_method = getattr(type(original_context), "as_dict", None)
                if callable(raw_method):
                    return _LazyContextDict(raw_method(original_context))
                meta = getattr(original_context, "__dict__", {}).get("metadata")
                if isinstance(meta, dict):
                    return _LazyContextDict(meta)
                return _LazyContextDict(
                    {
                        k: v
                        for k, v in vars(original_context).items()
                        if not k.startswith("_") and not callable(v)
                    }
                )

            def __getattr__(self, key):
                value = getattr(original_context, key)
                try:
                    return exporter._context_value_expression(value)
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Cannot export run-context value '{key}': {error}"
                    ) from error

        try:
            self.graph.run_context = (
                ContextExpressions() if original_context is not None else None
            )
            arguments = node._resolve_function_arguments(func, available)
        finally:
            self.graph.run_context = original_context
        return arguments

    def _format_function_execution(self, node: Node, function_string: str) -> str:
        if isinstance(node, InputNode):
            return f"{node.name}_output = input_data['{node.name}']"

        func = node.action_function
        _, bound_args, bound_kwargs = self._unwrap_partial(func)
        runtime_arguments = self._resolve_function_arguments(node, func)

        pos_parts: List[str] = [self._context_value_expression(arg) for arg in bound_args]
        kw_map: Dict[str, str] = {}
        for k, v in bound_kwargs.items():
            try:
                kw_map[k] = self._context_value_expression(v)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Cannot export bound argument '{k}' on node '{node.name}': {error}"
                ) from error
        for k, v in runtime_arguments.items():
            kw_map[k] = v if isinstance(v, str) else repr(v)

        all_parts = pos_parts + [f"{k}={v}" for k, v in kw_map.items()]
        if function_string:
            function_name = self._get_function_name_from_string(function_string)
        else:
            imported = self._portable_callable_name(func, node.name)
            assert imported is not None
            function_name = imported

        single_line = f"{node.name}_output = {function_name}({', '.join(all_parts)})"
        if len(all_parts) <= 2 and len(single_line) <= 92:
            return single_line
        indented = ",\n    ".join(all_parts)
        return f"{node.name}_output = {function_name}(\n    {indented},\n)"

    def _create_node_cells(self, node: Node, new_markdown_cell, new_code_cell) -> None:
        info = f"## Node: {node.name}\n"
        if node.node_description:
            info += f"{node.node_description}\n"
        self.nb.cells.append(new_markdown_cell(info))

        if not isinstance(node, InputNode):
            func_def = self._format_function_definition(node)
            if func_def:
                implementation = new_code_cell(func_def)
                if self.compact:
                    implementation.metadata["jupyter"] = {"source_hidden": True}
                    implementation.metadata["tags"] = ["implementation", "hide-input"]
                self.nb.cells.append(implementation)

            exec_code = self._format_function_execution(node, func_def)
            exec_cell = new_code_cell(exec_code)
            if self.compact and not func_def:
                exec_cell.metadata["jupyter"] = {"source_hidden": True}
                exec_cell.metadata["tags"] = ["implementation", "hide-input"]
            self.nb.cells.append(exec_cell)

            if node.display_function:
                notebook_display_code = self._format_display_function_call(node)
                display_cell = new_code_cell(notebook_display_code)
                if self.compact:
                    display_cell.metadata["jupyter"] = {"source_hidden": True}
                    display_cell.metadata["tags"] = ["hide-input"]
                self.nb.cells.append(display_cell)
            elif not getattr(node, "result_released", False) and isinstance(
                node.get_result_value(), EstimationResult
            ):
                auto_display = new_code_cell(f"{node.name}_output")
                if self.compact:
                    auto_display.metadata["jupyter"] = {"source_hidden": True}
                    auto_display.metadata["tags"] = ["hide-input"]
                self.nb.cells.append(auto_display)

    def _format_display_function_call(self, node: Node) -> str:
        fn = node.display_function
        if fn is None:
            return ""
        base_fn, bound_args, bound_kwargs = self._unwrap_partial(fn)
        extra_pos = [self._context_value_expression(a) for a in bound_args]
        extra_kw = [f"{k}={self._context_value_expression(v)}" for k, v in bound_kwargs.items()]
        call_args = ", ".join([f"{node.name}_output", *extra_pos, *extra_kw])

        fn_name = getattr(base_fn, "__name__", "")
        if fn_name and getattr(builtins, fn_name, None) is base_fn:
            return f"# Display Result\n{fn_name}({call_args})"

        module = getattr(base_fn, "__module__", "")
        if module and fn_name.isidentifier() and self._is_portable_module(module):
            try:
                resolved = getattr(importlib.import_module(module), fn_name, None)
            except Exception:
                resolved = None
            if resolved is base_fn:
                alias = f"_{node.name}_display"
                self.needed_imports.add(f"from {module} import {fn_name} as {alias}")
                return f"# Display Result\n{alias}({call_args})"

        self._get_function_imports(base_fn)
        try:
            source = textwrap.dedent(inspect.getsource(base_fn)).strip()
            if fn_name == "<lambda>":
                candidates = [
                    item for item in ast.walk(ast.parse(source)) if isinstance(item, ast.Lambda)
                ]
                if len(candidates) == 1:
                    expr = ast.unparse(candidates[0])
                    return f"# Display Result\n({expr})({call_args})"
            resolved_name = self._get_function_name_from_string(source)
            return f"{source}\n\n# Display Result\n{resolved_name}({call_args})"
        except Exception:
            return f"# Display Result\n{fn_name}({call_args})"

    def _create_input_node_cells(
        self, node: InputNode, has_data_loading: bool, new_markdown_cell, new_code_cell
    ) -> None:
        info = f"## Node: {node.name}\n"
        if node.node_description:
            info += f"{node.node_description}\n"
        self.nb.cells.append(new_markdown_cell(info))

        if has_data_loading:
            exec_code = f"{node.name}_output = input_data"
        else:
            exec_code = (
                f"# TODO: Load your input data for '{node.name}' here\n"
                f"{node.name}_output = None  # Replace with your data"
            )
        input_cell = new_code_cell(exec_code)
        if self.compact and has_data_loading:
            input_cell.metadata["jupyter"] = {"source_hidden": True}
            input_cell.metadata["tags"] = ["implementation", "hide-input"]
        self.nb.cells.append(input_cell)

    def _extract_imports_from_loading_function(self, loading_function: str) -> None:
        import_patterns = {
            "pd.": "import pandas as pd",
            "pandas.": "import pandas as pd",
            "np.": "import numpy as np",
            "numpy.": "import numpy as np",
            "pickle.": "import pickle",
            "json.": "import json",
            "yaml.": "import yaml",
            "torch.": "import torch",
            "joblib.": "import joblib",
        }
        for pattern, import_stmt in import_patterns.items():
            if pattern in loading_function:
                self.needed_imports.add(import_stmt)

    def export_notebook(
        self,
        filepath: str | Path,
        data_path: Optional[str] = None,
        loading_function: Optional[str] = None,
        compact: bool = False,
    ) -> None:
        """Export the completed execution path as a Jupyter notebook."""
        nbformat, new_notebook, new_code_cell, new_markdown_cell = _require_nbformat()

        if data_path is not None and loading_function is not None:
            completed_inputs = [
                node.name
                for node in self.graph.nodes
                if isinstance(node, InputNode) and node.is_completed()
            ]
            if len(completed_inputs) > 1:
                raise ValueError(
                    "A single data_path/loading_function cannot replay multiple inputs: "
                    f"{completed_inputs}. Export without a loader and fill each input "
                    "cell with its own data."
                )

        self.compact = compact
        self.nb = new_notebook()
        self.needed_imports = set()
        self._imported_symbols = {}

        self._create_header(new_markdown_cell)
        self._create_executive_summary(new_markdown_cell)

        markdown_content = visualize_graph(self.graph)
        markdown_content = "\n".join(markdown_content.split("\n")[1:])
        self.nb.cells.append(new_markdown_cell(markdown_content))

        imports_position = len(self.nb.cells)

        if data_path and loading_function:
            self._extract_imports_from_loading_function(loading_function)

        for node in self._get_topological_order():
            if isinstance(node, _BranchingNode):
                continue
            if node.is_completed():
                if isinstance(node, InputNode):
                    self._create_input_node_cells(
                        node,
                        data_path is not None and loading_function is not None,
                        new_markdown_cell,
                        new_code_cell,
                    )
                else:
                    self._create_node_cells(node, new_markdown_cell, new_code_cell)

        self._create_imports_cell(imports_position, new_code_cell)

        if data_path and loading_function:
            data_loading_position = imports_position + 1
            data_loading_code = (
                f"# Load input data\ninput_data = {loading_function}({data_path!r})"
            )
            self.nb.cells.insert(data_loading_position, new_code_cell(data_loading_code))

        report = self.graph.execution_report()
        self.nb.metadata["pyautocausal"] = report
        self.nb.cells.append(
            new_markdown_cell(
                "## Execution diagnostics and provenance\n\n"
                "This notebook replays the completed path from the original run. "
                "Changed input data may require running the original graph to select a new path.\n\n"
                "<details>\n<summary>Execution report JSON (click to expand)</summary>\n\n"
                "```json\n" + json.dumps(report, indent=2) + "\n```\n\n</details>"
            )
        )

        with open(filepath, "w", encoding="utf-8") as f:
            nbformat.write(self.nb, f)

    def export_and_run_to_html(
        self,
        notebook_filepath: str | Path,
        html_filepath: Optional[str | Path] = None,
        data_path: Optional[str] = None,
        loading_function: Optional[str] = None,
        timeout: int = 600,
        kernel_name: Optional[str] = None,
        compact: bool = False,
    ) -> Path:
        notebook_filepath = Path(notebook_filepath)
        self.export_notebook(
            str(notebook_filepath), data_path, loading_function, compact=compact
        )
        html_path = (
            notebook_filepath.with_suffix(".html")
            if html_filepath is None
            else Path(html_filepath)
        )
        return run_notebook_and_create_html(
            notebook_path=notebook_filepath,
            output_html_path=html_path,
            timeout=timeout,
            kernel_name=kernel_name,
            working_directory=notebook_filepath.parent,
        )

    def run_existing_notebook_to_html(
        self,
        notebook_filepath: str | Path,
        html_filepath: Optional[str | Path] = None,
        timeout: int = 600,
        kernel_name: Optional[str] = None,
    ) -> Path:
        notebook_filepath = Path(notebook_filepath)
        if not notebook_filepath.exists():
            raise FileNotFoundError(f"Notebook file not found: {notebook_filepath}")
        html_path = (
            notebook_filepath.with_suffix(".html")
            if html_filepath is None
            else Path(html_filepath)
        )
        return run_notebook_and_create_html(
            notebook_path=notebook_filepath,
            output_html_path=html_path,
            timeout=timeout,
            kernel_name=kernel_name,
            working_directory=notebook_filepath.parent,
        )
