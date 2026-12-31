"""Jupyter notebook exporter for executed PyAutoCausal graphs.

``nbformat`` is an optional dependency installed with ``pyautocausal[notebooks]``.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import importlib.util
import inspect
import json
import logging
import textwrap
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from ..orchestration.graph import ExecutableGraph
from ..orchestration.nodes import DecisionNode, InputNode, Node, RouterNode, _BranchingNode
from ..orchestration.run_result import RunResult
from .notebook_runner import convert_notebook_to_html, run_notebook_and_create_html
from .visualizer import visualize_graph

logger = logging.getLogger(__name__)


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
        self.needed_imports: set[str] = set()
        self.compact = False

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
            used_names: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    used_names.add(node.id)
                elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    used_names.add(node.value.id)

            builtin_names = set(dir(builtins))
            for name in used_names:
                if name in ("self", "cls") or name in builtin_names:
                    continue
                if name in import_mapping:
                    self.needed_imports.add(import_mapping[name])
                    continue
                if module is not None and hasattr(module, name):
                    obj = getattr(module, name)
                    if inspect.ismodule(obj):
                        self.needed_imports.add(f"import {obj.__name__}")
                    elif hasattr(obj, "__module__") and obj.__module__:
                        obj_module = obj.__module__
                        if obj_module == "builtins":
                            continue
                        try:
                            if inspect.isclass(obj) or inspect.isfunction(obj) or callable(obj):
                                self.needed_imports.add(f"from {obj_module} import {name}")
                        except Exception:
                            self.needed_imports.add(f"import {obj_module}")
        except Exception as e:
            self.needed_imports.add(f"# Import analysis failed: {str(e)}")

    def _format_function_definition(self, node: Node) -> str:
        """Format the function definition for a node."""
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

        portable = self._portable_function_definition(func, node.name)
        if portable is not None:
            return portable

        self._get_function_imports(func)

        source = textwrap.dedent(inspect.getsource(func))
        if getattr(func, "__name__", None) == "<lambda>":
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

    def _portable_function_definition(self, func: Callable, node_name: str) -> Optional[str]:
        """Import functions from configured portable packages instead of inlining source."""
        module = getattr(func, "__module__", "")
        name = getattr(func, "__name__", "")
        resolved = (
            getattr(importlib.import_module(module), name, None)
            if self._is_portable_module(module)
            else None
        )
        if resolved is func and name.isidentifier():
            self.needed_imports.add(
                f"from {module} import {name} as _{node_name}_implementation"
            )
            return (
                f"def {node_name}_function(**kwargs):\n"
                f"    return _{node_name}_implementation(**kwargs)"
            )
        return None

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

    def _context_value_expression(self, value: Any) -> str:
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
            contents = ", ".join(self._context_value_expression(item) for item in value)
            return "(" + contents + ("," if len(value) == 1 else "") + ")"
        if type(value) is list:
            return "[" + ", ".join(self._context_value_expression(item) for item in value) + "]"
        if type(value) is dict:
            return (
                "{"
                + ", ".join(
                    f"{self._context_value_expression(key)}: "
                    f"{self._context_value_expression(item)}"
                    for key, item in value.items()
                )
                + "}"
            )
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
        arguments = self._resolve_function_arguments(node, func)
        args_str = (
            ", ".join(
                f"{k}={v if isinstance(v, str) else repr(v)}"
                for k, v in arguments.items()
            )
            if arguments
            else ""
        )
        function_name = self._get_function_name_from_string(function_string)
        return f"{node.name}_output = {function_name}({args_str})"

    def _create_node_cells(self, node: Node, new_markdown_cell, new_code_cell) -> None:
        info = f"## Node: {node.name}\n"
        if node.node_description:
            info += f"{node.node_description}\n"
        self.nb.cells.append(new_markdown_cell(info))

        if not isinstance(node, InputNode):
            func_def = self._format_function_definition(node)
            implementation = new_code_cell(func_def)
            if self.compact:
                implementation.metadata["jupyter"] = {"source_hidden": True}
                implementation.metadata["tags"] = ["implementation", "hide-input"]
            self.nb.cells.append(implementation)

            exec_code = self._format_function_execution(node, func_def)
            self.nb.cells.append(new_code_cell(exec_code))

            if node.display_function:
                notebook_display_code = self._format_display_function_call(node)
                self.nb.cells.append(new_code_cell(notebook_display_code))

    def _format_display_function_call(self, node: Node) -> str:
        fn = node.display_function
        if fn is None:
            return ""
        fn_name = getattr(fn, "__name__", "")
        if fn_name and getattr(builtins, fn_name, None) is fn:
            return f"# Display Result\n{fn_name}({node.name}_output)"

        module = getattr(fn, "__module__", "")
        if module and fn_name.isidentifier() and self._is_portable_module(module):
            try:
                resolved = getattr(importlib.import_module(module), fn_name, None)
            except Exception:
                resolved = None
            if resolved is fn:
                alias = f"_{node.name}_display"
                self.needed_imports.add(f"from {module} import {fn_name} as {alias}")
                return f"# Display Result\n{alias}({node.name}_output)"

        self._get_function_imports(fn)
        try:
            source = textwrap.dedent(inspect.getsource(fn)).strip()
            if fn_name == "<lambda>":
                candidates = [
                    item for item in ast.walk(ast.parse(source)) if isinstance(item, ast.Lambda)
                ]
                if len(candidates) == 1:
                    expr = ast.unparse(candidates[0])
                    return f"# Display Result\n({expr})({node.name}_output)"
            resolved_name = self._get_function_name_from_string(source)
            return f"{source}\n\n# Display Result\n{resolved_name}({node.name}_output)"
        except Exception:
            return f"# Display Result\n{fn_name}({node.name}_output)"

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
        self.nb.cells.append(new_code_cell(exec_code))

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

        self._create_header(new_markdown_cell)

        markdown_content = visualize_graph(self.graph)
        markdown_content = "\n".join(markdown_content.split("\n")[1:])
        self.nb.cells.append(new_markdown_cell(markdown_content))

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

        imports_position = 2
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
                "```json\n" + json.dumps(report, indent=2) + "\n```"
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
