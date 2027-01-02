"""Report and artifact export utilities (supporting both notebook and headless modes)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import pandas as pd

from ..orchestration.graph import ExecutableGraph
from ..orchestration.run_result import RunResult
from .notebook_export import NotebookExporter
from .output_types import OutputType
from .sinks import ArtifactSink, LocalFileSink
from .visualizer import visualize_graph

logger = logging.getLogger(__name__)


def setup_output_directories(output_path: Path) -> Tuple[Path, Path]:
    """Create and return output subdirectories for plots and text."""
    resolved = Path(output_path).resolve()
    plots_dir = resolved / "plots"
    text_dir = resolved / "text"
    plots_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    return plots_dir, text_dir


def _is_lossless_parquet_dtype_coercion(orig: pd.Series, loaded: pd.Series) -> bool:
    """Allow only string-backend and datetime64-resolution Parquet dtype coercions."""
    if orig.dtype == loaded.dtype:
        return True
    if isinstance(orig.dtype, pd.CategoricalDtype) or isinstance(loaded.dtype, pd.CategoricalDtype):
        return False
    if pd.api.types.is_string_dtype(orig.dtype) and pd.api.types.is_string_dtype(loaded.dtype):
        return True
    if pd.api.types.is_datetime64_any_dtype(orig.dtype) and pd.api.types.is_datetime64_any_dtype(
        loaded.dtype
    ):
        orig_tz = getattr(orig.dtype, "tz", None)
        loaded_tz = getattr(loaded.dtype, "tz", None)
        return orig_tz == loaded_tz
    return False


def export_outputs(
    graph: Union[ExecutableGraph, RunResult],
    data_path: Optional[Union[Path, str]] = None,
    df: Optional[pd.DataFrame] = None,
    output_path: Optional[Union[Path, str]] = None,
    data_filename: str = "data.csv",
    *,
    compact: bool = False,
    headless: bool = False,
    include_notebook: bool = True,
    include_html: bool = True,
    sink: Optional[ArtifactSink] = None,
    portable_packages: Sequence[str] = ("pyautocausal",),
) -> Optional[Path]:
    """Export execution diagnostics, graph visualization, and optional notebook/HTML reports.

    Accepts either an executed :class:`ExecutableGraph` or a :class:`RunResult`.
    In ``headless=True`` mode (or ``include_notebook=False``), only the JSON
    execution report and Mermaid graph visualization are written, so no
    ``nbformat`` / ``nbconvert`` / Jupyter dependencies are required and
    ``df`` / ``data_path`` (and ``output_path`` when a custom ``sink`` is supplied)
    are optional.
    """
    if isinstance(graph, RunResult):
        if graph.graph is None:
            raise ValueError("RunResult is not attached to an ExecutableGraph")
        graph = graph.graph

    if headless:
        include_notebook = False
        include_html = False
    if not include_notebook:
        include_html = False

    if data_path is not None and df is not None:
        raise ValueError("Only one of data_path or df should be provided, not both")

    has_completed_root_inputs = any(
        node.is_completed() and not list(graph.predecessors(node))
        for node in graph.input_nodes.values()
    )
    if include_notebook and has_completed_root_inputs and data_path is None and df is None:
        raise ValueError("Either data_path or df must be provided when exporting notebooks")

    if output_path is None and (include_notebook or sink is None or df is not None):
        raise ValueError("output_path is required")

    resolved_output: Optional[Path] = Path(output_path).resolve() if output_path is not None else None
    text_dir: Optional[Path] = None
    if resolved_output is not None and (sink is None or include_notebook or df is not None):
        _, text_dir = setup_output_directories(resolved_output)

    target_sink: ArtifactSink = sink if sink is not None else LocalFileSink(resolved_output)

    report = graph.execution_report()
    report["export"] = {
        "state": "running",
        "stage": "data" if (df is not None or data_path is not None) else "visualization",
        "headless": not include_notebook,
    }
    target_sink.save("execution_report", report, OutputType.JSON)

    artifacts: dict[str, str] = {}

    try:
        loading_function = "pd.read_csv"
        resolved_data_path: Optional[Path] = None
        if df is not None:
            assert resolved_output is not None
            base_path = resolved_output / data_filename
            base_path.parent.mkdir(parents=True, exist_ok=True)
            if base_path.suffix.lower() == ".parquet":
                parquet_path = base_path
            else:
                df.to_csv(base_path, index=False)
                parquet_path = base_path.with_suffix(".parquet")
            df.to_parquet(parquet_path)
            round_tripped = pd.read_parquet(parquet_path)
            try:
                pd.testing.assert_frame_equal(df, round_tripped, check_exact=True)
            except AssertionError as error:
                # Allow only lossless string-backend or datetime-resolution Parquet coercions
                # (never Categorical -> plain numeric/object, which alters formula semantics).
                dtypes_safe = list(df.columns) == list(round_tripped.columns) and all(
                    _is_lossless_parquet_dtype_coercion(df[col], round_tripped[col])
                    for col in df.columns
                )
                try:
                    if not dtypes_safe:
                        raise AssertionError("Semantic dtype change across Parquet round-trip")
                    pd.testing.assert_frame_equal(
                        df,
                        round_tripped,
                        check_dtype=False,
                        check_categorical=True,
                        check_exact=False,
                        rtol=0.0,
                        atol=0.0,
                    )
                    logger.warning(
                        "Parquet replay coerced DataFrame dtypes losslessly (%s); proceeding.",
                        error,
                    )
                except AssertionError:
                    raise ValueError(
                        "DataFrame cannot be replayed faithfully from Parquet; "
                        "use NotebookExporter with an explicit typed loader"
                    ) from error
            resolved_data_path = parquet_path
            loading_function = "pd.read_parquet"
        elif data_path is not None:
            resolved_data_path = Path(data_path)
            is_parquet = resolved_data_path.suffix.lower() == ".parquet"
            loading_function = "pd.read_parquet" if is_parquet else "pd.read_csv"
            inputs = [
                node.get_result_value()
                for node in graph.input_nodes.values()
                if node.is_completed() and not list(graph.predecessors(node))
            ]
            if len(inputs) == 1 and isinstance(inputs[0], pd.DataFrame):
                try:
                    loaded_df = (
                        pd.read_parquet(resolved_data_path)
                        if is_parquet
                        else pd.read_csv(resolved_data_path)
                    )
                    pd.testing.assert_frame_equal(inputs[0], loaded_df, check_exact=True)
                except AssertionError as error:
                    raise ValueError(
                        f"{'Parquet' if is_parquet else 'CSV'} replay would change the executed input data; "
                        "pass df= with that DataFrame for a typed snapshot, "
                        "or use NotebookExporter with an explicit loader"
                    ) from error

        if resolved_data_path is not None:
            data_rel = (
                os.path.relpath(resolved_data_path.resolve(), resolved_output)
                if resolved_output is not None
                else str(resolved_data_path)
            )
            report["export"]["data"] = {
                "path": data_rel,
                "loader": loading_function,
            }

        report["export"]["stage"] = "visualization"
        if sink is not None:
            viz_markdown = visualize_graph(graph)
            target_sink.save("text/pipeline_visualization", viz_markdown, OutputType.TEXT)
            artifacts["visualization"] = "text/pipeline_visualization"
        else:
            assert resolved_output is not None and text_dir is not None
            md_visualization_path = text_dir / "pipeline_visualization.md"
            visualize_graph(graph, save_path=str(md_visualization_path))
            artifacts["visualization"] = str(md_visualization_path.relative_to(resolved_output))

        if include_notebook:
            assert resolved_output is not None
            notebook_path = resolved_output / "pipeline_execution.ipynb"
            html_path = resolved_output / "pipeline_execution.html"
            exporter = NotebookExporter(graph, portable_packages=portable_packages)
            data_file_name = (
                os.path.relpath(resolved_data_path.resolve(), resolved_output)
                if resolved_data_path is not None
                else None
            )
            loader_for_nb = loading_function if resolved_data_path is not None else None
            report["export"]["stage"] = "notebook"
            exporter.export_notebook(
                str(notebook_path),
                data_path=data_file_name,
                loading_function=loader_for_nb,
                compact=compact,
            )
            artifacts["notebook"] = notebook_path.name

            if include_html:
                report["export"]["stage"] = "html"
                exporter.run_existing_notebook_to_html(
                    notebook_filepath=notebook_path,
                    html_filepath=html_path,
                    timeout=300,
                )
                artifacts["html"] = html_path.name
    except Exception as e:
        report["export"].update(
            state="failed",
            error={"type": type(e).__name__, "message": str(e)},
        )
        try:
            target_sink.save("execution_report", report, OutputType.JSON)
        except Exception:
            logger.exception("Failed to persist failure execution_report")
        raise

    report["export"].update(state="completed", artifacts=artifacts)
    target_sink.save("execution_report", report, OutputType.JSON)
    return resolved_output
