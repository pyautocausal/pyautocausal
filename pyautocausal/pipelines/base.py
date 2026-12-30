"""Shared pipeline building blocks: cleaning nodes, balance sub-steps, and summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from pyautocausal.data import AutoCleaner
from pyautocausal.orchestration.graph import ExecutableGraph
from pyautocausal.orchestration.hooks import ExecutionHook
from pyautocausal.orchestration.run_context import RunContext
from pyautocausal.persistence.output_config import OutputConfig, OutputType
from pyautocausal.persistence.sinks import ArtifactSink
from pyautocausal.pipelines.library.balancing import compute_balance_tests
from pyautocausal.pipelines.library.output import write_balance_summary_table
from pyautocausal.pipelines.library.plots import plot_balance_coefficients


def validate_missing_policy(missing_strategy: str, max_missing_fraction: float) -> None:
    if missing_strategy not in {"drop_rows", "reject"}:
        raise ValueError("missing_strategy must be 'drop_rows' or 'reject'")
    if not 0 <= max_missing_fraction <= 1:
        raise ValueError("max_missing_fraction must be between 0 and 1")


def create_basic_cleaner(
    df: pd.DataFrame,
    *,
    missing_strategy: str = "drop_rows",
    max_missing_fraction: float = 0.1,
) -> pd.DataFrame:
    """Clean required fields and validate both treatment groups."""
    validate_missing_policy(missing_strategy, max_missing_fraction)
    unit_column = "id_unit" if "id_unit" in df.columns else None
    complete = (
        AutoCleaner(unit_column=unit_column)
        .check_required_columns(required_columns=["treat", "y"])
        .check_binary_treatment(treatment_column="treat", allow_missing=True)
        .check_for_missing_data(
            strategy=missing_strategy,
            max_missing_fraction=max_missing_fraction,
        )
        .clean(df)
    )
    return (
        AutoCleaner(unit_column=unit_column)
        .check_column_types(expected_types={"treat": int, "y": float})
        .check_binary_treatment(treatment_column="treat")
        .check_causal_design()
        .clean(complete)
    )


def create_panel_cleaner(
    df: pd.DataFrame,
    *,
    missing_strategy: str = "drop_rows",
    max_missing_fraction: float = 0.1,
) -> pd.DataFrame:
    """Clean panel data, preserving unit labels and recording time mappings."""
    validate_missing_policy(missing_strategy, max_missing_fraction)
    complete = (
        AutoCleaner(unit_column="id_unit")
        .check_required_columns(required_columns=["treat", "y", "t", "id_unit"])
        .check_for_missing_data(
            strategy=missing_strategy,
            max_missing_fraction=max_missing_fraction,
        )
        .clean(df)
    )
    return (
        AutoCleaner(unit_column="id_unit")
        .standardize_time_periods(treatment_column="treat", time_column="t")
        .check_causal_design(unit_column="id_unit", time_column="t")
        .clean(complete)
    )


def create_cross_sectional_cleaner(
    df: pd.DataFrame,
    *,
    missing_strategy: str = "drop_rows",
    max_missing_fraction: float = 0.1,
) -> pd.DataFrame:
    """Clean cross-sectional model columns and validate remaining treatment groups."""
    validate_missing_policy(missing_strategy, max_missing_fraction)
    return (
        AutoCleaner(unit_column="id_unit" if "id_unit" in df.columns else None)
        .check_required_columns(required_columns=["treat", "y"])
        .check_for_missing_data(
            strategy=missing_strategy,
            max_missing_fraction=max_missing_fraction,
        )
        .check_causal_design()
        .clean(df)
    )


def basic_clean_node(
    df: pd.DataFrame,
    missing_strategy: str = "drop_rows",
    max_missing_fraction: float = 0.1,
) -> pd.DataFrame:
    return create_basic_cleaner(
        df,
        missing_strategy=missing_strategy,
        max_missing_fraction=max_missing_fraction,
    )


def panel_clean_node(
    data_input: pd.DataFrame,
    missing_strategy: str = "drop_rows",
    max_missing_fraction: float = 0.1,
) -> pd.DataFrame:
    return create_panel_cleaner(
        data_input,
        missing_strategy=missing_strategy,
        max_missing_fraction=max_missing_fraction,
    )


def cross_sectional_clean_node(
    data_input: pd.DataFrame,
    missing_strategy: str = "drop_rows",
    max_missing_fraction: float = 0.1,
) -> pd.DataFrame:
    return create_cross_sectional_cleaner(
        data_input,
        missing_strategy=missing_strategy,
        max_missing_fraction=max_missing_fraction,
    )


def require_nodes(graph: ExecutableGraph, names: Sequence[str], branch: str) -> None:
    missing = [name for name in names if name not in graph._nodes_by_name]
    if missing:
        raise ValueError(
            f"Cannot create {branch}: missing prerequisite nodes {missing}. "
            "Create the shared cleaning and decision structure first."
        )


def configure_pipeline_runtime(
    graph: ExecutableGraph,
    output_dir: Optional[Path] = None,
    *,
    sink: Optional[ArtifactSink] = None,
    missing_strategy: str = "drop_rows",
    max_missing_fraction: float = 0.1,
    hooks: Optional[Sequence[ExecutionHook]] = None,
) -> ExecutableGraph:
    validate_missing_policy(missing_strategy, max_missing_fraction)
    context = RunContext(
        metadata={
            "missing_strategy": missing_strategy,
            "max_missing_fraction": max_missing_fraction,
        }
    )
    if sink is not None and output_dir is not None:
        raise ValueError("Provide at most one of output_dir or sink")
    if sink is not None:
        return graph.configure_runtime(sink=sink, run_context=context, hooks=hooks)
    return graph.configure_runtime(output_path=output_dir, run_context=context, hooks=hooks)


def add_shared_head(graph: ExecutableGraph) -> ExecutableGraph:
    """Add the shared ``df`` InputNode and ``basic_cleaning`` Node."""
    graph.create_input_node("df", input_dtype=pd.DataFrame)
    graph.create_node(
        "basic_cleaning",
        action_function=basic_clean_node,
        predecessors={"df": "df"},
    )
    return graph


def add_balance_tests(graph: ExecutableGraph, spec_node: str, spec_name: str) -> str:
    """Add balance diagnostics (compute, summary table, plot) downstream of a spec node."""
    balance_node = f"{spec_node}_balance"
    balance_table_node = f"{spec_node}_balance_table"
    balance_plot_node = f"{spec_node}_balance_plot"

    graph.create_node(
        balance_node,
        action_function=compute_balance_tests,
        predecessors={"spec": spec_node},
    )
    graph.create_node(
        balance_table_node,
        action_function=write_balance_summary_table,
        output_config=OutputConfig(
            output_filename=f"text/{spec_name}_balance_results",
            output_type=OutputType.TEXT,
        ),
        save_node=True,
        predecessors={"spec": balance_node},
    )
    graph.create_node(
        balance_plot_node,
        action_function=plot_balance_coefficients,
        output_config=OutputConfig(
            output_filename=f"plots/{spec_name}_balance_plot",
            output_type=OutputType.PNG,
        ),
        save_node=True,
        predecessors={"spec": balance_node},
    )
    return balance_node


def print_execution_summary(graph: ExecutableGraph) -> None:
    """Print a summary of graph execution states."""
    executed_nodes = sum(
        1 for node in graph.nodes() if hasattr(node, "state") and node.state.name == "COMPLETED"
    )
    skipped_nodes = sum(
        1 for node in graph.nodes() if hasattr(node, "state") and node.state.name == "PASSED"
    )
    total_nodes = len(graph)
    failed_nodes = sum(node.state.name == "FAILED" for node in graph.nodes())
    incomplete_nodes = len(graph.get_incomplete_nodes())
    print(f"Total nodes in graph: {total_nodes}")
    print(f"Executed nodes: {executed_nodes}")
    print(f"Skipped nodes (due to branching): {skipped_nodes}")
    print(f"Failed nodes: {failed_nodes}; incomplete nodes: {incomplete_nodes}")


def print_data_characteristics(data: pd.DataFrame) -> None:
    """Print a quick summary of panel/treatment structure."""
    all_units = data["id_unit"].unique()
    ever_treated_units = data[data["treat"] == 1]["id_unit"].unique()
    never_treated_units = set(all_units) - set(ever_treated_units)
    never_treated_ratio = len(never_treated_units) / len(all_units)

    print(f"Total units: {len(all_units)}, Ever treated: {len(ever_treated_units)}")
    print(f"Never-treated units: {never_treated_ratio * 100:.1f}%")

    periods = data["t"].nunique()
    if periods == 1:
        print("Single period data -> Cross-sectional analysis")
    elif len(ever_treated_units) == 1:
        print("Single treated unit -> Synthetic DiD analysis")
    elif data[data["treat"] == 1].groupby("id_unit")["t"].min().nunique() > 1:
        print("Staggered treatment -> Callaway & Sant'Anna methods")
    else:
        print("Panel data -> Standard DiD or Event study")
