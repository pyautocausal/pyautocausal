"""Composable cross-sectional and uplift causal inference pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from pyautocausal.orchestration.graph import ExecutableGraph
from pyautocausal.orchestration.hooks import ExecutionHook
from pyautocausal.persistence.output_config import OutputConfig, OutputType
from pyautocausal.persistence.sinks import ArtifactSink
from pyautocausal.pipelines.library.estimators import (
    fit_double_ml_binary,
    fit_ols,
    fit_s_learner,
    fit_t_learner,
    fit_x_learner,
)
from pyautocausal.pipelines.library.output import (
    write_statsmodels_to_summary,
    write_uplift_summary,
)
from pyautocausal.pipelines.library.plots import uplift_curve_plot_adaptive
from pyautocausal.pipelines.library.specifications import (
    create_cross_sectional_specification,
    create_uplift_specification,
)

from .base import (
    add_balance_tests,
    add_shared_head,
    configure_pipeline_runtime,
    cross_sectional_clean_node,
    require_nodes,
)


def create_cross_sectional_decision_structure(
    graph: ExecutableGraph, predecessor: str = "basic_cleaning"
) -> ExecutableGraph:
    """Add cross-sectional cleaning downstream of ``predecessor``."""
    graph.create_node(
        "cross_sectional_cleaned_data",
        action_function=cross_sectional_clean_node,
        predecessors={"data_input": predecessor},
    )
    return graph


def create_cross_sectional_branch(graph: ExecutableGraph) -> None:
    """Create OLS specification, balance diagnostics, estimation, and summary nodes."""
    require_nodes(graph, ["cross_sectional_cleaned_data"], "create_cross_sectional_branch")
    graph.create_node(
        "stand_spec",
        action_function=create_cross_sectional_specification,
        predecessors={"data": "cross_sectional_cleaned_data"},
    )
    balance_node = add_balance_tests(graph, "stand_spec", "cross_sectional")

    graph.create_node(
        "ols_stand",
        action_function=fit_ols,
        predecessors={"spec": balance_node},
    )
    graph.create_node(
        "ols_stand_output",
        action_function=write_statsmodels_to_summary,
        output_config=OutputConfig(
            output_filename="text/ols_stand_output",
            output_type=OutputType.TEXT,
        ),
        save_node=True,
        predecessors={"res": "ols_stand"},
    )


def create_uplift_branch(
    graph: ExecutableGraph,
    predecessor: Optional[str] = None,
) -> None:
    """Create parallel uplift modeling nodes (S/T/X-learners + cross-fitted AIPW)."""
    resolved_pred = predecessor or (
        "binary_treatment_outcome"
        if "binary_treatment_outcome" in graph._nodes_by_name
        else "cross_sectional_cleaned_data"
    )
    require_nodes(graph, [resolved_pred], "create_uplift_branch")

    graph.create_node(
        "uplift_spec",
        action_function=create_uplift_specification,
        predecessors={"data": resolved_pred},
    )

    for prefix, fit_fn in (
        ("s_learner", fit_s_learner),
        ("t_learner", fit_t_learner),
        ("x_learner", fit_x_learner),
    ):
        fit_node = f"{prefix}_fit"
        graph.create_node(
            fit_node,
            action_function=fit_fn,
            predecessors={"spec": "uplift_spec"},
        )
        graph.create_node(
            f"{prefix}_output",
            action_function=write_uplift_summary,
            output_config=OutputConfig(
                output_filename=f"text/{prefix}_results",
                output_type=OutputType.TEXT,
            ),
            save_node=True,
            predecessors={"spec": fit_node},
        )
        graph.create_node(
            f"{prefix}_plot",
            action_function=uplift_curve_plot_adaptive,
            output_config=OutputConfig(
                output_filename=f"{prefix}_curve",
                output_type=OutputType.PNG,
            ),
            save_node=True,
            predecessors={"spec": fit_node},
        )

    # Cross-fitted AIPW / Double ML estimates an ATE only (no CATE ranking curve)
    graph.create_node(
        "double_ml_fit",
        action_function=fit_double_ml_binary,
        predecessors={"spec": "uplift_spec"},
    )
    graph.create_node(
        "double_ml_output",
        action_function=write_uplift_summary,
        output_config=OutputConfig(
            output_filename="text/double_ml_results",
            output_type=OutputType.TEXT,
        ),
        save_node=True,
        predecessors={"spec": "double_ml_fit"},
    )


def create_cross_sectional_graph(
    output_dir: Optional[Path] = None,
    *,
    sink: Optional[ArtifactSink] = None,
    missing_strategy: str = "drop_rows",
    max_missing_fraction: float = 0.1,
    hooks: Optional[Sequence[ExecutionHook]] = None,
) -> ExecutableGraph:
    """Create the cross-sectional causal pipeline.

    Pass ``output_dir`` or a custom ``sink`` to persist artifacts, or omit both
    for headless in-memory execution.
    """
    graph = ExecutableGraph()
    configure_pipeline_runtime(
        graph,
        output_dir=output_dir,
        sink=sink,
        missing_strategy=missing_strategy,
        max_missing_fraction=max_missing_fraction,
        hooks=hooks,
    )
    add_shared_head(graph)
    create_cross_sectional_decision_structure(graph)
    create_cross_sectional_branch(graph)
    return graph
