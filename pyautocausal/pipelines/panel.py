"""Composable panel causal inference pipeline and branches."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from pyautocausal.orchestration.graph import ExecutableGraph
from pyautocausal.orchestration.hooks import ExecutionHook
from pyautocausal.persistence.output_config import OutputConfig, OutputType
from pyautocausal.persistence.sinks import ArtifactSink
from pyautocausal.pipelines.library.conditions import (
    has_minimum_post_periods,
    has_single_treated_unit,
    has_staggered_treatment,
    has_sufficient_never_treated_units,
)
from pyautocausal.pipelines.library.estimators import (
    fit_callaway_santanna_estimator,
    fit_callaway_santanna_nyt_estimator,
    fit_did_panel,
    fit_hainmueller_placebo_test,
    fit_hainmueller_synth_estimator,
    fit_panel_ols,
    fit_synthdid_estimator,
)
from pyautocausal.pipelines.library.output import (
    write_hainmueller_summary,
    write_linear_models_to_summary,
)
from pyautocausal.pipelines.library.plots import (
    callaway_santana_event_study_plot,
    callaway_santanna_group_event_plot,
    event_study_plot,
    hainmueller_synth_effect_plot,
    hainmueller_synth_validity_plot,
    synthdid_plot,
)
from pyautocausal.pipelines.library.specifications import (
    StaggeredDiDSpec,
    create_did_specification,
    create_event_study_specification,
    create_staggered_did_specification,
    create_synthdid_specification,
)

from .base import (
    add_balance_tests,
    add_shared_head,
    configure_pipeline_runtime,
    panel_clean_node,
    require_nodes,
)


def _has_never_treated_spec(spec: StaggeredDiDSpec) -> bool:
    treat_col = spec.treatment_cols[0] if spec.treatment_cols else "treat"
    return has_sufficient_never_treated_units(
        spec.data,
        n_controls=len(spec.control_cols),
        unit_col=spec.unit_col,
        treat_col=treat_col,
        time_col=spec.time_col,
    )


def create_panel_decision_structure(
    graph: ExecutableGraph, predecessor: str = "basic_cleaning"
) -> ExecutableGraph:
    """Create panel cleaning and structural routing decision nodes."""
    graph.create_node(
        "panel_cleaned_data",
        action_function=panel_clean_node,
        predecessors={"data_input": predecessor},
    )
    graph.create_decision_node(
        "single_treated_unit",
        condition=has_single_treated_unit,
        predecessors={"df": "panel_cleaned_data"},
    )
    graph.create_decision_node(
        "multi_post_periods",
        condition=has_minimum_post_periods,
        predecessors={"df": "single_treated_unit"},
    )
    graph.create_decision_node(
        "stag_treat",
        condition=has_staggered_treatment,
        predecessors={"df": "multi_post_periods"},
    )
    return graph


def create_synthetic_did_branch(graph: ExecutableGraph) -> None:
    """Create nodes for Synthetic DiD analysis (single treated unit)."""
    require_nodes(graph, ["single_treated_unit"], "create_synthetic_did_branch")
    graph.create_node(
        "synthdid_spec",
        action_function=create_synthdid_specification,
        predecessors={"data": "single_treated_unit"},
    )
    balance_node = add_balance_tests(graph, "synthdid_spec", "synthetic_did")

    graph.create_node(
        "synthdid_fit",
        action_function=fit_synthdid_estimator,
        predecessors={"spec": balance_node},
    )
    graph.create_node(
        "synthdid_plot",
        action_function=synthdid_plot,
        output_config=OutputConfig(
            output_filename="plots/synthdid_plot",
            output_type=OutputType.PNG,
        ),
        save_node=True,
        predecessors={"spec": "synthdid_fit"},
    )


def create_hainmueller_synth_branch(graph: ExecutableGraph) -> None:
    """Create nodes for Hainmueller Synthetic Control + placebo tests."""
    require_nodes(graph, ["synthdid_spec"], "create_hainmueller_synth_branch")
    graph.create_node(
        "hainmueller_fit",
        action_function=fit_hainmueller_synth_estimator,
        predecessors={"spec": "synthdid_spec"},
    )
    graph.create_node(
        "hainmueller_placebo_test",
        action_function=fit_hainmueller_placebo_test,
        predecessors={"spec": "hainmueller_fit"},
    )
    graph.create_node(
        "hainmueller_effect_plot",
        action_function=hainmueller_synth_effect_plot,
        output_config=OutputConfig(
            output_filename="plots/hainmueller_effect_plot",
            output_type=OutputType.PNG,
        ),
        save_node=True,
        predecessors={"spec": "hainmueller_fit"},
    )
    graph.create_node(
        "hainmueller_validity_plot",
        action_function=hainmueller_synth_validity_plot,
        output_config=OutputConfig(
            output_filename="plots/hainmueller_validity_plot",
            output_type=OutputType.PNG,
        ),
        save_node=True,
        predecessors={"spec": "hainmueller_placebo_test"},
    )
    graph.create_node(
        "hainmueller_output",
        action_function=write_hainmueller_summary,
        output_config=OutputConfig(
            output_filename="text/hainmueller_output",
            output_type=OutputType.TEXT,
        ),
        save_node=True,
        predecessors={"spec": "hainmueller_placebo_test"},
    )


def create_did_branch(graph: ExecutableGraph) -> None:
    """Create nodes for standard 2x2 / multi-unit Difference-in-Differences."""
    require_nodes(graph, ["multi_post_periods"], "create_did_branch")
    graph.create_node(
        "did_spec",
        action_function=create_did_specification,
        predecessors={"data": "multi_post_periods"},
    )
    balance_node = add_balance_tests(graph, "did_spec", "did")

    graph.create_node(
        "ols_did",
        action_function=fit_did_panel,
        predecessors={"spec": balance_node},
    )
    graph.create_node(
        "save_ols_did",
        action_function=write_linear_models_to_summary,
        output_config=OutputConfig(
            output_filename="text/save_ols_did",
            output_type=OutputType.TEXT,
        ),
        save_node=True,
        predecessors={"res": "ols_did"},
    )


def create_event_study_branch(graph: ExecutableGraph) -> None:
    """Create nodes for non-staggered panel event-study estimation."""
    require_nodes(graph, ["stag_treat"], "create_event_study_branch")
    graph.create_node(
        "event_spec",
        action_function=create_event_study_specification,
        predecessors={"data": "stag_treat"},
    )
    balance_node = add_balance_tests(graph, "event_spec", "event_study")

    graph.create_node(
        "ols_event",
        action_function=fit_panel_ols,
        predecessors={"spec": balance_node},
    )
    graph.create_node(
        "event_plot",
        action_function=event_study_plot,
        output_config=OutputConfig(
            output_filename="plots/event_study_plot",
            output_type=OutputType.PNG,
        ),
        save_node=True,
        predecessors={"spec": "ols_event"},
    )
    graph.create_node(
        "save_event_output",
        action_function=write_linear_models_to_summary,
        output_config=OutputConfig(
            output_filename="text/save_event_output",
            output_type=OutputType.TEXT,
        ),
        save_node=True,
        predecessors={"res": "ols_event"},
    )


def create_staggered_did_branch(graph: ExecutableGraph) -> None:
    """Create nodes for staggered DiD (TWFE event study + Callaway & Sant'Anna)."""
    require_nodes(graph, ["stag_treat"], "create_staggered_did_branch")
    graph.create_node(
        "stag_spec",
        action_function=create_staggered_did_specification,
        predecessors={"data": "stag_treat"},
    )
    balance_node = add_balance_tests(graph, "stag_spec", "staggered_did")

    graph.create_node(
        "ols_stag",
        action_function=fit_panel_ols,
        predecessors={"spec": balance_node},
    )
    graph.create_decision_node(
        "has_never_treated",
        condition=_has_never_treated_spec,
        predecessors={"spec": balance_node},
    )

    # Callaway & Sant'Anna — never-treated control group
    graph.create_node(
        "cs_never_treated",
        action_function=fit_callaway_santanna_estimator,
        predecessors={"spec": "has_never_treated"},
    )
    graph.create_node(
        "cs_never_treated_plot",
        action_function=callaway_santana_event_study_plot,
        output_config=OutputConfig(
            output_filename="plots/callaway_santanna_never_treated_plot",
            output_type=OutputType.PNG,
        ),
        save_node=True,
        predecessors={"spec": "cs_never_treated"},
    )
    graph.create_node(
        "cs_never_treated_group_plot",
        action_function=callaway_santanna_group_event_plot,
        output_config=OutputConfig(
            output_filename="plots/callaway_santanna_never_treated_group_plot",
            output_type=OutputType.PNG,
        ),
        save_node=True,
        predecessors={"spec": "cs_never_treated"},
    )

    # Callaway & Sant'Anna — not-yet-treated control group
    graph.create_node(
        "cs_not_yet_treated",
        action_function=fit_callaway_santanna_nyt_estimator,
        predecessors={"spec": "has_never_treated"},
    )
    graph.create_node(
        "cs_not_yet_treated_plot",
        action_function=callaway_santana_event_study_plot,
        output_config=OutputConfig(
            output_filename="plots/callaway_santanna_not_yet_treated_plot",
            output_type=OutputType.PNG,
        ),
        save_node=True,
        predecessors={"spec": "cs_not_yet_treated"},
    )
    graph.create_node(
        "cs_not_yet_treated_group_plot",
        action_function=callaway_santanna_group_event_plot,
        output_config=OutputConfig(
            output_filename="plots/callaway_santanna_not_yet_treated_group_plot",
            output_type=OutputType.PNG,
        ),
        save_node=True,
        predecessors={"spec": "cs_not_yet_treated"},
    )

    # Traditional TWFE staggered DiD outputs
    graph.create_node(
        "stag_event_plot",
        action_function=event_study_plot,
        output_config=OutputConfig(
            output_filename="plots/staggered_event_study_plot",
            output_type=OutputType.PNG,
        ),
        save_node=True,
        predecessors={"spec": "ols_stag"},
    )
    graph.create_node(
        "save_stag_output",
        action_function=write_linear_models_to_summary,
        output_config=OutputConfig(
            output_filename="text/save_stag_output",
            output_type=OutputType.TEXT,
        ),
        save_node=True,
        predecessors={"res": "ols_stag"},
    )


def configure_panel_decision_paths(graph: ExecutableGraph) -> None:
    """Wire True/False branches for the panel decision structure."""
    graph.when_true("single_treated_unit", "synthdid_spec")
    graph.when_false("single_treated_unit", "multi_post_periods")

    graph.when_true("multi_post_periods", "stag_treat")
    graph.when_false("multi_post_periods", "did_spec")

    graph.when_true("stag_treat", "stag_spec")
    graph.when_false("stag_treat", "event_spec")

    graph.when_true("has_never_treated", "cs_never_treated")
    graph.when_false("has_never_treated", "cs_not_yet_treated")


def create_panel_graph(
    output_dir: Optional[Path] = None,
    *,
    sink: Optional[ArtifactSink] = None,
    missing_strategy: str = "drop_rows",
    max_missing_fraction: float = 0.1,
    hooks: Optional[Sequence[ExecutionHook]] = None,
) -> ExecutableGraph:
    """Create the panel causal pipeline (Synthetic DiD, Hainmueller SC, DiD, Event Study, Staggered DiD).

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
    create_panel_decision_structure(graph)
    create_did_branch(graph)
    create_event_study_branch(graph)
    create_synthetic_did_branch(graph)
    create_hainmueller_synth_branch(graph)
    create_staggered_did_branch(graph)
    configure_panel_decision_paths(graph)
    return graph
