"""Composable causal inference pipeline builders."""

from pyautocausal.core.registry import PIPELINE_REGISTRY

from .base import (
    add_balance_tests,
    add_shared_head,
    basic_clean_node,
    configure_pipeline_runtime,
    create_basic_cleaner,
    create_cross_sectional_cleaner,
    create_panel_cleaner,
    cross_sectional_clean_node,
    panel_clean_node,
    print_data_characteristics,
    print_execution_summary,
    require_nodes,
    validate_missing_policy,
)
from .cross_sectional import (
    create_cross_sectional_branch,
    create_cross_sectional_decision_structure,
    create_cross_sectional_graph,
    create_uplift_branch,
)
from .panel import (
    configure_panel_decision_paths,
    create_did_branch,
    create_event_study_branch,
    create_hainmueller_synth_branch,
    create_panel_decision_structure,
    create_panel_graph,
    create_staggered_did_branch,
    create_synthetic_did_branch,
)

PIPELINE_REGISTRY.register("panel", create_panel_graph, overwrite=True)
PIPELINE_REGISTRY.register("cross_sectional", create_cross_sectional_graph, overwrite=True)

__all__ = [
    "add_balance_tests",
    "add_shared_head",
    "basic_clean_node",
    "configure_panel_decision_paths",
    "configure_pipeline_runtime",
    "create_basic_cleaner",
    "create_cross_sectional_branch",
    "create_cross_sectional_cleaner",
    "create_cross_sectional_decision_structure",
    "create_cross_sectional_graph",
    "create_did_branch",
    "create_event_study_branch",
    "create_hainmueller_synth_branch",
    "create_panel_cleaner",
    "create_panel_decision_structure",
    "create_panel_graph",
    "create_staggered_did_branch",
    "create_synthetic_did_branch",
    "create_uplift_branch",
    "cross_sectional_clean_node",
    "panel_clean_node",
    "print_data_characteristics",
    "print_execution_summary",
    "require_nodes",
    "validate_missing_policy",
]
