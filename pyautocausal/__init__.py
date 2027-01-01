"""PyAutoCausal: Automated Causal Inference Pipelines.

Quick Start:
    >>> from pyautocausal import create_panel_graph
    >>> from pathlib import Path
    >>> pipeline = create_panel_graph(Path("./output"))
    >>> results = pipeline.fit(df=your_panel_data)
"""

__version__ = "0.2.1"
__author__ = "Nicholas Topousis, Yogam Tchokni"
__email__ = "nicktopousis@gmail.com"

# Core pipeline builders
from .pipelines import (
    create_cross_sectional_graph,
    create_panel_graph,
)

# Core orchestration framework
from .orchestration import (
    BaseExecutionHook,
    DecisionNode,
    ExecutableGraph,
    ExecutionHook,
    IncompleteExecutionError,
    InputNode,
    Node,
    NodeExecutionError,
    NodeState,
    RetryPolicy,
    RouterNode,
    RunContext,
    RunResult,
)

# Data cleaning and validation
from .data import AutoCleaner, DataPrepPipeline, DataStep, DataValidationError

# Core domain contracts and plugin registries
from .core import (
    CausalSpec,
    DatasetSchema,
    Diagnostic,
    ESTIMATOR_REGISTRY,
    EffectEstimate,
    EstimationResult,
    Estimator,
    InferenceStatus,
    PIPELINE_REGISTRY,
    PluginRegistry,
    ProvenanceProvider,
    SINK_REGISTRY,
    TreatmentKind,
    WEIGHTER_REGISTRY,
    Weighter,
)

# Output, persistence, and report export utilities
from .persistence import (
    ArtifactPersistenceHook,
    ArtifactSink,
    CompositeSink,
    LocalFileSink,
    MemorySink,
    OutputConfig,
    OutputType,
    export_outputs,
)
from .persistence.local_output_handler import LocalOutputHandler

__all__ = [
    # Main pipeline entry points
    "create_panel_graph",
    "create_cross_sectional_graph",
    "export_outputs",
    # Core contracts & registries
    "CausalSpec",
    "DatasetSchema",
    "Diagnostic",
    "ESTIMATOR_REGISTRY",
    "EffectEstimate",
    "EstimationResult",
    "Estimator",
    "InferenceStatus",
    "PIPELINE_REGISTRY",
    "PluginRegistry",
    "ProvenanceProvider",
    "SINK_REGISTRY",
    "TreatmentKind",
    "WEIGHTER_REGISTRY",
    "Weighter",
    # Orchestration framework
    "BaseExecutionHook",
    "DecisionNode",
    "ExecutableGraph",
    "ExecutionHook",
    "IncompleteExecutionError",
    "InputNode",
    "Node",
    "NodeExecutionError",
    "NodeState",
    "RetryPolicy",
    "RouterNode",
    "RunContext",
    "RunResult",
    # Data utilities
    "AutoCleaner",
    "DataPrepPipeline",
    "DataStep",
    "DataValidationError",
    # Persistence utilities
    "ArtifactPersistenceHook",
    "ArtifactSink",
    "CompositeSink",
    "LocalFileSink",
    "LocalOutputHandler",
    "MemorySink",
    "OutputConfig",
    "OutputType",
    # Package metadata
    "__version__",
    "__author__",
    "__email__",
]
