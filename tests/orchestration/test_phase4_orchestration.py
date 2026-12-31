"""Phase 4 tests: decoupled orchestration, RunResult, RouterNode, RunContext subclassing,
multi-predecessor DecisionNode fix, replace_node, headless export, and lazy datasets.
"""

from __future__ import annotations

import builtins
import json
import subprocess
import sys
from dataclasses import dataclass

import networkx as nx
import pandas as pd
import pytest

from pyautocausal import (
    BaseExecutionHook,
    ExecutableGraph,
    MemorySink,
    NodeState,
    PIPELINE_REGISTRY,
    RouterNode,
    RunContext,
    RunResult,
    create_cross_sectional_graph,
    export_outputs,
)
from pyautocausal.persistence.notebook_export import NotebookExporter
from pyautocausal.persistence.visualizer import visualize_graph


def test_executable_graph_composes_not_inherits_digraph():
    graph = ExecutableGraph()
    assert not isinstance(graph, nx.DiGraph)
    assert isinstance(graph.networkx_graph, nx.DiGraph)
    assert graph.is_dag()


def test_orchestration_package_has_no_top_level_persistence_or_data_imports():
    import ast
    from pathlib import Path
    import pyautocausal.orchestration as orch

    orch_dir = Path(orch.__file__).parent
    for py_file in sorted(orch_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(
                        ("pyautocausal.persistence", "pyautocausal.data")
                    ), f"{py_file.name} has top-level import {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                forbidden = (
                    mod == "persistence"
                    or mod.startswith(("persistence.", "pyautocausal.persistence"))
                    or mod == "data"
                    or mod.startswith(("data.", "pyautocausal.data"))
                )
                assert not forbidden, (
                    f"{py_file.name} has top-level import from {mod}"
                )


def test_run_context_typed_dataclass_subclass_works_with_nodes_and_provenance():
    @dataclass
    class AnalysisContext(RunContext):
        alpha: float = 0.05
        estimator_name: str = "ols"

    ctx = AnalysisContext(metadata={"extra": 7}, alpha=0.01, estimator_name="dml")
    assert ctx.alpha == 0.01
    assert ctx.estimator_name == "dml"
    assert ctx.extra == 7
    assert "alpha" not in ctx.metadata
    assert ctx.as_dict() == {"extra": 7, "alpha": 0.01, "estimator_name": "dml"}
    assert ctx.get("alpha") == 0.01
    assert "estimator_name" in ctx

    # Dynamic attributes still land in metadata
    ctx.custom_flag = True
    assert ctx.metadata["custom_flag"] is True

    def summarize(alpha: float, estimator_name: str, extra: int) -> dict:
        return {"alpha": alpha, "estimator_name": estimator_name, "extra": extra}

    graph = ExecutableGraph().configure_runtime(run_context=ctx)
    graph.create_node("summary", summarize)
    run_result = graph.run()
    assert run_result.get("summary") == {
        "alpha": 0.01,
        "estimator_name": "dml",
        "extra": 7,
    }
    report = run_result.to_report()
    assert report["run_context"]["alpha"] == 0.01
    assert report["run_context"]["estimator_name"] == "dml"
    assert report["run_context"]["extra"] == 7


def test_decision_node_multi_predecessor_join_not_prematurely_passed():
    """A node reachable via a second active branch must NOT be skipped when one decision branch is inactive."""
    def branch_a(x: int) -> int:
        return x * 10

    def combine(x: int) -> int:
        return x + 1

    graph = ExecutableGraph().create_input_node("x", int)
    graph.create_decision_node("d1", lambda x: x > 10, predecessors=["x"])
    graph.create_decision_node("d2", lambda x: x <= 10, predecessors=["x"])
    graph.create_node("shared_target", combine, predecessors=["d1", "d2"])
    graph.create_node("other_true", branch_a, predecessors=["d1"])
    graph.create_node("other_false", branch_a, predecessors=["d2"])

    # For x=5: d1 is False (d1 -> shared_target is False/non-traversable),
    # while d2 is True (d2 -> shared_target is True/traversable).
    graph.when_true("d1", "shared_target").when_false("d1", "other_true")
    graph.when_true("d2", "shared_target").when_false("d2", "other_false")

    res_low = graph.run(x=5)
    assert res_low.state("shared_target") == NodeState.COMPLETED
    assert res_low.get("shared_target") == 6
    assert res_low.state("other_true") == NodeState.COMPLETED
    assert res_low.state("other_false") == NodeState.PASSED

    # Original blueprint remains PENDING and reusable for x=20 too
    assert all(n.state == NodeState.PENDING for n in graph.nodes())
    res_high = graph.run(x=20)
    assert res_high.state("shared_target") == NodeState.COMPLETED
    assert res_high.get("shared_target") == 21
    assert res_high.state("other_true") == NodeState.PASSED
    assert res_high.state("other_false") == NodeState.COMPLETED


def test_router_node_multi_way_routing_visualization_and_notebook_replay(tmp_path):
    nbformat = pytest.importorskip("nbformat")

    def pick_mode(kind: str) -> str:
        return kind

    def run_a(kind: str) -> str:
        return f"A:{kind}"

    def run_b(kind: str) -> str:
        return f"B:{kind}"

    def run_c(kind: str) -> str:
        return f"C:{kind}"

    def finish(out: str) -> str:
        return out + "!"

    graph = ExecutableGraph().create_input_node("kind", str)
    graph.create_router_node("router", pick_mode, predecessors=["kind"])
    graph.create_node("path_a", run_a, predecessors=["router"])
    graph.create_node("path_b", run_b, predecessors=["router"])
    graph.create_node("path_c", run_c, predecessors=["router"])
    graph.when_route("router", "a", "path_a")
    graph.when_route("router", "b", "path_b")
    graph.when_route("router", "c", "path_c")
    graph.create_node("done", finish, predecessors={"out": ["path_a", "path_b", "path_c"]})

    assert isinstance(graph.get("router"), RouterNode)

    # Blueprint runs cleanly for each route without mutating blueprint
    res_b = graph.run(kind="b")
    assert res_b.decisions["router"] == "b"
    assert res_b.get("done") == "B:b!"
    assert res_b.state("path_a") == NodeState.PASSED
    assert res_b.state("path_b") == NodeState.COMPLETED
    assert res_b.state("path_c") == NodeState.PASSED

    res_c = graph.run(kind="c")
    assert res_c.decisions["router"] == "c"
    assert res_c.get("done") == "C:c!"
    assert res_c.state("path_b") == NodeState.PASSED

    # Unknown route fails clearly
    with pytest.raises(Exception, match="unknown route"):
        graph.run(kind="unknown")

    # Mermaid visualization renders diamond and route labels
    mermaid = visualize_graph(res_b.graph)
    assert "{router}" in mermaid
    assert "|b|" in mermaid

    # Notebook export skips RouterNode and replays active branch
    nb_path = tmp_path / "router.ipynb"
    NotebookExporter(res_b.graph).export_notebook(nb_path)
    nb = nbformat.read(nb_path, as_version=4)
    code_sources = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "path_b_output" in code_sources
    assert "path_a_output" not in code_sources


def test_replace_node_preserves_edges_and_decision_branches():
    graph = ExecutableGraph().create_input_node("x", int)
    graph.create_decision_node("pos", lambda x: x > 0, predecessors=["x"])
    graph.create_node("worker", lambda x: x * 2, predecessors=["pos"])
    graph.create_node("fallback", lambda x: -x, predecessors=["pos"])
    graph.when_true("pos", "worker").when_false("pos", "fallback")
    graph.create_node("out", lambda v: v + 1, predecessors={"v": ["worker", "fallback"]})

    # Swap worker implementation in-place
    graph.replace_node("worker", lambda x: x * 100)
    res = graph.run(x=3)
    assert res.get("out") == 301

    with pytest.raises(TypeError, match="Cannot replace"):
        graph.replace_node("pos", lambda x: True)


def test_execution_hooks_receive_lifecycle_events():
    events: list[tuple[str, str]] = []

    class RecorderHook(BaseExecutionHook):
        def on_graph_start(self, graph):
            events.append(("graph_start", ""))

        def on_node_start(self, graph, node):
            events.append(("node_start", node.name))

        def on_node_complete(self, graph, node, output):
            events.append(("node_complete", f"{node.name}={output}"))

        def on_graph_complete(self, graph, run_result):
            events.append(("graph_complete", ",".join(run_result.execution_order)))

    graph = ExecutableGraph().configure_runtime(hooks=[RecorderHook()])
    graph.create_node("a", lambda: 2)
    graph.create_node("b", lambda a: a + 5, predecessors=["a"])
    result = graph.run()

    assert isinstance(result, RunResult)
    assert result.get("b") == 7
    assert events == [
        ("graph_start", ""),
        ("node_start", "a"),
        ("node_complete", "a=2"),
        ("node_start", "b"),
        ("node_complete", "b=7"),
        ("graph_complete", "a,b"),
    ]


def test_headless_export_outputs_and_optional_nbformat_error(tmp_path, monkeypatch):
    graph = ExecutableGraph().create_node("answer", lambda: 42)
    graph.execute_graph()

    # Simulate missing nbformat
    real_import = builtins.__import__

    def block_nbformat(name, *args, **kwargs):
        if name == "nbformat" or name.startswith("nbformat."):
            raise ImportError("No module named 'nbformat'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_nbformat)

    # Headless export works without nbformat and without df/data_path
    export_outputs(graph, output_path=tmp_path, headless=True)
    report = json.loads((tmp_path / "execution_report.json").read_text())
    assert report["export"]["state"] == "completed"
    assert report["export"]["headless"] is True
    assert (tmp_path / "text" / "pipeline_visualization.md").exists()
    assert not (tmp_path / "pipeline_execution.ipynb").exists()

    # Notebook export fails with an actionable install hint
    with pytest.raises(ImportError, match=r"pyautocausal\[notebooks\]"):
        NotebookExporter(graph).export_notebook(tmp_path / "blocked.ipynb")


def test_datasets_module_is_lazy_on_import():
    code = (
        "import pandas as pd\n"
        "calls = []\n"
        "orig = pd.read_csv\n"
        "def tracked(*args, **kwargs):\n"
        "    calls.append(args[0])\n"
        "    return orig(*args, **kwargs)\n"
        "pd.read_csv = tracked\n"
        "import pyautocausal.datasets as ds\n"
        "assert calls == [], f'Eager CSV reads on import: {calls}'\n"
        "df = ds.load_lalonde()\n"
        "assert len(calls) == 1 and not df.empty\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_pipeline_registry_and_memory_sink_cross_sectional_run():
    assert "panel" in PIPELINE_REGISTRY
    assert "cross_sectional" in PIPELINE_REGISTRY

    sink = MemorySink()
    graph = create_cross_sectional_graph(sink=sink)
    frame = pd.DataFrame(
        {
            "treat": [0, 0, 0, 1, 1, 1],
            "y": [1.0, 2.0, 1.5, 11.0, 12.0, 11.5],
            "x": [0.1, 0.2, 0.3, 0.15, 0.25, 0.35],
        }
    )
    run_result = graph.run(df=frame)
    # Blueprint remains PENDING while artifacts landed in MemorySink
    assert all(n.state == NodeState.PENDING for n in graph.nodes())
    assert "ols_stand" in run_result.outputs
    artifact_names = {name for name, _ in sink.artifacts}
    assert "text/ols_stand_output" in artifact_names
    assert "execution_report" in artifact_names


def test_gated_multi_predecessor_node_cannot_bypass_closed_decision():
    """A node gated by a DecisionNode must NOT run via an ungated data predecessor."""
    executed: list[str] = []

    def gated_worker(x: int) -> int:
        executed.append("gated_worker")
        return x * 10

    def fallback_worker(x: int) -> int:
        executed.append("fallback_worker")
        return x + 1

    graph = ExecutableGraph().create_input_node("x", int)
    graph.create_node("prep", lambda x: x, predecessors=["x"])
    graph.create_decision_node("gate", lambda x: x > 0, predecessors=["x"])
    # gated_worker depends on BOTH gate (branching) and prep (non-branching data)
    graph.create_node("gated_worker", gated_worker, predecessors=["gate", "prep"])
    graph.create_node("fallback_worker", fallback_worker, predecessors=["gate"])
    graph.when_true("gate", "gated_worker").when_false("gate", "fallback_worker")

    res = graph.run(x=-5)
    assert res.get("gate") is False
    assert res.state("gated_worker") == NodeState.PASSED
    assert res.state("fallback_worker") == NodeState.COMPLETED
    assert executed == ["fallback_worker"]


def test_can_wire_nodes_and_persistence_hook_handle_future_annotations(tmp_path):
    """from __future__ import annotations (enabled at top of this file) must work for wiring and saving."""

    def produce() -> int:
        return 7

    def consume(val: int) -> dict[str, int]:
        return {"v": val}

    g1 = ExecutableGraph().create_node("produce", produce)
    g2 = ExecutableGraph().create_input_node("val", int).create_node(
        "consume",
        consume,
        predecessors=["val"],
        save_node=True,
    )
    g1.merge_with(g2, g1.get("produce") >> g2.get("val"))
    g1.configure_runtime(output_path=tmp_path)
    res = g1.run()
    assert res.get("consume") == {"v": 7}
    assert json.loads((tmp_path / "consume.json").read_text()) == {"v": 7}


def test_incomplete_execution_fires_on_graph_error_not_on_graph_complete():
    from pyautocausal.orchestration.graph import IncompleteExecutionError

    events: list[str] = []

    class Hook(BaseExecutionHook):
        def on_graph_complete(self, graph, run_result):
            events.append("complete")

        def on_graph_error(self, graph, error):
            events.append(f"error:{type(error).__name__}")

    graph = ExecutableGraph().configure_runtime(hooks=[Hook()])
    graph.create_node("a", lambda: 1)
    graph.create_node("b", lambda a: a + 1, predecessors=["a"])
    # Simulate a stalled graph with an already-failed node before execute_graph
    graph.get("a").mark_failed()
    with pytest.raises(IncompleteExecutionError):
        graph.execute_graph()
    assert events == ["error:IncompleteExecutionError"]


def test_run_result_report_snapshot_and_run_context_property_setter():
    @dataclass
    class PropContext(RunContext):
        _scale: int = 1

        @property
        def scale(self) -> int:
            return self._scale

        @scale.setter
        def scale(self, value: int) -> None:
            self._scale = int(value) * 2

    ctx = PropContext()
    ctx.scale = 5
    assert ctx.scale == 10
    assert "scale" not in ctx.metadata

    graph = ExecutableGraph().create_input_node("x", int)
    graph.create_node("double", lambda x: x * 2, predecessors=["x"])
    graph.fit(x=3)
    first_result = graph.last_run
    assert first_result is not None
    report_before = first_result.to_report()
    graph.reset().fit(x=99)
    # Report snapshot from first run must not be mutated by reset/second fit
    assert first_result.to_report() == report_before
    assert first_result.get("double") == 6


def test_notebook_export_run_result_nested_def_display_and_headless_sink_only(tmp_path):
    nbformat = pytest.importorskip("nbformat")

    @dataclass
    class CtxWithExtra(RunContext):
        factor: int = 3
        unused_unserializable: object = None

    def compute_with_helper(x: int, factor: int) -> int:
        def helper(v: int) -> int:
            return v + 1

        return helper(x) * factor

    def custom_display(val: int) -> None:
        print(f"RESULT={val}")

    ctx = CtxWithExtra(factor=4, unused_unserializable=object())
    graph = ExecutableGraph().configure_runtime(run_context=ctx)
    graph.create_input_node("x", int)
    graph.create_node(
        "calc",
        compute_with_helper,
        predecessors=["x"],
        display_function=custom_display,
    )
    run_res = graph.run(x=5)
    assert run_res.get("calc") == 24

    # Export notebook directly from RunResult
    nb_path = tmp_path / "nested.ipynb"
    NotebookExporter(run_res).export_notebook(nb_path)
    nb = nbformat.read(nb_path, as_version=4)
    code_cells = [c.source for c in nb.cells if c.cell_type == "code"]
    combined = "\n\n".join(code_cells)
    # Verify nested def kept valid syntax and display_function is defined
    compile(combined, str(nb_path), "exec")
    assert "def helper(v: int)" in combined
    assert "def custom_display(val: int)" in combined

    # Headless export with custom MemorySink and NO output_path (zero split-brain)
    mem_sink = MemorySink()
    ret = export_outputs(run_res, headless=True, sink=mem_sink)
    assert ret is None
    saved_names = {name for name, _ in mem_sink.artifacts}
    assert "execution_report" in saved_names
    assert "text/pipeline_visualization" in saved_names


def test_create_uplift_branch_composes_with_cross_sectional_decision_structure():
    from pyautocausal.pipelines import (
        add_shared_head,
        create_cross_sectional_decision_structure,
        create_uplift_branch,
    )

    graph = ExecutableGraph()
    add_shared_head(graph)
    create_cross_sectional_decision_structure(graph)
    create_uplift_branch(graph)
    assert graph.get("uplift_spec") is not None
    assert graph.get("s_learner_fit") is not None
    assert graph.get("double_ml_fit") is not None


def test_datasets_star_import_stays_lazy():
    code = (
        "import pandas as pd\n"
        "calls = []\n"
        "orig = pd.read_csv\n"
        "def tracked(*args, **kwargs):\n"
        "    calls.append(args[0])\n"
        "    return orig(*args, **kwargs)\n"
        "pd.read_csv = tracked\n"
        "from pyautocausal.datasets import *\n"
        "assert calls == [], f'Eager CSV reads on star import: {calls}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout
