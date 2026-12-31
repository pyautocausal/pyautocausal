"""Unit tests for Phase 2 core extensibility contracts, sinks, provenance, and portable export."""

from __future__ import annotations

import importlib.metadata
import json
import sys
import types
from dataclasses import FrozenInstanceError

import nbformat
import numpy as np
import pandas as pd
import pytest

from pyautocausal.core import (
    CausalSpec,
    DatasetSchema,
    Diagnostic,
    EffectEstimate,
    EstimationResult,
    Estimator,
    InferenceStatus,
    PluginRegistry,
    ProvenanceProvider,
    TreatmentKind,
    Weighter,
)
from pyautocausal.orchestration.graph import ExecutableGraph
from pyautocausal.persistence.notebook_export import NotebookExporter
from pyautocausal.persistence.output_config import OutputConfig
from pyautocausal.persistence.output_types import OutputType
from pyautocausal.persistence.provenance import graph_execution_report
from pyautocausal.persistence.sinks import (
    ArtifactSink,
    CompositeSink,
    LocalFileSink,
    MemorySink,
)


def test_dataset_schema_validation_and_control_inference():
    df = pd.DataFrame({
        "revenue": [1.0, 2.0, 3.0],
        "promo": [0, 1, 0],
        "merchant_id": ["a", "b", "c"],
        "week": [1, 1, 2],
        "x1": [10.0, 20.0, 30.0],
        "label": ["foo", "bar", "baz"],
    })
    schema = DatasetSchema(
        outcome="revenue",
        treatment="promo",
        unit="merchant_id",
        time="week",
    )
    assert schema.is_panel
    assert schema.treatment_cols == ("promo",)
    assert schema.infer_controls(df) == ("x1",)
    assert schema.with_controls([]).infer_controls(df) == ()

    multi = DatasetSchema(
        outcome="revenue",
        treatment=["arm_a", "arm_b"],
        treatment_kind=TreatmentKind.MULTI_ARM,
    )
    assert multi.treatment_cols == ("arm_a", "arm_b")
    assert multi.primary_treatment == "arm_a"

    with pytest.raises(ValueError, match="distinct"):
        DatasetSchema(outcome="y", treatment="y")
    with pytest.raises(ValueError, match="overlap"):
        DatasetSchema(outcome="y", treatment="treat", controls=("treat",))


def test_causal_spec_is_immutable_and_supports_copy_updates():
    df = pd.DataFrame({"y": [1.0, 2.0], "treat": [0, 1], "x": [0.5, 1.5]})
    schema = DatasetSchema(outcome="y", treatment="treat")
    spec = CausalSpec(data=df, schema=schema, design="cross_sectional")

    with pytest.raises(FrozenInstanceError):
        spec.design = "did"  # type: ignore[misc]
    with pytest.raises(TypeError):
        spec.options["foo"] = 1  # type: ignore[index]

    updated = spec.with_options(cov_type="HC3").with_weights(pd.Series([1.0, 2.0]))
    assert spec.options == {}
    assert updated.options["cov_type"] == "HC3"
    assert updated.weights is not None
    assert isinstance(spec, ProvenanceProvider)


def test_estimation_result_and_protocol_provenance():
    df = pd.DataFrame({"y": [1.0, 3.0, 2.0, 4.0], "treat": [0, 1, 0, 1], "x": [0.1, 0.2, 0.3, 0.4]})
    schema = DatasetSchema(outcome="y", treatment="treat")
    spec = CausalSpec(data=df, schema=schema, design="cross_sectional")
    effect = EffectEstimate(
        estimand="ATE",
        estimate=2.0,
        se=0.25,
        ci_low=1.51,
        ci_high=2.49,
        p_value=0.001,
        inference_status=InferenceStatus.VALID,
        inference_method="HC3",
    )
    result = EstimationResult(
        method="custom_dml",
        spec=spec,
        primary_effect=effect,
        cate=pd.Series([1.9, 2.1, 1.8, 2.2]),
        diagnostics={"nonfinite_check": float("nan"), "folds": 5},
        capabilities=frozenset({"ate", "cate"}),
        raw_model=object(),
    )

    assert isinstance(result, ProvenanceProvider)
    assert result.has_capability("ate")
    assert len(result.effects_frame()) == 1

    class CustomEstimator:
        name = "custom_dml"

        def fit(self, s: CausalSpec) -> EstimationResult:
            return result

    assert isinstance(CustomEstimator(), Estimator)

    graph = ExecutableGraph().configure_runtime()
    graph.create_input_node("spec", input_dtype=CausalSpec)
    graph.create_node("fit", action_function=lambda spec: CustomEstimator().fit(spec), predecessors=["spec"])
    graph.fit(spec=spec)

    report = graph_execution_report(graph)
    fit_analysis = report["nodes"]["fit"]["analysis"]
    assert fit_analysis["method"] == "custom_dml"
    assert fit_analysis["primary_effect"]["estimate"] == 2.0
    assert fit_analysis["diagnostics"]["nonfinite_check"] is None
    assert fit_analysis["cate_summary"]["count"] == 4
    assert "raw_model" not in fit_analysis
    # Must remain strictly JSON-serializable without NaN
    json.dumps(report, allow_nan=False)


def test_plugin_registry_explicit_and_entry_points(monkeypatch):
    registry: PluginRegistry[object] = PluginRegistry("pyautocausal.test_plugins")

    @registry.register("local_plugin")
    class LocalPlugin:
        name = "local_plugin"

    assert "local_plugin" in registry
    assert registry.get("local_plugin") is LocalPlugin

    with pytest.raises(ValueError, match="already registered"):
        registry.register("local_plugin", object())

    class FakeEntryPoint:
        name = "external_plugin"

        def load(self):
            return {"loaded": True}

    monkeypatch.setattr(
        "pyautocausal.core.registry.entry_points",
        lambda *, group: [FakeEntryPoint()] if group == "pyautocausal.test_plugins" else [],
    )
    assert registry.get("external_plugin") == {"loaded": True}
    assert registry.list() == ["external_plugin", "local_plugin"]


def test_artifact_sink_memory_local_and_composite(tmp_path):
    mem = MemorySink()
    local = LocalFileSink(tmp_path)
    composite = CompositeSink([mem, local])
    assert isinstance(mem, ArtifactSink)
    assert isinstance(local, ArtifactSink)
    assert isinstance(composite, ArtifactSink)

    graph = ExecutableGraph().configure_runtime(sink=composite)
    graph.create_input_node("x", input_dtype=int)
    graph.create_node(
        "summary",
        action_function=lambda x: f"value={x}",
        output_config=OutputConfig(output_type=OutputType.TEXT, output_filename="text/out"),
        save_node=True,
        predecessors=["x"],
    )
    graph.fit(x=7)

    assert mem.get("text/out", OutputType.TEXT) == "value=7"
    assert (tmp_path / "text" / "out.txt").read_text() == "value=7"
    assert (tmp_path / "execution_report.json").exists()
    assert ("execution_report", OutputType.JSON) in mem.artifacts


def test_notebook_exporter_respects_portable_packages(tmp_path, monkeypatch):
    """Downstream private packages listed in portable_packages are imported, never source-inlined."""
    mod_name = "proprietary_internal_pkg.custom_step"
    pkg = types.ModuleType("proprietary_internal_pkg")
    submod = types.ModuleType(mod_name)

    def secret_estimator(x: int) -> int:
        # Proprietary logic that must not be inlined into exported notebooks
        secret_constant = 1337
        return x + secret_constant

    secret_estimator.__module__ = mod_name
    submod.secret_estimator = secret_estimator  # type: ignore[attr-defined]
    pkg.custom_step = submod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "proprietary_internal_pkg", pkg)
    monkeypatch.setitem(sys.modules, mod_name, submod)

    graph = ExecutableGraph().configure_runtime()
    graph.create_input_node("x", input_dtype=int)
    graph.create_node("step", action_function=secret_estimator, predecessors=["x"])
    graph.fit(x=10)

    nb_path = tmp_path / "exported.ipynb"
    exporter = NotebookExporter(
        graph,
        portable_packages=("pyautocausal", "proprietary_internal_pkg"),
    )
    exporter.export_notebook(str(nb_path))

    nb = nbformat.read(nb_path, as_version=4)
    full_source = "\n".join(cell.source for cell in nb.cells)
    assert f"from {mod_name} import secret_estimator as _step_implementation" in full_source
    assert "secret_constant" not in full_source


def test_dataset_schema_rejects_overlapping_structural_roles_and_bad_kind():
    with pytest.raises(ValueError, match="unit and time"):
        DatasetSchema(outcome="y", treatment="d", unit="col", time="col")
    with pytest.raises(ValueError, match="unit"):
        DatasetSchema(outcome="y", treatment="d", unit="y")
    with pytest.raises(ValueError, match="weight"):
        DatasetSchema(outcome="y", treatment="d", weight="d")
    with pytest.raises(ValueError, match="instruments"):
        DatasetSchema(outcome="y", treatment="d", instruments=("d",))
    with pytest.raises(ValueError, match="treatment_kind"):
        DatasetSchema(outcome="y", treatment="d", treatment_kind=123)  # type: ignore[arg-type]

    schema = DatasetSchema(outcome="y", treatment="d", treatment_value="treated")
    assert schema.to_provenance()["treatment_value"] == "treated"


def test_effects_frame_and_strict_json_provenance():
    import json
    import numpy as np

    df = pd.DataFrame({"y": [1.0, 2.0], "treat": [0, 1]})
    spec = CausalSpec(
        data=df,
        schema=DatasetSchema(),
        options={"arr": np.array([1.0, 2.0]), "alpha": 0.05},
    )
    primary = EffectEstimate(estimand="ATT", estimate=float("nan"))
    e1 = EffectEstimate(estimand="event", estimate=1.25, metadata={"estimate": 999.0, "period": -1})
    e2 = EffectEstimate(estimand="event", estimate=2.5, metadata={"period": 0})
    result = EstimationResult(
        method="demo",
        spec=spec,
        primary_effect=primary,
        effects=(e1, e2),
        diagnostics={"placebo_vals": np.array([0.1, 0.2, 0.3])},
    )

    full_df = result.effects_frame(include_primary=True)
    assert len(full_df) == 3
    sub_df = result.effects_frame(include_primary=False)
    assert len(sub_df) == 2
    # Metadata must never overwrite canonical estimate column
    assert sub_df.iloc[0]["estimate"] == 1.25
    assert sub_df.iloc[0]["period"] == -1

    prov = result.to_provenance()
    encoded = json.dumps(prov, allow_nan=False)
    assert "placebo_vals" in encoded
    assert prov["primary_effect"]["estimate"] is None
    assert "arr" not in prov.get("options", {})


def test_plugin_registry_survives_broken_entry_point(monkeypatch):
    class _BrokenEP:
        name = "broken"

        def load(self):
            raise ImportError("missing optional dep")

    class _GoodEP:
        name = "good"

        def load(self):
            return "ok"

    import pyautocausal.core.registry as reg_mod

    monkeypatch.setattr(reg_mod, "entry_points", lambda group: [_BrokenEP(), _GoodEP()])
    reg = PluginRegistry("pyautocausal.test_broken")
    assert reg.list() == ["good"]
    assert reg.get("good") == "ok"


def test_local_file_sink_normalizes_writers_blocks_escape_and_registers_builtins(tmp_path):
    from pyautocausal.core import SINK_REGISTRY

    assert {"local", "memory", "composite"}.issubset(set(SINK_REGISTRY.list()))

    sink = LocalFileSink(
        tmp_path,
        writers={OutputType.TEXT: ("md", lambda p, d: p.write_text(d, encoding="utf-8"))},
    )
    saved = sink.save("notes/summary", "# hi", OutputType.TEXT)
    assert saved.name == "summary.md"

    with pytest.raises(ValueError, match="escapes"):
        sink.save("../escape", "bad", OutputType.TEXT)
    with pytest.raises(ValueError, match="relative"):
        sink.save("/tmp/abs_escape", "bad", OutputType.TEXT)

    # Failed pickle must not leave a truncated .pkl file behind
    with pytest.raises(RuntimeError):
        sink.save("bad_pkl", lambda x: x, OutputType.PICKLE)
    assert not (tmp_path / "bad_pkl.pkl").exists()
