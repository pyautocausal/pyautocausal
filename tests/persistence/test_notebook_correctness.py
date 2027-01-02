import json
import sys
import nbformat
import numpy as np
import pandas as pd
import pytest
from pyautocausal.orchestration.graph import ExecutableGraph
from pyautocausal.orchestration.run_context import RunContext
from pyautocausal.persistence.notebook_export import NotebookExporter
from pyautocausal.persistence.notebook_runner import run_notebook_and_create_html
from pyautocausal.pipelines.library.specifications import create_cross_sectional_specification
from pyautocausal.pipelines.library.estimators import fit_ols


def treatment_estimate(fit) -> float:
    return float(fit.model.params['treat'])


def _execute_export(path):
    notebook = nbformat.read(path, as_version=4)
    namespace = {}
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            exec(compile(cell.source, str(path), 'exec'), namespace)
    return notebook, namespace


def test_exported_public_estimate_matches_run_with_explicit_controls(tmp_path):
    rng = np.random.default_rng(41)
    treatment = np.tile([0, 1], 50)
    x = rng.normal(size=100) + treatment
    frame = pd.DataFrame({'treat': treatment, 'x': x,
                          'y': 3 + 10 * treatment + 2 * x,
                          'id_unit': np.arange(100)})
    data_path = tmp_path / 'data.csv'
    frame.to_csv(data_path, index=False)
    context = RunContext(metadata={'control_cols': ['x']})
    graph = ExecutableGraph().configure_runtime(output_path=tmp_path, run_context=context)
    graph.create_input_node('data', pd.DataFrame)
    graph.create_node('specification', create_cross_sectional_specification, ['data'])
    graph.create_node('fit', fit_ols, ['specification'])
    graph.create_node('estimate', treatment_estimate, ['fit'], save_node=True)
    graph.fit(data=frame)
    path = tmp_path / 'analysis.ipynb'
    NotebookExporter(graph).export_notebook(path, str(data_path), 'pd.read_csv')
    notebook, namespace = _execute_export(path)
    assert abs(namespace['estimate_output'] - 10) < 1e-10
    assert abs(namespace['estimate_output'] - graph.get('estimate').get_result_value()) < 1e-10
    report = notebook.metadata.pyautocausal
    assert report['nodes']['specification']['analysis']['control_cols'] == ['x']
    assert report['nodes']['specification']['analysis']['rows'] == 100
    assert report['run_context']['control_cols'] == ['x']
    assert json.loads((tmp_path / 'estimate.json').read_text()) == graph.get('estimate').get_result_value()


def test_exported_join_uses_only_completed_alternative(tmp_path):
    def first():
        return 12
    def second():
        return 50
    def join(number, multiplier=1):
        return number * multiplier
    graph = ExecutableGraph().configure_runtime(run_context=RunContext({'multiplier': 3}))
    graph.create_node('a', first).create_node('b', second)
    graph.get('b').mark_passed()
    graph.create_node('result', join, {'number': ['a', 'b']})
    graph.execute_graph()
    path = tmp_path / 'join.ipynb'
    NotebookExporter(graph).export_notebook(path)
    notebook, namespace = _execute_export(path)
    assert namespace['result_output'] == 36
    assert notebook.metadata.pyautocausal['nodes']['b']['state'] == 'passed'
    assert all('b_output' not in cell.source for cell in notebook.cells if cell.cell_type == 'code')


def test_current_interpreter_kernel_ignores_stale_user_python3(tmp_path, monkeypatch):
    kernels = tmp_path / 'jupyter' / 'kernels' / 'python3'
    kernels.mkdir(parents=True)
    kernel = kernels / 'kernel.json'
    stale = {'argv': ['/nonexistent/stale/python', '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
             'display_name': 'stale', 'language': 'python'}
    kernel.write_text(json.dumps(stale))
    monkeypatch.setenv('JUPYTER_PATH', str(tmp_path / 'jupyter'))
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(
        f"import sys\nassert sys.executable == {sys.executable!r}\nprint('correct-current-interpreter')")])
    path = tmp_path / 'interpreter.ipynb'
    nbformat.write(notebook, path)
    html = run_notebook_and_create_html(path)
    assert 'correct-current-interpreter' in html.read_text()
    assert json.loads(kernel.read_text()) == stale


def test_compact_export_keeps_execution_diagnostics_and_descriptions(tmp_path):
    def meaning() -> int:
        """A documented result for the reader."""
        return 42
    graph = ExecutableGraph().create_node('answer', meaning)
    graph.execute_graph()
    path = tmp_path / 'compact.ipynb'
    NotebookExporter(graph).export_notebook(path, compact=True)
    notebook, namespace = _execute_export(path)
    assert namespace['answer_output'] == 42
    assert any(cell.metadata.get('jupyter', {}).get('source_hidden') for cell in notebook.cells)
    assert any('A documented result for the reader.' in cell.source
               for cell in notebook.cells if cell.cell_type == 'markdown')
    assert notebook.metadata.pyautocausal['nodes']['answer']['state'] == 'completed'
    cloned = graph.clone()
    assert cloned.get('answer').node_description == graph.get('answer').node_description


def test_notebook_missing_extra_has_install_instruction(tmp_path, monkeypatch):
    import pyautocausal.persistence.notebook_runner as runner
    import pytest
    path = tmp_path / 'example.ipynb'
    nbformat.write(nbformat.v4.new_notebook(), path)
    monkeypatch.setattr(runner, 'find_spec', lambda package: None)
    with pytest.raises(ImportError, match=r"pyautocausal\[notebooks\]"):
        runner.run_notebook_and_create_html(path)
    with pytest.raises(ImportError, match=r"pyautocausal\[notebooks\]"):
        runner.convert_notebook_to_html(path)


def test_merged_graph_notebook_replays_passthrough_and_lambda(tmp_path):
    def source() -> int:
        return 3
    left = ExecutableGraph().create_node('source', source)
    right = ExecutableGraph().create_input_node('number', int)
    right.create_node('answer', lambda number: number * 2, ['number'])
    left.merge_with(right, left.get('source') >> right.get('number'))
    left.execute_graph()
    path = tmp_path / 'merged.ipynb'
    NotebookExporter(left).export_notebook(path)
    _, namespace = _execute_export(path)
    assert namespace['answer_output'] == 6


def test_notebook_replays_explicit_binding_from_decision(tmp_path):
    def source():
        return 3
    def positive(number):
        return number > 0
    def answer(value):
        return value * 2
    graph = ExecutableGraph().create_node('source', source)
    graph.create_decision_node('decision', positive, ['source'])
    graph.create_node('answer', answer, {'value': 'decision'})
    graph.when_true('decision', 'answer')
    graph.execute_graph()
    path = tmp_path / 'decision.ipynb'
    NotebookExporter(graph).export_notebook(path)
    _, namespace = _execute_export(path)
    assert namespace['answer_output'] == graph.get('answer').get_result_value() == 6


def test_notebook_preserves_bindings_through_nested_decisions(tmp_path):
    def first():
        return 3
    def second():
        return 5
    def positive(left, right):
        return left < right
    def answer(left, right):
        return left * 10 + right
    graph = ExecutableGraph().create_node('a', first).create_node('b', second)
    graph.create_decision_node('check', positive, {'left': 'a', 'right': 'b'})
    graph.create_decision_node('check_again', positive, ['check'])
    graph.create_node('answer', answer, ['check_again'])
    graph.when_true('check', 'check_again').when_true('check_again', 'answer')
    graph.execute_graph()
    path = tmp_path / 'nested_decisions.ipynb'
    NotebookExporter(graph).export_notebook(path)
    _, namespace = _execute_export(path)
    assert namespace['answer_output'] == graph.get('answer').get_result_value() == 35


def test_notebook_named_optional_binding_preserves_required_context(tmp_path):
    def source():
        return 3
    def result(data, multiplier=2):
        return data * multiplier
    graph = ExecutableGraph().configure_runtime(run_context=RunContext({'data': 10}))
    graph.create_node('factor', source).create_node('result', result, {'multiplier': 'factor'})
    graph.execute_graph()
    path = tmp_path / 'binding.ipynb'
    NotebookExporter(graph).export_notebook(path)
    _, namespace = _execute_export(path)
    assert namespace['result_output'] == graph.get('result').get_result_value() == 30


def test_notebook_preserves_array_shape_dtype_and_numerical_behavior(tmp_path):
    def calculate(coefficients):
        return coefficients * 2
    values = np.array([[1, 2], [3, 4]], dtype=np.int16)
    graph = ExecutableGraph().configure_runtime(run_context=RunContext({'coefficients': values}))
    graph.create_node('result', calculate).execute_graph()
    path = tmp_path / 'array.ipynb'
    NotebookExporter(graph).export_notebook(path)
    _, namespace = _execute_export(path)
    result = namespace['result_output']
    assert result.dtype == values.dtype
    np.testing.assert_array_equal(result, graph.get('result').get_result_value())


def test_notebook_preserves_datetime_scalar_and_nested_tuple_context(tmp_path):
    import datetime
    from zoneinfo import ZoneInfo
    def identity(values):
        return values
    values = (
        pd.Timestamp('2024-03-30 12:00:00.123456789', tz='Europe/Berlin'),
        pd.Timedelta('2 days 3ns'),
        datetime.datetime(2024, 10, 27, 2, 30, tzinfo=ZoneInfo('Europe/Berlin'), fold=1),
        datetime.date(2024, 2, 29),
        datetime.timedelta(days=2, microseconds=3),
        np.datetime64('2024-01-01T12:23:34.123456789'),
        np.timedelta64(13, 'ns'),
        np.int16(7),
        {'nested': (1, (2,))},
    )
    graph = ExecutableGraph().configure_runtime(run_context=RunContext({'values': values}))
    graph.create_node('result', identity).execute_graph()
    path = tmp_path / 'typed-context.ipynb'
    NotebookExporter(graph).export_notebook(path)
    _, namespace = _execute_export(path)
    result = namespace['result_output']
    assert type(result) is tuple
    assert result == values
    assert [type(value) for value in result] == [type(value) for value in values]
    assert str(result[0].tz) == 'Europe/Berlin'
    assert result[2].fold == 1
    assert result[5].dtype == values[5].dtype
    assert result[6].dtype == values[6].dtype


def test_notebook_rejects_unsupported_consumed_context_without_changing_graph(tmp_path):
    import pytest
    def identity(value):
        return value
    class Settings:
        pass
    context = RunContext({'value': Settings()})
    graph = ExecutableGraph().configure_runtime(run_context=context)
    graph.create_node('result', identity).execute_graph()
    with pytest.raises(ValueError, match="Cannot export run-context value 'value'.*Settings"):
        NotebookExporter(graph).export_notebook(tmp_path / 'unsupported.ipynb')
    assert graph.run_context is context


def test_notebook_ignores_context_values_not_used_by_the_executed_functions(tmp_path):
    def answer():
        return 42
    graph = ExecutableGraph().configure_runtime(run_context=RunContext({'unused': object()}))
    graph.create_node('result', answer).execute_graph()
    path = tmp_path / 'unused-context.ipynb'
    NotebookExporter(graph).export_notebook(path)
    _, namespace = _execute_export(path)
    assert namespace['result_output'] == 42


def test_notebook_rejects_ambiguous_single_loader_for_multiple_inputs(tmp_path):
    import pytest
    def difference(treated, control):
        return treated.y.mean() - control.y.mean()
    graph = ExecutableGraph().create_input_node('treated', pd.DataFrame)
    graph.create_input_node('control', pd.DataFrame)
    graph.create_node('result', difference, {'treated': 'treated', 'control': 'control'})
    graph.fit(treated=pd.DataFrame({'y': [5.]}), control=pd.DataFrame({'y': [2.]}))
    path = tmp_path / 'multiple-inputs.ipynb'
    with pytest.raises(ValueError, match='single data_path/loading_function.*multiple inputs'):
        NotebookExporter(graph).export_notebook(path, 'treated.csv', 'pd.read_csv')
    assert not path.exists()
    # Manual export still gives each input its own editable cell.
    NotebookExporter(graph).export_notebook(path)
    notebook = nbformat.read(path, as_version=4)
    assert any('treated_output = None' in cell.source for cell in notebook.cells)
    assert any('control_output = None' in cell.source for cell in notebook.cells)



def test_notebook_preserves_pytz_datetime_instants_and_ambiguous_offsets(tmp_path):
    import datetime
    import pytz

    def inspect_datetime(when):
        return (when.isoformat(), when.timestamp(), when.utcoffset().total_seconds(), when.fold)

    zone = pytz.timezone('America/New_York')
    values = [
        zone.localize(datetime.datetime(2024, 7, 1, 12, 13, 14, 123456)),
        zone.localize(datetime.datetime(2024, 1, 1, 12)),
        zone.localize(datetime.datetime(2024, 11, 3, 1, 30), is_dst=True),
        zone.localize(datetime.datetime(2024, 11, 3, 1, 30), is_dst=False),
    ]
    for index, value in enumerate(values):
        graph = ExecutableGraph().configure_runtime(run_context=RunContext({'when': value}))
        graph.create_node('result', inspect_datetime).execute_graph()
        path = tmp_path / f'pytz-{index}.ipynb'
        NotebookExporter(graph).export_notebook(path)
        _, namespace = _execute_export(path)
        assert namespace['result_output'] == graph.get('result').get_result_value()


def test_notebook_rejects_nonexistent_local_datetimes_instead_of_changing_them(tmp_path):
    import datetime
    import pytz
    import pytest
    from zoneinfo import ZoneInfo

    def identity(when):
        return when

    wall_time = datetime.datetime(2024, 3, 10, 2, 30)
    values = [
        pytz.timezone('America/New_York').localize(wall_time, is_dst=False),
        wall_time.replace(tzinfo=ZoneInfo('America/New_York')),
    ]
    for value in values:
        context = RunContext({'when': value})
        graph = ExecutableGraph().configure_runtime(run_context=context)
        graph.create_node('result', identity).execute_graph()
        with pytest.raises(ValueError, match='Nonexistent or inconsistent local datetime'):
            NotebookExporter(graph).export_notebook(tmp_path / 'nonexistent.ipynb')
        assert graph.run_context is context


def test_notebook_unwraps_portable_partial_with_dataclass_and_renders_estimation_result(tmp_path):
    from functools import partial
    from pyautocausal import CausalSpec, DatasetSchema, export_outputs
    from pyautocausal.core.results import EffectEstimate, EstimationResult, InferenceStatus
    from pyautocausal.estimators.ols import OLSEstimator

    def fit_with_schema(df: pd.DataFrame, *, schema: DatasetSchema) -> EstimationResult:
        spec = CausalSpec(data=df, schema=schema, design="cross_sectional")
        return OLSEstimator().fit(spec)

    # Register as portable via pyautocausal-style top-level partial using built-in OLS
    rng = np.random.default_rng(7)
    t = np.tile([0, 1], 40)
    x = rng.normal(size=80)
    df = pd.DataFrame({"y": 1.0 + 4.5 * t + 0.8 * x, "t": t, "x": x, "u": np.arange(80)})
    schema = DatasetSchema(outcome="y", treatment="t", controls=("x",), unit="u")

    graph = ExecutableGraph().configure_runtime(
        run_context=RunContext({"workflow": "demo_ols", "outcome_col": "y", "treatment_col": "t"})
    )
    graph.create_input_node("df", pd.DataFrame)
    graph.create_node("fit", partial(fit_with_schema, schema=schema), {"df": "df"})
    graph.fit(df=df)

    export_outputs(graph, df=df, output_path=tmp_path, include_notebook=True, include_html=True)

    nb = nbformat.read(tmp_path / "pipeline_execution.ipynb", as_version=4)
    html = (tmp_path / "pipeline_execution.html").read_text(encoding="utf-8")

    # Executive summary appears near the top with the effect estimate
    assert any("## Executive Summary" in cell.source for cell in nb.cells[:3])
    assert "4.5000" in html
    assert "DatasetSchema(" in "\n".join(c.source for c in nb.cells if c.cell_type == "code")

    # Replay via plain Python exec from tmp_path so relative parquet path resolves
    import os
    old_cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        _, ns = _execute_export(tmp_path / "pipeline_execution.ipynb")
    finally:
        os.chdir(old_cwd)
    assert isinstance(ns["fit_output"], EstimationResult)
    assert abs(ns["fit_output"].primary_effect.estimate - 4.5) < 1e-8
    assert "4.5000" in ns["fit_output"].to_markdown()
    assert "4.5000" in ns["fit_output"]._repr_html_()


def test_export_outputs_without_root_input_node_and_with_portable_packages(tmp_path, monkeypatch):
    import types
    from functools import partial
    from pyautocausal import export_outputs

    mod_name = "custom_portable_pkg.steps"
    pkg = types.ModuleType("custom_portable_pkg")
    submod = types.ModuleType(mod_name)

    def produce(scale: int = 1) -> int:
        return 7 * scale

    produce.__module__ = mod_name
    submod.produce = produce  # type: ignore[attr-defined]
    pkg.steps = submod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "custom_portable_pkg", pkg)
    monkeypatch.setitem(sys.modules, mod_name, submod)

    graph = ExecutableGraph().configure_runtime()
    graph.create_node("source", partial(produce, scale=3), display_function=print)
    graph.execute_graph()

    # No df or data_path required when graph has no root InputNode
    export_outputs(
        graph,
        output_path=tmp_path,
        include_notebook=True,
        include_html=False,
        portable_packages=("pyautocausal", "custom_portable_pkg"),
    )
    nb = nbformat.read(tmp_path / "pipeline_execution.ipynb", as_version=4)
    full_code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert f"from {mod_name} import produce as _source_implementation" in full_code
    assert "def source_function" not in full_code
    _, ns = _execute_export(tmp_path / "pipeline_execution.ipynb")
    assert ns["source_output"] == 21


def test_export_outputs_handles_lossless_parquet_dtype_coercions(tmp_path):
    from pyautocausal import export_outputs

    df = pd.DataFrame(
        {
            "label": pd.Series(["a", "b", "c"], dtype="string[pyarrow]"),
            "ts": pd.date_range("2025-01-01", periods=3, freq="D").as_unit("s"),
            "y": [1.0, 2.0, 3.0],
        }
    )
    graph = ExecutableGraph().create_input_node("data", pd.DataFrame)
    graph.create_node("total", lambda data: float(data["y"].sum()), ["data"], display_function=print)
    graph.fit(data=df)

    export_outputs(graph, df=df, output_path=tmp_path, include_notebook=True, include_html=True)
    html = (tmp_path / "pipeline_execution.html").read_text(encoding="utf-8")
    assert "<pre>6.0\n</pre>" in html


def test_export_outputs_rejects_categorical_to_numeric_parquet_coercion(tmp_path):
    from pyautocausal import export_outputs

    df = pd.DataFrame({"cat_int": pd.Categorical([1, 2, 1]), "y": [1.0, 2.0, 3.0]})
    graph = ExecutableGraph().create_input_node("data", pd.DataFrame)
    graph.create_node("total", lambda data: float(data["y"].sum()), ["data"])
    graph.fit(data=df)

    with pytest.raises(ValueError, match="cannot be replayed faithfully"):
        export_outputs(graph, df=df, output_path=tmp_path, include_notebook=True, include_html=False)


def test_export_outputs_uses_read_parquet_for_parquet_data_path(tmp_path):
    from pyautocausal import export_outputs

    df = pd.DataFrame({"y": [1.0, 2.0, 3.0]})
    pq_path = tmp_path / "input.parquet"
    df.to_parquet(pq_path)

    graph = ExecutableGraph().create_input_node("data", pd.DataFrame)
    graph.create_node("total", lambda data: float(data["y"].sum()), ["data"])
    graph.fit(data=df)

    out_dir = tmp_path / "out"
    export_outputs(graph, data_path=pq_path, output_path=out_dir, include_notebook=True, include_html=False)
    nb = nbformat.read(out_dir / "pipeline_execution.ipynb", as_version=4)
    full_code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "pd.read_parquet(" in full_code
    assert "pd.read_csv(" not in full_code


def test_notebook_never_emits_from_main_imports_for_parameters_or_locals(tmp_path, monkeypatch):
    import __main__

    monkeypatch.setattr(__main__, "df", "sentinel_global", raising=False)

    def summarize(df: pd.DataFrame) -> float:
        total = float(df["y"].sum())
        return total

    summarize.__module__ = "__main__"
    df_in = pd.DataFrame({"y": [1.0, 2.0, 3.0]})
    graph = ExecutableGraph().create_input_node("df", pd.DataFrame)
    graph.create_node("summarize", summarize, ["df"])
    graph.fit(df=df_in)

    nb_path = tmp_path / "main_func.ipynb"
    NotebookExporter(graph).export_notebook(nb_path)
    nb = nbformat.read(nb_path, as_version=4)
    full_code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "from __main__ import" not in full_code


def test_executive_summary_and_results_respect_ci_level_and_escape_markdown(tmp_path):
    from pyautocausal import CausalSpec, DatasetSchema
    from pyautocausal.core.results import EffectEstimate, EstimationResult, InferenceStatus

    dummy_spec = CausalSpec(
        data=pd.DataFrame({"y": [1.0, 2.0], "t": [0, 1], "u": [1, 2]}),
        schema=DatasetSchema(outcome="y", treatment="t", unit="u"),
        design="cross_sectional",
    )
    eff_90 = EffectEstimate(
        estimand="ATT",
        estimate=2.0,
        se=0.5,
        ci_low=1.18,
        ci_high=2.82,
        p_value=0.0001,
        ci_level=0.90,
        inference_status=InferenceStatus.VALID,
        label="arm | <img onerror=1>",
    )
    eff_95 = EffectEstimate(
        estimand="ATE",
        estimate=1.0,
        se=0.25,
        ci_low=0.51,
        ci_high=1.49,
        p_value=0.0001,
        ci_level=0.95,
        inference_status=InferenceStatus.VALID,
        label="second",
    )
    res_single = EstimationResult(
        method="demo",
        spec=dummy_spec,
        primary_effect=eff_90,
        effects=(eff_90,),
        diagnostics={"warnings": ["bad | <script>x</script>"]},
    )
    md_single = res_single.to_markdown()
    assert "90% CI" in md_single
    assert "95% CI" not in md_single
    assert "<img" not in md_single
    assert "<script>" not in md_single
    assert "\\|" in md_single

    res_mixed = EstimationResult(
        method="demo", spec=dummy_spec, primary_effect=eff_90, effects=(eff_90, eff_95)
    )
    md_mixed = res_mixed.to_markdown()
    assert "| CI |" in md_mixed
    assert "(90%)" in md_mixed and "(95%)" in md_mixed

    graph = ExecutableGraph().configure_runtime()
    graph.create_node("fit", lambda: res_single)
    graph.execute_graph()
    nb_path = tmp_path / "ci90.ipynb"
    NotebookExporter(graph).export_notebook(nb_path)
    nb = nbformat.read(nb_path, as_version=4)
    summary_md = nb.cells[1].source
    assert "90% CI" in summary_md
    assert "95% CI" not in summary_md
    assert "<img" not in summary_md


def test_context_serialization_handles_flag_array_nan_and_cycles(monkeypatch):
    import dataclasses
    import enum
    import types

    mod_name = "custom_ser_pkg.cfg"
    pkg = types.ModuleType("custom_ser_pkg")
    submod = types.ModuleType(mod_name)

    class Perm(enum.Flag):
        R = 1
        W = 2

    @dataclasses.dataclass
    class Cfg:
        arr: np.ndarray = dataclasses.field(default_factory=lambda: np.array([1, 2]))
        tol: float = float("nan")
        perm: Perm = Perm.R

    Perm.__module__ = mod_name
    Cfg.__module__ = mod_name
    submod.Perm = Perm  # type: ignore[attr-defined]
    submod.Cfg = Cfg  # type: ignore[attr-defined]
    pkg.cfg = submod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "custom_ser_pkg", pkg)
    monkeypatch.setitem(sys.modules, mod_name, submod)

    graph = ExecutableGraph()
    exporter = NotebookExporter(graph, portable_packages=("pyautocausal", "custom_ser_pkg"))

    # Array default_factory + NaN default + combined Flag
    expr = exporter._context_value_expression(Cfg(perm=Perm.R | Perm.W))
    assert expr == "Cfg(perm=Perm(3))"

    # Non-default array is serialized without raising ValueError on bool(array == array)
    expr2 = exporter._context_value_expression(Cfg(arr=np.array([3, 4])))
    assert "arr=" in expr2 and "tol=" not in expr2

    # Circular container raises ValueError instead of RecursionError
    cyclic: list = []
    cyclic.append(cyclic)
    with pytest.raises(ValueError, match="Circular reference"):
        exporter._context_value_expression(cyclic)


def test_provenance_deduplicates_identical_transformations_across_nodes():
    from pyautocausal import CausalSpec, DatasetSchema
    from pyautocausal.estimators.ols import OLSEstimator

    df = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "t": [0, 1, 0, 1], "u": [1, 2, 3, 4]})
    df.attrs["time_period_mapping"] = [{"raw": f"p{i}", "encoded": i} for i in range(50)]
    schema = DatasetSchema(outcome="y", treatment="t", unit="u")

    graph = ExecutableGraph().create_input_node("data", pd.DataFrame)
    graph.create_node(
        "spec_node",
        lambda data: CausalSpec(data=data, schema=schema, design="cross_sectional"),
        ["data"],
    )
    graph.create_node("fit_node", lambda spec_node: OLSEstimator().fit(spec_node), ["spec_node"])
    graph.fit(data=df)

    report = graph.execution_report()
    assert isinstance(report["nodes"]["data"]["analysis"]["transformations"]["time_period_mapping"], list)
    assert report["nodes"]["spec_node"]["analysis"]["transformations"] == {"same_as": "data"}
    assert report["nodes"]["fit_node"]["analysis"]["transformations"] == {"same_as": "data"}


def test_executive_summary_renders_multi_arm_effects_and_keeps_event_study_concise(tmp_path):
    from pyautocausal import CausalSpec, DatasetSchema
    from pyautocausal.core.results import EffectEstimate, EstimationResult, InferenceStatus

    dummy_spec = CausalSpec(
        data=pd.DataFrame({"y": [1.0, 2.0], "t": [0, 1], "u": [1, 2]}),
        schema=DatasetSchema(outcome="y", treatment="t", unit="u"),
        design="cross_sectional",
    )

    # 1. Multi-arm experiment with 7 treatment arms where primary_effect is effects[0]
    arms_7 = tuple(
        EffectEstimate(
            estimand="ATE",
            estimate=float(i + 1),
            se=0.25,
            ci_low=float(i + 1) - 0.49,
            ci_high=float(i + 1) + 0.49,
            p_value=0.001,
            inference_status=InferenceStatus.VALID,
            label=f"arm_{i + 1} vs control",
        )
        for i in range(7)
    )
    res_7 = EstimationResult(
        method="multi_arm_ols",
        spec=dummy_spec,
        primary_effect=arms_7[0],
        effects=arms_7,
        capabilities=frozenset({"ate"}),
    )
    g7 = ExecutableGraph().configure_runtime()
    g7.create_node("fit", lambda: res_7)
    g7.execute_graph()
    nb7_path = tmp_path / "multi_arm_7.ipynb"
    NotebookExporter(g7).export_notebook(nb7_path)
    summary_7 = nbformat.read(nb7_path, as_version=4).cells[1].source
    for i in range(7):
        assert f"arm_{i + 1} vs control" in summary_7
    assert "more effect(s)" not in summary_7

    # 2. Multi-arm experiment with 20 arms caps at 15 rows with overflow footer
    arms_20 = tuple(
        EffectEstimate(
            estimand="ATE",
            estimate=float(i + 1),
            se=0.1,
            ci_low=float(i + 1) - 0.2,
            ci_high=float(i + 1) + 0.2,
            p_value=0.001,
            inference_status=InferenceStatus.VALID,
            label=f"arm_{i + 1:02d}",
        )
        for i in range(20)
    )
    res_20 = EstimationResult(
        method="multi_arm_ols",
        spec=dummy_spec,
        primary_effect=arms_20[0],
        effects=arms_20,
        capabilities=frozenset({"ate"}),
    )
    g20 = ExecutableGraph().configure_runtime()
    g20.create_node("fit", lambda: res_20)
    g20.execute_graph()
    nb20_path = tmp_path / "multi_arm_20.ipynb"
    NotebookExporter(g20).export_notebook(nb20_path)
    summary_20 = nbformat.read(nb20_path, as_version=4).cells[1].source
    assert "arm_01" in summary_20
    assert "arm_15" in summary_20
    assert "arm_16" not in summary_20
    assert "... and 5 more effect(s) in `fit`" in summary_20

    # 3. Event-study panel with 50 dynamic periods stays concise
    overall_att = EffectEstimate(
        estimand="ATT",
        estimate=2.5,
        se=0.3,
        ci_low=1.91,
        ci_high=3.09,
        p_value=1e-6,
        inference_status=InferenceStatus.ASYMPTOTIC,
    )
    dyn_50 = tuple(
        EffectEstimate(
            estimand="dynamic_ATT",
            estimate=2.0 + 0.01 * e,
            se=0.4,
            ci_low=1.2,
            ci_high=2.8,
            p_value=0.01,
            inference_status=InferenceStatus.VALID,
            label=f"e={e}",
        )
        for e in range(-25, 25)
    )
    res_es = EstimationResult(
        method="callaway_santanna",
        spec=dummy_spec,
        primary_effect=overall_att,
        effects=dyn_50,
        capabilities=frozenset({"ate", "event_study", "group_time"}),
    )
    ges = ExecutableGraph().configure_runtime()
    ges.create_node("fit", lambda: res_es)
    ges.execute_graph()
    nbes_path = tmp_path / "event_study.ipynb"
    NotebookExporter(ges).export_notebook(nbes_path)
    summary_es = nbformat.read(nbes_path, as_version=4).cells[1].source
    assert "| `fit` | `callaway_santanna` | ATT | 2.5000 |" in summary_es
    assert "e=-25" not in summary_es
    assert "e=24" not in summary_es
    assert "`fit` also contains 50 dynamic/group effect(s)" in summary_es

    # 4. Event-study panel with primary_effect=None emits concise note without flooding table
    res_es_no_primary = EstimationResult(
        method="panel_ols",
        spec=dummy_spec,
        primary_effect=None,
        effects=dyn_50[:12],
        capabilities=frozenset({"ate", "regression", "panel", "event_study"}),
    )
    ges_np = ExecutableGraph().configure_runtime()
    ges_np.create_node("es_fit", lambda: res_es_no_primary)
    ges_np.execute_graph()
    nbes_np_path = tmp_path / "event_study_no_primary.ipynb"
    NotebookExporter(ges_np).export_notebook(nbes_np_path)
    summary_es_np = nbformat.read(nbes_np_path, as_version=4).cells[1].source
    assert "## Executive Summary" in summary_es_np
    assert "`es_fit` contains 12 dynamic/group effect(s)" in summary_es_np
    assert "e=-25" not in summary_es_np
