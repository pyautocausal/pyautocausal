"""Compact, machine-readable run diagnostics without serializing raw datasets."""
from enum import Enum
from importlib.metadata import PackageNotFoundError, version
import json
import platform
import math
import numpy as np
import pandas as pd


def _safe(value):
    if isinstance(value, Enum):
        return _safe(value.value)
    if isinstance(value, np.ndarray) and value.ndim == 0:
        # Scalar arrays cannot be iterated; normalize their contained value
        # through the same non-finite policy as ordinary diagnostic scalars.
        return _safe(value.item())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_safe(item) for item in value]
    return str(value)


def graph_execution_report(graph):
    """Capture actual states, method settings, sample sizes and fitted estimates.

    Non-finite diagnostics are represented by null; this report never replaces
    the strict JSON policy used for saved result values. Raw data and fitted
    model objects are deliberately excluded.
    """
    packages = {}
    for package in ('pyautocausal', 'numpy', 'pandas', 'statsmodels', 'scikit-learn', 'linearmodels'):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = 'not installed'
    report = {
        'schema_version': 1,
        'python_version': platform.python_version(),
        'package_versions': packages,
        'run_context': (
            _safe(graph.run_context.as_dict())
            if graph.run_context is not None and hasattr(graph.run_context, 'as_dict')
            else (_safe(graph.run_context.metadata) if graph.run_context else {})
        ),
        'diagnostic_nonfinite_policy': 'non-finite diagnostics are null',
        'nodes': {},
    }
    fields = ('formula', 'outcome_col', 'treatment_cols', 'control_cols', 'time_col',
              'unit_col', 'N0', 'T0', 'reference_period', 'model_type', 'ate_estimate',
              'ate_ci', 'experimental', 'inference', 'treatment_mapping', 'random_state', 'seed',
              'balance_diagnostics', 'hainmueller_placebo_metadata',
              'treatment_time_col', 'relative_time_col', 'event_time_map')
    seen_transformations: dict[str, str] = {}
    for node in graph.nodes:
        details = {'state': node.state.value, 'execution_count': node.execution_count}
        if getattr(node, 'retry_count', 0):
            details['retry_count'] = node.retry_count
        if getattr(node, 'error', None):
            details['error'] = _safe(node.error)
        if getattr(node, 'decision_result', None) is not None:
            details['decision_result'] = _safe(node.decision_result)
        if node.is_passed():
            details['reason'] = 'not selected by decision branching'
        if node.is_completed():
            if getattr(node, 'result_released', False):
                details['result_released'] = True
            else:
                value = node.get_result_value()
                if hasattr(value, 'to_provenance') and callable(value.to_provenance):
                    analysis = _safe(value.to_provenance())
                else:
                    analysis = _legacy_analysis_provenance(value, fields)
                if isinstance(analysis, dict) and analysis.get('transformations'):
                    tx_key = json.dumps(analysis['transformations'], sort_keys=True)
                    if tx_key in seen_transformations:
                        analysis = dict(analysis)
                        analysis['transformations'] = {'same_as': seen_transformations[tx_key]}
                    else:
                        seen_transformations[tx_key] = node.name
                if analysis:
                    details['analysis'] = analysis
            if node.output_config:
                details['output'] = {'filename': node.output_config.output_filename or node.name,
                                     'type': node.output_config.output_type.value}
        report['nodes'][node.name] = details
    return report


def _legacy_analysis_provenance(value, fields):
    """Fallback provenance extractor for objects not implementing ProvenanceProvider."""
    analysis = {key: _safe(getattr(value, key)) for key in fields if hasattr(value, key)}
    data = value if isinstance(value, pd.DataFrame) else getattr(value, 'data', None)
    if isinstance(data, pd.DataFrame):
        analysis['rows'] = len(data)
        analysis['columns'] = list(data.columns)
        analysis['transformations'] = _safe(data.attrs)
        unit_col = getattr(value, 'unit_col', 'id_unit')
        if unit_col in data:
            analysis['units'] = int(data[unit_col].nunique())
    model = getattr(value, 'model', value)
    for field in ('estimate', 'inference', 'estimator'):
        if getattr(model, field, None) is not None:
            analysis[field] = _safe(getattr(model, field))
    if isinstance(model, dict):
        for key in ('control_group', 'estimator', 'column_mapping',
                    'random_state', 'bootstrap_iterations'):
            if key in model:
                analysis[key] = _safe(model[key])
        overall = getattr(model.get('overall_effect'), 'atte', None)
        if isinstance(overall, dict):
            analysis['overall_effect'] = {}
            for key in ('overall_att', 'overall_se', 'inference'):
                if key in overall:
                    statistic = overall[key]
                    if key != 'inference' and np.asarray(statistic).size == 1:
                        statistic = np.asarray(statistic).item()
                    analysis['overall_effect'][key] = _safe(statistic)
        inference = {}
        att_gt = model.get('att_gt_object')
        if getattr(att_gt, 'inference', None) is not None:
            inference['group_time_effects'] = _safe(att_gt.inference)
        for key in ('overall_effect', 'dynamic_effects', 'group_effects'):
            aggregation = getattr(model.get(key), 'atte', None)
            if isinstance(aggregation, dict) and 'inference' in aggregation:
                inference[key] = _safe(aggregation['inference'])
        if inference:
            analysis['inference'] = inference
        seeds = {name: _safe(getattr(fitted, 'random_state'))
                 for name, fitted in model.items() if hasattr(fitted, 'random_state')}
        if seeds:
            analysis['model_random_states'] = seeds
    params = getattr(model, 'params', None)
    if isinstance(params, pd.Series):
        analysis['coefficients'] = _safe(params.to_dict())
    if hasattr(model, 'nobs'):
        analysis['estimation_rows'] = _safe(model.nobs)
    return analysis
