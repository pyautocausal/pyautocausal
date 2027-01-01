"""Internal helpers for converting specifications and fitted models to ``EstimationResult``."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from pyautocausal.core.results import EffectEstimate, EstimationResult, InferenceStatus
from pyautocausal.core.schema import DatasetSchema
from pyautocausal.core.spec import CausalSpec


def outcome_forest(random_state: int = 42) -> RandomForestClassifier:
    """Default regularized random forest classifier for binary outcome nuisances."""
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=50,
        min_samples_leaf=20,
        random_state=random_state,
    )


def positive_probability(model: Any, X: np.ndarray) -> np.ndarray:
    """Extract P(Y=1 | X) robustly even if a fold only saw class 0."""
    classes = np.asarray(model.classes_)
    if 1 not in classes:
        return np.zeros(len(X))
    return model.predict_proba(X)[:, np.flatnonzero(classes == 1)[0]]


def legacy_spec_to_causal_spec(spec: Any, *, design: str = "custom") -> CausalSpec:
    """Build a canonical ``CausalSpec`` view from a legacy specification object."""
    if isinstance(spec, CausalSpec):
        return spec
    treatment_cols = getattr(spec, "treatment_cols", ("treat",))
    treatment: str | Sequence[str] = (
        treatment_cols[0] if len(treatment_cols) == 1 else tuple(treatment_cols)
    )
    control_cols = getattr(spec, "control_cols", None)
    schema = DatasetSchema(
        outcome=getattr(spec, "outcome_col", "y"),
        treatment=treatment,
        unit=getattr(spec, "unit_col", None),
        time=getattr(spec, "time_col", None),
        controls=tuple(control_cols) if control_cols is not None else None,
    )
    formula = getattr(spec, "formula", None) or None
    options: dict[str, Any] = {}
    interaction_col = getattr(spec, "interaction_col", None)
    if interaction_col:
        options["target_param"] = interaction_col
    for attr in ("post_col", "relative_time_col", "treatment_time_col", "reference_period", "event_time_map"):
        if hasattr(spec, attr):
            options[attr] = getattr(spec, attr)
    return CausalSpec(
        data=spec.data,
        schema=schema,
        design=design,
        formula=str(formula) if formula else None,
        options=options,
    )


def explicit_controls(spec: CausalSpec) -> tuple[str, ...]:
    """Return only explicitly declared controls from ``spec.schema``.

    Panel, DiD, staggered DiD, and synthetic control estimators default to
    explicit controls rather than sweeping all undeclared numeric columns
    (such as co-outcomes or post-treatment variables) into estimation when
    ``spec.schema.controls`` is ``None``.
    """
    return spec.schema.controls if spec.schema.controls is not None else ()


def default_formula(spec: CausalSpec, *, infer_controls: bool = True) -> str:
    """Build a patsy formula from ``spec.formula``, ``spec.options['formula']``, or ``spec.schema``."""
    if spec.formula:
        return str(spec.formula)
    if "formula" in spec.options and spec.options["formula"]:
        return str(spec.options["formula"])
    controls = spec.schema.infer_controls(spec.data) if infer_controls else explicit_controls(spec)
    rhs_terms = [*spec.schema.treatment_cols, *controls]
    return f"{spec.schema.outcome} ~ " + " + ".join(rhs_terms)


def effect_from_regression_model(
    model: Any,
    param_name: str,
    *,
    estimand: str = "ATE",
    inference_method: Optional[str] = None,
    confidence_level: float = 0.95,
) -> EffectEstimate:
    """Extract a canonical ``EffectEstimate`` from a statsmodels or linearmodels fit."""
    params = getattr(model, "params", None)
    if params is None or param_name not in params.index:
        return EffectEstimate(
            estimand=estimand,
            estimate=float("nan"),
            inference_status=InferenceStatus.UNAVAILABLE,
            inference_method=inference_method,
            notes=f"Parameter '{param_name}' not found in fitted regression model.",
        )

    estimate = float(params[param_name])
    se: Optional[float] = None
    p_value: Optional[float] = None
    t_stat: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None

    for se_attr in ("bse", "std_errors"):
        se_series = getattr(model, se_attr, None)
        if se_series is not None and param_name in se_series.index:
            val = float(se_series[param_name])
            se = val if np.isfinite(val) else None
            break

    for t_attr in ("tvalues", "tstats"):
        t_series = getattr(model, t_attr, None)
        if t_series is not None and param_name in t_series.index:
            val = float(t_series[param_name])
            t_stat = val if np.isfinite(val) else None
            break

    pvals = getattr(model, "pvalues", None)
    if pvals is not None and param_name in pvals.index:
        val = float(pvals[param_name])
        p_value = val if np.isfinite(val) else None

    if se is not None and se <= 0.0:
        return EffectEstimate(
            estimand=estimand,
            estimate=estimate,
            se=se,
            ci_low=None,
            ci_high=None,
            p_value=None,
            t_stat=None,
            ci_level=confidence_level,
            inference_status=InferenceStatus.DEGENERATE,
            inference_method=inference_method,
            notes="Standard error is zero or non-positive; inference is degenerate.",
        )

    try:
        try:
            ci = model.conf_int(level=confidence_level)
        except TypeError:
            ci = model.conf_int(alpha=1.0 - confidence_level)
        if param_name in ci.index:
            lo = float(ci.loc[param_name].iloc[0])
            hi = float(ci.loc[param_name].iloc[1])
            if np.isfinite(lo) and np.isfinite(hi):
                ci_low, ci_high = lo, hi
    except Exception:
        pass

    status = InferenceStatus.VALID if (se is not None and ci_low is not None) else InferenceStatus.UNAVAILABLE
    return EffectEstimate(
        estimand=estimand,
        estimate=estimate,
        se=se,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        t_stat=t_stat,
        ci_level=confidence_level,
        inference_status=status,
        inference_method=inference_method,
    )
