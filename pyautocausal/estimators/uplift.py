"""Meta-learner uplift estimators (S-learner, T-learner, X-learner)."""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pyautocausal.core.results import EffectEstimate, EstimationResult, InferenceStatus
from pyautocausal.core.spec import CausalSpec
from pyautocausal.persistence.parameter_mapper import make_transformable

from ._helpers import legacy_spec_to_causal_spec, outcome_forest, positive_probability


def _validate_uplift_data(X: np.ndarray, y: np.ndarray, t: np.ndarray) -> None:
    if len(X) != len(y) or len(X) != len(t):
        raise ValueError("X, y, and t must have the same length")
    if not np.isin(t, [0, 1]).all() or len(np.unique(t)) != 2:
        raise ValueError("Treatment must contain both binary arms (0, 1)")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Outcome must be binary (0, 1)")
    if not np.isfinite(X.astype(float)).all():
        raise ValueError("Uplift features must be finite numeric values")
    if min(np.sum(t == 0), np.sum(t == 1)) < 10:
        warnings.warn("Fewer than ten observations in a treatment arm", UserWarning)


def _uplift_arrays(spec: CausalSpec):
    controls = list(spec.schema.infer_controls(spec.data))
    X = spec.data[controls].to_numpy(dtype=float) if controls else np.ones((len(spec.data), 1))
    y = spec.data[spec.schema.outcome].to_numpy()
    t = spec.data[spec.schema.primary_treatment].to_numpy()
    _validate_uplift_data(X, y, t)
    return X, y, t


def _build_uplift_result(
    method: str,
    spec: CausalSpec,
    cate: np.ndarray,
    models: dict[str, Any],
    *,
    extra_diagnostics: Optional[dict[str, Any]] = None,
    extra_caps: frozenset[str] = frozenset(),
) -> EstimationResult:
    ate = float(np.mean(cate))
    effect = EffectEstimate(
        estimand="sample-average predicted CATE",
        estimate=ate,
        inference_status=InferenceStatus.UNAVAILABLE,
        inference_method=method,
        notes="Model-fitting uncertainty is not estimated for this experimental meta-learner.",
    )
    diag = {
        "nobs": len(cate),
        "experimental": True,
        "inference_status": "unavailable",
        **(extra_diagnostics or {}),
    }
    return EstimationResult(
        method=method,
        spec=spec,
        primary_effect=effect,
        cate=pd.Series(cate, index=spec.data.index, name="cate"),
        diagnostics=diag,
        capabilities=frozenset({"ate", "cate"}) | extra_caps,
        raw_model=models,
    )


@dataclass(frozen=True)
class SLearnerEstimator:
    """Experimental S-learner; point predictions only (ATE inference unavailable)."""

    random_state: int = 42
    name: str = "s_learner"

    def fit(self, spec: CausalSpec) -> EstimationResult:
        X, y, t = _uplift_arrays(spec)
        model = outcome_forest(self.random_state)
        model.fit(np.column_stack([X, t]), y)
        treated = positive_probability(model, np.column_stack([X, np.ones(len(X))]))
        control = positive_probability(model, np.column_stack([X, np.zeros(len(X))]))
        return _build_uplift_result(self.name, spec, treated - control, {"s_model": model})


@dataclass(frozen=True)
class TLearnerEstimator:
    """Experimental T-learner; retains natural outcome class probabilities."""

    random_state: int = 42
    name: str = "t_learner"

    def fit(self, spec: CausalSpec) -> EstimationResult:
        X, y, t = _uplift_arrays(spec)
        treated = outcome_forest(self.random_state)
        control = outcome_forest(self.random_state)
        treated.fit(X[t == 1], y[t == 1])
        control.fit(X[t == 0], y[t == 0])
        cate = positive_probability(treated, X) - positive_probability(control, X)
        return _build_uplift_result(
            self.name, spec, cate, {"treated_model": treated, "control_model": control}
        )


@dataclass(frozen=True)
class XLearnerEstimator:
    """Experimental X-learner (Kunzel et al.); point predictions only."""

    random_state: int = 42
    name: str = "x_learner"

    def fit(self, spec: CausalSpec) -> EstimationResult:
        X, y, t = _uplift_arrays(spec)
        treated = outcome_forest(self.random_state)
        control = outcome_forest(self.random_state)
        treated.fit(X[t == 1], y[t == 1])
        control.fit(X[t == 0], y[t == 0])
        pseudo_treated = y[t == 1] - positive_probability(control, X[t == 1])
        pseudo_control = positive_probability(treated, X[t == 0]) - y[t == 0]
        params = dict(
            n_estimators=200,
            max_depth=8,
            min_samples_split=30,
            min_samples_leaf=15,
            random_state=self.random_state,
        )
        tau_treated = RandomForestRegressor(**params).fit(X[t == 1], pseudo_treated)
        tau_control = RandomForestRegressor(**params).fit(X[t == 0], pseudo_control)
        propensity = make_pipeline(
            StandardScaler(),
            LogisticRegression(random_state=self.random_state, max_iter=1000),
        ).fit(X, t)
        e = positive_probability(propensity, X)
        cate = e * tau_control.predict(X) + (1 - e) * tau_treated.predict(X)
        models = {
            "treated_model": treated,
            "control_model": control,
            "tau_treated_model": tau_treated,
            "tau_control_model": tau_control,
            "propensity_model": propensity,
            "propensity_score": e,
        }
        return _build_uplift_result(
            self.name,
            spec,
            cate,
            models,
            extra_caps=frozenset({"propensity"}),
        )


def _store_uplift_legacy(spec, result: EstimationResult):
    spec = copy.copy(spec)
    name = result.method
    spec.model_type = name.replace("_", "-")
    models = dict(result.raw_model)
    propensity_score = models.pop("propensity_score", None)
    if propensity_score is not None:
        spec.propensity_score = propensity_score
    spec.models = spec.model = models
    assert result.cate is not None
    spec.cate_estimates = {name: result.cate.to_numpy()}
    assert result.primary_effect is not None
    spec.ate_estimate = result.primary_effect.estimate
    spec.ate_ci = None
    spec.inference = {
        "status": "unavailable",
        "estimand": "sample-average predicted CATE",
        "reason": "Model-fitting uncertainty is not estimated for this experimental meta-learner.",
    }
    spec.estimation_result = result
    return spec


@make_transformable
def fit_s_learner(spec):
    """Experimental S-learner; point predictions only (ATE inference unavailable)."""
    if isinstance(spec, CausalSpec):
        return SLearnerEstimator().fit(spec)
    cspec = legacy_spec_to_causal_spec(spec, design="uplift")
    return _store_uplift_legacy(spec, SLearnerEstimator().fit(cspec))


@make_transformable
def fit_t_learner(spec):
    """Experimental T-learner; retains natural outcome class probabilities."""
    if isinstance(spec, CausalSpec):
        return TLearnerEstimator().fit(spec)
    cspec = legacy_spec_to_causal_spec(spec, design="uplift")
    return _store_uplift_legacy(spec, TLearnerEstimator().fit(cspec))


@make_transformable
def fit_x_learner(spec):
    """Experimental X-learner (Kunzel et al.); no causal interval is claimed."""
    if isinstance(spec, CausalSpec):
        return XLearnerEstimator().fit(spec)
    cspec = legacy_spec_to_causal_spec(spec, design="uplift")
    return _store_uplift_legacy(spec, XLearnerEstimator().fit(cspec))
