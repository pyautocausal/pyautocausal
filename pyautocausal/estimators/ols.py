"""OLS, weighted OLS, and double-Lasso cross-sectional estimators."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pyautocausal.core.results import EffectEstimate, EstimationResult, InferenceStatus
from pyautocausal.core.spec import CausalSpec
from pyautocausal.persistence.parameter_mapper import make_transformable

from ._helpers import default_formula, effect_from_regression_model, legacy_spec_to_causal_spec


def _align_and_validate_weights(raw_weights, index: pd.Index) -> np.ndarray:
    """Align Series weights to ``index`` and reject non-finite, negative, or zero-sum weights."""
    if isinstance(raw_weights, pd.Series):
        aligned = raw_weights.reindex(index)
        if aligned.isna().any():
            raise ValueError("Weights contain missing values or indices misaligned with spec.data")
        weights = aligned.to_numpy(dtype=float)
    else:
        weights = np.asarray(raw_weights, dtype=float)
    if weights.ndim != 1 or len(weights) != len(index):
        raise ValueError(f"Weights must be a 1D array of length {len(index)}, got shape {weights.shape}")
    if not np.isfinite(weights).all():
        raise ValueError("Weights must be finite (no NaN or Inf values)")
    if (weights < 0).any():
        raise ValueError("Weights must be non-negative")
    total = float(np.sum(weights))
    if total <= 0.0:
        raise ValueError("Sum of weights must be strictly positive")
    return weights


def create_model_matrices(spec) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create design matrices ``(y, X)`` from a specification using patsy."""
    formula = default_formula(spec) if isinstance(spec, CausalSpec) else spec.formula
    y, X = patsy.dmatrices(formula, data=spec.data, return_type="dataframe")
    return y, X


def extract_treatment_from_design(X: pd.DataFrame, treatment_col: str) -> Tuple[np.ndarray, pd.DataFrame]:
    """Extract treatment vector and control matrix from a patsy design matrix."""
    treatment_cols = [
        col
        for col in X.columns
        if col == treatment_col
        or col.startswith(f"{treatment_col}[")
        or col.startswith(f"C({treatment_col})")
    ]
    if not treatment_cols:
        raise ValueError(f"Treatment column '{treatment_col}' not found in design matrix")
    exact_matches = [col for col in treatment_cols if col == treatment_col]
    treatment_col_name = exact_matches[0] if exact_matches else treatment_cols[0]
    d = X[treatment_col_name].values
    X_controls = X.drop(columns=treatment_cols)
    return d, X_controls


@dataclass(frozen=True)
class OLSEstimator:
    """Ordinary or weighted least squares estimator with robust covariance."""

    cov_type: str = "HC1"
    name: str = "ols"

    def fit(self, spec: CausalSpec) -> EstimationResult:
        formula = default_formula(spec)
        raw_weights = spec.weights
        if raw_weights is None and spec.schema.weight and spec.schema.weight in spec.data.columns:
            raw_weights = spec.data[spec.schema.weight]
        if raw_weights is not None:
            weights = _align_and_validate_weights(raw_weights, spec.data.index)
            model = sm.WLS.from_formula(formula, data=spec.data, weights=weights).fit(
                cov_type=self.cov_type
            )
        else:
            model = sm.OLS.from_formula(formula, data=spec.data).fit(cov_type=self.cov_type)

        effect = effect_from_regression_model(
            model,
            spec.schema.primary_treatment,
            estimand="ATE",
            inference_method=f"OLS ({self.cov_type})",
        )
        return EstimationResult(
            method=self.name,
            spec=spec,
            primary_effect=effect,
            diagnostics={
                "nobs": int(model.nobs),
                "r_squared": float(model.rsquared),
                "cov_type": self.cov_type,
                "formula": formula,
            },
            capabilities=frozenset({"ate", "regression"}),
            raw_model=model,
        )


@dataclass(frozen=True)
class WeightedOLSEstimator:
    """Weighted OLS using weights from ``spec.weights``, ``spec.schema.weight``, or ``spec.data['weights']``."""

    cov_type: str = "HC1"
    name: str = "weighted_ols"

    def fit(self, spec: CausalSpec) -> EstimationResult:
        if spec.weights is not None:
            raw_weights = spec.weights
        elif spec.schema.weight and spec.schema.weight in spec.data.columns:
            raw_weights = spec.data[spec.schema.weight]
        elif "weights" in spec.data.columns:
            raw_weights = spec.data["weights"]
        else:
            raise ValueError("Weights must be provided for weighted OLS")

        weights = _align_and_validate_weights(raw_weights, spec.data.index)
        weights = weights / float(np.sum(weights))

        weighted_spec = spec.with_weights(pd.Series(weights, index=spec.data.index))
        base = OLSEstimator(cov_type=self.cov_type, name=self.name).fit(weighted_spec)
        return EstimationResult(
            method=self.name,
            spec=weighted_spec,
            primary_effect=base.primary_effect,
            diagnostics=dict(base.diagnostics),
            capabilities=frozenset({"ate", "regression", "weights"}),
            raw_model=base.raw_model,
        )


@dataclass(frozen=True)
class DoubleLassoEstimator:
    """Cross-fitted Double/Debiased Lasso estimator (Chernozhukov et al., 2018)."""

    alpha: float = 0.1
    cv_folds: int = 5
    random_state: int = 42
    name: str = "double_lasso"

    def fit(self, spec: CausalSpec) -> EstimationResult:
        y_df, X_df = create_model_matrices(spec)
        y = y_df.values.ravel()
        d, X_controls = extract_treatment_from_design(X_df, spec.schema.primary_treatment)
        if "Intercept" in X_controls.columns:
            X_controls = X_controls.drop(columns=["Intercept"])
        if X_controls.shape[1] == 0:
            raise ValueError("Control variables are required for double lasso")

        kf = KFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        y_resid = np.zeros_like(y, dtype=float)
        d_resid = np.zeros_like(d, dtype=float)

        for train_idx, test_idx in kf.split(X_controls):
            X_train, X_test = X_controls.iloc[train_idx], X_controls.iloc[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            d_train, d_test = d[train_idx], d[test_idx]

            lasso_y = make_pipeline(StandardScaler(), Lasso(alpha=self.alpha, random_state=self.random_state))
            lasso_y.fit(X_train, y_train)
            y_resid[test_idx] = y_test - lasso_y.predict(X_test)

            lasso_d = make_pipeline(StandardScaler(), Lasso(alpha=self.alpha, random_state=self.random_state))
            lasso_d.fit(X_train, d_train)
            d_resid[test_idx] = d_test - lasso_d.predict(X_test)

        final_model = sm.OLS(y_resid, sm.add_constant(d_resid, has_constant="add")).fit(cov_type="HC1")
        coef = float(final_model.params[1])
        se = float(final_model.bse[1])
        t_stat = float(final_model.tvalues[1])
        pval = float(final_model.pvalues[1])
        ci = final_model.conf_int()

        if float(np.std(d_resid)) == 0.0 or not np.isfinite(se) or se <= 0.0:
            status = InferenceStatus.DEGENERATE if np.isfinite(se) and se <= 0.0 else InferenceStatus.UNAVAILABLE
            effect = EffectEstimate(
                estimand="ATE",
                estimate=coef,
                se=se if np.isfinite(se) else None,
                ci_low=None,
                ci_high=None,
                p_value=None,
                t_stat=None,
                inference_status=status,
                inference_method="Double Lasso cross-fitted HC1",
                notes="Residualized treatment has zero variation or degenerate standard error.",
            )
        else:
            effect = EffectEstimate(
                estimand="ATE",
                estimate=coef,
                se=se,
                ci_low=float(ci[1, 0]) if np.isfinite(ci[1, 0]) else None,
                ci_high=float(ci[1, 1]) if np.isfinite(ci[1, 1]) else None,
                p_value=pval if np.isfinite(pval) else None,
                t_stat=t_stat if np.isfinite(t_stat) else None,
                inference_status=InferenceStatus.ASYMPTOTIC,
                inference_method="Double Lasso cross-fitted HC1",
            )
        return EstimationResult(
            method=self.name,
            spec=spec,
            primary_effect=effect,
            diagnostics={
                "nobs": int(final_model.nobs),
                "alpha": self.alpha,
                "cv_folds": self.cv_folds,
                "random_state": self.random_state,
            },
            capabilities=frozenset({"ate", "regression"}),
            raw_model=final_model,
        )


@make_transformable
def fit_ols(spec, weights: Optional[np.ndarray] = None):
    """Fit OLS/WLS on a ``CausalSpec`` (returning ``EstimationResult``) or legacy spec."""
    if isinstance(spec, CausalSpec):
        if weights is not None:
            spec = spec.with_weights(pd.Series(weights, index=spec.data.index))
        return OLSEstimator().fit(spec)

    spec = copy.copy(spec)
    cspec = legacy_spec_to_causal_spec(spec, design="cross_sectional")
    if weights is not None:
        cspec = cspec.with_weights(pd.Series(weights, index=spec.data.index))
    result = OLSEstimator().fit(cspec)
    spec.model = result.raw_model
    spec.estimation_result = result
    return spec


@make_transformable
def fit_weighted_ols(spec):
    """Fit weighted OLS on a ``CausalSpec`` or legacy spec."""
    if isinstance(spec, CausalSpec):
        return WeightedOLSEstimator().fit(spec)

    spec = copy.copy(spec)
    cspec = legacy_spec_to_causal_spec(spec, design="cross_sectional")
    result = WeightedOLSEstimator().fit(cspec)
    spec.model = result.raw_model
    spec.estimation_result = result
    return spec


@make_transformable
def fit_double_lasso(spec, alpha: float = 0.1, cv_folds: int = 5):
    """Fit Double Lasso on a ``CausalSpec`` or legacy spec."""
    estimator = DoubleLassoEstimator(alpha=alpha, cv_folds=cv_folds)
    if isinstance(spec, CausalSpec):
        return estimator.fit(spec)

    cspec = legacy_spec_to_causal_spec(spec, design="cross_sectional")
    result = estimator.fit(cspec)
    return result.raw_model
