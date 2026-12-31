"""Panel regression estimators (PanelOLS, DiD, RandomEffects, FirstDifference, Between)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import pandas as pd
from linearmodels import BetweenOLS, FirstDifferenceOLS, PanelOLS, RandomEffects

from pyautocausal.core.results import EffectEstimate, EstimationResult
from pyautocausal.core.spec import CausalSpec
from pyautocausal.persistence.parameter_mapper import make_transformable

from ._helpers import default_formula, effect_from_regression_model, legacy_spec_to_causal_spec


def _panel_index(spec: CausalSpec) -> pd.DataFrame:
    data = spec.data
    unit_col = spec.schema.unit
    time_col = spec.schema.time
    if isinstance(data.index, pd.MultiIndex) and data.index.nlevels == 2:
        if unit_col is None or time_col is None or list(data.index.names) == [unit_col, time_col]:
            return data.copy()
        data = data.reset_index()
    if not spec.schema.is_panel or unit_col is None or time_col is None:
        raise ValueError("Panel estimators require both unit and time columns in DatasetSchema")
    return data.set_index([unit_col, time_col])


def _strip_effects_terms(formula: str, *, strip_constant: bool = False) -> str:
    """Remove fixed-effect markers (and optional bare constant '1') from a patsy RHS."""
    if "~" not in formula:
        return formula.strip()
    lhs, rhs = formula.split("~", 1)
    excluded = {"EntityEffects", "TimeEffects"}
    if strip_constant:
        excluded.add("1")
    terms = [term.strip() for term in rhs.split("+")]
    kept = [term for term in terms if term and term not in excluded]
    return f"{lhs.strip()} ~ {' + '.join(kept)}".strip()


def _extract_event_effects(
    spec: CausalSpec,
    model: Any,
    *,
    inference_method: str = "PanelOLS (entity clustered)",
) -> tuple[EffectEstimate, ...]:
    event_time_map = spec.options.get("event_time_map")
    if not isinstance(event_time_map, dict) or not event_time_map:
        return ()
    effects: list[EffectEstimate] = []
    for col_name, period in sorted(event_time_map.items(), key=lambda kv: kv[1]):
        if col_name in model.params.index:
            eff = effect_from_regression_model(
                model,
                col_name,
                estimand="event_time_att",
                inference_method=inference_method,
            )
            effects.append(
                EffectEstimate(
                    estimand=eff.estimand,
                    estimate=eff.estimate,
                    se=eff.se,
                    ci_low=eff.ci_low,
                    ci_high=eff.ci_high,
                    p_value=eff.p_value,
                    t_stat=eff.t_stat,
                    ci_level=eff.ci_level,
                    inference_status=eff.inference_status,
                    inference_method=eff.inference_method,
                    label=str(period),
                )
            )
    return tuple(effects)


def _panel_formula(spec: CausalSpec, *, include_fe: bool = True) -> str:
    if spec.formula:
        return str(spec.formula)
    if "formula" in spec.options and spec.options["formula"]:
        return str(spec.options["formula"])
    base = default_formula(spec)
    if include_fe:
        return f"{base} + EntityEffects + TimeEffects"
    return base


@dataclass(frozen=True)
class PanelOLSEstimator:
    """Fixed-effects panel OLS via ``linearmodels.PanelOLS``."""

    cluster_entity: bool = True
    name: str = "panel_ols"

    def fit(self, spec: CausalSpec) -> EstimationResult:
        data_indexed = _panel_index(spec)
        formula = _panel_formula(spec, include_fe=True)
        model = PanelOLS.from_formula(formula, data_indexed, drop_absorbed=True, check_rank=False)
        if self.cluster_entity:
            fit_result = model.fit(cov_type="clustered", cluster_entity=True)
            inf_method = "PanelOLS (entity clustered)"
        else:
            fit_result = model.fit(cov_type="robust")
            inf_method = "PanelOLS (robust)"
        event_effects = _extract_event_effects(spec, fit_result, inference_method=inf_method)
        primary_param = str(spec.options.get("target_param") or spec.schema.primary_treatment)
        if primary_param not in fit_result.params.index and event_effects:
            primary_effect = None
        else:
            primary_effect = effect_from_regression_model(
                fit_result,
                primary_param,
                estimand="ATT",
                inference_method=inf_method,
            )

        caps = {"ate", "regression", "panel"}
        if event_effects:
            caps.add("event_study")

        return EstimationResult(
            method=self.name,
            spec=spec,
            primary_effect=primary_effect,
            effects=event_effects,
            diagnostics={
                "nobs": int(fit_result.nobs),
                "formula": formula,
                "cluster_entity": self.cluster_entity,
            },
            capabilities=frozenset(caps),
            raw_model=fit_result,
        )


@dataclass(frozen=True)
class DiDPanelEstimator:
    """Two-way fixed effects Difference-in-Differences panel estimator."""

    cluster_entity: bool = True
    name: str = "did_panel"

    def fit(self, spec: CausalSpec) -> EstimationResult:
        result = PanelOLSEstimator(cluster_entity=self.cluster_entity, name=self.name).fit(spec)
        return result


@dataclass(frozen=True)
class RandomEffectsEstimator:
    """Random effects panel regression via ``linearmodels.RandomEffects``."""

    cov_type: str = "robust"
    name: str = "random_effects"

    def fit(self, spec: CausalSpec) -> EstimationResult:
        data_indexed = _panel_index(spec)
        formula = _strip_effects_terms(_panel_formula(spec, include_fe=False))
        fit_result = RandomEffects.from_formula(formula, data_indexed).fit(cov_type=self.cov_type)
        effect = effect_from_regression_model(
            fit_result,
            spec.schema.primary_treatment,
            estimand="ATE",
            inference_method=f"RandomEffects ({self.cov_type})",
        )
        return EstimationResult(
            method=self.name,
            spec=spec,
            primary_effect=effect,
            diagnostics={"nobs": int(fit_result.nobs), "formula": formula},
            capabilities=frozenset({"ate", "regression", "panel"}),
            raw_model=fit_result,
        )


@dataclass(frozen=True)
class FirstDifferenceEstimator:
    """First-difference panel regression via ``linearmodels.FirstDifferenceOLS``."""

    cluster_entity: bool = True
    name: str = "first_difference"

    def fit(self, spec: CausalSpec) -> EstimationResult:
        data_indexed = _panel_index(spec)
        formula = _strip_effects_terms(_panel_formula(spec, include_fe=False), strip_constant=True)
        fd_model = FirstDifferenceOLS.from_formula(formula, data_indexed)
        if self.cluster_entity:
            fit_result = fd_model.fit(cov_type="clustered", cluster_entity=True)
            inf_method = "FirstDifferenceOLS (entity clustered)"
        else:
            fit_result = fd_model.fit(cov_type="robust")
            inf_method = "FirstDifferenceOLS (robust)"
        effect = effect_from_regression_model(
            fit_result,
            spec.schema.primary_treatment,
            estimand="ATE",
            inference_method=inf_method,
        )
        return EstimationResult(
            method=self.name,
            spec=spec,
            primary_effect=effect,
            diagnostics={"nobs": int(fit_result.nobs), "formula": formula},
            capabilities=frozenset({"ate", "regression", "panel"}),
            raw_model=fit_result,
        )


@dataclass(frozen=True)
class BetweenEstimator:
    """Between-entity panel regression via ``linearmodels.BetweenOLS``."""

    cov_type: str = "robust"
    name: str = "between"

    def fit(self, spec: CausalSpec) -> EstimationResult:
        data_indexed = _panel_index(spec)
        formula = _strip_effects_terms(_panel_formula(spec, include_fe=False))
        fit_result = BetweenOLS.from_formula(formula, data_indexed).fit(cov_type=self.cov_type)
        effect = effect_from_regression_model(
            fit_result,
            spec.schema.primary_treatment,
            estimand="ATE",
            inference_method=f"BetweenOLS ({self.cov_type})",
        )
        return EstimationResult(
            method=self.name,
            spec=spec,
            primary_effect=effect,
            diagnostics={"nobs": int(fit_result.nobs), "formula": formula},
            capabilities=frozenset({"ate", "regression", "panel"}),
            raw_model=fit_result,
        )


def _fit_panel_wrapper(estimator: Any, spec: Any, *, design: str = "panel"):
    if isinstance(spec, CausalSpec):
        return estimator.fit(spec)
    spec = copy.copy(spec)
    cspec = legacy_spec_to_causal_spec(spec, design=design)
    result = estimator.fit(cspec)
    spec.model = result.raw_model
    spec.estimation_result = result
    return spec


@make_transformable
def fit_panel_ols(spec):
    """Fit Panel OLS regression using linearmodels."""
    return _fit_panel_wrapper(PanelOLSEstimator(), spec, design="panel")


@make_transformable
def fit_did_panel(spec):
    """Fit Difference-in-Differences using Panel OLS with entity and time fixed effects."""
    return _fit_panel_wrapper(DiDPanelEstimator(), spec, design="did")


@make_transformable
def fit_random_effects(spec):
    """Fit Random Effects regression using linearmodels."""
    return _fit_panel_wrapper(RandomEffectsEstimator(), spec, design="panel")


@make_transformable
def fit_first_difference(spec):
    """Fit First Difference regression using linearmodels."""
    return _fit_panel_wrapper(FirstDifferenceEstimator(), spec, design="panel")


@make_transformable
def fit_between_estimator(spec):
    """Fit Between estimator regression using linearmodels."""
    return _fit_panel_wrapper(BetweenEstimator(), spec, design="panel")
