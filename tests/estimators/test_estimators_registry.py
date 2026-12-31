"""Tests for the unified ``pyautocausal.estimators`` package, registry, and capability-driven output/plots."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pyautocausal.core import (
    CausalSpec,
    DatasetSchema,
    ESTIMATOR_REGISTRY,
    EstimationResult,
    Estimator,
    InferenceStatus,
)
import pyautocausal.estimators as est
from pyautocausal.pipelines.library.output import format_estimation_summary
from pyautocausal.pipelines.library.plots import plot_estimation_result


def _cross_sectional_spec(n: int = 200, binary_y: bool = False) -> CausalSpec:
    rng = np.random.default_rng(123)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    treat = (rng.uniform(size=n) > 0.5).astype(int)
    if binary_y:
        probs = 1.0 / (1.0 + np.exp(-(0.5 * treat + 0.4 * x1 - 0.3 * x2)))
        y = (rng.uniform(size=n) < probs).astype(int)
    else:
        y = 2.5 * treat + 1.2 * x1 - 0.7 * x2 + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"y": y, "treat": treat, "x1": x1, "x2": x2})
    schema = DatasetSchema(outcome="y", treatment="treat", controls=("x1", "x2"))
    return CausalSpec(data=df, schema=schema, design="cross_sectional")


def _panel_spec(n_units: int = 24, n_periods: int = 6, staggered: bool = True) -> CausalSpec:
    rng = np.random.default_rng(99)
    rows = []
    for u in range(n_units):
        if staggered:
            cohort = 4 if u < n_units // 3 else (5 if u < 2 * n_units // 3 else 0)
        else:
            cohort = 4 if u < n_units // 2 else 0
        unit_fe = rng.normal(scale=0.5)
        for t in range(1, n_periods + 1):
            treat = int(cohort > 0 and t >= cohort)
            y = unit_fe + 0.3 * t + 3.0 * treat + rng.normal(scale=0.4)
            rows.append({"id_unit": f"u{u}", "t": t, "treat": treat, "y": y, "x1": rng.normal()})
    df = pd.DataFrame(rows)
    schema = DatasetSchema(outcome="y", treatment="treat", unit="id_unit", time="t", controls=("x1",))
    return CausalSpec(data=df, schema=schema, design="panel")


def test_builtin_estimators_are_registered_and_conform_to_protocol():
    registered = set(ESTIMATOR_REGISTRY.list())
    expected = {
        "ols",
        "weighted_ols",
        "double_lasso",
        "panel_ols",
        "did_panel",
        "random_effects",
        "first_difference",
        "between",
        "callaway_santanna",
        "synthdid",
        "hainmueller_synth",
        "s_learner",
        "t_learner",
        "x_learner",
        "aipw_binary",
        "double_ml_plr",
    }
    assert expected.issubset(registered)
    for name in expected:
        cls = ESTIMATOR_REGISTRY.get(name)
        assert isinstance(cls(), Estimator)


def test_cross_sectional_estimators_return_estimation_result():
    spec = _cross_sectional_spec()
    ols_res = est.OLSEstimator().fit(spec)
    assert isinstance(ols_res, EstimationResult)
    assert ols_res.primary_effect is not None
    assert ols_res.primary_effect.estimate == pytest.approx(2.5, abs=0.35)
    assert ols_res.primary_effect.inference_status == InferenceStatus.VALID

    w_spec = spec.with_weights(pd.Series(np.ones(len(spec.data))))
    wls_res = est.WeightedOLSEstimator().fit(w_spec)
    assert wls_res.primary_effect is not None
    assert wls_res.primary_effect.estimate == pytest.approx(ols_res.primary_effect.estimate, abs=1e-6)

    dl_res = est.DoubleLassoEstimator(alpha=0.05, cv_folds=3).fit(spec)
    assert dl_res.primary_effect is not None
    assert dl_res.primary_effect.estimate == pytest.approx(2.5, abs=0.4)
    assert dl_res.primary_effect.inference_status == InferenceStatus.ASYMPTOTIC


def test_uplift_and_aipw_estimators_return_estimation_result():
    spec = _cross_sectional_spec(n=240, binary_y=True)
    for cls in (est.SLearnerEstimator, est.TLearnerEstimator, est.XLearnerEstimator):
        res = cls().fit(spec)
        assert isinstance(res, EstimationResult)
        assert res.has_capability("cate")
        assert res.cate is not None and len(res.cate) == len(spec.data)
        assert res.primary_effect is not None
        assert res.primary_effect.inference_status == InferenceStatus.UNAVAILABLE
        summary = format_estimation_summary(res)
        assert "Inference unavailable" in summary
        fig = plot_estimation_result(res)
        plt.close(fig)

    aipw_res = est.AIPWBinaryEstimator(n_splits=3).fit(spec)
    assert aipw_res.primary_effect is not None
    assert aipw_res.primary_effect.inference_status == InferenceStatus.ASYMPTOTIC
    assert aipw_res.primary_effect.se is not None and aipw_res.primary_effect.se > 0
    summary = format_estimation_summary(aipw_res)
    assert "95% CI:" in summary
    fig = plot_estimation_result(aipw_res)
    plt.close(fig)


def test_panel_and_staggered_estimators_and_capability_plots():
    panel_spec = _panel_spec(staggered=False)
    for cls in (
        est.PanelOLSEstimator,
        est.DiDPanelEstimator,
        est.RandomEffectsEstimator,
        est.FirstDifferenceEstimator,
        est.BetweenEstimator,
    ):
        res = cls().fit(panel_spec)
        assert isinstance(res, EstimationResult)
        assert res.primary_effect is not None
        summary = format_estimation_summary(res)
        assert res.method in summary

    stag_spec = _panel_spec(staggered=True)
    cs_res = est.CallawaySantAnnaEstimator(control_group="never_treated", biters=100).fit(stag_spec)
    assert cs_res.has_capability("event_study")
    assert cs_res.primary_effect is not None
    assert cs_res.primary_effect.estimate == pytest.approx(3.0, abs=0.5)
    assert len(cs_res.effects) > 0
    fig = plot_estimation_result(cs_res)
    plt.close(fig)

    sdid_res = est.SynthDIDEstimator(random_state=42).fit(panel_spec)
    assert sdid_res.has_capability("synthetic_control")
    assert sdid_res.primary_effect is not None
    assert sdid_res.primary_effect.estimate == pytest.approx(3.0, abs=0.6)
    fig2 = plot_estimation_result(sdid_res)
    plt.close(fig2)


def test_first_difference_preserves_covariate_ending_in_one():
    rng = np.random.default_rng(7)
    rows = []
    for u in range(20):
        fe = rng.normal()
        for t in range(1, 5):
            x1 = rng.normal()
            x2 = rng.normal()
            d = int(u < 10 and t >= 3)
            y = fe + 0.5 * t + 2.0 * d + 1.5 * x1 - 0.5 * x2 + rng.normal(scale=0.1)
            rows.append({"id_unit": u, "t": t, "treat": d, "x1": x1, "x2": x2, "y": y})
    df = pd.DataFrame(rows)
    spec = CausalSpec(
        data=df,
        schema=DatasetSchema(outcome="y", treatment="treat", unit="id_unit", time="t", controls=("x1", "x2")),
        design="panel",
        formula="y ~ treat + x1 + x2 + 1 + EntityEffects",
    )
    res = est.FirstDifferenceEstimator(cluster_entity=False).fit(spec)
    assert res.primary_effect is not None
    assert np.isfinite(res.primary_effect.estimate)
    assert "x1" in res.diagnostics["formula"]
    assert "robust" in (res.primary_effect.inference_method or "")


def test_did_panel_extracts_interaction_effect_and_honors_causal_spec_formula():
    from pyautocausal.pipelines.library.specifications import create_did_specification

    panel_spec = _panel_spec(staggered=False)
    df = panel_spec.data.copy()
    # Assign custom treatment_time_col (NaN for never-treated)
    first_t = df.loc[df["treat"] == 1].groupby("id_unit")["t"].min()
    df["adopt_year"] = df["id_unit"].map(first_t)
    did_spec = create_did_specification(df, treatment_time_col="adopt_year")
    # Never-treated units must not be dropped when treatment_time_col is custom
    assert len(did_spec.data) == len(df)
    assert "adopt_year" not in did_spec.control_cols
    fitted = est.fit_did_panel(did_spec)
    assert fitted.estimation_result.primary_effect is not None
    assert np.isfinite(fitted.estimation_result.primary_effect.estimate)
    assert fitted.estimation_result.primary_effect.estimate == pytest.approx(3.0, abs=0.6)

    # CausalSpec.formula must be honored directly by OLSEstimator
    cs_spec = _cross_sectional_spec().with_formula("y ~ treat + I(x1**2)")
    ols_res = est.OLSEstimator().fit(cs_spec)
    assert "I(x1**2)" in ols_res.diagnostics["formula"]
    assert ols_res.primary_effect is not None
    assert ols_res.primary_effect.t_stat is not None


def test_weighted_ols_rejects_invalid_weights_and_double_lasso_requires_controls():
    base = _cross_sectional_spec()
    for bad in (
        pd.Series([np.nan] + [1.0] * (len(base.data) - 1), index=base.data.index),
        pd.Series([np.inf] + [1.0] * (len(base.data) - 1), index=base.data.index),
        pd.Series([-1.0] + [1.0] * (len(base.data) - 1), index=base.data.index),
        pd.Series([0.0] * len(base.data), index=base.data.index),
    ):
        with pytest.raises(ValueError):
            est.WeightedOLSEstimator().fit(base.with_weights(bad))

    # DoubleLasso with zero controls must raise (not silently fit on Patsy's Intercept)
    no_ctrl_spec = CausalSpec(
        data=base.data[["y", "treat"]].copy(),
        schema=DatasetSchema(outcome="y", treatment="treat", controls=()),
    )
    with pytest.raises(ValueError, match="Control variables are required"):
        est.DoubleLassoEstimator().fit(no_ctrl_spec)


def test_format_estimation_summary_preserves_all_effects_and_cs_respects_alpha():
    stag_spec = _panel_spec(staggered=True)
    cs_res = est.CallawaySantAnnaEstimator(control_group="never_treated", biters=100, alpha=0.10).fit(stag_spec)
    assert cs_res.primary_effect is not None
    assert cs_res.primary_effect.ci_level == pytest.approx(0.90)
    summary = format_estimation_summary(cs_res)
    first_label = cs_res.effects[0].label
    assert first_label is not None
    assert first_label in summary


def test_conditions_and_balancing_fixes():
    from pyautocausal.pipelines.library.balancing import compute_balance_tests
    from pyautocausal.pipelines.library.conditions import (
        has_binary_treatment_and_outcome,
        has_covariate_imbalance,
        has_minimum_pre_periods,
    )
    from pyautocausal.pipelines.library.specifications import create_did_specification

    # Outcome 'y' must NOT trigger covariate imbalance when covariates are balanced
    df_cs = pd.DataFrame(
        {
            "treat": [0, 0, 0, 1, 1, 1],
            "x": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
            "y": [0.0, 0.0, 0.0, 100.0, 100.0, 100.0],
        }
    )
    assert has_covariate_imbalance(df_cs) is False
    assert has_binary_treatment_and_outcome(pd.DataFrame({"treat": [0, 1], "y": [5, 10]})) is False

    # Never-treated units must not inflate pre-period count via -np.inf
    df_panel = pd.DataFrame(
        {
            "id_unit": [1, 1, 1, 2, 2, 2],
            "t": [1, 2, 3, 1, 2, 3],
            "treat": [0, 0, 1, 0, 0, 0],
            "x": [10.0, 20.0, 30.0, 10.0, 20.0, 999.0],
            "y": [1.0, 2.0, 5.0, 1.0, 2.0, 3.0],
        }
    )
    assert has_minimum_pre_periods(df_panel, min_periods=2) is True
    assert has_minimum_pre_periods(df_panel, min_periods=3) is False

    # Balance test must compare never-treated pre-period (x=20), NOT post-period (x=999)!
    did_spec = create_did_specification(df_panel, control_cols=["x"])
    bal = compute_balance_tests(did_spec)
    assert float(bal.balance_stats.loc[0, "control_mean"]) == pytest.approx(20.0)
    assert float(bal.balance_stats.loc[0, "diff"]) == pytest.approx(0.0)


def test_hainmueller_causal_spec_and_unbalanced_rejection():
    rng = np.random.default_rng(11)
    rows = []
    for u in range(6):
        for t in range(1, 7):
            d = int(u == 0 and t >= 4)
            y = 10.0 + u + t + 3.0 * d + rng.normal(scale=0.05)
            rows.append({"id_unit": f"u{u}", "t": t, "treat": d, "x": float(u + 0.1 * t), "y": y})
    df = pd.DataFrame(rows)
    spec = CausalSpec(
        data=df,
        schema=DatasetSchema(outcome="y", treatment="treat", unit="id_unit", time="t", controls=("x",)),
        design="synthetic_control",
    )
    res = est.HainmuellerSynthEstimator(n_optim=2, random_state=42).fit(spec)
    assert res.primary_effect is not None
    assert np.isfinite(res.primary_effect.estimate)

    unbalanced = df.iloc[:-1].copy()
    with pytest.raises(ValueError, match="balanced panel"):
        est.HainmuellerSynthEstimator(n_optim=1).fit(
            CausalSpec(data=unbalanced, schema=spec.schema, design="synthetic_control")
        )
