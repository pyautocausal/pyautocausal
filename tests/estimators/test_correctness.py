"""Regression tests for previously silent changes to causal estimands."""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pyautocausal.pipelines.library import estimators as fit
from pyautocausal.pipelines.library.specifications import (
    create_cross_sectional_specification, create_event_study_specification,
    create_staggered_did_specification, create_synthdid_specification,
    create_uplift_specification,
)
from pyautocausal._backends.synthdid.utils import panel_matrices
from pyautocausal._backends.synthdid.synthdid import (
    synthdid_estimate, synthdid_effect_curve, did_estimate,
)
from pyautocausal._backends.synthdid.vcov import (
    bootstrap_se, jackknife_se, placebo_se,
)
from pyautocausal._backends.synthdid.plot import plot_synthdid


def panel(effect=9, n_treated=1):
    return pd.DataFrame([
        {'id_unit': f'u{u}', 't': t, 'treat': int(u < n_treated and t >= 3),
         'y': u + t + effect * (u < n_treated and t >= 3), 'x': 10 * u + t}
        for u in range(5) for t in range(5)
    ])


def test_cross_sectional_treatment_sign_survives_every_row_permutation():
    original = pd.DataFrame({'y': [10., 10., 0., 0.], 'treat': [1, 1, 0, 0]})
    for order in itertools.permutations(range(4)):
        data = original.iloc[list(order)]
        spec = create_cross_sectional_specification(data, control_cols=[])
        assert fit.fit_ols(spec).model.params['treat'] == pytest.approx(10)
        pd.testing.assert_frame_equal(data, original.iloc[list(order)])


def test_explicit_label_and_boolean_treatment_contract():
    data = pd.DataFrame({'y': [10, 10, 0, 0], 'treat': ['yes', 'yes', 'no', 'no']})
    with pytest.raises(ValueError, match='treatment_value'):
        create_cross_sectional_specification(data)
    spec = create_cross_sectional_specification(data, treatment_value='yes')
    assert fit.fit_ols(spec).model.params['treat'] == pytest.approx(10)
    data['treat'] = [True, True, False, False]
    assert fit.fit_ols(create_cross_sectional_specification(data)).model.params['treat'] == pytest.approx(10)


def test_control_contract_and_missing_data_policy():
    data = pd.DataFrame({'y': [0, 1, 3, 4], 'treat': [0, 0, 1, 1],
                         'x': [1, 2, 1, 2], 'irrelevant': [None] * 4})
    assert create_cross_sectional_specification(data).control_cols == ['x']
    assert create_cross_sectional_specification(data, control_cols=[]).control_cols == []
    assert len(create_cross_sectional_specification(data).data) == 4
    with pytest.raises(ValueError, match='missing required columns'):
        create_cross_sectional_specification(data, control_cols=['unknown'])
    data.loc[0, 'x'] = np.nan
    with pytest.raises(ValueError, match='Missing required values'):
        create_cross_sectional_specification(data, missing_strategy='reject')
    result = create_cross_sectional_specification(data)
    assert result.data.attrs['preparation']['rows_dropped'] == 1


@pytest.mark.parametrize('n_treated', [1, 2])
def test_synthetic_did_boundary_and_row_order(n_treated):
    data = panel(n_treated=n_treated)
    for seed in range(3):
        spec = create_synthdid_specification(data.sample(frac=1, random_state=seed), control_cols=[])
        assert spec.T0 == 3
        model = fit.fit_synthdid_estimator(spec).model
        assert float(model) == pytest.approx(9)
        np.testing.assert_allclose(synthdid_effect_curve(model), [9, 9])


def test_synthetic_covariates_follow_outcome_unit_order():
    spec = create_synthdid_specification(panel(), control_cols=['x'])
    np.testing.assert_array_equal(spec.X[:, :, 0],
                                  np.array([10 * u + np.arange(5) for u in [1, 2, 3, 4, 0]]))


@pytest.mark.parametrize('defect, match', [
    ('missing_cell', 'balanced'), ('duplicate', 'exactly one'),
    ('reversal', 'permanent'), ('first_period', 'pre-treatment'),
    ('no_donors', 'donors'), ('staggered', 'simultaneous'),
])
def test_invalid_synthetic_design_fails_before_estimation(defect, match):
    data = panel()
    if defect == 'missing_cell':
        data = data.iloc[1:]
    elif defect == 'duplicate':
        data = pd.concat([data, data.iloc[[0]]])
    elif defect == 'reversal':
        data.loc[(data.id_unit == 'u0') & (data.t == 4), 'treat'] = 0
    elif defect == 'first_period':
        data.loc[data.id_unit == 'u0', 'treat'] = 1
    elif defect == 'no_donors':
        data.loc[data.t >= 3, 'treat'] = 1
    else:
        data.loc[(data.id_unit == 'u1') & (data.t == 4), 'treat'] = 1
    with pytest.raises(ValueError, match=match):
        create_synthdid_specification(data, control_cols=[])


def test_synthetic_last_period_and_explicit_noise_boundary():
    data = panel()
    data.treat = ((data.id_unit == 'u0') & (data.t == 4)).astype(int)
    data.y = data.t + 9 * data.treat
    spec = create_synthdid_specification(data, control_cols=[])
    assert spec.T0 == 4
    assert float(fit.fit_synthdid_estimator(spec).model) == pytest.approx(9)
    with pytest.raises(ValueError, match='differences'):
        synthdid_estimate(np.array([[1, 2], [1, 5]]), 1, 1)
    assert float(synthdid_estimate(np.array([[1, 2], [1, 5]]), 1, 1, noise_level=0)) == pytest.approx(3)


def test_two_period_did_and_fixed_contrasts_do_not_require_noise_estimation():
    Y = np.array([[1., 2.], [1., 5.]])
    assert float(did_estimate(Y, 1, 1)) == pytest.approx(3)
    estimate = synthdid_estimate(Y, 1, 1,
                                weights={'omega': np.ones(1), 'lambda': np.ones(1)})
    assert float(estimate) == pytest.approx(3)
    # Asking to fit either weight vector still needs a supplied noise level.
    with pytest.raises(ValueError, match='differences'):
        synthdid_estimate(Y, 1, 1, weights={'omega': np.ones(1)}, update_lambda=True)


def test_synthetic_plot_reports_actual_signed_effect_and_treatment_boundary():
    spec = create_synthdid_specification(panel(effect=-9), control_cols=[])
    est = fit.fit_synthdid_estimator(spec).model
    before = np.random.get_state()
    fig, ax = plot_synthdid(est, ci_level=0, show_guides=False)
    curve = next(line for line in ax.lines if line.get_label() == 'Effect curve')
    np.testing.assert_array_equal(curve.get_xdata(), [3, 4])
    np.testing.assert_allclose(curve.get_ydata(), [-9, -9])
    boundary = next(line for line in ax.lines if line.get_label() == 'Treatment begins')
    np.testing.assert_array_equal(boundary.get_xdata(), [3, 3])
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    plt.close(fig)


def test_synthetic_fixed_weights_are_not_sparsified_or_mutated():
    Y = np.random.default_rng(381).normal(size=(8, 7))
    weights = {'omega': np.array([.01, .02, .07, .3, .6]), 'lambda': np.array([.01, .09, .3, .6])}
    est = synthdid_estimate(Y, 5, 4, weights=weights)
    np.testing.assert_array_equal(est.weights['omega'], weights['omega'])
    np.testing.assert_array_equal(est.weights['lambda'], weights['lambda'])
    assert 'vals' not in weights


def test_synthetic_inference_matches_r_reference_point_and_jackknife():
    # Values generated by unmodified synth-inference/synthdid R functions:
    # R/{utils,solver,synthdid,vcov}.R, retrieved 2026-10-07.
    # Direct check also verified both fitted weight vectors to machine precision.
    Y = np.random.default_rng(381).normal(size=(8, 7)) + np.arange(8)[:, None] + np.arange(7)[None, :]
    Y[5:, 4:] += 2
    est = synthdid_estimate(Y, 5, 4)
    assert float(est) == pytest.approx(0.30084457615458027, abs=1e-12)
    assert jackknife_se(est)['se'] == pytest.approx(0.63641129175261912, abs=1e-12)


def test_synthetic_resampling_keeps_actual_periods_and_uses_only_donors_for_placebos(monkeypatch):
    import importlib
    module = importlib.import_module("pyautocausal._backends.synthdid.vcov")
    Y = np.arange(8 * 5).reshape(8, 5).astype(float)
    est = did_estimate(Y, 5, 3)
    calls = []
    original = module.synthdid_estimate
    def capture(Y, N0, T0, **kwargs):
        calls.append((Y.copy(), N0, T0))
        return original(Y, N0, T0, **kwargs)
    monkeypatch.setattr(module, 'synthdid_estimate', capture)
    placebo_se(est, 8, random_state=2)
    assert all(T0 == 3 and N0 == 2 and len(y) == 5 for y, N0, T0 in calls)
    assert all(np.all(y[:, 0] < 25) for y, _, _ in calls)
    assert all(np.all(np.diff(y, axis=1) == 1) for y, _, _ in calls)
    calls.clear()
    bootstrap_se(est, 8, random_state=2)
    assert all(T0 == 3 and len(y) == 8 and np.all(np.diff(y, axis=1) == 1)
               for y, _, T0 in calls)


def test_synthetic_inference_unavailable_designs_are_explicit():
    est = synthdid_estimate(np.arange(20).reshape(4, 5), 3, 3)
    for method in [bootstrap_se, jackknife_se]:
        with pytest.raises(ValueError, match='treated'):
            method(est)
    with pytest.raises(ValueError, match='replications'):
        placebo_se(est, replications=1)


def uplift_data():
    return pd.DataFrame({'y': [0] * 800 + [1] * 200 + [0] * 200 + [1] * 800,
                         'treat': [0] * 1000 + [1] * 1000, 'x': 1.,
                         'id_unit': np.arange(2000)})


@pytest.mark.parametrize('learner', [fit.fit_s_learner, fit.fit_t_learner, fit.fit_x_learner])
def test_meta_learners_preserve_constant_effect_and_natural_probabilities(learner):
    spec = learner(create_uplift_specification(uplift_data(), control_cols=['x']))
    cate = next(iter(spec.cate_estimates.values()))
    assert np.isfinite(cate).all()
    assert np.std(cate) < 1e-12
    assert spec.ate_estimate == pytest.approx(0.6, abs=0.025)
    assert spec.ate_estimate == pytest.approx(cate.mean())
    assert spec.ate_ci is None
    assert spec.inference['status'] == 'unavailable'
    assert spec.experimental


@pytest.mark.parametrize('learner', [fit.fit_t_learner, fit.fit_x_learner, fit.fit_double_ml_binary])
def test_uplift_supports_single_outcome_class_in_each_arm(learner):
    data = uplift_data()
    data.y = data.treat
    spec = learner(create_uplift_specification(data, control_cols=[]))
    assert spec.ate_estimate == pytest.approx(1)


def test_aipw_returns_ate_without_invented_individual_effects():
    spec = fit.fit_double_ml_binary(create_uplift_specification(uplift_data(), control_cols=['x']))
    assert spec.ate_estimate == pytest.approx(.6, abs=.01)
    assert spec.cate_estimates is None
    assert spec.ate_ci[0] < .6 < spec.ate_ci[1]
    assert spec.inference['status'] == 'asymptotic'
    assert len(spec.models['fold_models']) == 5


@pytest.mark.parametrize('defect, match', [('one_arm', 'both binary arms'),
                                         ('overlap', 'overlap'), ('repeated', 'independent')])
def test_aipw_invalid_design_is_rejected(defect, match):
    data = uplift_data()
    spec = create_uplift_specification(data, control_cols=['x'])
    if defect == 'one_arm':
        spec.data.treat = 0
    elif defect == 'overlap':
        spec.data.x = 100 * spec.data.treat
    else:
        spec.data.id_unit = 1
    with pytest.raises(ValueError, match=match):
        fit.fit_double_ml_binary(spec)


def test_event_study_never_treated_rows_have_no_event_dummies():
    spec = create_event_study_specification(panel(), control_cols=[])
    controls = spec.data.loc[spec.data.id_unit != 'u0', spec.event_cols]
    assert not controls.to_numpy().any()


def test_parallel_estimators_do_not_overwrite_shared_specification_results():
    spec = create_uplift_specification(uplift_data(), control_cols=['x'])
    first = fit.fit_t_learner(spec)
    second = fit.fit_double_ml_binary(spec)
    assert first is not second and first is not spec and second is not spec
    assert first.model_type == 't-learner'
    assert first.cate_estimates is not None
    assert second.model_type == 'double-ml'
    assert spec.model is None


def test_synthetic_refits_solve_fresh_weights_without_full_sample_leakage():
    from pyautocausal._backends.synthdid.synthdid import sc_estimate
    from pyautocausal._backends.synthdid.vcov import _refit

    Y = np.random.default_rng(381).normal(size=(8, 7)) + np.arange(8)[:, None] + np.arange(7)[None, :]
    Y[5:, 4:] += 2
    est = synthdid_estimate(Y, 5, 4)

    # Free-weight bootstrap and placebo refits must match a fresh fit on the
    # resampled units (no warm-starting from full-sample weights).
    for units, n_control in [
        ([0, 0, 1, 3, 5, 5, 6, 7], 4),
        ([0, 1, 1, 2, 3, 4, 4, 7], 7),
        ([4, 1, 2, 0, 3], 2),
        ([1, 3, 4, 0, 2], 2),
    ]:
        idx = np.array(units)
        fresh = float(
            synthdid_estimate(Y[idx], n_control, 4, weights=None, noise_level=0.0, **est.opts)
        )
        assert _refit(est, idx, n_control) == pytest.approx(fresh, abs=1e-12)

    # SC refits must preserve fixed zero lambda while solving fresh omega.
    sc_est = sc_estimate(Y, 5, 4)
    idx = np.array([4, 1, 2, 0, 3])
    fresh_sc = float(
        synthdid_estimate(
            Y[idx],
            2,
            4,
            weights={"lambda": np.zeros(4)},
            noise_level=0.0,
            **sc_est.opts,
        )
    )
    assert _refit(sc_est, idx, 2) == pytest.approx(fresh_sc, abs=1e-12)


def test_synthetic_placebo_se_does_not_collapse_when_t0_exceeds_n0():
    # Regression test: when T0 >= N0, full-sample lambda overfits all donors'
    # post-treatment periods; warm-starting placebo refits from full-sample
    # lambda collapsed placebo SE to ~1e-3 instead of O(noise).
    rng = np.random.default_rng(7)
    noise_sd = 2.0
    Y = rng.normal(scale=noise_sd, size=(4, 65)) + np.arange(4)[:, None] * 0.5
    Y[3, 60:] += 5.0
    est = synthdid_estimate(Y, N0=3, T0=60)
    inf = placebo_se(est, replications=200, random_state=42)
    assert inf["se"] > 0.5
    assert np.std(inf["placebo_vals"]) > 0.5


def test_synthetic_covariate_solver_matches_official_r_reference():
    rng = np.random.default_rng(92)
    X = rng.normal(scale=.25, size=(8, 7))
    Y = rng.normal(size=(8, 7)) + 2 * X
    Y[5:, 4:] += 2
    est = synthdid_estimate(Y, 5, 4, X=X)
    # Unmodified R synthdid_estimate including sc.weight.fw.covariates.
    assert float(est) == pytest.approx(2.6405636648830888, abs=1e-12)
    assert est.weights['beta'][0] == pytest.approx(.12140539100077039, abs=1e-12)


def test_placebo_se_exact_enumeration_is_deterministic_across_seeds():
    from pyautocausal._backends.synthdid.vcov import _refit

    rng = np.random.default_rng(123)
    N0, N1, T0, T1 = 4, 2, 5, 2
    Y = rng.normal(scale=1.5, size=(N0 + N1, T0 + T1)) + np.arange(N0 + N1)[:, None] * 0.4
    Y[N0:, T0:] += 3.0
    est = synthdid_estimate(Y, N0, T0)

    # C(4, 2) = 6 <= replications -> exact deterministic enumeration of all 6 assignments
    res_a = placebo_se(est, replications=10, random_state=1)
    res_b = placebo_se(est, replications=10, random_state=999)
    res_exact_bound = placebo_se(est, replications=6, random_state=None)

    assert len(res_a["placebo_vals"]) == 6
    np.testing.assert_array_equal(res_a["placebo_vals"], res_b["placebo_vals"])
    np.testing.assert_array_equal(res_a["placebo_vals"], res_exact_bound["placebo_vals"])
    assert res_a["se"] == pytest.approx(res_b["se"], abs=1e-15)
    assert res_a["se"] == pytest.approx(float(np.std(res_a["placebo_vals"], ddof=0)), abs=1e-12)

    expected_vals = np.array([
        _refit(
            est,
            np.array([i for i in range(N0) if i not in set(combo)] + list(combo), dtype=int),
            N0 - N1,
        )
        for combo in itertools.combinations(range(N0), N1)
    ])
    np.testing.assert_allclose(res_a["placebo_vals"], expected_vals, atol=1e-12)

    # When replications < C(N0, N1), Monte Carlo sampling runs with exact requested count
    mc_res = placebo_se(est, replications=4, random_state=7)
    assert len(mc_res["placebo_vals"]) == 4


def test_jackknife_se_with_covariates_holds_beta_fixed():
    from pyautocausal._backends.synthdid.utils import contract3

    rng = np.random.default_rng(92)
    X = rng.normal(scale=0.25, size=(8, 7, 2))
    Y = rng.normal(size=(8, 7)) + 1.5 * X[:, :, 0] - 0.8 * X[:, :, 1]
    Y[5:, 4:] += 2.0
    est = synthdid_estimate(Y, 5, 4, X=X)
    beta_full = est.weights["beta"].copy()
    assert np.linalg.norm(beta_full) > 0

    # Verify update_beta=False keeps beta unchanged on a leave-one-out subsample
    idx = np.delete(np.arange(8), 0)
    omega_sub = est.weights["omega"][idx[:4]]
    omega_sub = omega_sub / omega_sub.sum()
    fixed_refit = synthdid_estimate(
        Y[idx], 4, 4, X=X[idx],
        weights={"omega": omega_sub, "lambda": est.weights["lambda"], "beta": beta_full},
        update_omega=False, update_lambda=False, update_beta=False,
        noise_level=0.0,
    )
    np.testing.assert_array_equal(fixed_refit.weights["beta"], beta_full)

    # Verify jackknife_se matches exact closed-form fixed-(omega, lambda, beta) LOO values
    Y_adj = Y - contract3(X, beta_full)
    lam = est.weights["lambda"]
    lam_vec = np.concatenate([-lam, np.ones(3) / 3.0])
    expected_loo = []
    for i in range(8):
        keep = np.delete(np.arange(8), i)
        n0_i = 5 - int(i < 5)
        n1_i = len(keep) - n0_i
        w_ctrl = est.weights["omega"][keep[:n0_i]]
        w_ctrl = w_ctrl / w_ctrl.sum()
        omega_vec = np.concatenate([-w_ctrl, np.ones(n1_i) / n1_i])
        expected_loo.append(float(omega_vec @ Y_adj[keep] @ lam_vec))
    expected_loo_arr = np.asarray(expected_loo)
    expected_se = float(np.sqrt(7 / 8 * np.sum((expected_loo_arr - expected_loo_arr.mean()) ** 2)))

    jk = jackknife_se(est)
    np.testing.assert_allclose(jk["jack_vals_units"], expected_loo_arr, atol=1e-12)
    assert jk["se"] == pytest.approx(expected_se, abs=1e-12)


def test_cross_sectional_public_pipeline_keeps_positive_treatment_effect(tmp_path):
    from pyautocausal.pipelines import create_cross_sectional_graph
    rng = np.random.default_rng(4)
    treatment = np.repeat([1, 0], 100)
    # Exact balanced X distributions prevent adjustment from changing the effect.
    x = np.tile(rng.normal(size=100), 2)
    data = pd.DataFrame({'id_unit': np.arange(200), 'treat': treatment,
                         'x': x, 'y': 10 * treatment + 2 * x})
    graph = create_cross_sectional_graph(tmp_path)
    graph.fit(df=data)
    fitted = graph.get('ols_stand').get_result_value()
    assert fitted.model.params['treat'] == pytest.approx(10)
    assert (tmp_path / 'text').is_dir()


@pytest.mark.parametrize('learner', [fit.fit_s_learner, fit.fit_t_learner, fit.fit_x_learner])
def test_zero_outcomes_remain_zero_without_artificial_heterogeneity(learner):
    data = uplift_data()
    data.y = 0
    result = learner(create_uplift_specification(data, control_cols=[]))
    assert result.ate_estimate == 0
    np.testing.assert_array_equal(next(iter(result.cate_estimates.values())), np.zeros(len(data)))


@pytest.mark.parametrize('columns', [[], ['treat', 'other']])
def test_unsupported_treatment_column_counts_raise_clear_error(columns):
    with pytest.raises(ValueError, match='Exactly one treatment'):
        create_cross_sectional_specification(uplift_data(), treatment_cols=columns)


class _PlaceboRecorder:
    def __init__(self):
        self.calls = []

    def in_space_placebo(self, n_placebo):
        self.calls.append(('space', n_placebo))

    def in_time_placebo(self, period):
        self.calls.append(('time', period))


@pytest.mark.parametrize('random_state', [42, 9])
def test_hainmueller_placebo_period_is_reproducible_without_global_rng_mutation(random_state):
    spec = create_synthdid_specification(panel(), control_cols=[])
    spec.hainmueller_model = _PlaceboRecorder()
    before = np.random.get_state()
    first = fit.fit_hainmueller_placebo_test(spec, random_state=random_state)
    second = fit.fit_hainmueller_placebo_test(spec, random_state=random_state)
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[0] == after[0] and before[2:] == after[2:]
    assert first.hainmueller_model.calls == second.hainmueller_model.calls
    assert first.hainmueller_placebo_metadata == second.hainmueller_placebo_metadata
    assert first.hainmueller_placebo_metadata['random_state'] == random_state
    period = first.hainmueller_placebo_metadata['placebo_period']
    assert period in [1, 2]  # Both have observations before and after pseudo-adoption.
    assert first.hainmueller_model.calls[-1] == ('time', period)
    assert spec.hainmueller_model.calls == []
    assert not hasattr(spec, 'hainmueller_placebo_metadata')


def test_hainmueller_placebo_rejects_no_pretreatment_comparison():
    data = panel()
    data.treat = ((data.id_unit == 'u0') & (data.t >= 1)).astype(int)
    spec = create_synthdid_specification(data, control_cols=[])
    spec.hainmueller_model = _PlaceboRecorder()
    with pytest.raises(ValueError, match='two observed pre-treatment'):
        fit.fit_hainmueller_placebo_test(spec)
    assert spec.hainmueller_model.calls == []
