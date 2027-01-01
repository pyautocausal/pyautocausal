"""Synthetic Difference-in-Differences and Hainmueller Synthetic Control estimators."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats

from pyautocausal._backends.synthcontrol.SyntheticControlMethods import Synth
from pyautocausal._backends.synthdid.synthdid import synthdid_estimate
from pyautocausal._backends.synthdid.utils import contract3, panel_matrices
from pyautocausal._backends.synthdid.vcov import synthdid_se
from pyautocausal.core.results import EffectEstimate, EstimationResult, InferenceStatus
from pyautocausal.core.spec import CausalSpec

from ._helpers import explicit_controls, legacy_spec_to_causal_spec


def _extract_sdid_matrices(spec: CausalSpec):
    if all(k in spec.options for k in ("Y", "N0", "T0")):
        Y = spec.options["Y"]
        N0 = int(spec.options["N0"])
        T0 = int(spec.options["T0"])
        X = spec.options.get("X")
        donor_labels: Optional[list[str]] = None
        if spec.options.get("donor_labels") is not None:
            donor_labels = [str(u) for u in spec.options["donor_labels"]]
        elif spec.options.get("Y_df") is not None:
            donor_labels = [str(u) for u in spec.options["Y_df"].index[:N0]]
        elif (
            spec.schema.is_panel
            and spec.schema.unit is not None
            and spec.data is not None
            and not spec.data.empty
            and spec.schema.unit in spec.data.columns
            and spec.schema.primary_treatment in spec.data.columns
        ):
            unit_col = spec.schema.unit
            treat_col = spec.schema.primary_treatment
            treated_set = set(spec.data.loc[spec.data[treat_col] == 1, unit_col].unique())
            control_units = [u for u in np.sort(spec.data[unit_col].unique()) if u not in treated_set]
            if len(control_units) == N0:
                donor_labels = [str(u) for u in control_units]
        if donor_labels is None or len(donor_labels) != N0:
            donor_labels = [str(i) for i in range(N0)]
        return Y, N0, T0, X, donor_labels
    if not spec.schema.is_panel or spec.schema.unit is None or spec.schema.time is None:
        raise ValueError("SynthDID requires panel data with unit and time columns")
    pm = panel_matrices(
        spec.data,
        unit=spec.schema.unit,
        time=spec.schema.time,
        outcome=spec.schema.outcome,
        treatment=spec.schema.primary_treatment,
    )
    N0 = int(pm["N0"])
    T0 = int(pm["T0"])
    Y_df = pm.get("Y_df")
    donor_labels = (
        [str(u) for u in Y_df.index[:N0]] if Y_df is not None else [str(i) for i in range(N0)]
    )
    X_arr = None
    control_cols = list(explicit_controls(spec))
    if control_cols and Y_df is not None:
        matrices = []
        for col in control_cols:
            piv = spec.data.pivot(index=spec.schema.unit, columns=spec.schema.time, values=col)
            piv = piv.reindex(index=Y_df.index, columns=Y_df.columns)
            mat = piv.to_numpy(dtype=float)
            if not np.isfinite(mat).all():
                raise ValueError(f"SynthDID covariate '{col}' contains non-finite values")
            matrices.append(mat)
        X_arr = np.stack(matrices, axis=2)
    return pm["Y"], N0, T0, X_arr, donor_labels


@dataclass(frozen=True)
class SynthDIDEstimator:
    """Synthetic Difference-in-Differences estimator (Arkhangelsky et al., 2021)."""

    random_state: Optional[int] = 42
    replications: int = 200
    name: str = "synthdid"

    def fit(self, spec: CausalSpec) -> EstimationResult:
        Y, N0, T0, X, donor_labels = _extract_sdid_matrices(spec)
        estimate = synthdid_estimate(Y, N0, T0, X=X)

        N1 = len(Y) - N0
        n_placebo_combos = math.comb(N0, N1) if N0 > N1 else 0

        if N0 > N1:
            inference = synthdid_se(
                estimate,
                method="placebo",
                replications=self.replications,
                random_state=self.random_state,
            )
        else:
            inference = {
                "status": "unavailable",
                "se": None,
                "ci": None,
                "reason": "Placebo inference requires more donors than treated units.",
            }
        estimate.inference = inference

        tau = float(estimate.estimate)
        se_val: Optional[float] = None
        ci_low: Optional[float] = None
        ci_high: Optional[float] = None
        t_stat: Optional[float] = None
        p_value: Optional[float] = None
        status = InferenceStatus.UNAVAILABLE
        notes: Optional[str] = None

        raw_se: Any = None
        raw_ci: Any = None
        if isinstance(inference, dict):
            raw_se = inference.get("se")
            raw_ci = inference.get("ci")
            notes = inference.get("reason")
        elif inference is not None:
            raw_se = inference

        if raw_se is not None and np.isfinite(float(raw_se)):
            se_val = float(raw_se)
            notes = None
            if se_val <= 0.0:
                status = InferenceStatus.DEGENERATE
                notes = "Placebo standard error is zero or non-positive."
            else:
                t_stat = tau / se_val
                p_value = float(2.0 * stats.norm.sf(abs(t_stat)))
                if raw_ci is not None and len(raw_ci) == 2:
                    ci_low, ci_high = float(raw_ci[0]), float(raw_ci[1])
                else:
                    ci_low, ci_high = tau - 1.96 * se_val, tau + 1.96 * se_val
                if n_placebo_combos < 20:
                    status = InferenceStatus.PARTIAL
                    notes = (
                        f"Only {n_placebo_combos} unique placebo assignments exist "
                        f"(N0={N0}, N1={N1}); placebo standard errors are unreliable with few donors."
                    )
                else:
                    status = InferenceStatus.VALID

        Y_adj = np.asarray(Y, dtype=np.float64)
        X_setup = estimate.setup.get("X")
        beta = estimate.weights.get("beta")
        if X_setup is not None and X_setup.size > 0 and beta is not None:
            Y_adj = Y_adj - contract3(X_setup, np.asarray(beta, dtype=np.float64))
        omega = np.asarray(estimate.weights["omega"], dtype=np.float64).ravel()
        lam = np.asarray(estimate.weights["lambda"], dtype=np.float64).ravel()
        donor_weights = {str(label): float(w) for label, w in zip(donor_labels, omega)}
        time_weights_nonzero = int(np.sum(lam > 1e-12))

        treated_pre = Y_adj[N0:, :T0].mean(axis=0)
        synth_pre = omega @ Y_adj[:N0, :T0]
        pre_diff = treated_pre - synth_pre
        if estimate.opts.get("omega_intercept", True):
            pre_diff = pre_diff - np.mean(pre_diff)
        pre_rmspe = float(np.sqrt(np.mean(pre_diff ** 2)))

        effect = EffectEstimate(
            estimand="ATT",
            estimate=tau,
            se=se_val,
            ci_low=ci_low,
            ci_high=ci_high,
            p_value=p_value,
            t_stat=t_stat,
            inference_status=status,
            inference_method="placebo",
            notes=notes,
        )
        return EstimationResult(
            method=self.name,
            spec=spec,
            primary_effect=effect,
            diagnostics={
                "N0": N0,
                "N1": N1,
                "T0": T0,
                "T1": Y.shape[1] - T0,
                "n_placebo_combos": n_placebo_combos,
                "replications": self.replications,
                "random_state": self.random_state,
                "donor_weights": donor_weights,
                "time_weights_nonzero": time_weights_nonzero,
                "pre_rmspe": pre_rmspe,
                "inference": inference,
            },
            capabilities=frozenset({"ate", "synthetic_control", "weights"}),
            raw_model=estimate,
        )


@dataclass(frozen=True)
class HainmuellerSynthEstimator:
    """Classic Synthetic Control estimator (Abadie, Diamond, Hainmueller 2010)."""

    n_optim: int = 5
    pen: Any = "auto"
    random_state: int = 42
    name: str = "hainmueller_synth"

    def fit(self, spec: CausalSpec) -> EstimationResult:
        if not spec.schema.is_panel or spec.schema.unit is None or spec.schema.time is None:
            raise ValueError("Hainmueller synthetic control requires panel data with unit and time columns")

        outcome_col = spec.schema.outcome
        time_col = spec.schema.time
        unit_col = spec.schema.unit
        treatment_col = spec.schema.primary_treatment
        control_cols = list(explicit_controls(spec))

        columns = list(dict.fromkeys([unit_col, time_col, outcome_col, treatment_col, *control_cols]))
        data = spec.data.loc[:, columns].copy()
        for column in [outcome_col, *control_cols]:
            try:
                data[column] = pd.to_numeric(data[column], errors="raise")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Synthetic control predictor {column!r} must be numeric") from exc
            if not np.isfinite(data[column].to_numpy(dtype=float)).all():
                raise ValueError(f"Synthetic control predictor {column!r} must be finite")

        if pd.api.types.is_numeric_dtype(data[unit_col]):
            data[unit_col] = data[unit_col].astype(str)
        if data.duplicated([unit_col, time_col]).any():
            raise ValueError("Hainmueller synthetic control requires one observation per unit and time")
        n_units = data[unit_col].nunique()
        n_periods = data[time_col].nunique()
        if len(data) != n_units * n_periods:
            raise ValueError("Hainmueller synthetic control requires a balanced panel")
        if n_units < 2:
            raise ValueError("Hainmueller synthetic control requires at least one control donor unit")
        data = data.sort_values([unit_col, time_col]).reset_index(drop=True)

        treated_units = data[data[treatment_col] == 1][unit_col].unique()
        if len(treated_units) != 1:
            raise ValueError("Hainmueller synthetic control requires exactly one treated unit")
        treated_unit = treated_units[0]
        treatment_period = data.loc[data[treatment_col] == 1, time_col].min()
        if not (data[time_col] < treatment_period).any() or not (data[time_col] >= treatment_period).any():
            raise ValueError("Hainmueller synthetic control requires both pre-treatment and post-treatment periods")

        sc = Synth(
            dataset=data,
            outcome_var=outcome_col,
            id_var=unit_col,
            time_var=time_col,
            treatment_period=treatment_period,
            treated_unit=treated_unit,
            n_optim=self.n_optim,
            pen=self.pen,
            exclude_columns=[treatment_col],
            random_seed=self.random_state,
        )

        # Compute post-treatment average gap and pre-period RMSPE if available
        orig = sc.original_data
        post_gap = float("nan")
        pre_rmspe = float("nan")
        if hasattr(orig, "treated_outcome_all") and hasattr(orig, "synth_outcome"):
            n_pre = getattr(orig, "periods_pre_treatment", None)
            if n_pre is None and hasattr(orig, "treated_outcome"):
                n_pre = len(orig.treated_outcome)
            if n_pre is not None:
                treated_arr = np.asarray(orig.treated_outcome_all, dtype=float).ravel()
                synth_arr = np.asarray(orig.synth_outcome, dtype=float).ravel()
                pre_slice = treated_arr[:n_pre] - synth_arr[:n_pre]
                if len(pre_slice):
                    pre_rmspe = float(np.sqrt(np.mean(pre_slice ** 2)))
                post_slice = treated_arr[n_pre:] - synth_arr[n_pre:]
                if len(post_slice):
                    post_gap = float(np.mean(post_slice))

        donor_weights: dict[str, float] = {}
        if getattr(orig, "control_units", None) is not None and getattr(orig, "w", None) is not None:
            w_arr = np.asarray(orig.w, dtype=float).ravel()
            donor_weights = {
                str(unit): float(weight)
                for unit, weight in zip(orig.control_units, w_arr)
            }

        effect = EffectEstimate(
            estimand="post_treatment_average_gap",
            estimate=post_gap,
            inference_status=InferenceStatus.UNAVAILABLE,
            inference_method="synthetic_control_point_estimate",
            notes="Run placebo tests for permutation-based diagnostics; parametric SE is unavailable.",
        )
        return EstimationResult(
            method=self.name,
            spec=spec,
            primary_effect=effect,
            diagnostics={
                "treated_unit": str(treated_unit),
                "treatment_period": int(treatment_period) if hasattr(treatment_period, "item") else treatment_period,
                "penalty": getattr(orig, "pen", None),
                "random_state": self.random_state,
                "donor_weights": donor_weights,
                "time_weights_nonzero": 0,
                "pre_rmspe": pre_rmspe,
            },
            capabilities=frozenset({"synthetic_control", "weights"}),
            raw_model=sc,
        )


def fit_synthdid_estimator(spec):
    """Fit a Synthetic Difference-in-Differences estimator."""
    if isinstance(spec, CausalSpec):
        return SynthDIDEstimator().fit(spec)

    spec = copy.copy(spec)
    cspec = legacy_spec_to_causal_spec(spec, design="synthdid").with_options(
        Y=spec.Y, N0=spec.N0, T0=spec.T0, X=spec.X
    )
    result = SynthDIDEstimator().fit(cspec)
    spec.model = result.raw_model
    spec.estimation_result = result
    return spec


def fit_hainmueller_synth_estimator(spec):
    """Fit a Hainmueller Synthetic Control estimator."""
    if isinstance(spec, CausalSpec):
        return HainmuellerSynthEstimator().fit(spec)

    spec = copy.copy(spec)
    cspec = legacy_spec_to_causal_spec(spec, design="synthetic_control")
    result = HainmuellerSynthEstimator().fit(cspec)
    spec.hainmueller_model = result.raw_model
    spec.estimation_result = result
    return spec


def fit_hainmueller_placebo_test(
    spec, n_placebo: int = 1, random_state: Optional[int] = 42
):
    """Perform in-space and in-time placebo tests with a reproducible time draw."""
    if isinstance(spec, EstimationResult):
        sc_copy = copy.deepcopy(spec.raw_model)
        if random_state is not None and hasattr(sc_copy, "original_data"):
            sc_copy.original_data.rng = np.random.default_rng(random_state)
        data = spec.spec.data
        time_col = spec.spec.schema.time
        treat_col = spec.spec.schema.primary_treatment
        assert time_col is not None
        placebo_period = _select_placebo_period(data, time_col, treat_col, random_state)
        sc_copy.in_space_placebo(n_placebo)
        sc_copy.in_time_placebo(placebo_period)
        return EstimationResult(
            method=spec.method,
            spec=spec.spec,
            primary_effect=spec.primary_effect,
            effects=spec.effects,
            diagnostics={
                **dict(spec.diagnostics),
                "placebo_random_state": random_state,
                "placebo_period": placebo_period,
                "n_placebo": n_placebo,
            },
            capabilities=spec.capabilities | frozenset({"placebo_tests"}),
            raw_model=sc_copy,
        )

    spec = copy.copy(spec)
    spec.hainmueller_model = copy.deepcopy(spec.hainmueller_model)
    if random_state is not None and hasattr(spec.hainmueller_model, "original_data"):
        spec.hainmueller_model.original_data.rng = np.random.default_rng(random_state)
    placebo_period = _select_placebo_period(
        spec.data, spec.time_col, spec.treatment_cols[0], random_state
    )
    spec.hainmueller_placebo_metadata = {
        "random_state": random_state,
        "placebo_period": placebo_period,
    }
    spec.hainmueller_model.in_space_placebo(n_placebo)
    spec.hainmueller_model.in_time_placebo(placebo_period)
    return spec


def _select_placebo_period(
    data: pd.DataFrame, time_col: str, treatment_col: str, random_state: Optional[int]
) -> Any:
    min_period = data[time_col].min()
    treatment_period = data[data[treatment_col] == 1][time_col].min()
    periods = np.sort(data[time_col].unique())
    eligible = periods[(periods > min_period) & (periods < treatment_period)]
    if not len(eligible):
        raise ValueError("In-time placebo requires at least two observed pre-treatment periods")
    buffer = (treatment_period - min_period) // 4
    interior = eligible[
        (eligible >= min_period + buffer) & (eligible < treatment_period - buffer)
    ]
    candidates = interior if len(interior) else eligible
    return np.random.default_rng(random_state).choice(candidates).item()
