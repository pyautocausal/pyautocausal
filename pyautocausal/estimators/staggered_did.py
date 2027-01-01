"""Staggered Difference-in-Differences (Callaway & Sant'Anna 2021) estimator."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
import patsy
from scipy.stats import norm

from pyautocausal._backends.csdid.att_gt import ATTgt
from pyautocausal.core.results import EffectEstimate, EstimationResult, InferenceStatus
from pyautocausal.core.spec import CausalSpec

from ._helpers import explicit_controls, legacy_spec_to_causal_spec

_CONTROL_GROUP_ALIASES: dict[str, str] = {
    "never_treated": "never_treated",
    "nevertreated": "never_treated",
    "not_yet_treated": "not_yet_treated",
    "notyettreated": "not_yet_treated",
}

_CS_RESERVED_COLUMNS = {
    "Intercept",
    "w",
    "w1",
    "rowid",
    "C",
    "G_m",
    "y_main",
    "y0",
    "y1",
    "dy",
    "never_treated",
}


def _cs_backend_columns(
    data: pd.DataFrame,
    outcome_col: str,
    unit_col: str,
    time_col: str,
    treatment_time_col: str,
    control_cols: list[str],
):
    columns = list(dict.fromkeys([outcome_col, unit_col, time_col, treatment_time_col, *control_cols]))
    occupied = set(data.columns)
    mapping: dict[str, str] = {}
    for col in columns:
        if col in _CS_RESERVED_COLUMNS:
            alias = f"__pyautocausal_cs_{len(mapping)}"
            while alias in occupied:
                alias += "_"
            mapping[col] = alias
            occupied.add(alias)
    renamed = data.rename(columns=mapping)
    return (
        renamed,
        mapping.get(outcome_col, outcome_col),
        mapping.get(unit_col, unit_col),
        mapping.get(time_col, time_col),
        mapping.get(treatment_time_col, treatment_time_col),
        [mapping.get(c, c) for c in control_cols],
        mapping,
    )


def _cs_covariate_formula(data: pd.DataFrame, outcome_col: str, control_cols: list[str]) -> str:
    missing = [c for c in control_cols if c not in data]
    if missing:
        raise ValueError(f"Missing C&S covariates: {missing}")
    for col in control_cols:
        if not col.isidentifier() or not pd.api.types.is_numeric_dtype(data[col]):
            raise ValueError("C&S covariates must be numeric columns with identifier names")
        if not np.isfinite(data[col].to_numpy(dtype=float)).all():
            raise ValueError(f"C&S covariate {col} must be finite")
    formula = f"{outcome_col} ~ " + (" + ".join(control_cols) if control_cols else "1")
    try:
        patsy.dmatrices(formula, data, NA_action="raise")
    except Exception as exc:
        raise ValueError(f"Invalid C&S covariate formula: {formula}") from exc
    return formula


def _prepare_cs_data(
    data: pd.DataFrame,
    outcome_col: str,
    unit_col: str,
    time_col: str,
    treatment_time_col: str,
    control_cols: list[str],
) -> pd.DataFrame:
    out = data.copy()
    if out.duplicated([unit_col, time_col]).any():
        raise ValueError("C&S requires one observation per unit and time")
    if out.groupby(unit_col)[treatment_time_col].nunique(dropna=False).gt(1).any():
        raise ValueError("Treatment cohort must be constant within each unit")
    times = sorted(out[time_col].unique())
    mapping = {value: i + 1 for i, value in enumerate(times)}
    nonmissing = out[treatment_time_col].notna()
    if not out.loc[nonmissing, treatment_time_col].isin(times).all():
        raise ValueError("Treatment cohorts must be observed time values; use NaN for never treated")
    out[time_col] = out[time_col].map(mapping)
    out[treatment_time_col] = out[treatment_time_col].map(mapping).fillna(0)
    out[unit_col] = pd.factorize(out[unit_col], sort=True)[0] + 1
    _cs_covariate_formula(out, outcome_col, control_cols)
    for col in control_cols:
        out[col] = out[col].astype(float)
    return out


def _infer_treatment_time_column(spec: CausalSpec) -> tuple[pd.DataFrame, str]:
    col = spec.options.get("treatment_time_col")
    if col and col in spec.data.columns:
        return spec.data, str(col)
    if not spec.schema.is_panel or spec.schema.unit is None or spec.schema.time is None:
        raise ValueError("Callaway & Sant'Anna requires panel data with unit and time columns")
    data = spec.data.copy()
    treat_col = spec.schema.primary_treatment
    unit_col = spec.schema.unit
    time_col = spec.schema.time
    first_treat = (
        data.loc[data[treat_col] == 1]
        .groupby(unit_col)[time_col]
        .min()
    )
    gen_col = "__pyautocausal_treatment_time"
    data[gen_col] = data[unit_col].map(first_treat)
    return data, gen_col


def _map_inference_status(raw_status: Optional[str]) -> InferenceStatus:
    if raw_status == "unavailable":
        return InferenceStatus.UNAVAILABLE
    if raw_status == "partial":
        return InferenceStatus.PARTIAL
    if raw_status == "asymptotic":
        return InferenceStatus.ASYMPTOTIC
    return InferenceStatus.VALID


@dataclass(frozen=True)
class CallawaySantAnnaEstimator:
    """Callaway & Sant'Anna (2021) staggered DiD estimator."""

    control_group: str = "never_treated"
    random_state: Optional[int] = 42
    biters: int = 1000
    alpha: float = 0.05
    est_method: str = "dr"
    name: str = "callaway_santanna"

    def __post_init__(self) -> None:
        if not isinstance(self.control_group, str):
            raise ValueError(
                "control_group must be a string: 'never_treated' (alias 'nevertreated') "
                "or 'not_yet_treated' (alias 'notyettreated')"
            )
        normalized = _CONTROL_GROUP_ALIASES.get(self.control_group)
        if normalized is None:
            raise ValueError(
                "control_group must be 'never_treated' (alias 'nevertreated') "
                "or 'not_yet_treated' (alias 'notyettreated')"
            )
        if normalized != self.control_group:
            object.__setattr__(self, "control_group", normalized)

    def fit(self, spec: CausalSpec) -> EstimationResult:
        if not spec.schema.is_panel or spec.schema.unit is None or spec.schema.time is None:
            raise ValueError("Callaway & Sant'Anna requires panel data with unit and time columns")

        rng = np.random.default_rng(self.random_state)
        raw_df, treatment_time_col = _infer_treatment_time_column(spec)
        control_cols = [
            c
            for c in explicit_controls(spec)
            if c != treatment_time_col
        ]

        (
            renamed_df,
            outcome_col,
            unit_col,
            time_col,
            g_col,
            mapped_controls,
            column_mapping,
        ) = _cs_backend_columns(
            raw_df,
            spec.schema.outcome,
            spec.schema.unit,
            spec.schema.time,
            treatment_time_col,
            control_cols,
        )

        data_cs = _prepare_cs_data(
            renamed_df, outcome_col, unit_col, time_col, g_col, mapped_controls
        )
        data_cs[g_col] = data_cs[g_col].fillna(0)
        if self.control_group == "never_treated":
            n_never_treated = int(data_cs.loc[data_cs[g_col] == 0, unit_col].nunique())
            if n_never_treated < 2:
                raise ValueError(
                    f"Callaway & Sant'Anna with control_group='never_treated' requires at least 2 "
                    f"never-treated units (found {n_never_treated}); try control_group='not_yet_treated'."
                )
        cg_arg = ["nevertreated"] if self.control_group == "never_treated" else ["notyettreated"]

        att_gt = ATTgt(
            yname=outcome_col,
            tname=time_col,
            idname=unit_col,
            gname=g_col,
            data=data_cs,
            control_group=cg_arg,
            xformla=_cs_covariate_formula(renamed_df, outcome_col, mapped_controls),
            panel=True,
            allow_unbalanced_panel=True,
            anticipation=0,
            cband=True,
            biters=self.biters,
            alp=self.alpha,
        )
        att_gt.fit(est_method=self.est_method, base_period="varying", bstrap=True, random_state=rng)
        att_gt.summ_attgt(n=4)

        att_gt_overall = copy.deepcopy(att_gt)
        att_gt_overall.aggte(typec="simple", bstrap=True, cband=True, random_state=rng)

        att_gt_dynamic = copy.deepcopy(att_gt)
        att_gt_dynamic.aggte(typec="dynamic", bstrap=True, cband=True, random_state=rng)

        att_gt_group = copy.deepcopy(att_gt)
        att_gt_group.aggte(typec="group", bstrap=True, cband=True, random_state=rng)

        z_crit = float(norm.ppf(1.0 - self.alpha / 2.0))
        overall_atte = att_gt_overall.atte
        overall_att = float(np.asarray(overall_atte["overall_att"]).item())
        raw_se = overall_atte.get("overall_se")
        overall_se_val = float(np.asarray(raw_se).item()) if raw_se is not None else float("nan")
        overall_inf = overall_atte.get("inference", {})
        overall_status = _map_inference_status(overall_inf.get("status"))
        if np.isfinite(overall_se_val) and overall_se_val > 0.0 and overall_status != InferenceStatus.UNAVAILABLE:
            se_out: Optional[float] = overall_se_val
            ci_low: Optional[float] = overall_att - z_crit * overall_se_val
            ci_high: Optional[float] = overall_att + z_crit * overall_se_val
            t_out: Optional[float] = overall_att / overall_se_val
            p_out: Optional[float] = float(2.0 * norm.sf(abs(t_out)))
        elif np.isfinite(overall_se_val) and overall_se_val <= 0.0:
            se_out = overall_se_val
            ci_low = None
            ci_high = None
            t_out = None
            p_out = None
            overall_status = InferenceStatus.DEGENERATE
        else:
            se_out = None
            ci_low = None
            ci_high = None
            t_out = None
            p_out = None
            overall_status = InferenceStatus.UNAVAILABLE

        primary_effect = EffectEstimate(
            estimand="ATT",
            estimate=overall_att,
            se=se_out,
            ci_low=ci_low,
            ci_high=ci_high,
            p_value=p_out,
            t_stat=t_out,
            ci_level=1.0 - self.alpha,
            inference_status=overall_status,
            inference_method=f"Callaway & Sant'Anna ({self.control_group}, multiplier bootstrap)",
            notes=overall_inf.get("reason"),
        )

        # Build dynamic event-study effects list
        dynamic_effects_list: list[EffectEstimate] = []
        dyn_atte = getattr(att_gt_dynamic, "atte", None) or {}
        egt = np.asarray(dyn_atte.get("egt", [])).ravel()
        att_egt = np.asarray(dyn_atte.get("att_egt", [])).ravel()
        se_egt = np.asarray(dyn_atte.get("se_egt", [])).ravel()
        raw_dyn_crit = dyn_atte.get("crit_val_egt")
        dyn_crit_val = float(np.asarray(raw_dyn_crit).item()) if raw_dyn_crit is not None else float("nan")
        use_simultaneous = np.isfinite(dyn_crit_val) and dyn_crit_val > 0.0
        dyn_crit = dyn_crit_val if use_simultaneous else z_crit
        dyn_method = (
            "multiplier bootstrap (simultaneous)"
            if use_simultaneous
            else "multiplier bootstrap (pointwise)"
        )
        dyn_status = _map_inference_status(dyn_atte.get("inference", {}).get("status"))
        for idx, (event_time, est) in enumerate(zip(egt, att_egt)):
            est_f = float(est)
            se_i = float(se_egt[idx]) if idx < len(se_egt) else float("nan")
            valid_se = np.isfinite(se_i) and se_i > 0.0 and dyn_status != InferenceStatus.UNAVAILABLE
            t_i = (est_f / se_i) if valid_se else None
            p_i = float(2.0 * norm.sf(abs(t_i))) if t_i is not None else None
            eff_status = (
                InferenceStatus.VALID
                if valid_se
                else (
                    InferenceStatus.DEGENERATE
                    if np.isfinite(se_i) and se_i <= 0.0
                    else InferenceStatus.UNAVAILABLE
                )
            )
            dynamic_effects_list.append(
                EffectEstimate(
                    estimand="dynamic_ATT",
                    estimate=est_f,
                    se=se_i if valid_se else None,
                    ci_low=(est_f - dyn_crit * se_i) if valid_se else None,
                    ci_high=(est_f + dyn_crit * se_i) if valid_se else None,
                    p_value=p_i,
                    t_stat=t_i,
                    ci_level=1.0 - self.alpha,
                    inference_status=eff_status,
                    inference_method=dyn_method,
                    label=str(event_time),
                )
            )

        raw_model: dict[str, Any] = {
            "att_gt_object": att_gt,
            "overall_effect": att_gt_overall,
            "dynamic_effects": att_gt_dynamic,
            "group_effects": att_gt_group,
            "column_mapping": column_mapping,
            "control_group": self.control_group,
            "estimator": "callaway_santanna_csdid",
            "random_state": self.random_state,
            "bootstrap_iterations": self.biters,
        }

        inference_diag: dict[str, Any] = {}
        if getattr(att_gt, "inference", None) is not None:
            inference_diag["group_time_effects"] = att_gt.inference
        for key in ("overall_effect", "dynamic_effects", "group_effects"):
            agg = getattr(raw_model[key], "atte", None)
            if isinstance(agg, dict) and "inference" in agg:
                inference_diag[key] = agg["inference"]

        return EstimationResult(
            method=self.name if self.control_group == "never_treated" else "callaway_santanna_nyt",
            spec=spec,
            primary_effect=primary_effect,
            effects=tuple(dynamic_effects_list),
            diagnostics={
                "control_group": self.control_group,
                "random_state": self.random_state,
                "bootstrap_iterations": self.biters,
                "column_mapping": column_mapping,
                "inference": inference_diag,
            },
            capabilities=frozenset({"ate", "event_study", "group_time"}),
            raw_model=raw_model,
        )


def _fit_cs_wrapper(spec: Any, *, control_group: str, random_state: Optional[int] = 42):
    estimator = CallawaySantAnnaEstimator(control_group=control_group, random_state=random_state)
    if isinstance(spec, CausalSpec):
        return estimator.fit(spec)
    spec = copy.copy(spec)
    cspec = legacy_spec_to_causal_spec(spec, design="staggered_did")
    result = estimator.fit(cspec)
    spec.model = result.raw_model
    spec.estimation_result = result
    return spec


def fit_callaway_santanna_estimator(spec, random_state: Optional[int] = 42):
    """Fit Callaway & Sant'Anna (2021) using never-treated controls."""
    return _fit_cs_wrapper(spec, control_group="never_treated", random_state=random_state)


def fit_callaway_santanna_nyt_estimator(spec, random_state: Optional[int] = 42):
    """Fit Callaway & Sant'Anna (2021) using not-yet-treated controls."""
    return _fit_cs_wrapper(spec, control_group="not_yet_treated", random_state=random_state)
