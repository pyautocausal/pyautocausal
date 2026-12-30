"""Double / Debiased Machine Learning estimators (AIPW binary and optional DoubleML PLR)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pyautocausal.core.results import EffectEstimate, EstimationResult, InferenceStatus
from pyautocausal.core.schema import DatasetSchema
from pyautocausal.core.spec import CausalSpec
from pyautocausal.persistence.parameter_mapper import make_transformable

from ._helpers import legacy_spec_to_causal_spec, outcome_forest, positive_probability


@dataclass(frozen=True)
class AIPWBinaryEstimator:
    """Cross-fitted AIPW ATE estimator for independent binary-treatment, binary-outcome data."""

    n_splits: int = 5
    random_state: int = 42
    overlap_bounds: Tuple[float, float] = (0.01, 0.99)
    name: str = "aipw_binary"

    def fit(self, spec: CausalSpec) -> EstimationResult:
        controls = list(spec.schema.infer_controls(spec.data))
        X = spec.data[controls].to_numpy(dtype=float) if controls else np.ones((len(spec.data), 1))
        y = spec.data[spec.schema.outcome].to_numpy()
        t = spec.data[spec.schema.primary_treatment].to_numpy()

        if not np.isin(t, [0, 1]).all() or len(np.unique(t)) != 2:
            raise ValueError("Treatment must contain both binary arms (0, 1)")
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Outcome must be binary (0, 1)")
        if not np.isfinite(X.astype(float)).all():
            raise ValueError("AIPW features must be finite numeric values")
        if min(np.sum(t == 0), np.sum(t == 1)) < self.n_splits:
            raise ValueError(
                f"Cross-fitting requires at least {self.n_splits} observations in each arm"
            )
        unit_col = spec.schema.unit or ("id_unit" if "id_unit" in spec.data.columns else None)
        if unit_col and unit_col in spec.data and spec.data[unit_col].duplicated().any():
            raise ValueError("AIPW inference requires independent units; repeated unit IDs are unsupported")

        mu0, mu1, propensity = (np.zeros(len(y)) for _ in range(3))
        fold_models = []
        folds = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for train, test in folds.split(X, t):
            control = outcome_forest(self.random_state)
            treated = outcome_forest(self.random_state)
            control.fit(X[train][t[train] == 0], y[train][t[train] == 0])
            treated.fit(X[train][t[train] == 1], y[train][t[train] == 1])
            prop = make_pipeline(
                StandardScaler(),
                LogisticRegression(random_state=self.random_state, max_iter=1000),
            ).fit(X[train], t[train])
            mu0[test] = positive_probability(control, X[test])
            mu1[test] = positive_probability(treated, X[test])
            propensity[test] = positive_probability(prop, X[test])
            fold_models.append(
                {"control_model": control, "treated_model": treated, "propensity_model": prop}
            )

        low_b, high_b = self.overlap_bounds
        if np.any((propensity <= low_b) | (propensity >= high_b)):
            raise ValueError(
                f"Estimated propensity scores violate required overlap ({low_b}, {high_b})"
            )

        scores = mu1 - mu0 + t * (y - mu1) / propensity - (1 - t) * (y - mu0) / (1 - propensity)
        ate = float(np.mean(scores))
        se = float(np.std(scores, ddof=1) / np.sqrt(len(scores)))
        if not np.isfinite(se) or se <= 0.0:
            effect = EffectEstimate(
                estimand="ATE",
                estimate=ate,
                se=se if np.isfinite(se) else None,
                ci_low=None,
                ci_high=None,
                p_value=None,
                t_stat=None,
                inference_status=InferenceStatus.DEGENERATE if np.isfinite(se) else InferenceStatus.UNAVAILABLE,
                inference_method="cross-fitted AIPW influence function",
                notes="Degenerate standard error in AIPW influence-function scores.",
            )
        else:
            margin = float(norm.ppf(0.975) * se)
            z_stat = float(ate / se)
            p_val = float(2.0 * norm.sf(abs(z_stat)))
            effect = EffectEstimate(
                estimand="ATE",
                estimate=ate,
                se=se,
                ci_low=ate - margin,
                ci_high=ate + margin,
                p_value=p_val,
                t_stat=z_stat,
                inference_status=InferenceStatus.ASYMPTOTIC,
                inference_method="cross-fitted AIPW influence function",
                notes="Independent units, unconfoundedness, overlap, and consistent nuisance fits.",
            )
        return EstimationResult(
            method=self.name,
            spec=spec,
            primary_effect=effect,
            diagnostics={
                "nobs": len(y),
                "n_splits": self.n_splits,
                "random_state": self.random_state,
                "propensity_min": float(np.min(propensity)),
                "propensity_max": float(np.max(propensity)),
                "cate_status": "unavailable",
            },
            capabilities=frozenset({"ate", "propensity"}),
            raw_model={"fold_models": fold_models, "propensity_score": propensity, "scores": scores},
        )


@make_transformable
def fit_double_ml_binary(spec):
    """Cross-fitted AIPW ATE for binary treatment and outcome."""
    if isinstance(spec, CausalSpec):
        return AIPWBinaryEstimator().fit(spec)

    spec = copy.copy(spec)
    cspec = legacy_spec_to_causal_spec(spec, design="cross_sectional")
    result = AIPWBinaryEstimator().fit(cspec)
    eff = result.primary_effect
    assert eff is not None
    spec.model_type = "double-ml"
    spec.models = spec.model = {"fold_models": result.raw_model["fold_models"]}
    spec.cate_estimates = None
    spec.ate_estimate = eff.estimate
    spec.ate_ci = (eff.ci_low, eff.ci_high) if eff.ci_low is not None and eff.ci_high is not None else None
    spec.propensity_score = result.raw_model["propensity_score"]
    spec.inference = {
        "status": "asymptotic",
        "method": eff.inference_method,
        "estimand": eff.estimand,
        "standard_error": eff.se,
        "confidence_level": eff.ci_level,
        "assumptions": "Independent units, unconfoundedness, overlap, and consistent nuisance fits at sufficient rates.",
        "cate_status": "unavailable",
    }
    spec.estimation_result = result
    return spec


@dataclass(frozen=True)
class DoubleMLPLREstimator:
    """Optional cross-fitted partially linear DoubleML estimator (requires ``pyautocausal[doubleml]``)."""

    ml_learner: str = "random_forest"
    n_folds: int = 5
    n_rep: int = 1
    random_state: int = 42
    name: str = "double_ml_plr"

    def fit(self, spec: CausalSpec) -> EstimationResult:
        try:
            from doubleml import DoubleMLData, DoubleMLPLR
        except ImportError as exc:
            raise ImportError(
                "Install the optional dependency with: pip install 'pyautocausal[doubleml]'"
            ) from exc

        df = spec.data
        outcome = spec.schema.outcome
        treatment = spec.schema.primary_treatment

        if not isinstance(df, pd.DataFrame) or not df.columns.is_unique:
            raise ValueError("df must be a DataFrame with unique column names")
        if outcome == treatment:
            raise ValueError("Outcome and treatment must be different columns")

        if spec.schema.controls is None:
            reserved = set(spec.schema.structural_columns)
            covariates = [c for c in df.columns if c not in reserved]
        else:
            covariates = list(spec.schema.controls)
        if not covariates:
            raise ValueError("DoubleML requires at least one explicitly identified covariate")
        if len(set(covariates)) != len(covariates) or set(covariates) & {outcome, treatment}:
            raise ValueError("Covariates must be unique and exclude outcome and treatment")

        columns = [outcome, treatment, *covariates]
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(f"Required columns not found: {missing}")
        if any(not pd.api.types.is_numeric_dtype(df[c]) for c in columns):
            raise ValueError("DoubleML requires numeric outcome, treatment and covariates")
        if not np.isfinite(df[columns].to_numpy(dtype=float)).all():
            raise ValueError("DoubleML inputs must be finite and contain no missing values")
        if df[treatment].nunique() < 2:
            raise ValueError("Treatment must contain at least two distinct values")
        if isinstance(self.n_folds, bool) or not isinstance(self.n_folds, int) or not 2 <= self.n_folds <= len(df):
            raise ValueError("n_folds must be an integer between 2 and the sample size")
        if isinstance(self.n_rep, bool) or not isinstance(self.n_rep, int) or self.n_rep < 1:
            raise ValueError("n_rep must be a positive integer")
        min_train_size = len(df) - int(np.ceil(len(df) / self.n_folds))
        if min_train_size < 2:
            raise ValueError("Each training fold must contain at least two observations")

        if self.ml_learner == "random_forest":
            ml_l = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=self.random_state)
            ml_m = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=self.random_state)
        elif self.ml_learner == "lasso":
            cv = min(5, min_train_size)
            ml_l = make_pipeline(StandardScaler(), LassoCV(cv=cv, random_state=self.random_state))
            ml_m = make_pipeline(StandardScaler(), LassoCV(cv=cv, random_state=self.random_state))
        else:
            raise ValueError("ml_learner must be 'random_forest' or 'lasso'")

        data = DoubleMLData(df[columns].copy(), y_col=outcome, d_cols=treatment, x_cols=covariates)
        model = DoubleMLPLR(
            data,
            ml_l=ml_l,
            ml_m=ml_m,
            n_folds=self.n_folds,
            n_rep=self.n_rep,
            draw_sample_splitting=False,
        )
        rng = np.random.default_rng(self.random_state)
        splits = [
            list(
                KFold(
                    n_splits=self.n_folds,
                    shuffle=True,
                    random_state=int(rng.integers(0, 2**31 - 1)),
                ).split(df)
            )
            for _ in range(self.n_rep)
        ]
        model.set_sample_splitting(splits)
        model.fit()

        coefficient = float(np.asarray(model.coef).reshape(-1)[0])
        se = float(np.asarray(model.se).reshape(-1)[0])
        t_stat = float(np.asarray(model.t_stat).reshape(-1)[0])
        pvalue = float(np.asarray(model.pval).reshape(-1)[0])
        low, high = model.confint(level=0.95).iloc[0].to_numpy(dtype=float)
        if not np.isfinite([coefficient, se, t_stat, pvalue, low, high]).all():
            raise ValueError(
                "DoubleML returned non-finite inference; check sample size and identification"
            )

        effect = EffectEstimate(
            estimand="partially linear treatment coefficient",
            estimate=coefficient,
            se=se,
            ci_low=float(low),
            ci_high=float(high),
            p_value=pvalue,
            t_stat=t_stat,
            inference_status=InferenceStatus.ASYMPTOTIC,
            inference_method=f"DoubleMLPLR ({self.ml_learner}, {self.n_folds}-fold, {self.n_rep}-rep)",
        )
        return EstimationResult(
            method=self.name,
            spec=spec,
            primary_effect=effect,
            diagnostics={
                "ml_learner": self.ml_learner,
                "nobs": len(df),
                "covariates": covariates,
                "n_folds": self.n_folds,
                "n_rep": self.n_rep,
                "random_state": self.random_state,
                "t_stat": t_stat,
            },
            capabilities=frozenset({"ate"}),
            raw_model=model,
        )


def double_ml_estimation(
    df: pd.DataFrame,
    outcome: str = "y",
    treatment: str = "treat",
    covariates: Optional[List[str]] = None,
    ml_learner: str = "random_forest",
    n_folds: int = 5,
    n_rep: int = 1,
    random_state: int = 42,
) -> str:
    """Fit a partially linear DoubleML model and return its formatted statistical summary."""
    schema = DatasetSchema(
        outcome=outcome,
        treatment=treatment,
        controls=tuple(covariates) if covariates is not None else None,
    )
    spec = CausalSpec(data=df, schema=schema, design="double_ml")
    result = DoubleMLPLREstimator(
        ml_learner=ml_learner,
        n_folds=n_folds,
        n_rep=n_rep,
        random_state=random_state,
    ).fit(spec)
    eff = result.primary_effect
    assert eff is not None
    diag = result.diagnostics
    covs = diag["covariates"]
    return "\n".join(
        [
            "Double Machine Learning Estimation Results",
            "=" * 40,
            f"Estimand: {eff.estimand}",
            f"ML Learner: {ml_learner}",
            f"Number of observations: {diag['nobs']}",
            f"Number of covariates: {len(covs)}",
            f"Covariates: {', '.join(map(str, covs))}",
            f"Cross-fitting: {n_folds} folds, {n_rep} repetitions; seed={random_state}",
            f"Coefficient: {eff.estimate:.4f}",
            f"Std. Error: {eff.se:.4f}",
            f"t-statistic: {diag['t_stat']:.4f}",
            f"P-value: {eff.p_value:.4f}",
            f"95% Confidence Interval: [{eff.ci_low:.4f}, {eff.ci_high:.4f}]",
        ]
    )
