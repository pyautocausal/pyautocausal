"""Built-in causal inference estimators implementing ``pyautocausal.core.Estimator``."""

from __future__ import annotations

from pyautocausal.core.registry import ESTIMATOR_REGISTRY

from .dml import AIPWBinaryEstimator, DoubleMLPLREstimator, double_ml_estimation, fit_double_ml_binary
from .ols import (
    DoubleLassoEstimator,
    OLSEstimator,
    WeightedOLSEstimator,
    create_model_matrices,
    extract_treatment_from_design,
    fit_double_lasso,
    fit_ols,
    fit_weighted_ols,
)
from .panel import (
    BetweenEstimator,
    DiDPanelEstimator,
    FirstDifferenceEstimator,
    PanelOLSEstimator,
    RandomEffectsEstimator,
    fit_between_estimator,
    fit_did_panel,
    fit_first_difference,
    fit_panel_ols,
    fit_random_effects,
)
from .staggered_did import (
    CallawaySantAnnaEstimator,
    fit_callaway_santanna_estimator,
    fit_callaway_santanna_nyt_estimator,
    min_never_treated_units,
)
from .synthetic import (
    HainmuellerSynthEstimator,
    SynthDIDEstimator,
    fit_hainmueller_placebo_test,
    fit_hainmueller_synth_estimator,
    fit_synthdid_estimator,
)
from .uplift import (
    SLearnerEstimator,
    TLearnerEstimator,
    XLearnerEstimator,
    fit_s_learner,
    fit_t_learner,
    fit_x_learner,
)

# Register all built-in estimators into the global plugin registry
for _name, _cls in [
    ("ols", OLSEstimator),
    ("weighted_ols", WeightedOLSEstimator),
    ("double_lasso", DoubleLassoEstimator),
    ("panel_ols", PanelOLSEstimator),
    ("did_panel", DiDPanelEstimator),
    ("random_effects", RandomEffectsEstimator),
    ("first_difference", FirstDifferenceEstimator),
    ("between", BetweenEstimator),
    ("callaway_santanna", CallawaySantAnnaEstimator),
    ("synthdid", SynthDIDEstimator),
    ("hainmueller_synth", HainmuellerSynthEstimator),
    ("s_learner", SLearnerEstimator),
    ("t_learner", TLearnerEstimator),
    ("x_learner", XLearnerEstimator),
    ("aipw_binary", AIPWBinaryEstimator),
    ("double_ml_plr", DoubleMLPLREstimator),
]:
    ESTIMATOR_REGISTRY.register(_name, _cls, overwrite=True)

__all__ = [
    # Estimator classes
    "AIPWBinaryEstimator",
    "BetweenEstimator",
    "CallawaySantAnnaEstimator",
    "DiDPanelEstimator",
    "DoubleLassoEstimator",
    "DoubleMLPLREstimator",
    "FirstDifferenceEstimator",
    "HainmuellerSynthEstimator",
    "OLSEstimator",
    "PanelOLSEstimator",
    "RandomEffectsEstimator",
    "SLearnerEstimator",
    "SynthDIDEstimator",
    "TLearnerEstimator",
    "WeightedOLSEstimator",
    "XLearnerEstimator",
    # Functional helpers / legacy wrappers
    "create_model_matrices",
    "double_ml_estimation",
    "extract_treatment_from_design",
    "fit_between_estimator",
    "fit_callaway_santanna_estimator",
    "fit_callaway_santanna_nyt_estimator",
    "fit_did_panel",
    "fit_double_lasso",
    "fit_double_ml_binary",
    "fit_first_difference",
    "fit_hainmueller_placebo_test",
    "fit_hainmueller_synth_estimator",
    "fit_ols",
    "fit_panel_ols",
    "fit_random_effects",
    "fit_s_learner",
    "fit_synthdid_estimator",
    "fit_t_learner",
    "fit_weighted_ols",
    "fit_x_learner",
    "min_never_treated_units",
]
