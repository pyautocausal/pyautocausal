"""Compatibility re-exports from ``pyautocausal.estimators``."""

from pyautocausal.estimators import (  # noqa: F401
    create_model_matrices,
    double_ml_estimation,
    extract_treatment_from_design,
    fit_between_estimator,
    fit_callaway_santanna_estimator,
    fit_callaway_santanna_nyt_estimator,
    fit_did_panel,
    fit_double_lasso,
    fit_double_ml_binary,
    fit_first_difference,
    fit_hainmueller_placebo_test,
    fit_hainmueller_synth_estimator,
    fit_ols,
    fit_panel_ols,
    fit_random_effects,
    fit_s_learner,
    fit_synthdid_estimator,
    fit_t_learner,
    fit_weighted_ols,
    fit_x_learner,
)
