import copy
from typing import Union

import numpy as np
import pandas as pd
from scipy import stats

from pyautocausal.persistence.parameter_mapper import make_transformable
from pyautocausal.pipelines.library.specifications import DiDSpec


@make_transformable
def compute_balance_tests(spec: Union[DiDSpec, 'StaggeredDiDSpec', 'EventStudySpec', 'CrossSectionalSpec']) -> Union[DiDSpec, 'StaggeredDiDSpec', 'EventStudySpec', 'CrossSectionalSpec']:
    """
    Compute balance tests on control variables for any specification type.

    For panel data specifications (DiD, Staggered, Event Study):
    - Tests balance in the last pre-treatment period

    For cross-sectional specifications:
    - Tests balance across all data

    Args:
        spec: Any specification object (DiDSpec, StaggeredDiDSpec, etc.)

    Returns:
        Copy of the specification object with balance test results added
    """
    spec = copy.copy(spec)
    # An explicit empty list means that the specification has no controls.
    # Do not silently substitute numeric identifiers or other unused columns.
    control_cols = getattr(spec, 'control_cols', None)
    if control_cols is None:
        exclude_cols = [spec.outcome_col, spec.treatment_cols[0]]
        exclude_cols += [getattr(spec, name) for name in ('unit_col', 'time_col') if hasattr(spec, name)]
        control_cols = [column for column in spec.data.select_dtypes(include=[np.number])
                        if column not in exclude_cols]
    columns = ['covariate', 'treated_mean', 'treated_std', 'treated_n',
               'control_mean', 'control_std', 'control_n', 'diff', 'se_diff',
               't_stat', 'p_value']
    if not control_cols:
        spec.balance_stats = pd.DataFrame(columns=columns)
        spec.balance_data = spec.data.iloc[:0].copy()
        spec.balance_diagnostics = {
            'status': 'unavailable',
            'reason': 'No control covariates were specified; covariate balance cannot be assessed.',
            'control_cols': [],
        }
        return spec
    balance_data = _extract_balance_data(spec)

    # Compute balance statistics
    balance_stats = []
    treatment_col = spec.treatment_cols[0]
    
    for covariate in control_cols:
        # Split by treatment status (drop missing values cleanly)
        treated_data = balance_data[balance_data[treatment_col] == 1][covariate].dropna()
        control_data = balance_data[balance_data[treatment_col] == 0][covariate].dropna()

        treated_n = int(treated_data.count())
        control_n = int(control_data.count())
        treated_mean = float(treated_data.mean()) if treated_n > 0 else np.nan
        treated_std = float(treated_data.std()) if treated_n > 1 else np.nan
        control_mean = float(control_data.mean()) if control_n > 0 else np.nan
        control_std = float(control_data.std()) if control_n > 1 else np.nan

        diff = treated_mean - control_mean
        if treated_n > 1 and control_n > 1:
            t_stat, p_value = stats.ttest_ind(treated_data, control_data, equal_var=False, nan_policy='omit')
            se_diff = float(np.sqrt((treated_std**2 / treated_n) + (control_std**2 / control_n)))
        else:
            t_stat, p_value, se_diff = np.nan, np.nan, np.nan
        
        balance_stats.append({
            'covariate': covariate,
            'treated_mean': treated_mean,
            'treated_std': treated_std,
            'treated_n': treated_n,
            'control_mean': control_mean,
            'control_std': control_std,
            'control_n': control_n,
            'diff': diff,
            'se_diff': se_diff,
            't_stat': t_stat,
            'p_value': p_value
        })
    
    # Add balance results to spec
    spec.balance_stats = pd.DataFrame(balance_stats, columns=columns)
    spec.balance_diagnostics = {
        'status': 'computed', 'control_cols': list(control_cols),
        'rows': len(balance_data),
    }
    spec.balance_data = balance_data
    
    return spec


def _extract_balance_data(spec) -> pd.DataFrame:
    """
    Extract appropriate data for balance testing based on specification type.
    
    Args:
        spec: Any specification object
        
    Returns:
        DataFrame with data appropriate for balance testing
    """
    data = spec.data
    
    # Check if we have panel data (DiD, Staggered, Event Study)
    if hasattr(spec, 'time_col') and hasattr(spec, 'unit_col'):
        # Panel data: extract pre-treatment data
        return _extract_pretreatment_data(data, spec.treatment_cols[0], spec.unit_col, spec.time_col)
    else:
        # Cross-sectional data: use all data
        return data.copy()


def _extract_pretreatment_data(data: pd.DataFrame, treatment_col: str, unit_col: str, time_col: str) -> pd.DataFrame:
    """
    Extract pre-treatment data for balancing tests.

    For each treated unit, selects its last period before treatment begins.
    For never-treated units, matches the last period strictly before the earliest
    treatment adoption period across the panel (avoiding post-treatment time-trend
    confounding), falling back to the unit's earliest observed period if needed.
    """
    treated_rows = data[data[treatment_col] == 1]
    earliest_adoption = treated_rows[time_col].min() if len(treated_rows) > 0 else None

    balance_data = []

    for unit in data[unit_col].unique():
        unit_data = data[data[unit_col] == unit].sort_values(time_col)

        treated_periods = unit_data[unit_data[treatment_col] == 1]

        if len(treated_periods) > 0:
            first_treatment_period = treated_periods[time_col].min()
            pre_treatment_data = unit_data[unit_data[time_col] < first_treatment_period]

            if len(pre_treatment_data) > 0:
                last_pre_period = pre_treatment_data.iloc[-1:].copy()
                last_pre_period[treatment_col] = 1
                balance_data.append(last_pre_period)
        else:
            if earliest_adoption is not None:
                pre_control = unit_data[unit_data[time_col] < earliest_adoption]
                selected = pre_control.iloc[-1:].copy() if len(pre_control) > 0 else unit_data.iloc[:1].copy()
            else:
                selected = unit_data.iloc[-1:].copy()
            selected[treatment_col] = 0
            balance_data.append(selected)

    if not balance_data:
        raise ValueError("No pre-treatment data available for balance testing")

    return pd.concat(balance_data, ignore_index=True)

