from typing import Callable, Any, Optional
import pandas as pd
import numpy as np

from pyautocausal.estimators.staggered_did import min_never_treated_units


def is_continuous(series: pd.Series) -> bool:
    """
    Check if a series contains continuous values (not just 0s and 1s).
    
    Args:
        series: pandas Series to check
        
    Returns:
        bool: True if series contains values other than 0 and 1
    """
    unique_values = series.dropna().unique()
    return (
        len(unique_values) > 2 or 
        (len(unique_values) == 2 and not all(v in [0, 1] for v in unique_values))
    )


def index_relative_time(df: pd.DataFrame) -> pd.DataFrame:
    """
    Helper function to calculate relative time to treatment.

    Never-treated units receive ``np.nan`` so they are not counted as pre-periods.
    """
    if not all(col in df.columns for col in ['t', 'treat', 'id_unit']):
        raise ValueError("DataFrame must contain 't', 'treat', and 'id_unit' columns")

    treatment_starts = df.loc[df['treat'] == 1].groupby('id_unit')['t'].min()
    df = df.copy()
    starts = df['id_unit'].map(treatment_starts)
    df['relative_time'] = np.where(starts.notna(), df['t'] - starts, np.nan)
    return df


# Time-related functions (moved from TimeConditions class)

def has_minimum_periods(df: pd.DataFrame, min_periods: int = 3) -> bool:
    """
    Check if dataset has at least the specified number of time periods.
    
    Args:
        df: DataFrame with 't' column
        min_periods: Minimum number of periods required
        
    Returns:
        bool: True if dataset has at least min_periods time periods
    """
    if 't' not in df.columns:
        return False  # Single period case
    return df['t'].nunique() >= min_periods


def has_multiple_periods(df: pd.DataFrame) -> bool:
    """
    Check if dataset has multiple time periods.
    
    Args:
        df: DataFrame with 't' column
        
    Returns:
        bool: True if dataset has multiple time periods
    """
    if 't' not in df.columns:
        return False  # Single period case
    return df['t'].nunique() > 1


def has_single_period(df: pd.DataFrame) -> bool:
    """
    Check if dataset has only a single time period.
    
    Args:
        df: DataFrame with 't' column
        
    Returns:
        bool: True if dataset has only a single time period
    """
    if 't' not in df.columns:
        return True  # No time column means single period
    return df['t'].nunique() <= 1


def has_staggered_treatment(df: pd.DataFrame) -> bool:
    """
    Check if treatment timing is staggered across units.

    Args:
        df: DataFrame with 'treat', 'id_unit', and 't' columns

    Returns:
        bool: True if treatment is staggered across units
    """
    required_cols = {'treat', 'id_unit', 't'}
    if not required_cols.issubset(df.columns):
        return False

    # Get treatment start time for each unit, if any
    treatment_starts = (
        df[df['treat'] == 1]
        .groupby('id_unit')['t']
        .min()
    )
    # More than one unique treatment start → staggered
    return treatment_starts.nunique(dropna=True) > 1


def has_minimum_pre_periods(df: pd.DataFrame, min_periods: int = 3) -> bool:
    """
    Check if there are enough pre-treatment periods.
    
    Args:
        df: DataFrame with 't', 'treat', and 'id_unit' columns
        min_periods: Minimum number of pre-treatment periods required
        
    Returns:
        bool: True if dataset has at least min_periods pre-treatment periods
    """
    if not all(col in df.columns for col in ['t', 'treat', 'id_unit']):
        return False
    df = index_relative_time(df)
    return df[df['relative_time'] < 0]['relative_time'].nunique() >= min_periods


def has_minimum_post_periods(df: pd.DataFrame, min_periods: int = 2) -> bool:
    """
    Check if there are enough post-treatment periods.
    
    Args:
        df: DataFrame with 't', 'treat', and 'id_unit' columns
        min_periods: Minimum number of post-treatment periods required
        
    Returns:
        bool: True if dataset has at least min_periods post-treatment periods
    """
    if not all(col in df.columns for col in ['t', 'treat', 'id_unit']):
        return False
    df = index_relative_time(df)
    return df[df['relative_time'] >= 0]['relative_time'].nunique() >= min_periods


# Treatment-related functions (moved from TreatmentConditions class)

def has_multiple_treated_units(df: pd.DataFrame) -> bool:
    """
    Check if dataset has multiple treated units.
    
    Args:
        df: DataFrame with 'treat' and 'id_unit' columns
        
    Returns:
        bool: True if dataset has multiple treated units
    """
    return len(df[df['treat']==1]['id_unit'].unique()) > 1

def has_single_treated_unit(df: pd.DataFrame) -> bool:
    """
    Check if dataset has exactly one treated unit.
    
    Args:
        df: DataFrame with 'treat' and 'id_unit' columns
        
    Returns:
        bool: True if dataset has exactly one treated unit
    """
    return len(df[df['treat']==1]['id_unit'].unique()) == 1

def has_never_treated_units(df: pd.DataFrame) -> bool:
    """
    Check if dataset has never treated units.
    
    Args:
        df: DataFrame with 'treat' and 'id_unit' columns
        
    Returns:
        bool: True if dataset has units that are never treated
    """
    all_units = df['id_unit'].unique()
    ever_treated_units = df[df['treat'] == 1]['id_unit'].unique()
    return len(set(all_units) - set(ever_treated_units)) > 0

def has_sufficient_never_treated_units(
    df: pd.DataFrame,
    min_percentage: float = 0.1,
    min_count: Optional[int] = None,
    *,
    n_controls: int = 0,
    unit_col: str = "id_unit",
    treat_col: str = "treat",
    time_col: str = "t",
) -> bool:
    """
    Check if dataset has sufficient never-treated units for Callaway & Sant'Anna estimation.

    A dataset should have a sufficient number of never-treated units to serve as a proper
    control group for the Callaway & Sant'Anna estimator. By default, ``min_count`` uses
    :func:`min_never_treated_units(n_controls)` (``n_controls + 6``) and checks effective
    never-treated units (``never_treated_rows / n_periods`` when ``time_col`` is present)
    alongside unique never-treated units and ``min_percentage``.

    Args:
        df: DataFrame with treatment and unit columns
        min_percentage: Minimum percentage of units that should be never-treated (default: 0.1 or 10%)
        min_count: Optional explicit minimum number of effective never-treated units required
            (defaults to ``min_never_treated_units(n_controls)``)
        n_controls: Number of adjustment covariates in the C&S specification (default: 0)
        unit_col: Unit identifier column name (default: ``'id_unit'``)
        treat_col: Treatment indicator column name (default: ``'treat'``)
        time_col: Time period column name (default: ``'t'``)

    Returns:
        bool: True if dataset has sufficient never-treated units
    """
    if not {treat_col, unit_col}.issubset(df.columns):
        return False

    all_units = df[unit_col].unique()
    total_units = len(all_units)
    if total_units == 0:
        return False

    ever_treated_units = df.loc[df[treat_col] == 1, unit_col].unique()
    never_treated_units = set(all_units) - set(ever_treated_units)

    never_treated_count = len(never_treated_units)
    never_treated_percentage = never_treated_count / total_units

    if time_col in df.columns:
        n_periods = int(df[time_col].nunique())
        if n_periods > 0:
            never_treated_rows = int(df[unit_col].isin(never_treated_units).sum())
            effective_never_treated = never_treated_rows / n_periods
        else:
            effective_never_treated = float(never_treated_count)
    else:
        effective_never_treated = float(never_treated_count)

    required_count = (
        min_never_treated_units(n_controls) if min_count is None else int(min_count)
    )
    return (
        effective_never_treated >= required_count
        and never_treated_count >= required_count
        and never_treated_percentage >= min_percentage
    )

def has_covariate_imbalance(df: pd.DataFrame, threshold: float = 0.5, imbalance_threshold: float = 0.25) -> bool:
    """
    Check if there is covariate imbalance between treatment and control groups.
    
    Args:
        df: DataFrame with 'treat' column and covariates
        threshold: Treatment threshold for continuous treatment
        imbalance_threshold: Standardized difference threshold above which covariates are considered imbalanced
        
    Returns:
        bool: True if covariates are imbalanced
    """
    if 'treat' not in df.columns:
        raise ValueError("DataFrame must contain 'treat' column")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    covariates = [col for col in numeric_cols if col not in ['treat', 'y', 't', 'id_unit']]

    if not covariates:
        return False

    # Define treatment groups based on continuous or binary treatment
    if is_continuous(df['treat']):
        treated_mask = df['treat'] > threshold
    else:
        treated_mask = df['treat'] == 1

    for col in covariates:
        treated_vals = df.loc[treated_mask, col].dropna()
        control_vals = df.loc[~treated_mask, col].dropna()
        if len(treated_vals) == 0 or len(control_vals) == 0:
            continue
        treated_mean = treated_vals.mean()
        control_mean = control_vals.mean()
        treated_var = treated_vals.var()
        control_var = control_vals.var()
        pooled_sd = np.sqrt((treated_var + control_var) / 2)
        if not np.isfinite(pooled_sd) or pooled_sd == 0:
            if treated_mean != control_mean:
                return True
            continue
        std_diff = abs(treated_mean - control_mean) / pooled_sd
        if std_diff > imbalance_threshold:
            return True

    return False


def has_binary_treatment_and_outcome(df: pd.DataFrame) -> bool:
    """Enhanced check with safety validations."""
    # Check for required columns
    if 'y' not in df.columns or 'treat' not in df.columns:
        return False

    # Ensure no time column (cross-sectional only)
    if 't' in df.columns:
        return False

    # Verify strict 0/1 binary encoding
    y_vals = set(df['y'].dropna().unique())
    t_vals = set(df['treat'].dropna().unique())
    return y_vals == {0, 1} and t_vals == {0, 1}


