import numpy as np
import pandas as pd


def generate_mock_data(
    n_units: int = 100,
    n_periods: int = 1,
    n_treated: int = 50,
    n_pre_periods: int = 0,
    n_post_periods: int = 0,
    treatment_effect: float = 2.0,
    noise_to_signal_ratio: float = 0.1,
    covariate_imbalance: float = 0.0,
    add_confounders: bool = False,
    add_colliders: bool = False,
    add_omitted_variable: bool = False,
    staggered_treatment: bool = False,
    random_seed: int = 42,
    omitted_variable_effect: float = 0.0,
) -> pd.DataFrame:
    """Generate a synthetic dataset for testing causal inference pipelines."""
    rng = np.random.default_rng(random_seed)

    if n_periods > 1:
        if n_pre_periods == 0 and n_post_periods == 0:
            n_pre_periods = n_periods // 2
            n_post_periods = n_periods - n_pre_periods
        elif n_pre_periods == 0:
            n_pre_periods = n_periods - n_post_periods
        elif n_post_periods == 0:
            n_post_periods = n_periods - n_pre_periods
        if n_pre_periods + n_post_periods != n_periods:
            raise ValueError("For panel data, n_pre_periods + n_post_periods must equal n_periods")

    if n_treated > n_units:
        raise ValueError("Number of treated units cannot exceed total units")

    if staggered_treatment and n_periods > 1:
        if n_pre_periods == 0:
            n_pre_periods = max(1, n_periods // 3)
            n_post_periods = n_periods - n_pre_periods

        available_treatment_times = list(range(n_pre_periods, n_periods))
        if len(available_treatment_times) < 2:
            treatment_starts = np.full(n_treated, n_pre_periods)
        else:
            cohort_size = max(1, n_treated // len(available_treatment_times))
            starts = []
            for idx, start_time in enumerate(available_treatment_times):
                start_idx = idx * cohort_size
                end_idx = min((idx + 1) * cohort_size, n_treated)
                starts.extend([start_time] * (end_idx - start_idx))
            while len(starts) < n_treated:
                starts.append(available_treatment_times[-1])
            treatment_starts = np.array(starts[:n_treated])
            rng.shuffle(treatment_starts)
    else:
        treatment_starts = np.full(n_treated, n_pre_periods if n_periods > 1 else 0)

    rows = []
    periods_to_generate = n_periods if n_periods > 1 else 1

    for i in range(n_units):
        is_treated = i < n_treated
        x1_base = float(rng.normal(0, 1))
        x2_base = float(rng.normal(0, 1))

        if covariate_imbalance > 0 and is_treated:
            x1_base += covariate_imbalance * 2
            x2_base -= covariate_imbalance * 1.5

        if add_confounders:
            confounder_base = float(rng.normal(0, 1))
            if not staggered_treatment:
                is_treated = bool(rng.binomial(1, 1 / (1 + np.exp(-confounder_base))))
        else:
            confounder_base = 0.0

        omitted_variable_base = float(rng.normal(0, 1)) if add_omitted_variable else 0.0

        if is_treated:
            if staggered_treatment and n_periods > 1:
                treatment_start = int(treatment_starts[i] if i < len(treatment_starts) else treatment_starts[0])
            else:
                treatment_start = n_pre_periods if n_periods > 1 else 0
        else:
            treatment_start = float("inf")

        unit_signals = []
        for t in range(periods_to_generate):
            treat = 1 if (is_treated and t >= treatment_start) else 0
            signal = (
                1.0
                + x1_base
                + x2_base
                + treatment_effect * treat
                + omitted_variable_effect * omitted_variable_base
                + confounder_base
            )
            unit_signals.append(signal)

        signal_std = float(np.std(unit_signals)) if len(unit_signals) > 1 else abs(unit_signals[0])
        noise_std = signal_std * noise_to_signal_ratio

        for t, signal in enumerate(unit_signals):
            treat = 1 if (is_treated and t >= treatment_start) else 0
            relative_time = t - treatment_start if is_treated else -999
            post = 1 if t >= treatment_start else 0

            period_rng = np.random.default_rng(random_seed + i * 100 + t * 10)
            noise = float(period_rng.normal(0, noise_std))
            y = signal + noise
            collider = (0.5 * treat + 0.5 * y + float(period_rng.normal(0, 0.5))) if add_colliders else 0.0

            rows.append(
                {
                    "id_unit": i,
                    "t": t,
                    "treat": treat,
                    "y": y,
                    "x1": x1_base,
                    "x2": x2_base,
                    "confounder": confounder_base,
                    "collider": collider,
                    "post": post,
                    "relative_time": relative_time,
                }
            )

    df = pd.DataFrame(rows)
    if not add_confounders:
        df = df.drop(columns=["confounder"])
    if not add_colliders:
        df = df.drop(columns=["collider"])
    return df
