from typing import Any, Optional
import io
from linearmodels.shared.base import _SummaryStr
from sklearn.base import BaseEstimator
from statsmodels.base.model import Results
from statsmodels.base.wrapper import ResultsWrapper

from pyautocausal.core.results import EstimationResult, InferenceStatus
from pyautocausal.persistence.output_config import OutputConfig
from pyautocausal.persistence.parameter_mapper import make_transformable
from pyautocausal.pipelines.library.specifications import BaseSpec


@make_transformable
def format_estimation_summary(result: EstimationResult) -> str:
    """Capability-driven text summary for any ``EstimationResult``.

    Works uniformly for built-in and custom third-party estimators without
    inspecting private backend model classes.
    """
    if not isinstance(result, EstimationResult):
        raise TypeError("format_estimation_summary expects an EstimationResult")

    lines = [
        "=" * 60,
        f"ESTIMATION RESULT: {result.method}",
        "=" * 60,
        f"Design: {result.spec.design}",
        f"Outcome: {result.spec.schema.outcome} | Treatment: {', '.join(result.spec.schema.treatment_cols)}",
        f"Sample size: {len(result.spec.data)}",
    ]
    if result.capabilities:
        lines.append(f"Capabilities: {', '.join(sorted(result.capabilities))}")
    lines.append("")

    if result.primary_effect is not None:
        eff = result.primary_effect
        lines.append("PRIMARY EFFECT:")
        lines.append("-" * 30)
        lines.append(f"Estimand:  {eff.estimand}")
        lines.append(f"Estimate:  {eff.estimate:.4f}")
        if eff.inference_status != InferenceStatus.UNAVAILABLE and eff.se is not None:
            lines.append(f"Std Error: {eff.se:.4f}")
            if eff.ci_low is not None and eff.ci_high is not None:
                pct = int(round(eff.ci_level * 100))
                lines.append(f"{pct}% CI:    [{eff.ci_low:.4f}, {eff.ci_high:.4f}]")
            if eff.p_value is not None:
                lines.append(f"P-value:   {eff.p_value:.4f}")
            if eff.inference_method:
                lines.append(f"Inference: {eff.inference_method} ({eff.inference_status.value})")
        else:
            lines.append("Std Error: unavailable")
            lines.append("CI:        unavailable")
            reason = eff.notes or "Uncertainty estimation is unavailable for this estimator."
            lines.append(f"Inference unavailable: {reason}")
        lines.append("")

    if result.effects:
        lines.append("ADDITIONAL EFFECTS:")
        lines.append("-" * 30)
        df_eff = result.effects_frame(include_primary=False)
        lines.append(df_eff.to_string(index=False))
        lines.append("")

    if result.cate is not None and result.has_capability("cate"):
        lines.append("CONDITIONAL TREATMENT EFFECTS (CATE):")
        lines.append("-" * 30)
        lines.append(f"Count: {len(result.cate)}")
        lines.append(f"Mean:  {float(result.cate.mean()):.4f}")
        lines.append(f"Std:   {float(result.cate.std()):.4f}")
        lines.append(f"Min:   {float(result.cate.min()):.4f}")
        lines.append(f"Max:   {float(result.cate.max()):.4f}")
        lines.append("")

    if result.diagnostics:
        lines.append("DIAGNOSTICS:")
        lines.append("-" * 30)
        for key, value in result.diagnostics.items():
            lines.append(f"{key}: {value}")
        lines.append("")

    lines.append("=" * 60)
    return "\n".join(lines)


@make_transformable
def write_linear_models_to_summary(res: BaseSpec) -> str:
    """Write linear models summary to text."""
    # Handle the case where res is a BaseSpec object with a model attribute
    if hasattr(res, 'model'):
        result = res.model
    else:
        raise ValueError("res must be a BaseSpec object with a model attribute")
    if not isinstance(result, _SummaryStr):
        raise ValueError("res must be a BaseSpec object with a model attribute that is a (linearmodels) _SummaryStr object")
    
    # Create summary
    try:
        buffer = io.StringIO()
        buffer.write(str(result))
        return buffer.getvalue()
    except Exception as e:
        return f"Error creating summary: {str(e)}"
    

@make_transformable
def write_statsmodels_to_summary(res: BaseSpec) -> str:
    """Write statsmodels summary to text."""
    # Handle the case where res is a BaseSpec object with a model attribute
    if hasattr(res, 'model'):
        result = res.model
    else:
        raise ValueError("res must be a BaseSpec object with a model attribute")
    if not isinstance(result, Results) and not isinstance(result, ResultsWrapper):
        raise ValueError("res must be a BaseSpec object with a model attribute that is a (statsmodels) Results or ResultsWrapper object")
    
    # Create summary
    try:
        buffer = io.StringIO()
        buffer.write(str(result.summary()))
        return buffer.getvalue()
    except Exception as e:
        return f"Error creating summary: {str(e)}"


@make_transformable
def write_sklearn_summary(res: BaseEstimator) -> str:
    """Write sklearn model summary to text."""
    output = []
    output.append(f"Model Type: {type(res).__name__}")
    output.append("\nModel Parameters:")
    output.append(str(res.get_params()))

    return "\n".join(output)


@make_transformable
def write_statsmodels_summary_notebook(output: Any) -> None:
    """Display statsmodels summary in a notebook."""
    print(output)


def display_cs_results_notebook(output: Any) -> None:
    """Display Callaway & Sant'Anna results in a notebook."""
    print(output)


@make_transformable
def write_hainmueller_summary(spec, output_config: Optional[OutputConfig] = None) -> str:
    """
    Write a text summary of Hainmueller Synthetic Control results.
    
    Args:
        spec: A specification object with fitted Hainmueller model
        output_config: Optional output configuration for saving
        
    Returns:
        String containing the formatted summary
    """
    
    
    model = spec.hainmueller_model
    
    # Check if we have a SyntheticControlMethods Synth object
    if not hasattr(model, 'original_data'):
        raise ValueError("Hainmueller model must be a SyntheticControlMethods Synth object")
    
    # Use SyntheticControlMethods results
    summary_lines = []
    summary_lines.append("=" * 60)
    summary_lines.append("HAINMUELLER SYNTHETIC CONTROL RESULTS")
    summary_lines.append("=" * 60)
    summary_lines.append("")
    
    # Display weight DataFrame
    summary_lines.append("DONOR UNIT WEIGHTS:")
    summary_lines.append("-" * 20)
    weight_df_str = str(model.original_data.weight_df)
    summary_lines.append(weight_df_str)
    summary_lines.append("")
    
    # Display comparison DataFrame
    summary_lines.append("COMPARISON RESULTS:")
    summary_lines.append("-" * 20)
    comparison_df_str = str(model.original_data.comparison_df)
    summary_lines.append(comparison_df_str)
    summary_lines.append("")
    
    # Display penalty parameter if available
    summary_lines.append(f"Penalty parameter: {model.original_data.pen}")
    summary_lines.append("")
    
    # Display RMSPE results if placebo test was run
    summary_lines.append("PLACEBO TEST RESULTS (RMSPE):")
    summary_lines.append("-" * 30)
    rmspe_df_str = str(model.original_data.rmspe_df)
    summary_lines.append(rmspe_df_str)
    summary_lines.append("")

    summary_lines.append("=" * 60)

    # Join all lines
    summary_text = "\n".join(summary_lines)

    return summary_text


@make_transformable 
def write_balance_summary_table(spec) -> str:
    """
    Write a text summary of balance test results.
    
    Args:
        spec: A specification object with balance_stats attribute
        
    Returns:
        String containing the formatted balance test summary
    """
    if not hasattr(spec, 'balance_stats'):
        raise ValueError("No balance statistics found. Run balance tests first.")
    
    balance_df = spec.balance_stats
    if balance_df.empty:
        reason = getattr(spec, 'balance_diagnostics', {}).get(
            'reason', 'No control covariates are available for balance assessment.')
        return f"BALANCE TEST RESULTS\nCovariate balance unavailable. {reason}"
    
    # Create formatted summary
    summary_lines = []
    summary_lines.append("=" * 80)
    summary_lines.append("BALANCE TEST RESULTS")
    summary_lines.append("=" * 80)
    summary_lines.append("")
    
    # Column headers
    summary_lines.append(f"{'Variable':<15} {'Treated':<10} {'Control':<10} {'Difference':<12} {'Std. Err.':<10} {'t-stat':<8} {'p-value':<8}")
    summary_lines.append("-" * 80)
    
    # Add rows for each covariate
    for _, row in balance_df.iterrows():
        summary_lines.append(
            f"{row['covariate']:<15} "
            f"{row['treated_mean']:<10.3f} "
            f"{row['control_mean']:<10.3f} "
            f"{row['diff']:<12.3f} "
            f"{row['se_diff']:<10.3f} "
            f"{row['t_stat']:<8.3f} "
            f"{row['p_value']:<8.3f}"
        )
    
    summary_lines.append("")
    summary_lines.append("Notes:")
    summary_lines.append("- Difference = Treated Mean - Control Mean")
    summary_lines.append("- Tests use Welch's t-test (unequal variances)")
    summary_lines.append("=" * 80)
    
    # Join all lines
    return "\n".join(summary_lines)


@make_transformable
def write_uplift_summary(spec) -> str:
    """
    Write a text summary of uplift modeling results.
    
    Args:
        spec: An UpliftSpec object with fitted model and evaluation metrics
        
    Returns:
        String containing the formatted uplift summary
    """
    
    # Create formatted summary
    summary_lines = []
    summary_lines.append("=" * 60)
    summary_lines.append("UPLIFT MODELING RESULTS")
    summary_lines.append("=" * 60)
    summary_lines.append("")
    
    # Method information
    method_label = getattr(spec, 'model_type', None) or getattr(spec, 'method_name', None)
    if method_label:
        summary_lines.append(f"Method: {method_label}")
    if hasattr(spec, 'model') and spec.model is not None:
        if isinstance(spec.model, dict):
            summary_lines.append(f"Sub-models: {', '.join(sorted(spec.model.keys()))}")
        else:
            summary_lines.append(f"Model Type: {type(spec.model).__name__}")
    summary_lines.append("")
    
    # ATE estimates
    if getattr(spec, 'ate_estimate', None) is not None:
        summary_lines.append(f"Average Treatment Effect (ATE): {spec.ate_estimate:.4f}")
    
    if getattr(spec, 'ate_ci', None) is not None:
        summary_lines.append(f"95% Confidence Interval: [{spec.ate_ci[0]:.4f}, {spec.ate_ci[1]:.4f}]")
    
    summary_lines.append("")
    
    # Evaluation metrics
    if hasattr(spec, 'evaluation_metrics') and spec.evaluation_metrics:
        summary_lines.append("EVALUATION METRICS:")
        summary_lines.append("-" * 20)
        for metric, value in spec.evaluation_metrics.items():
            summary_lines.append(f"{metric}: {value:.4f}")
        summary_lines.append("")
    
    if getattr(spec, 'experimental', False):
        summary_lines.append("Experimental estimator: validate design and inference assumptions before use.")
    if getattr(spec, 'inference', None):
        summary_lines.append(f"Inference: {spec.inference}")
    if getattr(spec, 'ate_ci', None) is None:
        summary_lines.append("Confidence interval: unavailable (no validated interval for this estimator).")

    # CATE statistics
    if getattr(spec, 'cate_estimates', None) is not None:
        estimates = spec.cate_estimates
        if isinstance(estimates, dict):
            estimates = next(iter(estimates.values()))
        summary_lines.append("CONDITIONAL TREATMENT EFFECT ESTIMATES (CATE):")
        summary_lines.append("-" * 40)
        summary_lines.append(f"Mean CATE: {estimates.mean():.4f}")
        summary_lines.append(f"Std Dev CATE: {estimates.std():.4f}")
        summary_lines.append(f"Min CATE: {estimates.min():.4f}")
        summary_lines.append(f"Max CATE: {estimates.max():.4f}")
        summary_lines.append("")
    
    if getattr(spec, 'cate_estimates', None) is None:
        summary_lines.append("Conditional treatment effects: unavailable; this method estimates an average effect only.")
    summary_lines.append("=" * 60)

    # Join all lines
    return "\n".join(summary_lines)