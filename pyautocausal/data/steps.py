"""Composable, schema-aware data validation and preparation steps."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import Any, Mapping, Optional, Protocol, Sequence, runtime_checkable

import numpy as np
import pandas as pd

from pyautocausal.core.schema import DatasetSchema, TreatmentKind

from .errors import DataValidationError, ValidationIssue, ValidationReport, ValidationSeverity


@runtime_checkable
class DataStep(Protocol):
    """Protocol for an extensible step in ``DataPrepPipeline``."""

    name: str

    def apply(
        self,
        df: pd.DataFrame,
        schema: DatasetSchema,
    ) -> tuple[pd.DataFrame, dict[str, Any]]: ...


def _fail(step: str, message: str, *, columns: Sequence[str] = (), **details: Any) -> None:
    issue = ValidationIssue(
        step=step,
        message=message,
        severity=ValidationSeverity.ERROR,
        columns=tuple(columns),
        details=details,
    )
    report = ValidationReport(rows_before=0, rows_after=0, issues=[issue])
    raise DataValidationError(message, report=report)


@dataclass(frozen=True)
class RequireColumnsStep:
    """Verify that required columns exist in the DataFrame."""

    columns: Optional[tuple[str, ...]] = None
    name: str = "require_columns"

    def apply(
        self,
        df: pd.DataFrame,
        schema: DatasetSchema,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        if not isinstance(df, pd.DataFrame):
            _fail(self.name, "Input must be a pandas DataFrame")
        if not df.columns.is_unique:
            _fail(self.name, "DataFrame column names must be unique")
        required = self.columns if self.columns is not None else schema.required_columns
        missing = [col for col in required if col not in df.columns]
        if missing:
            _fail(
                self.name,
                f"Missing required columns: {missing}",
                columns=missing,
                available_columns=list(df.columns),
            )
        return df, {"checked_columns": list(required)}


@dataclass(frozen=True)
class MissingDataStep:
    """Enforce explicit missingness policy scoped to relevant columns.

    By default, ``scope="schema"`` checks only columns referenced by ``schema``
    (plus any explicit ``columns``) so unrelated columns in wide warehouse tables
    do not falsely trigger missingness rejections. Pass ``scope="all"`` to check
    every column in the DataFrame.
    """

    strategy: str = "drop_rows"
    max_missing_fraction: float = 0.1
    columns: Optional[tuple[str, ...]] = None
    scope: str = "schema"
    fill_value: Any = None
    name: str = "missing_data"

    def __post_init__(self) -> None:
        if self.strategy not in {"drop_rows", "reject", "fill"}:
            raise ValueError(f"Unknown missing data strategy: {self.strategy}")
        if self.strategy == "fill" and self.fill_value is None:
            raise ValueError("fill_value must be provided when strategy='fill'")
        if not 0 <= self.max_missing_fraction <= 1:
            raise ValueError("max_missing_fraction must be between 0 and 1")
        if self.scope not in {"schema", "all"}:
            raise ValueError("scope must be 'schema' or 'all'")

    def apply(
        self,
        df: pd.DataFrame,
        schema: DatasetSchema,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        if self.columns is not None:
            target_cols = [col for col in self.columns if col in df.columns]
        elif self.scope == "schema":
            schema_cols = list(schema.required_columns)
            if schema.controls is None:
                schema_cols.extend(
                    c for c in schema.infer_controls(df) if c not in schema_cols
                )
            target_cols = [col for col in schema_cols if col in df.columns]
        else:
            target_cols = list(df.columns)

        if df.empty or not target_cols:
            return df, {"strategy": self.strategy, "checked_columns": target_cols, "rows_dropped": 0}

        threshold = 0.0 if self.strategy == "reject" else self.max_missing_fraction
        missing_stats: dict[str, float] = {}
        exceeded: dict[str, float] = {}
        for col in target_cols:
            frac = float(df[col].isna().mean())
            if frac > 0:
                missing_stats[col] = frac
                if frac > threshold:
                    exceeded[col] = frac

        if exceeded:
            cols = list(exceeded)
            details_str = ", ".join(f"{c} ({v:.1%})" for c, v in exceeded.items())
            _fail(
                self.name,
                f"Missing data exceeding threshold ({threshold:.1%}) in columns: {details_str}",
                columns=cols,
                missing_fractions=exceeded,
                threshold=threshold,
            )

        rows_before = len(df)
        if not missing_stats:
            return df, {"strategy": self.strategy, "checked_columns": target_cols, "rows_dropped": 0}

        if self.strategy == "drop_rows":
            cleaned = df.dropna(subset=target_cols)
            return cleaned, {
                "strategy": self.strategy,
                "checked_columns": target_cols,
                "rows_dropped": rows_before - len(cleaned),
                "missing_fractions": missing_stats,
            }

        if self.strategy == "fill":
            cleaned = df.copy()
            for col in missing_stats:
                cleaned[col] = cleaned[col].fillna(self.fill_value)
            return cleaned, {
                "strategy": self.strategy,
                "checked_columns": target_cols,
                "rows_dropped": 0,
                "filled_columns": list(missing_stats),
            }

        return df, {"strategy": self.strategy, "checked_columns": target_cols, "rows_dropped": 0}


@dataclass(frozen=True)
class CastTypesStep:
    """Safely cast specified columns without silent corruption."""

    expected_types: Mapping[str, Any]
    name: str = "cast_types"

    def __post_init__(self) -> None:
        object.__setattr__(self, "expected_types", MappingProxyType(dict(self.expected_types)))

    def apply(
        self,
        df: pd.DataFrame,
        schema: DatasetSchema,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        cleaned = df.copy()
        converted: dict[str, str] = {}
        for col, target_type in self.expected_types.items():
            if col not in cleaned.columns:
                continue
            series = cleaned[col]
            if target_type in (int, "int", "int64"):
                if pd.api.types.is_bool_dtype(series):
                    cleaned[col] = series.astype("int64")
                else:
                    numeric = pd.to_numeric(series, errors="coerce")
                    if numeric.isna().sum() > series.isna().sum():
                        _fail(self.name, f"Column '{col}' cannot be safely cast to int", columns=[col])
                    non_null = numeric.dropna()
                    if not np.isfinite(non_null.to_numpy(dtype=float)).all():
                        _fail(self.name, f"Column '{col}' contains non-finite values", columns=[col])
                    if not np.all(np.floor(non_null) == non_null):
                        _fail(self.name, f"Column '{col}' contains non-integer values", columns=[col])
                    cleaned[col] = numeric.astype("Int64" if numeric.isna().any() else "int64")
                converted[col] = str(cleaned[col].dtype)
            elif target_type in (float, "float", "float64"):
                numeric = pd.to_numeric(series, errors="coerce")
                if numeric.isna().sum() > series.isna().sum():
                    _fail(self.name, f"Column '{col}' cannot be safely cast to float", columns=[col])
                non_null = numeric.dropna()
                if not np.isfinite(non_null.to_numpy(dtype=float)).all():
                    _fail(self.name, f"Column '{col}' contains non-finite values", columns=[col])
                cleaned[col] = numeric.astype("float64")
                converted[col] = "float64"
            else:
                try:
                    cleaned[col] = series.astype(target_type)
                except (TypeError, ValueError) as exc:
                    _fail(self.name, f"Failed to cast column '{col}' to {target_type}: {exc}", columns=[col])
                converted[col] = str(cleaned[col].dtype)
        return cleaned, {"converted": converted}


@dataclass(frozen=True)
class TreatmentCheckStep:
    """Validate treatment encoding according to ``schema.treatment_kind``."""

    allow_missing: bool = False
    name: str = "treatment_check"

    def apply(
        self,
        df: pd.DataFrame,
        schema: DatasetSchema,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        summary: dict[str, Any] = {"kind": schema.treatment_kind.value, "columns": {}}
        for col in schema.treatment_cols:
            if col not in df.columns:
                _fail(self.name, f"Treatment column '{col}' not found", columns=[col])
            series = df[col]
            missing_count = int(series.isna().sum())
            if missing_count > 0 and not self.allow_missing:
                _fail(
                    self.name,
                    f"Treatment column '{col}' has {missing_count} missing values",
                    columns=[col],
                )
            non_null = series.dropna()
            if schema.treatment_kind == TreatmentKind.BINARY:
                unique_vals = set(non_null.unique())
                if schema.treatment_value is None:
                    invalid = unique_vals - {0, 1, False, True}
                    if invalid:
                        _fail(
                            self.name,
                            f"Treatment column '{col}' contains invalid binary values: {invalid}",
                            columns=[col],
                            invalid_values=list(invalid),
                        )
                elif len(unique_vals) > 2:
                    _fail(
                        self.name,
                        f"Binary treatment '{col}' has more than 2 distinct values: {unique_vals}",
                        columns=[col],
                    )
            elif schema.treatment_kind == TreatmentKind.CONTINUOUS:
                numeric = pd.to_numeric(non_null, errors="coerce")
                if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
                    _fail(
                        self.name,
                        f"Continuous treatment '{col}' must be finite and numeric",
                        columns=[col],
                    )
                if len(numeric) > 0 and numeric.nunique() < 2:
                    _fail(
                        self.name,
                        f"Continuous treatment '{col}' must have at least two distinct values",
                        columns=[col],
                    )
            elif schema.treatment_kind == TreatmentKind.MULTI_ARM:
                if len(non_null) > 0 and non_null.nunique() < 2:
                    _fail(
                        self.name,
                        f"Multi-arm treatment '{col}' must contain at least two distinct arms",
                        columns=[col],
                    )
            summary["columns"][col] = {
                "unique_count": int(non_null.nunique()),
                "missing_count": missing_count,
            }
        return df, summary


def _source_time_value(value: Any) -> Any:
    if isinstance(value, str):
        return value
    if isinstance(value, pd.Timestamp) or hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).isoformat()
    return value.item() if hasattr(value, "item") else value


def _check_mixed_time_types(time_values: Sequence[Any], time_col: str) -> None:
    families: set[str] = set()
    for val in time_values:
        if pd.isna(val):
            continue
        if isinstance(val, Real) and not isinstance(val, (bool, np.bool_)):
            families.add("numeric")
        elif isinstance(val, str):
            families.add("string")
        elif isinstance(val, np.datetime64) or hasattr(val, "strftime"):
            families.add("datetime")
        else:
            families.add("other")
    if len(families) > 1:
        _fail(
            "standardize_time",
            f"Time column '{time_col}' contains mixed data types: {sorted(families)}",
            columns=[time_col],
        )


def _is_treated_mask(series: pd.Series, schema: DatasetSchema) -> pd.Series:
    """Return a boolean mask identifying treated observations honoring ``schema.treatment_value``."""
    if schema.treatment_value is not None:
        return series == schema.treatment_value
    return series == 1


def _try_parse_numeric_str(val: str) -> Optional[int | float]:
    try:
        return int(val)
    except ValueError:
        try:
            num = float(val)
            return num if np.isfinite(num) else None
        except ValueError:
            return None


def _parse_time_values(time_values: Sequence[Any], time_col: str) -> list[Any]:
    non_null = [val for val in time_values if not pd.isna(val)]
    if non_null and all(isinstance(val, str) for val in non_null):
        numeric_vals = [_try_parse_numeric_str(val) for val in non_null]
        if all(num is not None for num in numeric_vals):
            return [num for num in numeric_vals if num is not None]

    parsed: list[Any] = []
    for val in non_null:
        if isinstance(val, Real) and not isinstance(val, (bool, np.bool_)):
            if not np.isfinite(val):
                _fail("standardize_time", f"Time period must be finite: {val}", columns=[time_col])
            parsed.append(val)
            continue
        if isinstance(val, (str, np.datetime64)) or hasattr(val, "strftime"):
            try:
                ts = pd.Timestamp(val)
                if not pd.isna(ts):
                    parsed.append(ts)
                    continue
            except (ValueError, TypeError):
                pass
        _fail(
            "standardize_time",
            f"Unable to parse time period value '{val}' in column '{time_col}'",
            columns=[time_col],
        )
    if parsed:
        has_ts = any(isinstance(v, pd.Timestamp) for v in parsed)
        has_num = any(isinstance(v, Real) for v in parsed)
        if has_ts and has_num:
            _fail(
                "standardize_time",
                f"Time column '{time_col}' mixes numeric and timestamp strings",
                columns=[time_col],
            )
    return parsed


@dataclass(frozen=True)
class StandardizeTimeStep:
    """Map chronological time periods to consecutive 1-based integers with reversible metadata."""

    require_treated_reference: bool = True
    name: str = "standardize_time"

    def apply(
        self,
        df: pd.DataFrame,
        schema: DatasetSchema,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        if schema.time is None:
            return df, {"skipped": True, "reason": "no time column in schema"}
        time_col = schema.time
        treat_col = schema.primary_treatment
        if time_col not in df.columns:
            _fail(self.name, f"Time column '{time_col}' not found", columns=[time_col])

        unique_times = df[time_col].dropna().unique()
        if len(unique_times) == 0:
            _fail(self.name, f"Time column '{time_col}' has no non-missing values", columns=[time_col])

        _check_mixed_time_types(unique_times, time_col)
        parsed = _parse_time_values(unique_times, time_col)
        if len(set(parsed)) != len(parsed):
            _fail(
                self.name,
                "Distinct time labels describe the same period; normalize them explicitly before cleaning",
                columns=[time_col],
            )

        ranks = {val: rank for rank, val in enumerate(sorted(parsed), start=1)}
        value_mapping = {orig: ranks[p] for orig, p in zip(unique_times, parsed)}

        treatment_start_period: Optional[int] = None
        if self.require_treated_reference and schema.treatment_kind == TreatmentKind.BINARY:
            if treat_col not in df.columns:
                _fail(self.name, f"Treatment column '{treat_col}' not found", columns=[treat_col])
            treated_mask = _is_treated_mask(df[treat_col], schema)
            treated_times = df.loc[treated_mask, time_col].dropna().unique()
            if len(treated_times) == 0:
                expected_val = schema.treatment_value if schema.treatment_value is not None else 1
                _fail(
                    self.name,
                    f"No treatment data found (no rows where {treat_col}=={expected_val!r}) for time standardization",
                    columns=[treat_col, time_col],
                )
            treatment_start_period = min(value_mapping[val] for val in treated_times)

        cleaned = df.copy()
        mapped = cleaned[time_col].map(value_mapping)
        cleaned[time_col] = mapped.astype("Int64" if mapped.isna().any() else "int64")

        mapping_records = [
            {
                "original": _source_time_value(orig),
                "original_type": type(orig).__name__,
                "standardized": int(period),
            }
            for orig, period in value_mapping.items()
        ]
        cleaned.attrs["time_period_mapping"] = mapping_records

        return cleaned, {
            "time_column": time_col,
            "total_unique_periods": len(value_mapping),
            "standardized_range": [1, len(value_mapping)],
            "treatment_start_period": treatment_start_period,
            "value_mapping": mapping_records,
        }


@dataclass(frozen=True)
class CausalDesignStep:
    """Single canonical validation of cross-sectional or panel causal design support."""

    require_absorbing_treatment: bool = True
    name: str = "causal_design"

    def apply(
        self,
        df: pd.DataFrame,
        schema: DatasetSchema,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        if df.empty:
            _fail(self.name, "Cleaning left no observations for causal estimation")

        key_cols = [schema.outcome, *schema.treatment_cols]
        if schema.is_panel:
            assert schema.unit is not None and schema.time is not None
            key_cols.extend([schema.unit, schema.time])

        missing = [c for c in key_cols if c not in df.columns]
        if missing:
            _fail(self.name, f"Missing required analysis columns: {missing}", columns=missing)
        incomplete = [c for c in key_cols if df[c].isna().any()]
        if incomplete:
            _fail(
                self.name,
                f"Analysis columns contain missing values after cleaning: {incomplete}",
                columns=incomplete,
            )

        outcome = pd.to_numeric(df[schema.outcome], errors="coerce")
        if not np.isfinite(outcome.to_numpy(dtype=float)).all():
            _fail(self.name, "Outcome must contain finite numeric values after cleaning", columns=[schema.outcome])

        treat_col = schema.primary_treatment
        treatment = df[treat_col]
        if schema.treatment_kind == TreatmentKind.BINARY:
            if schema.treatment_value is None:
                if set(treatment.unique()) != {0, 1}:
                    _fail(
                        self.name,
                        "Causal estimation requires both treatment groups coded 0 and 1 after cleaning",
                        columns=[treat_col],
                        observed_values=treatment.unique().tolist(),
                    )
            elif treatment.nunique() < 2:
                _fail(
                    self.name,
                    "Causal estimation requires at least two treatment values after cleaning",
                    columns=[treat_col],
                )
        elif treatment.nunique() < 2:
            _fail(
                self.name,
                f"Treatment column '{treat_col}' must vary across observations",
                columns=[treat_col],
            )

        meta: dict[str, Any] = {
            "rows": len(df),
            "panel": schema.is_panel,
            "treatment_kind": schema.treatment_kind.value,
        }

        if not schema.is_panel:
            return df, meta

        assert schema.unit is not None and schema.time is not None
        unit, time = schema.unit, schema.time
        duplicates = df.duplicated([unit, time], keep=False)
        if duplicates.any():
            _fail(
                self.name,
                "Duplicate unit-time observations are ambiguous; resolve them explicitly before estimation",
                columns=[unit, time],
                rows=int(duplicates.sum()),
            )
        if df[unit].nunique() < 2 or df[time].nunique() < 2:
            _fail(
                self.name,
                "Panel causal estimation requires at least two units and two periods",
                columns=[unit, time],
            )

        meta["units"] = int(df[unit].nunique())
        meta["periods"] = int(df[time].nunique())
        meta["balanced"] = len(df) == meta["units"] * meta["periods"]

        if schema.treatment_kind != TreatmentKind.BINARY or not self.require_absorbing_treatment:
            return df, meta

        ordered = df.sort_values(time)
        adoption_times = []
        no_pre_period = []
        reversals = []
        treated_units = []
        for label, observations in ordered.groupby(unit, sort=False, observed=True):
            treated_seq = _is_treated_mask(observations[treat_col], schema)
            if (treated_seq.astype("int64").diff() < 0).any():
                reversals.append(label)
            treated_obs = observations.loc[treated_seq, time]
            if len(treated_obs):
                treated_units.append(label)
                adoption = treated_obs.min()
                adoption_times.append(adoption)
                if not ((~treated_seq) & (observations[time] < adoption)).any():
                    no_pre_period.append(label)

        if reversals:
            _fail(
                self.name,
                "Panel treatment reversals are unsupported by the automatic pipeline",
                columns=[unit, treat_col],
                units=reversals[:10],
            )
        if no_pre_period:
            _fail(
                self.name,
                "Treated units require observed pre-treatment periods after cleaning",
                columns=[unit, time, treat_col],
                units=no_pre_period[:10],
            )
        full_treated_mask = _is_treated_mask(treatment, schema)
        comparison_times = df.loc[~full_treated_mask, time]
        if adoption_times and not all((comparison_times == adoption).any() for adoption in set(adoption_times)):
            _fail(
                self.name,
                "No untreated comparison observations remain at one or more treatment adoption periods",
                columns=[time, treat_col],
            )

        meta["treated_units"] = len(treated_units)
        meta["never_treated_units"] = meta["units"] - len(treated_units)
        return df, meta


@dataclass(frozen=True)
class DropDuplicatesStep:
    """Drop exact duplicate rows."""

    subset: Optional[tuple[str, ...]] = None
    name: str = "drop_duplicates"

    def apply(
        self,
        df: pd.DataFrame,
        schema: DatasetSchema,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        rows_before = len(df)
        cleaned = df.drop_duplicates(subset=list(self.subset) if self.subset else None)
        return cleaned, {"rows_dropped": rows_before - len(cleaned)}


@dataclass(frozen=True)
class ConvertCategoricalsStep:
    """Convert low-cardinality string/object non-structural columns to categorical dtype."""

    max_cardinality_ratio: float = 0.2
    exclude_columns: tuple[str, ...] = ()
    name: str = "convert_categoricals"

    def apply(
        self,
        df: pd.DataFrame,
        schema: DatasetSchema,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        excluded = set(schema.structural_columns) | set(self.exclude_columns)
        cleaned = df.copy()
        converted: list[str] = []
        n_rows = len(cleaned)
        if n_rows == 0:
            return cleaned, {"converted_columns": converted}
        for col in cleaned.columns:
            if col in excluded:
                continue
            dtype = cleaned[col].dtype
            if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
                nunique = cleaned[col].nunique(dropna=True)
                if nunique > 0 and (nunique / n_rows) <= self.max_cardinality_ratio:
                    cleaned[col] = cleaned[col].astype("category")
                    converted.append(col)
        return cleaned, {"converted_columns": converted}
