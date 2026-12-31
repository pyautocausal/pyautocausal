"""Composable schema-driven data preparation pipeline."""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

import pandas as pd

from pyautocausal.core.schema import DatasetSchema, TreatmentKind

from .errors import DataValidationError, ValidationReport
from .steps import (
    CastTypesStep,
    CausalDesignStep,
    DataStep,
    MissingDataStep,
    RequireColumnsStep,
    StandardizeTimeStep,
    TreatmentCheckStep,
)

logger = logging.getLogger(__name__)


class DataPrepPipeline:
    """Extensible sequence of ``DataStep`` transformations scoped to a ``DatasetSchema``.

    Callers can compose standard pipelines with ``cross_sectional(...)`` or
    ``panel(...)``, or append custom ``DataStep`` implementations for domain-specific
    checks (e.g., warehouse invariants, trimming, custom winsorization).
    """

    def __init__(
        self,
        schema: DatasetSchema,
        steps: Sequence[DataStep] = (),
    ):
        self.schema = schema
        self._steps: list[DataStep] = list(steps)
        self.last_report: Optional[ValidationReport] = None

    @property
    def steps(self) -> tuple[DataStep, ...]:
        return tuple(self._steps)

    def add_step(self, step: DataStep) -> DataPrepPipeline:
        """Append a ``DataStep`` to this pipeline (returns self for chaining)."""
        self._steps.append(step)
        return self

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Execute all configured steps on a copy of ``df`` and record metadata."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("DataPrepPipeline.run expects a pandas DataFrame")

        rows_before = len(df)
        current = df.copy(deep=True)
        existing_meta = list(current.attrs.get("cleaning_metadata", []))
        step_metadata: list[dict[str, Any]] = []

        for step in self._steps:
            step_rows_before = len(current)
            try:
                current, meta = step.apply(current, self.schema)
            except DataValidationError as exc:
                issues = list(exc.report.issues) if exc.report else []
                failed_report = ValidationReport(
                    rows_before=rows_before,
                    rows_after=len(current),
                    issues=issues,
                    step_metadata=step_metadata,
                )
                self.last_report = failed_report
                raise DataValidationError(str(exc), report=failed_report) from exc
            record: dict[str, Any] = {
                "step": step.name,
                "rows_before": step_rows_before,
                "rows_after": len(current),
                "rows_dropped": step_rows_before - len(current),
                **meta,
            }
            step_metadata.append(record)

        report = ValidationReport(
            rows_before=rows_before,
            rows_after=len(current),
            step_metadata=step_metadata,
        )
        self.last_report = report

        summary_entry = {
            "rows_before": rows_before,
            "rows_after": len(current),
            "rows_dropped": report.rows_dropped,
            "steps": step_metadata,
        }
        current.attrs["cleaning_metadata"] = [*existing_meta, summary_entry]
        logger.info(
            "DataPrepPipeline completed: %d -> %d rows (%d dropped)",
            rows_before,
            len(current),
            report.rows_dropped,
        )
        return current

    @classmethod
    def cross_sectional(
        cls,
        schema: DatasetSchema,
        *,
        missing_strategy: str = "drop_rows",
        max_missing_fraction: float = 0.1,
        missing_scope: str = "schema",
    ) -> DataPrepPipeline:
        """Create a standard cross-sectional preparation pipeline for ``schema``."""
        expected_types: dict[str, Any] = {schema.outcome: float}
        if schema.treatment_kind == TreatmentKind.BINARY and schema.treatment_value is None:
            expected_types[schema.primary_treatment] = int
        elif schema.treatment_kind == TreatmentKind.CONTINUOUS:
            expected_types[schema.primary_treatment] = float

        return cls(
            schema,
            steps=[
                RequireColumnsStep(),
                MissingDataStep(
                    strategy=missing_strategy,
                    max_missing_fraction=max_missing_fraction,
                    scope=missing_scope,
                ),
                CastTypesStep(expected_types=expected_types),
                TreatmentCheckStep(allow_missing=False),
                CausalDesignStep(),
            ],
        )

    @classmethod
    def panel(
        cls,
        schema: DatasetSchema,
        *,
        missing_strategy: str = "drop_rows",
        max_missing_fraction: float = 0.1,
        missing_scope: str = "schema",
        standardize_time: bool = True,
        require_absorbing_treatment: bool = True,
    ) -> DataPrepPipeline:
        """Create a standard panel preparation pipeline for ``schema``."""
        if not schema.is_panel:
            raise ValueError("Panel DataPrepPipeline requires both unit and time in DatasetSchema")
        expected_types: dict[str, Any] = {schema.outcome: float}
        if schema.treatment_kind == TreatmentKind.BINARY and schema.treatment_value is None:
            expected_types[schema.primary_treatment] = int
        elif schema.treatment_kind == TreatmentKind.CONTINUOUS:
            expected_types[schema.primary_treatment] = float

        steps: list[DataStep] = [
            RequireColumnsStep(),
            MissingDataStep(
                strategy=missing_strategy,
                max_missing_fraction=max_missing_fraction,
                scope=missing_scope,
            ),
            CastTypesStep(expected_types=expected_types),
            TreatmentCheckStep(allow_missing=False),
        ]
        if standardize_time:
            steps.append(StandardizeTimeStep(require_treated_reference=require_absorbing_treatment))
        steps.append(CausalDesignStep(require_absorbing_treatment=require_absorbing_treatment))
        return cls(schema, steps=steps)
