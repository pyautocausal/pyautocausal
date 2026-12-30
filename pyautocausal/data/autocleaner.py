"""Ergonomic AutoCleaner facade built on ``DataPrepPipeline``."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from pyautocausal.core.schema import DatasetSchema

from .pipeline import DataPrepPipeline
from .steps import (
    CastTypesStep,
    CausalDesignStep,
    ConvertCategoricalsStep,
    DataStep,
    DropDuplicatesStep,
    MissingDataStep,
    RequireColumnsStep,
    StandardizeTimeStep,
    TreatmentCheckStep,
)


class AutoCleaner:
    """Fluent facade over ``DataPrepPipeline`` for common validation and cleaning tasks."""

    def __init__(self, unit_column: Optional[str] = None):
        self._unit_column = unit_column
        self._time_column: Optional[str] = None
        self._treatment_column: str = "treat"
        self._outcome_column: str = "y"
        self._steps: list[DataStep] = []
        self._post_steps: list[DataStep] = []
        self.metadata: Optional[dict[str, Any]] = None

    def check_required_columns(self, required_columns: List[str], **_kwargs: Any) -> AutoCleaner:
        self._steps.append(RequireColumnsStep(columns=tuple(required_columns)))
        return self

    def check_column_types(self, expected_types: Dict[str, Any], **_kwargs: Any) -> AutoCleaner:
        self._steps.append(CastTypesStep(expected_types=dict(expected_types)))
        return self

    def check_for_missing_data(
        self,
        strategy: str = "drop_rows",
        check_columns: Optional[List[str]] = None,
        fill_value: Any = None,
        max_missing_fraction: float = 0.1,
        **_kwargs: Any,
    ) -> AutoCleaner:
        self._steps.append(
            MissingDataStep(
                strategy=strategy,
                max_missing_fraction=max_missing_fraction,
                columns=tuple(check_columns) if check_columns is not None else None,
                scope="all" if check_columns is None else "schema",
                fill_value=fill_value,
            )
        )
        return self

    def check_binary_treatment(
        self,
        treatment_column: str = "treat",
        allow_missing: bool = False,
        **_kwargs: Any,
    ) -> AutoCleaner:
        self._treatment_column = treatment_column
        self._steps.append(TreatmentCheckStep(allow_missing=allow_missing))
        return self

    def standardize_time_periods(
        self,
        treatment_column: str = "treat",
        time_column: str = "t",
        **_kwargs: Any,
    ) -> AutoCleaner:
        self._treatment_column = treatment_column
        self._time_column = time_column
        self._steps.append(StandardizeTimeStep())
        return self

    def check_causal_design(
        self,
        treatment_column: Optional[str] = None,
        outcome_column: Optional[str] = None,
        unit_column: Optional[str] = None,
        time_column: Optional[str] = None,
    ) -> AutoCleaner:
        if (unit_column is None) != (time_column is None):
            raise ValueError("unit_column and time_column must be supplied together")
        if treatment_column is not None:
            self._treatment_column = treatment_column
        if outcome_column is not None:
            self._outcome_column = outcome_column
        if unit_column is not None:
            self._unit_column = unit_column
            self._time_column = time_column
        self._post_steps.append(CausalDesignStep())
        return self

    def drop_duplicates(self, subset: Optional[List[str]] = None, **_kwargs: Any) -> AutoCleaner:
        self._steps.append(DropDuplicatesStep(subset=tuple(subset) if subset else None))
        return self

    def infer_and_convert_categoricals(
        self,
        max_cardinality_ratio: float = 0.2,
        exclude_columns: Optional[List[str]] = None,
        **_kwargs: Any,
    ) -> AutoCleaner:
        self._steps.append(
            ConvertCategoricalsStep(
                max_cardinality_ratio=max_cardinality_ratio,
                exclude_columns=tuple(exclude_columns or ()),
            )
        )
        return self

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        schema = DatasetSchema(
            outcome=self._outcome_column,
            treatment=self._treatment_column,
            unit=self._unit_column,
            time=self._time_column,
        )
        pipeline = DataPrepPipeline(schema, steps=[*self._steps, *self._post_steps])
        cleaned = pipeline.run(df)
        self.metadata = pipeline.last_report.to_dict() if pipeline.last_report else None
        return cleaned
