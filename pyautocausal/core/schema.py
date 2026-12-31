"""Dataset schema describing causal roles of columns in a DataFrame."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Optional, Sequence

import pandas as pd


class TreatmentKind(str, Enum):
    """Supported treatment encodings for causal specifications."""

    BINARY = "binary"
    CONTINUOUS = "continuous"
    MULTI_ARM = "multi_arm"


def _as_tuple(value: str | Sequence[str] | None) -> Optional[tuple[str, ...]]:
    if value is None:
        return None
    if isinstance(value, str):
        return (value,)
    return tuple(value)


@dataclass(frozen=True)
class DatasetSchema:
    """Declarative mapping from semantic causal roles to DataFrame column names.

    Using an explicit schema decouples data preparation, specification building,
    and estimation from hardcoded ``y`` / ``treat`` / ``id_unit`` / ``t`` column names
    and enables continuous, multi-arm, clustered, weighted, and IV designs.
    """

    outcome: str = "y"
    treatment: str | tuple[str, ...] = "treat"
    unit: Optional[str] = None
    time: Optional[str] = None
    controls: Optional[tuple[str, ...]] = None
    weight: Optional[str] = None
    cluster: Optional[str] = None
    instruments: Optional[tuple[str, ...]] = None
    treatment_kind: TreatmentKind = TreatmentKind.BINARY
    treatment_value: Any = None

    def __post_init__(self) -> None:
        if not self.outcome or not isinstance(self.outcome, str):
            raise ValueError("DatasetSchema.outcome must be a non-empty column name")

        treatments = _as_tuple(self.treatment)
        if not treatments or any(not isinstance(col, str) or not col for col in treatments):
            raise ValueError("DatasetSchema.treatment must contain at least one column name")
        if len(set(treatments)) != len(treatments):
            raise ValueError("DatasetSchema.treatment cannot contain duplicate column names")
        object.__setattr__(self, "treatment", treatments[0] if len(treatments) == 1 else treatments)

        if self.controls is not None:
            controls = _as_tuple(self.controls)
            if controls is not None:
                if any(not isinstance(col, str) or not col for col in controls):
                    raise ValueError("DatasetSchema.controls must contain non-empty column names")
                if len(set(controls)) != len(controls):
                    raise ValueError("DatasetSchema.controls cannot contain duplicate column names")
            object.__setattr__(self, "controls", controls)

        if self.instruments is not None:
            instruments = _as_tuple(self.instruments)
            if instruments is not None:
                if any(not isinstance(col, str) or not col for col in instruments):
                    raise ValueError("DatasetSchema.instruments must contain non-empty column names")
                if len(set(instruments)) != len(instruments):
                    raise ValueError("DatasetSchema.instruments cannot contain duplicate column names")
            object.__setattr__(self, "instruments", instruments)

        if isinstance(self.treatment_kind, str) and not isinstance(self.treatment_kind, TreatmentKind):
            object.__setattr__(self, "treatment_kind", TreatmentKind(self.treatment_kind))
        elif not isinstance(self.treatment_kind, TreatmentKind):
            raise ValueError(
                f"DatasetSchema.treatment_kind must be a TreatmentKind, got {self.treatment_kind!r}"
            )

        if self.outcome in self.treatment_cols:
            raise ValueError("Outcome and treatment must be distinct columns")

        if self.unit is not None and self.time is not None and self.unit == self.time:
            raise ValueError("DatasetSchema.unit and time must be distinct columns")

        core_roles = {self.outcome, *self.treatment_cols}
        for role_name, col in (("unit", self.unit), ("time", self.time), ("weight", self.weight)):
            if col is not None and col in core_roles:
                raise ValueError(f"DatasetSchema.{role_name} ('{col}') cannot overlap outcome or treatment")
        if self.instruments:
            inst_overlap = core_roles.intersection(self.instruments)
            if inst_overlap:
                raise ValueError(
                    f"DatasetSchema.instruments cannot overlap outcome or treatment: {sorted(inst_overlap)}"
                )

        reserved = set(self.structural_columns)
        if self.controls is not None:
            overlap = reserved.intersection(self.controls)
            if overlap:
                raise ValueError(f"Controls cannot overlap structural columns: {sorted(overlap)}")

    @property
    def treatment_cols(self) -> tuple[str, ...]:
        """Return treatment column names as a non-empty tuple."""
        return (self.treatment,) if isinstance(self.treatment, str) else self.treatment

    @property
    def primary_treatment(self) -> str:
        """Return the primary (first) treatment column name."""
        return self.treatment_cols[0]

    @property
    def is_panel(self) -> bool:
        """True when both unit and time identifiers are specified."""
        return self.unit is not None and self.time is not None

    @property
    def structural_columns(self) -> tuple[str, ...]:
        """Columns playing a structural role (excluded from inferred controls)."""
        cols: list[str] = [self.outcome, *self.treatment_cols]
        for optional in (self.unit, self.time, self.weight, self.cluster):
            if optional is not None and optional not in cols:
                cols.append(optional)
        if self.instruments:
            for col in self.instruments:
                if col not in cols:
                    cols.append(col)
        return tuple(cols)

    @property
    def required_columns(self) -> tuple[str, ...]:
        """All columns that must be present in the DataFrame."""
        cols = list(self.structural_columns)
        if self.controls:
            for col in self.controls:
                if col not in cols:
                    cols.append(col)
        return tuple(cols)

    def with_controls(self, controls: Optional[Sequence[str]]) -> DatasetSchema:
        """Return a copy of the schema with updated control columns."""
        return replace(self, controls=None if controls is None else tuple(controls))

    def infer_controls(self, df: pd.DataFrame) -> tuple[str, ...]:
        """Return explicit controls, or infer numeric non-structural columns from ``df``."""
        if self.controls is not None:
            return self.controls
        excluded = set(self.structural_columns)
        return tuple(
            col
            for col in df.columns
            if col not in excluded and pd.api.types.is_numeric_dtype(df[col])
        )

    def validate_columns(self, df: pd.DataFrame) -> None:
        """Raise ValueError if any required schema column is missing from ``df``."""
        missing = [col for col in self.required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns in DataFrame: {missing}")

    def to_provenance(self) -> dict[str, Any]:
        """Return a JSON-safe provenance summary of the schema."""
        payload: dict[str, Any] = {
            "outcome": self.outcome,
            "treatment": list(self.treatment_cols),
            "treatment_kind": self.treatment_kind.value,
            "unit": self.unit,
            "time": self.time,
            "controls": list(self.controls) if self.controls is not None else None,
            "weight": self.weight,
            "cluster": self.cluster,
            "instruments": list(self.instruments) if self.instruments is not None else None,
        }
        if self.treatment_value is not None:
            payload["treatment_value"] = self.treatment_value
        return payload
