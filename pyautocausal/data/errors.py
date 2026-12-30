"""Validation error and reporting types for data preparation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Optional


class ValidationSeverity(IntEnum):
    """Severity level of a data validation finding."""

    INFO = 1
    WARNING = 2
    ERROR = 3


@dataclass(frozen=True)
class ValidationIssue:
    """Single validation issue discovered during data preparation."""

    step: str
    message: str
    severity: ValidationSeverity = ValidationSeverity.ERROR
    columns: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    """Aggregated report produced by ``DataPrepPipeline.run``."""

    rows_before: int
    rows_after: int
    issues: list[ValidationIssue] = field(default_factory=list)
    step_metadata: list[dict[str, Any]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(issue.severity == ValidationSeverity.ERROR for issue in self.issues)

    @property
    def rows_dropped(self) -> int:
        return self.rows_before - self.rows_after

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "rows_before": self.rows_before,
            "rows_after": self.rows_after,
            "rows_dropped": self.rows_dropped,
            "issues": [
                {
                    "step": issue.step,
                    "severity": issue.severity.name,
                    "message": issue.message,
                    "columns": list(issue.columns),
                    "details": issue.details,
                }
                for issue in self.issues
            ],
            "steps": list(self.step_metadata),
        }


class DataValidationError(ValueError):
    """Raised when a data preparation step finds blocking validation errors."""

    def __init__(
        self,
        message: str,
        report: Optional[ValidationReport] = None,
    ):
        super().__init__(message)
        self.report = report
        # Alias retained for callers inspecting validation_result
        self.validation_result = report

    def with_node_context(self, node_name: str) -> "DataValidationError":
        """Recreate this error prefixed with the failing orchestration node name."""
        enhanced_message = f"Error in node '{node_name}': {self.args[0]}"
        recreated = DataValidationError(enhanced_message, self.report)
        for attr in ("cleaning_metadata", "cleaning_history"):
            if hasattr(self, attr):
                setattr(recreated, attr, getattr(self, attr))
        return recreated
