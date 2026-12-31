"""Retry policy for transient node execution failures."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple, Type


def _validate_finite_number(name: str, value: float, *, minimum: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum}, got {value!r}")


@dataclass(frozen=True)
class RetryPolicy:
    """Configurable retry policy for transient node execution failures.

    Attributes:
        max_attempts: Total number of execution attempts (>= 1). ``1`` disables retries.
        backoff_seconds: Base delay in seconds before the first retry (finite, >= 0).
        backoff_multiplier: Exponential multiplier applied to ``backoff_seconds``
            on subsequent retries (finite, >= 1.0).
        max_backoff_seconds: Optional upper bound on computed retry delay (finite, >= 0).
        retry_on: Exception types eligible for retry (subclasses of ``Exception``).
        retry_if: Optional predicate receiving the raw exception raised by the
            node action function and returning ``True`` to retry.
        sleep_fn: Sleep callable used between attempts (injectable for testing).
    """

    max_attempts: int = 1
    backoff_seconds: float = 0.0
    backoff_multiplier: float = 2.0
    max_backoff_seconds: Optional[float] = None
    retry_on: Tuple[Type[Exception], ...] = (Exception,)
    retry_if: Optional[Callable[[Exception], bool]] = None
    sleep_fn: Callable[[float], None] = field(default=time.sleep, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or self.max_attempts < 1:
            raise ValueError(f"max_attempts must be an integer >= 1, got {self.max_attempts!r}")
        _validate_finite_number("backoff_seconds", self.backoff_seconds, minimum=0.0)
        _validate_finite_number("backoff_multiplier", self.backoff_multiplier, minimum=1.0)
        if self.max_backoff_seconds is not None:
            _validate_finite_number("max_backoff_seconds", self.max_backoff_seconds, minimum=0.0)
        if not isinstance(self.retry_on, tuple) or not all(
            isinstance(exc_type, type) and issubclass(exc_type, Exception)
            for exc_type in self.retry_on
        ):
            raise TypeError("retry_on must be a tuple of Exception subclasses")
        if self.retry_if is not None and not callable(self.retry_if):
            raise TypeError("retry_if must be callable or None")
        if not callable(self.sleep_fn):
            raise TypeError("sleep_fn must be callable")

    def should_retry(self, error: Exception, attempt: int) -> bool:
        """Return True when ``error`` raised on 1-based ``attempt`` should be retried."""
        if attempt >= self.max_attempts:
            return False
        if not self.retry_on or not isinstance(error, self.retry_on):
            return False
        if self.retry_if is not None:
            return bool(self.retry_if(error))
        return True

    def delay_for_attempt(self, attempt: int) -> float:
        """Return backoff delay in seconds before retrying after 1-based ``attempt``."""
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
            raise ValueError(f"attempt must be an integer >= 1, got {attempt!r}")
        if self.backoff_seconds == 0.0:
            return 0.0
        exponent = attempt - 1
        try:
            delay = float(self.backoff_seconds) * (float(self.backoff_multiplier) ** exponent)
        except OverflowError:
            if self.max_backoff_seconds is not None:
                return float(self.max_backoff_seconds)
            raise
        if self.max_backoff_seconds is not None:
            delay = min(delay, float(self.max_backoff_seconds))
        return float(delay)
