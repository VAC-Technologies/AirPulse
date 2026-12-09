"""Retry, exponential backoff, and secret-redaction utilities for M2 ingestion."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
import random
import time
from typing import Any, TypeVar

from backend.app.ingestion.schemas import APIErrorInfo

logger = logging.getLogger(__name__)

T = TypeVar("T")

_SENSITIVE_KEY_MARKERS = (
    "api_key",
    "apikey",
    "x-api-key",
    "authorization",
    "secret",
    "token",
    "password",
)
_REDACTED = "***REDACTED***"


@dataclass(frozen=True)
class RetryPolicy:
    """Configuration for bounded retries with exponential backoff and optional jitter."""

    max_retries: int = 3
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 30.0
    jitter_ratio: float = 0.0

    def delay_for_attempt(
        self,
        retry_index: int,
        *,
        retry_after_seconds: float | None = None,
        jitter_fn: Callable[[float, float], float] | None = None,
    ) -> float:
        """Return bounded backoff delay in seconds, honoring Retry-After and jitter."""
        exp_delay = min(self.base_delay_seconds * (2**retry_index), self.max_delay_seconds)
        ratio = max(0.0, min(1.0, self.jitter_ratio))
        if ratio > 0.0:
            sampler = jitter_fn or random.uniform
            jitter_bound = exp_delay * ratio
            exp_delay = max(0.0, min(self.max_delay_seconds, exp_delay + sampler(-jitter_bound, jitter_bound)))

        if retry_after_seconds is not None:
            bounded_retry_after = max(0.0, min(float(retry_after_seconds), self.max_delay_seconds))
            return max(exp_delay, bounded_retry_after)
        return exp_delay


def is_retryable_error(error: APIErrorInfo | None) -> bool:
    """Return True for transient network or upstream server errors."""
    if error is None:
        return False
    if error.error_type in ("timeout_error", "connection_error"):
        return True
    if error.error_type == "http_error" and error.status_code is not None:
        return error.status_code == 429 or error.status_code >= 500
    return False


def execute_with_retry(
    operation: Callable[[], T],
    *,
    policy: RetryPolicy,
    extract_error: Callable[[T], APIErrorInfo | None],
    sleep_fn: Callable[[float], None] = time.sleep,
    jitter_fn: Callable[[float, float], float] | None = None,
    operation_name: str = "ingestion_call",
    stats_out: dict[str, int] | None = None,
) -> tuple[T, int]:
    """Execute an operation with retries and bounded backoff on transient failures.

    Returns:
        Tuple of (final_result, total_attempts).
    """
    max_attempts = max(1, policy.max_retries + 1)
    last_result: T | None = None

    for attempt in range(1, max_attempts + 1):
        result = operation()
        last_result = result
        error = extract_error(result)

        if error is None:
            return result, attempt

        if stats_out is not None and error.error_type == "http_error":
            if error.status_code == 429:
                stats_out["http_429_count"] = stats_out.get("http_429_count", 0) + 1
            else:
                stats_out["http_error_count"] = stats_out.get("http_error_count", 0) + 1

        if not is_retryable_error(error) or attempt >= max_attempts:
            return result, attempt

        if stats_out is not None:
            stats_out["retry_count"] = stats_out.get("retry_count", 0) + 1

        delay = policy.delay_for_attempt(
            attempt - 1,
            retry_after_seconds=error.retry_after_seconds,
            jitter_fn=jitter_fn,
        )
        logger.warning(
            "Transient failure in %s (attempt %d/%d, error_type=%s, status=%s); retrying in %.2fs.",
            operation_name,
            attempt,
            max_attempts,
            error.error_type,
            error.status_code,
            delay,
        )
        sleep_fn(delay)

    assert last_result is not None
    return last_result, max_attempts


def redact_secrets(value: Any, *, extra_secrets: Sequence[str] = ()) -> Any:
    """Recursively mask sensitive dictionary keys and known secret strings."""
    secret_values = [s for s in extra_secrets if isinstance(s, str) and len(s) >= 4]

    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            lowered = key_str.lower()
            if any(marker in lowered for marker in _SENSITIVE_KEY_MARKERS):
                sanitized[key_str] = _REDACTED
            else:
                sanitized[key_str] = redact_secrets(item, extra_secrets=secret_values)
        return sanitized

    if isinstance(value, list):
        return [redact_secrets(item, extra_secrets=secret_values) for item in value]

    if isinstance(value, tuple):
        return [redact_secrets(item, extra_secrets=secret_values) for item in value]

    if isinstance(value, str):
        masked = value
        for secret in secret_values:
            if secret in masked:
                masked = masked.replace(secret, _REDACTED)
        return masked

    return value
