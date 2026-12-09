"""Shared HTTP request, timeout, error handling, and timestamp utilities."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import logging
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from backend.app.ingestion.schemas import APIErrorInfo

logger = logging.getLogger(__name__)

_IST_FALLBACK = timezone(timedelta(hours=5, minutes=30), name="Asia/Kolkata")


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def resolve_timezone(tz_name: str | None) -> timezone | ZoneInfo:
    """Resolve an IANA timezone name with a safe Asia/Kolkata fallback."""
    if not tz_name or tz_name.upper() == "UTC":
        return timezone.utc
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        if tz_name == "Asia/Kolkata":
            return _IST_FALLBACK
        return timezone.utc


def parse_timestamp(value: str | None, default_tz: str | None = None) -> datetime | None:
    """Parse an ISO-8601 timestamp string while preserving or attaching timezone info."""
    if not value:
        return None
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        logger.warning("Unable to parse provider timestamp: %s", value)
        return None
    if parsed.tzinfo is None and default_tz:
        parsed = parsed.replace(tzinfo=resolve_timezone(default_tz))
    return parsed


def build_timeout(connect_timeout: float, read_timeout: float) -> httpx.Timeout:
    """Build an httpx.Timeout configuration with explicit connect and read bounds."""
    return httpx.Timeout(timeout=read_timeout, connect=connect_timeout, read=read_timeout)


def create_http_client(connect_timeout: float, read_timeout: float) -> httpx.Client:
    """Create a reusable httpx.Client with strict TLS verification enabled."""
    return httpx.Client(
        timeout=build_timeout(connect_timeout, read_timeout),
        verify=True,
    )


@contextmanager
def managed_http_session(
    holder: Any,
    *,
    connect_timeout: float,
    read_timeout: float,
    attr_name: str = "_http_client",
) -> Iterator[httpx.Client]:
    """Temporarily bind a pooled httpx.Client when none was explicitly injected."""
    existing = getattr(holder, attr_name, None)
    if existing is not None:
        yield existing
        return

    client = create_http_client(connect_timeout, read_timeout)
    setattr(holder, attr_name, client)
    try:
        yield client
    finally:
        setattr(holder, attr_name, None)
        client.close()


def parse_retry_after_seconds(
    headers: Any,
    *,
    now: datetime | None = None,
) -> float | None:
    """Parse HTTP `Retry-After` seconds or HTTP-date into a non-negative delay."""
    if headers is None:
        return None
    raw = headers.get("Retry-After") if hasattr(headers, "get") else None
    if raw is None:
        return None
    cleaned = str(raw).strip()
    if not cleaned:
        return None
    try:
        seconds = float(cleaned)
        return max(0.0, seconds)
    except ValueError:
        pass
    try:
        target_dt = parsedate_to_datetime(cleaned)
    except (TypeError, ValueError, OverflowError):
        return None
    if target_dt.tzinfo is None:
        target_dt = target_dt.replace(tzinfo=timezone.utc)
    ref_now = now or utc_now()
    return max(0.0, (target_dt.astimezone(timezone.utc) - ref_now.astimezone(timezone.utc)).total_seconds())


def perform_get_json(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    connect_timeout: float = 5.0,
    read_timeout: float = 15.0,
    client: httpx.Client | None = None,
) -> tuple[dict[str, Any] | None, APIErrorInfo | None]:
    """Execute a GET request and return decoded JSON or a structured APIErrorInfo.

    Headers are never logged so API keys remain protected.
    """
    timeout = build_timeout(connect_timeout, read_timeout)

    def _execute(active_client: httpx.Client) -> httpx.Response:
        response = active_client.get(url, params=params, headers=headers, timeout=timeout)
        response.raise_for_status()
        return response

    try:
        if client is not None:
            response = _execute(client)
        else:
            with create_http_client(connect_timeout, read_timeout) as managed_client:
                response = _execute(managed_client)
    except httpx.TimeoutException as exc:
        logger.warning("Request timed out for %s: %s", url, exc)
        return None, APIErrorInfo(
            error_type="timeout_error",
            message=f"Request to {url} timed out.",
        )
    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code if exc.response is not None else None
        retry_after = (
            parse_retry_after_seconds(exc.response.headers) if exc.response is not None else None
        )
        logger.warning("HTTP error %s returned by %s", status_code, url)
        return None, APIErrorInfo(
            error_type="http_error",
            message=f"HTTP {status_code} returned by {url}.",
            status_code=status_code,
            retry_after_seconds=retry_after,
        )
    except httpx.RequestError as exc:
        detail = str(exc) or type(exc).__name__
        logger.warning("Connection error for %s: %s (%s)", url, type(exc).__name__, detail)
        return None, APIErrorInfo(
            error_type="connection_error",
            message=f"Connection error while requesting {url}: {type(exc).__name__}: {detail}",
        )

    try:
        payload = response.json()
    except ValueError:
        logger.warning("Invalid JSON payload returned by %s", url)
        return None, APIErrorInfo(
            error_type="invalid_json",
            message=f"Provider at {url} returned invalid JSON.",
            status_code=response.status_code,
        )

    if not isinstance(payload, dict):
        logger.warning("Unexpected non-object JSON payload returned by %s", url)
        return None, APIErrorInfo(
            error_type="invalid_json",
            message=f"Provider at {url} returned a non-object JSON payload.",
            status_code=response.status_code,
        )

    return payload, None
