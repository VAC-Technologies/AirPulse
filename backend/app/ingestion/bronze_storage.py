"""Raw Bronze persistence, atomic writes, and incremental deduplication state."""

from collections.abc import Callable, Sequence
from datetime import datetime, timezone
import errno
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import re
import tempfile
import threading
import time
from typing import Any
import uuid

from backend.app.common.locks import CrossProcessLock
from backend.app.ingestion.http_client import parse_timestamp, utc_now
from backend.app.ingestion.retry import redact_secrets
from backend.app.ingestion.schemas import DataClassification, NormalizedRecord

logger = logging.getLogger(__name__)

_SAFE_SEGMENT_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_WINDOWS_TRANSIENT_ERRNOS = frozenset({5, 32, 33})  # ACCESS_DENIED, SHARING_VIOLATION, LOCK_VIOLATION
_POSIX_TRANSIENT_ERRNOS = frozenset({errno.EACCES, errno.EBUSY})


def _is_retryable_fs_error(exc: OSError) -> bool:
    """Return True for transient Windows/POSIX sharing or access-denied errors."""
    if isinstance(exc, PermissionError):
        return True
    if getattr(exc, "winerror", None) in _WINDOWS_TRANSIENT_ERRNOS:
        return True
    return exc.errno in _POSIX_TRANSIENT_ERRNOS


def _unlink_with_retry(
    path: Path,
    *,
    max_attempts: int = 3,
    base_delay: float = 0.03,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    """Best-effort cleanup of a temporary file with brief retry on Windows lock."""
    for attempt in range(max(1, max_attempts)):
        try:
            path.unlink()
            return
        except FileNotFoundError:
            return
        except OSError as exc:
            if not _is_retryable_fs_error(exc) or attempt >= max_attempts - 1:
                logger.warning("Failed to clean up temporary file %s: %s", path, exc)
                return
            sleep_fn(base_delay * (2**attempt))


def sanitize_filename_segment(value: str) -> str:
    """Return a filesystem-safe segment for Bronze directory and file names."""
    cleaned = _SAFE_SEGMENT_RE.sub("_", value.strip()).strip("_")
    return cleaned or "unknown"


def compute_forecast_payload_hash(source: str, zone_id: str, raw_response: Any) -> str:
    """Compute a deterministic SHA-256 hash for Open-Meteo hourly forecast payloads.

    Ignores volatile response metadata such as `generationtime_ms` while remaining
    sensitive to any change in coordinates, timezone, units, timestamps, or values.
    """
    if isinstance(raw_response, dict) and "hourly" in raw_response:
        canonical_payload: Any = {
            "source": source,
            "zone_id": zone_id,
            "latitude": raw_response.get("latitude"),
            "longitude": raw_response.get("longitude"),
            "timezone": raw_response.get("timezone"),
            "hourly_units": raw_response.get("hourly_units"),
            "hourly": raw_response.get("hourly"),
        }
    else:
        canonical_payload = {
            "source": source,
            "zone_id": zone_id,
            "raw_response": raw_response,
        }
    encoded = json.dumps(canonical_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_dedup_key(record: NormalizedRecord) -> str:
    """Build a deterministic SHA-256 deduplication key for a normalized record."""
    ts_iso = ""
    if record.timestamp is not None:
        aware = (
            record.timestamp.replace(tzinfo=timezone.utc)
            if record.timestamp.tzinfo is None
            else record.timestamp.astimezone(timezone.utc)
        )
        ts_iso = aware.strftime("%Y-%m-%dT%H:%M:%SZ")

    canonical = "|".join(
        [
            record.source,
            record.zone_id or "",
            "" if record.station_id is None else str(record.station_id),
            "" if record.sensor_id is None else str(record.sensor_id),
            record.parameter,
            ts_iso,
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def atomic_write_json(
    target_path: Path,
    payload: Any,
    *,
    max_replace_attempts: int = 8,
    retry_base_delay: float = 0.05,
    retry_max_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Path:
    """Write JSON atomically via a same-directory temp file and bounded-retry os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    attempts = max(1, int(max_replace_attempts))
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=".tmp_",
            suffix=".json",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(payload, tmp_file, ensure_ascii=False, indent=2, default=str)
            tmp_file.write("\n")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        for attempt in range(attempts):
            try:
                os.replace(tmp_path, target_path)
                return target_path
            except OSError as exc:
                retryable = _is_retryable_fs_error(exc)
                if not retryable or attempt >= attempts - 1:
                    if retryable:
                        logger.warning(
                            "Atomic replace exhausted %d attempt(s) for %s: %s",
                            attempts,
                            target_path,
                            exc,
                        )
                    raise
                exp_delay = min(retry_max_delay, retry_base_delay * (2**attempt))
                delay = exp_delay * random.uniform(0.5, 1.0)
                logger.debug(
                    "Transient %s replacing %s (attempt %d/%d); retrying in %.3fs.",
                    type(exc).__name__,
                    target_path,
                    attempt + 1,
                    attempts,
                    delay,
                )
                sleep_fn(delay)
        return target_path
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            _unlink_with_retry(
                tmp_path,
                max_attempts=3,
                base_delay=min(0.05, retry_base_delay),
                sleep_fn=sleep_fn,
            )
        raise


def read_bronze_json(path: Path) -> dict[str, Any] | None:
    """Safely read a Bronze JSON file, returning None if missing or corrupted."""
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Failed to read Bronze JSON file %s: %s", path, exc)
        return None

    if not isinstance(data, dict):
        logger.warning("Bronze JSON file %s does not contain a JSON object.", path)
        return None
    return data


class BronzeStorage:
    """Manages raw Bronze storage under `data/bronze/` and incremental OpenAQ state."""

    def __init__(
        self,
        base_dir: str | Path = "data/bronze",
        *,
        max_seen_keys: int = 250_000,
        secrets_to_redact: Sequence[str] = (),
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.max_seen_keys = max(100, max_seen_keys)
        self._secrets_to_redact = tuple(secrets_to_redact)
        self._sleep_fn = sleep_fn
        self._state_path = self.base_dir / "_state" / "ingestion_state.json"
        self._state_file_lock_path = self.base_dir / "_state" / "ingestion_state.lock"
        self._run_logs_dir = self.base_dir / "_state" / "run_logs"
        self._state_lock = threading.Lock()

    def _state_cross_lock(self) -> CrossProcessLock:
        return CrossProcessLock(
            self._state_file_lock_path,
            operation="ingestion_state",
            timeout_seconds=20.0,
            poll_interval_seconds=0.05,
        )

    def build_target_path(
        self,
        *,
        source: str,
        zone_id: str,
        ingestion_timestamp: datetime,
        run_id: str,
        suffix: str | None = None,
    ) -> Path:
        """Build a non-colliding Bronze file path partitioned by source/YYYY/MM/DD."""
        utc_ts = (
            ingestion_timestamp.replace(tzinfo=timezone.utc)
            if ingestion_timestamp.tzinfo is None
            else ingestion_timestamp.astimezone(timezone.utc)
        )
        safe_source = sanitize_filename_segment(source)
        safe_zone = sanitize_filename_segment(zone_id)
        safe_run = sanitize_filename_segment(run_id)[:12]
        ts_part = utc_ts.strftime("%Y%m%dT%H%M%SZ")
        extra = f"_{sanitize_filename_segment(suffix)}" if suffix else ""
        unique_nonce = uuid.uuid4().hex[:6]
        filename = f"{safe_zone}_{ts_part}_{safe_run}{extra}_{unique_nonce}.json"

        dated_dir = (
            self.base_dir
            / safe_source
            / utc_ts.strftime("%Y")
            / utc_ts.strftime("%m")
            / utc_ts.strftime("%d")
        )
        candidate = dated_dir / filename
        resolved_base = self.base_dir.resolve()
        if resolved_base not in candidate.resolve().parents:
            raise ValueError(f"Unsafe Bronze path outside base directory: {candidate}")
        return candidate

    def write_raw_batch(
        self,
        *,
        run_id: str,
        source: str,
        zone_id: str,
        zone_name: str,
        ingestion_timestamp: datetime,
        data_classification: DataClassification,
        request_metadata: dict[str, Any],
        raw_response: Any,
        records: Sequence[NormalizedRecord],
        records_written: int | None = None,
        duplicates_skipped: int = 0,
        dedup_keys: Sequence[str] | None = None,
        suffix: str | None = None,
    ) -> Path:
        """Persist raw provider data and metadata atomically to Bronze storage."""
        target_path = self.build_target_path(
            source=source,
            zone_id=zone_id,
            ingestion_timestamp=ingestion_timestamp,
            run_id=run_id,
            suffix=suffix,
        )
        computed_keys = list(dedup_keys) if dedup_keys is not None else [
            build_dedup_key(record) for record in records
        ]
        written_count = records_written if records_written is not None else len(records)

        document = {
            "run_id": run_id,
            "source": source,
            "zone_id": zone_id,
            "zone_name": zone_name,
            "ingestion_timestamp": ingestion_timestamp.isoformat(),
            "data_classification": data_classification.value,
            "request_metadata": request_metadata,
            "record_count": len(records),
            "records_written": written_count,
            "duplicates_skipped": duplicates_skipped,
            "dedup_keys": computed_keys,
            "raw_response": raw_response,
        }
        sanitized_document = redact_secrets(document, extra_secrets=self._secrets_to_redact)
        return atomic_write_json(target_path, sanitized_document, sleep_fn=self._sleep_fn)

    def _empty_state(self) -> dict[str, Any]:
        return {
            "sensor_watermarks": {},
            "zone_sensor_watermarks": {},
            "seen_dedup_keys": [],
            "forecast_payload_hashes": {},
        }

    def _read_state_json(self) -> dict[str, Any] | None:
        """Read ingestion state safely with retry on transient Windows read locks."""
        if not self._state_path.exists():
            return None
        attempts = 8
        for attempt in range(attempts):
            try:
                with self._state_path.open("r", encoding="utf-8") as handle:
                    data = json.load(handle)
                if not isinstance(data, dict):
                    logger.warning("Bronze state file %s does not contain a JSON object.", self._state_path)
                    return None
                return data
            except (json.JSONDecodeError, ValueError) as exc:
                logger.warning("Failed to read Bronze state JSON %s: %s", self._state_path, exc)
                return None
            except OSError as exc:
                if not _is_retryable_fs_error(exc) or attempt >= attempts - 1:
                    raise
                delay = min(0.5, 0.04 * (2**attempt)) * random.uniform(0.5, 1.0)
                self._sleep_fn(delay)
        return None

    def _load_state(self) -> dict[str, Any]:
        """Load incremental state safely, recovering cleanly if missing or corrupted."""
        raw_state = self._read_state_json()
        if raw_state is None:
            return self._empty_state()

        watermarks = raw_state.get("sensor_watermarks")
        seen_keys = raw_state.get("seen_dedup_keys")
        if not isinstance(watermarks, dict) or not isinstance(seen_keys, list):
            logger.warning(
                "Corrupted structure in %s; resetting incremental state safely.",
                self._state_path,
            )
            return self._empty_state()

        raw_zone_watermarks = raw_state.get("zone_sensor_watermarks")
        zone_watermarks = (
            {str(k): str(v) for k, v in raw_zone_watermarks.items() if isinstance(v, str)}
            if isinstance(raw_zone_watermarks, dict)
            else {}
        )
        raw_hashes = raw_state.get("forecast_payload_hashes")
        payload_hashes = (
            {str(k): str(v) for k, v in raw_hashes.items() if isinstance(v, str)}
            if isinstance(raw_hashes, dict)
            else {}
        )

        return {
            "sensor_watermarks": {
                str(k): str(v)
                for k, v in watermarks.items()
                if isinstance(v, str)
            },
            "zone_sensor_watermarks": zone_watermarks,
            "seen_dedup_keys": [str(k) for k in seen_keys if isinstance(k, str)],
            "forecast_payload_hashes": payload_hashes,
        }

    @staticmethod
    def _resolve_zone_sensor_watermark(
        state: dict[str, Any],
        sensor_id: int,
        zone_id: str | None = None,
    ) -> datetime | None:
        sensor_str = str(sensor_id)
        if zone_id is None:
            return parse_timestamp(state["sensor_watermarks"].get(sensor_str))

        zone_watermarks = state.get("zone_sensor_watermarks", {})
        zone_key = f"{zone_id}:{sensor_str}"
        if zone_key in zone_watermarks:
            return parse_timestamp(zone_watermarks[zone_key])

        # Fallback to legacy global sensor_watermarks only if this sensor has no per-zone entries yet.
        sensor_suffix = f":{sensor_str}"
        if any(k.endswith(sensor_suffix) for k in zone_watermarks):
            return None
        return parse_timestamp(state["sensor_watermarks"].get(sensor_str))

    def get_sensor_watermark(
        self,
        sensor_id: int,
        *,
        zone_id: str | None = None,
    ) -> datetime | None:
        """Return the last recorded observation timestamp for an OpenAQ sensor."""
        with self._state_lock, self._state_cross_lock():
            state = self._load_state()
        return self._resolve_zone_sensor_watermark(state, sensor_id, zone_id=zone_id)

    def get_shared_sensor_watermark(
        self,
        sensor_id: int,
        zone_ids: Sequence[str],
    ) -> datetime | None:
        """Return the earliest watermark across matching zones so none miss observations."""
        with self._state_lock, self._state_cross_lock():
            state = self._load_state()
        if not zone_ids:
            return self._resolve_zone_sensor_watermark(state, sensor_id, zone_id=None)

        watermarks = [
            self._resolve_zone_sensor_watermark(state, sensor_id, zone_id=z)
            for z in zone_ids
        ]
        if any(wm is None for wm in watermarks):
            return None
        return min(wm for wm in watermarks if wm is not None)

    def filter_new_records(
        self,
        records: Sequence[NormalizedRecord],
    ) -> tuple[list[NormalizedRecord], list[str], int]:
        """Filter out records whose deterministic dedup key was previously persisted."""
        with self._state_lock, self._state_cross_lock():
            state = self._load_state()
        seen_set = set(state["seen_dedup_keys"])
        batch_seen: set[str] = set()

        new_records: list[NormalizedRecord] = []
        new_keys: list[str] = []
        duplicates_skipped = 0

        for record in records:
            key = build_dedup_key(record)
            if key in seen_set or key in batch_seen:
                duplicates_skipped += 1
                continue
            batch_seen.add(key)
            new_records.append(record)
            new_keys.append(key)

        return new_records, new_keys, duplicates_skipped

    def commit_sensor_progress(
        self,
        *,
        sensor_id: int,
        latest_timestamp: datetime | None,
        new_dedup_keys: Sequence[str],
        zone_ids: Sequence[str] | None = None,
        advance_global_watermark: bool = True,
    ) -> None:
        """Persist updated sensor watermark(s) and seen dedup keys atomically."""
        with self._state_lock, self._state_cross_lock():
            state = self._load_state()
            watermarks = state["sensor_watermarks"]
            zone_watermarks = state["zone_sensor_watermarks"]

            if latest_timestamp is not None:
                aware = (
                    latest_timestamp.replace(tzinfo=timezone.utc)
                    if latest_timestamp.tzinfo is None
                    else latest_timestamp.astimezone(timezone.utc)
                )
                aware_str = aware.strftime("%Y-%m-%dT%H:%M:%SZ")
                sensor_str = str(sensor_id)

                if advance_global_watermark:
                    existing = parse_timestamp(watermarks.get(sensor_str))
                    if existing is None or aware > existing:
                        watermarks[sensor_str] = aware_str

                if zone_ids:
                    for z_id in zone_ids:
                        z_key = f"{z_id}:{sensor_str}"
                        z_existing = parse_timestamp(zone_watermarks.get(z_key))
                        if z_existing is None or aware > z_existing:
                            zone_watermarks[z_key] = aware_str

            seen_list: list[str] = state["seen_dedup_keys"]
            seen_set = set(seen_list)
            for key in new_dedup_keys:
                if key not in seen_set:
                    seen_list.append(key)
                    seen_set.add(key)

            if len(seen_list) > self.max_seen_keys:
                seen_list = seen_list[-self.max_seen_keys :]

            state["seen_dedup_keys"] = seen_list
            atomic_write_json(self._state_path, state, sleep_fn=self._sleep_fn)

    def is_unchanged_forecast_payload(
        self,
        *,
        source: str,
        zone_id: str,
        payload_hash: str,
    ) -> bool:
        """Return True when the canonical forecast payload hash matches the last stored run."""
        with self._state_lock, self._state_cross_lock():
            state = self._load_state()
        return state["forecast_payload_hashes"].get(f"{source}:{zone_id}") == payload_hash

    def record_forecast_payload_hash(
        self,
        *,
        source: str,
        zone_id: str,
        payload_hash: str,
    ) -> None:
        """Persist the latest stored forecast payload hash for `(source, zone_id)`."""
        with self._state_lock, self._state_cross_lock():
            state = self._load_state()
            state["forecast_payload_hashes"][f"{source}:{zone_id}"] = payload_hash
            atomic_write_json(self._state_path, state, sleep_fn=self._sleep_fn)

    def save_run_log(self, summary: Any) -> Path:
        """Persist a redacted JSON ingestion cycle summary under `_state/run_logs/`."""
        payload = summary.model_dump(mode="json") if hasattr(summary, "model_dump") else dict(summary)
        sanitized = redact_secrets(payload, extra_secrets=self._secrets_to_redact)
        ts_part = utc_now().strftime("%Y%m%dT%H%M%SZ")
        run_id = sanitize_filename_segment(str(sanitized.get("run_id", uuid.uuid4().hex)))[:16]
        target = self._run_logs_dir / f"{ts_part}_{run_id}.json"
        return atomic_write_json(target, sanitized, sleep_fn=self._sleep_fn)
