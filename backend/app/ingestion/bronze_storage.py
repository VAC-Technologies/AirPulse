"""Raw Bronze persistence, atomic writes, and incremental deduplication state."""

from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any
import uuid

from backend.app.ingestion.http_client import parse_timestamp, utc_now
from backend.app.ingestion.retry import redact_secrets
from backend.app.ingestion.schemas import DataClassification, NormalizedRecord

logger = logging.getLogger(__name__)

_SAFE_SEGMENT_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def sanitize_filename_segment(value: str) -> str:
    """Return a filesystem-safe segment for Bronze directory and file names."""
    cleaned = _SAFE_SEGMENT_RE.sub("_", value.strip()).strip("_")
    return cleaned or "unknown"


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


def atomic_write_json(target_path: Path, payload: Any) -> Path:
    """Write JSON atomically via a same-directory temp file and os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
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
        os.replace(tmp_path, target_path)
        return target_path
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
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
        max_seen_keys: int = 50_000,
        secrets_to_redact: Sequence[str] = (),
    ) -> None:
        self.base_dir = Path(base_dir)
        self.max_seen_keys = max(100, max_seen_keys)
        self._secrets_to_redact = tuple(secrets_to_redact)
        self._state_path = self.base_dir / "_state" / "ingestion_state.json"
        self._state_lock = threading.Lock()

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
        return atomic_write_json(target_path, sanitized_document)

    def _load_state(self) -> dict[str, Any]:
        """Load incremental state safely, recovering cleanly if missing or corrupted."""
        raw_state = read_bronze_json(self._state_path)
        if raw_state is None:
            return {"sensor_watermarks": {}, "seen_dedup_keys": []}

        watermarks = raw_state.get("sensor_watermarks")
        seen_keys = raw_state.get("seen_dedup_keys")
        if not isinstance(watermarks, dict) or not isinstance(seen_keys, list):
            logger.warning(
                "Corrupted structure in %s; resetting incremental state safely.",
                self._state_path,
            )
            return {"sensor_watermarks": {}, "seen_dedup_keys": []}

        return {
            "sensor_watermarks": {
                str(k): str(v)
                for k, v in watermarks.items()
                if isinstance(v, str)
            },
            "seen_dedup_keys": [str(k) for k in seen_keys if isinstance(k, str)],
        }

    def get_sensor_watermark(self, sensor_id: int) -> datetime | None:
        """Return the last recorded observation timestamp for an OpenAQ sensor."""
        with self._state_lock:
            state = self._load_state()
        raw_ts = state["sensor_watermarks"].get(str(sensor_id))
        return parse_timestamp(raw_ts)

    def filter_new_records(
        self,
        records: Sequence[NormalizedRecord],
    ) -> tuple[list[NormalizedRecord], list[str], int]:
        """Filter out records whose deterministic dedup key was previously persisted."""
        with self._state_lock:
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
    ) -> None:
        """Persist updated sensor watermark and seen dedup keys atomically."""
        with self._state_lock:
            state = self._load_state()
            watermarks = state["sensor_watermarks"]

            if latest_timestamp is not None:
                aware = (
                    latest_timestamp.replace(tzinfo=timezone.utc)
                    if latest_timestamp.tzinfo is None
                    else latest_timestamp.astimezone(timezone.utc)
                )
                existing = parse_timestamp(watermarks.get(str(sensor_id)))
                if existing is None or aware > existing:
                    watermarks[str(sensor_id)] = aware.strftime("%Y-%m-%dT%H:%M:%SZ")

            seen_list: list[str] = state["seen_dedup_keys"]
            seen_set = set(seen_list)
            for key in new_dedup_keys:
                if key not in seen_set:
                    seen_list.append(key)
                    seen_set.add(key)

            if len(seen_list) > self.max_seen_keys:
                seen_list = seen_list[-self.max_seen_keys :]

            state["seen_dedup_keys"] = seen_list
            atomic_write_json(self._state_path, state)
