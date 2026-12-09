"""Immutable Bronze JSON envelope reader for the AirPulse Medallion pipeline."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

from backend.app.ingestion.http_client import parse_timestamp

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BronzeEnvelope:
    """Parsed immutable Bronze batch envelope with file provenance."""

    file_path: Path
    run_id: str
    source: str
    zone_id: str
    zone_name: str
    ingestion_timestamp_utc: datetime
    data_classification: str
    request_metadata: dict[str, Any]
    raw_response: Any


@dataclass(frozen=True)
class BronzeFileError:
    """Error metadata for a malformed or unreadable Bronze file."""

    file_path: Path
    reason: str


@dataclass
class BronzeReadResult:
    """Aggregated outcome of scanning and reading Bronze JSON files."""

    envelopes: list[BronzeEnvelope] = field(default_factory=list)
    failed_files: list[BronzeFileError] = field(default_factory=list)

    @property
    def total_files_scanned(self) -> int:
        return len(self.envelopes) + len(self.failed_files)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def discover_bronze_files(
    bronze_dir: str | Path,
    *,
    sources: Sequence[str] | None = None,
) -> list[Path]:
    """Discover raw Bronze JSON files while ignoring `_state/` and `.tmp_*` files."""
    base = Path(bronze_dir)
    if not base.exists():
        return []

    search_roots: list[Path]
    if sources:
        search_roots = [
            base / source
            for source in sources
            if source != "_state" and (base / source).exists()
        ]
    else:
        search_roots = [
            child
            for child in sorted(base.iterdir())
            if child.is_dir() and child.name != "_state"
        ]

    discovered: list[Path] = []
    for root in search_roots:
        for path in sorted(root.rglob("*.json")):
            if path.name.startswith(".tmp_"):
                continue
            if "_state" in path.parts:
                continue
            discovered.append(path)

    return sorted(discovered)


def read_bronze_envelope(path: Path) -> tuple[BronzeEnvelope | None, BronzeFileError | None]:
    """Read and structurally validate a single Bronze JSON envelope without mutating it."""
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Malformed or unreadable Bronze file %s: %s", path, exc)
        return None, BronzeFileError(file_path=path, reason=f"JSON read error: {exc}")

    if not isinstance(payload, dict):
        return None, BronzeFileError(
            file_path=path,
            reason="Bronze file root must be a JSON object.",
        )

    source = payload.get("source")
    zone_id = payload.get("zone_id")
    raw_ing_ts = payload.get("ingestion_timestamp")
    raw_response = payload.get("raw_response")

    if not isinstance(source, str) or not source.strip():
        return None, BronzeFileError(file_path=path, reason="Missing or invalid 'source' field.")
    if not isinstance(zone_id, str) or not zone_id.strip():
        return None, BronzeFileError(file_path=path, reason="Missing or invalid 'zone_id' field.")

    ingestion_ts = parse_timestamp(str(raw_ing_ts)) if raw_ing_ts is not None else None
    if ingestion_ts is None:
        return None, BronzeFileError(
            file_path=path,
            reason="Missing or invalid 'ingestion_timestamp' field.",
        )

    if raw_response is None:
        return None, BronzeFileError(
            file_path=path,
            reason="Missing 'raw_response' payload.",
        )

    request_meta = payload.get("request_metadata")
    if not isinstance(request_meta, dict):
        request_meta = {}

    zone_name = payload.get("zone_name")
    return (
        BronzeEnvelope(
            file_path=path,
            run_id=str(payload.get("run_id") or "unknown"),
            source=source.strip(),
            zone_id=zone_id.strip(),
            zone_name=str(zone_name).strip() if isinstance(zone_name, str) and zone_name.strip() else zone_id.strip(),
            ingestion_timestamp_utc=_to_utc(ingestion_ts),
            data_classification=str(payload.get("data_classification") or ""),
            request_metadata=request_meta,
            raw_response=raw_response,
        ),
        None,
    )


def read_bronze_batches(
    bronze_dir: str | Path,
    *,
    sources: Sequence[str] | None = None,
) -> BronzeReadResult:
    """Read all matching Bronze files sorted chronologically by ingestion timestamp."""
    files = discover_bronze_files(bronze_dir, sources=sources)
    result = BronzeReadResult()

    for path in files:
        envelope, error = read_bronze_envelope(path)
        if error is not None:
            result.failed_files.append(error)
        elif envelope is not None:
            result.envelopes.append(envelope)

    # Chronological order ensures revised forecast runs process oldest -> newest.
    result.envelopes.sort(key=lambda env: (env.ingestion_timestamp_utc, str(env.file_path)))
    return result
