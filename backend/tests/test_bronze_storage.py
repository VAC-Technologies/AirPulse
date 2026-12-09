"""Automated tests for raw Bronze storage, atomic writes, dedup, and redaction."""

from datetime import datetime, timezone
import json
from pathlib import Path

from backend.app.ingestion.bronze_storage import (
    BronzeStorage,
    build_dedup_key,
    read_bronze_json,
    sanitize_filename_segment,
)
from backend.app.ingestion.retry import redact_secrets
from backend.app.ingestion.schemas import DataClassification, NormalizedRecord


def _sample_record(ts_hour: int = 10, value: float = 22.5) -> NormalizedRecord:
    return NormalizedRecord(
        source="openaq",
        zone_id="central_bengaluru",
        zone_name="Central Bengaluru",
        latitude=12.9716,
        longitude=77.5946,
        parameter="pm25",
        value=value,
        unit="µg/m³",
        timestamp=datetime(2026, 12, 9, ts_hour, 0, tzinfo=timezone.utc),
        retrieved_at=datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc),
        station_id=9901,
        sensor_id=5001,
        data_type=DataClassification.GROUND_OBSERVATION,
    )


def test_bronze_directory_layout_unique_filenames_and_atomic_write(tmp_path: Path) -> None:
    """Verify Bronze layout data/bronze/<source>/YYYY/MM/DD/ and non-overwriting runs."""
    storage = BronzeStorage(base_dir=tmp_path / "bronze")
    ingestion_ts = datetime(2026, 12, 9, 14, 30, tzinfo=timezone.utc)
    record = _sample_record()

    path_one = storage.write_raw_batch(
        run_id="run-alpha-111",
        source="openmeteo_weather",
        zone_id="central_bengaluru",
        zone_name="Central Bengaluru",
        ingestion_timestamp=ingestion_ts,
        data_classification=DataClassification.MODEL_FORECAST,
        request_metadata={"latitude": 12.9716, "longitude": 77.5946},
        raw_response={"hourly": {"time": ["2026-12-09T10:00"]}},
        records=[record],
    )
    path_two = storage.write_raw_batch(
        run_id="run-beta-222",
        source="openmeteo_weather",
        zone_id="central_bengaluru",
        zone_name="Central Bengaluru",
        ingestion_timestamp=ingestion_ts,
        data_classification=DataClassification.MODEL_FORECAST,
        request_metadata={"latitude": 12.9716, "longitude": 77.5946},
        raw_response={"hourly": {"time": ["2026-12-09T10:00"]}},
        records=[record],
    )

    expected_dir = tmp_path / "bronze" / "openmeteo_weather" / "2026" / "12" / "09"
    assert path_one.parent == expected_dir
    assert path_two.parent == expected_dir
    assert path_one != path_two
    assert path_one.exists() and path_two.exists()
    assert list(expected_dir.glob(".tmp_*")) == []

    data = read_bronze_json(path_one)
    assert data is not None
    assert data["run_id"] == "run-alpha-111"
    assert data["source"] == "openmeteo_weather"
    assert data["zone_id"] == "central_bengaluru"
    assert data["raw_response"] == {"hourly": {"time": ["2026-12-09T10:00"]}}


def test_secret_redaction_and_safe_filename_sanitization(tmp_path: Path) -> None:
    """Verify API keys and sensitive headers are redacted before Bronze persistence."""
    assert sanitize_filename_segment("../etc/passwd") == "etc_passwd"

    secret_val = "super-secret-openaq-key-9876"
    storage = BronzeStorage(
        base_dir=tmp_path / "bronze",
        secrets_to_redact=(secret_val,),
    )
    written = storage.write_raw_batch(
        run_id="run-secret-check",
        source="openaq",
        zone_id="hebbal",
        zone_name="Hebbal",
        ingestion_timestamp=datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc),
        data_classification=DataClassification.GROUND_OBSERVATION,
        request_metadata={
            "headers": {"X-API-Key": secret_val},
            "note": f"Failed using key {secret_val}",
        },
        raw_response={"results": []},
        records=[],
    )

    raw_text = written.read_text(encoding="utf-8")
    assert secret_val not in raw_text
    assert "***REDACTED***" in raw_text

    scrubbed = redact_secrets({"api_key": "abc", "nested": [{"token": "xyz"}]})
    assert scrubbed == {"api_key": "***REDACTED***", "nested": [{"token": "***REDACTED***"}]}


def test_corrupted_bronze_and_state_files_handled_safely(tmp_path: Path) -> None:
    """Verify corrupted JSON Bronze files and corrupted state recover without crashing."""
    bronze_dir = tmp_path / "bronze"
    storage = BronzeStorage(base_dir=bronze_dir)

    corrupt_file = bronze_dir / "openaq" / "2026" / "12" / "09" / "broken.json"
    corrupt_file.parent.mkdir(parents=True, exist_ok=True)
    corrupt_file.write_text("{truncated json...", encoding="utf-8")
    assert read_bronze_json(corrupt_file) is None

    state_file = bronze_dir / "_state" / "ingestion_state.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text("{corrupt state", encoding="utf-8")

    assert storage.get_sensor_watermark(5001) is None
    record = _sample_record()
    new_records, new_keys, skipped = storage.filter_new_records([record])
    assert len(new_records) == 1
    assert skipped == 0
    assert new_keys == [build_dedup_key(record)]

    # Verify deterministic dedup blocks subsequent duplicate inserts
    storage.commit_sensor_progress(
        sensor_id=5001,
        latest_timestamp=record.timestamp,
        new_dedup_keys=new_keys,
    )
    reloaded = json.loads(state_file.read_text(encoding="utf-8"))
    assert reloaded["sensor_watermarks"]["5001"] == "2026-12-09T10:00:00Z"

    dup_records, dup_keys, dup_skipped = storage.filter_new_records([record])
    assert dup_records == []
    assert dup_keys == []
    assert dup_skipped == 1

    # Verify deduplication and watermark persist across a fresh BronzeStorage instance (restart)
    restarted_storage = BronzeStorage(base_dir=bronze_dir)
    assert restarted_storage.get_sensor_watermark(5001) == datetime(
        2026, 12, 9, 10, 0, tzinfo=timezone.utc
    )
    restart_new, restart_keys, restart_skipped = restarted_storage.filter_new_records([record])
    assert restart_new == []
    assert restart_keys == []
    assert restart_skipped == 1


def test_dedup_key_distinguishes_zero_and_none_ids() -> None:
    """Verify build_dedup_key does not collapse integer ID 0 to None."""
    rec_none = _sample_record().model_copy(update={"station_id": None})
    rec_zero = _sample_record().model_copy(update={"station_id": 0})
    assert build_dedup_key(rec_none) != build_dedup_key(rec_zero)
