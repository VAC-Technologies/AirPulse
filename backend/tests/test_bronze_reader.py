"""Automated tests for immutable Bronze envelope discovery and parsing."""

from datetime import datetime, timezone
import json
from pathlib import Path

from backend.app.ingestion.bronze_storage import BronzeStorage
from backend.app.ingestion.schemas import DataClassification, NormalizedRecord
from backend.app.medallion.bronze_reader import read_bronze_batches


def test_bronze_reader_discovers_files_ignores_state_and_sorts_chronologically(
    tmp_path: Path,
) -> None:
    """Verify Bronze reader loads valid batches, skips _state/.tmp, and orders oldest->newest."""
    bronze_dir = tmp_path / "bronze"
    storage = BronzeStorage(base_dir=bronze_dir)

    rec = NormalizedRecord(
        source="openmeteo_weather",
        zone_id="central_bengaluru",
        zone_name="Central Bengaluru",
        latitude=12.9716,
        longitude=77.5946,
        parameter="temperature_2m",
        value=25.0,
        unit="°C",
        timestamp=datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc),
        retrieved_at=datetime(2026, 12, 9, 10, 5, tzinfo=timezone.utc),
        data_type=DataClassification.MODEL_FORECAST,
    )

    newer_path = storage.write_raw_batch(
        run_id="run-newer",
        source="openmeteo_weather",
        zone_id="central_bengaluru",
        zone_name="Central Bengaluru",
        ingestion_timestamp=datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc),
        data_classification=DataClassification.MODEL_FORECAST,
        request_metadata={"timezone": "Asia/Kolkata"},
        raw_response={"hourly": {"time": ["2026-12-09T10:00"], "temperature_2m": [26.0]}},
        records=[rec],
    )
    older_path = storage.write_raw_batch(
        run_id="run-older",
        source="openmeteo_weather",
        zone_id="central_bengaluru",
        zone_name="Central Bengaluru",
        ingestion_timestamp=datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc),
        data_classification=DataClassification.MODEL_FORECAST,
        request_metadata={"timezone": "Asia/Kolkata"},
        raw_response={"hourly": {"time": ["2026-12-09T10:00"], "temperature_2m": [25.0]}},
        records=[rec],
    )

    # Create _state and .tmp_ files that must be ignored
    storage.commit_sensor_progress(sensor_id=5001, latest_timestamp=None, new_dedup_keys=["k1"])
    tmp_file = newer_path.parent / ".tmp_partial.json"
    tmp_file.write_text("{incomplete", encoding="utf-8")

    result = read_bronze_batches(bronze_dir)
    assert len(result.failed_files) == 0
    assert len(result.envelopes) == 2
    assert result.envelopes[0].file_path == older_path
    assert result.envelopes[1].file_path == newer_path


def test_bronze_reader_handles_malformed_json_and_missing_fields_safely(
    tmp_path: Path,
) -> None:
    """Verify malformed JSON or invalid envelope metadata is captured in failed_files."""
    bronze_dir = tmp_path / "bronze" / "openaq" / "2026" / "12" / "09"
    bronze_dir.mkdir(parents=True, exist_ok=True)

    corrupt_file = bronze_dir / "corrupt.json"
    corrupt_file.write_text("{bad json...", encoding="utf-8")

    incomplete_file = bronze_dir / "missing_fields.json"
    incomplete_file.write_text(json.dumps({"source": "openaq"}), encoding="utf-8")

    result = read_bronze_batches(tmp_path / "bronze", sources=["openaq"])
    assert len(result.envelopes) == 0
    assert len(result.failed_files) == 2
    failed_paths = {err.file_path for err in result.failed_files}
    assert failed_paths == {corrupt_file, incomplete_file}
