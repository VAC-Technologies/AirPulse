"""Automated tests for raw Bronze storage, atomic writes, dedup, and redaction."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from backend.app.ingestion.bronze_storage import (
    BronzeStorage,
    atomic_write_json,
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


def _make_win_error(winerror: int, msg: str = "Access is denied") -> PermissionError:
    exc = PermissionError(13, msg)
    exc.winerror = winerror  # type: ignore[attr-defined]
    return exc


def test_atomic_write_json_retries_transient_windows_permission_errors(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify atomic_write_json retries transient WinError 5/32 replace errors and succeeds."""
    target = tmp_path / "_state" / "ingestion_state.json"
    atomic_write_json(target, {"step": "initial"})

    real_replace = os.replace
    attempts = {"count": 0}
    sleeps: list[float] = []

    def flaky_replace(src, dst):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise _make_win_error(5, "WinError 5 Access is denied")
        if attempts["count"] == 2:
            err = OSError(13, "Sharing violation")
            err.winerror = 32  # type: ignore[attr-defined]
            raise err
        return real_replace(src, dst)

    monkeypatch.setattr("backend.app.ingestion.bronze_storage.os.replace", flaky_replace)

    atomic_write_json(
        target,
        {"step": "updated"},
        max_replace_attempts=5,
        retry_base_delay=0.05,
        sleep_fn=sleeps.append,
    )

    assert attempts["count"] == 3
    assert len(sleeps) == 2
    assert sleeps[0] > 0 and sleeps[1] > 0
    assert json.loads(target.read_text(encoding="utf-8")) == {"step": "updated"}
    assert list(target.parent.glob(".tmp_*")) == []


def test_atomic_write_json_retry_exhaustion_preserves_target_and_cleans_temp(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify persistent PermissionError raises, leaves existing file intact, and cleans temp files."""
    target = tmp_path / "_state" / "ingestion_state.json"
    original_payload = {"sensor_watermarks": {"5001": "2026-12-10T10:00:00Z"}, "seen_dedup_keys": ["k1"]}
    atomic_write_json(target, original_payload)

    attempts = {"count": 0}

    def always_denied(src, dst):  # noqa: ARG001
        attempts["count"] += 1
        raise _make_win_error(5, "Persistent Access is denied")

    monkeypatch.setattr("backend.app.ingestion.bronze_storage.os.replace", always_denied)

    with pytest.raises(PermissionError):
        atomic_write_json(
            target,
            {"sensor_watermarks": {}, "seen_dedup_keys": []},
            max_replace_attempts=4,
            sleep_fn=lambda _d: None,
        )

    assert attempts["count"] == 4
    assert json.loads(target.read_text(encoding="utf-8")) == original_payload
    assert list(target.parent.glob(".tmp_*")) == []


def test_commit_sensor_progress_preserves_state_on_transient_read_and_write_locks(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify transient read/replace PermissionErrors never clobber existing state."""
    storage = BronzeStorage(base_dir=tmp_path / "bronze", sleep_fn=lambda _d: None)
    ts1 = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)
    ts2 = datetime(2026, 12, 10, 11, 0, tzinfo=timezone.utc)

    storage.commit_sensor_progress(
        sensor_id=5001,
        latest_timestamp=ts1,
        new_dedup_keys=["existing-key-1"],
        zone_ids=["peenya"],
    )

    real_path_open = Path.open
    open_attempts = {"count": 0}

    def flaky_state_open(self, *args, **kwargs):
        if self == storage._state_path and (not args or "r" in str(args[0])):
            open_attempts["count"] += 1
            if open_attempts["count"] <= 2:
                raise _make_win_error(32, "Transient OneDrive read lock")
        return real_path_open(self, *args, **kwargs)

    real_replace = os.replace
    replace_attempts = {"count": 0}

    def flaky_replace(src, dst):
        replace_attempts["count"] += 1
        if replace_attempts["count"] == 1:
            raise _make_win_error(5, "Transient OneDrive replace lock")
        return real_replace(src, dst)

    monkeypatch.setattr(Path, "open", flaky_state_open)
    monkeypatch.setattr("backend.app.ingestion.bronze_storage.os.replace", flaky_replace)

    storage.commit_sensor_progress(
        sensor_id=5002,
        latest_timestamp=ts2,
        new_dedup_keys=["new-key-2"],
        zone_ids=["hebbal"],
    )

    reloaded = json.loads(storage._state_path.read_text(encoding="utf-8"))
    assert reloaded["sensor_watermarks"]["5001"] == "2026-12-10T10:00:00Z"
    assert reloaded["sensor_watermarks"]["5002"] == "2026-12-10T11:00:00Z"
    assert reloaded["seen_dedup_keys"] == ["existing-key-1", "new-key-2"]
    assert list(storage._state_path.parent.glob(".tmp_*")) == []


def test_persistent_read_lock_raises_without_wiping_existing_state(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """If existing state file cannot be read due to persistent lock, raise instead of wiping it."""
    storage = BronzeStorage(base_dir=tmp_path / "bronze", sleep_fn=lambda _d: None)
    storage.commit_sensor_progress(
        sensor_id=5001,
        latest_timestamp=datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc),
        new_dedup_keys=["keep-this-key"],
    )

    real_path_open = Path.open

    def always_locked_read(self, *args, **kwargs):
        if self == storage._state_path and (not args or "r" in str(args[0])):
            raise _make_win_error(5, "Locked for reading")
        return real_path_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", always_locked_read)

    with pytest.raises(PermissionError):
        storage.commit_sensor_progress(
            sensor_id=5002,
            latest_timestamp=datetime(2026, 12, 10, 11, 0, tzinfo=timezone.utc),
            new_dedup_keys=["new-key"],
        )

    monkeypatch.undo()
    reloaded = json.loads(storage._state_path.read_text(encoding="utf-8"))
    assert reloaded["sensor_watermarks"] == {"5001": "2026-12-10T10:00:00Z"}
    assert reloaded["seen_dedup_keys"] == ["keep-this-key"]


def test_concurrent_processes_preserve_all_state_updates(tmp_path: Path) -> None:
    """Two OS processes updating OpenAQ progress and Open-Meteo hashes must not overwrite each other."""
    bronze_dir = tmp_path / "bronze"
    storage = BronzeStorage(base_dir=bronze_dir)
    storage.commit_sensor_progress(
        sensor_id=1001,
        latest_timestamp=datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc),
        new_dedup_keys=["seed-key"],
        zone_ids=["central_bengaluru"],
    )

    openaq_worker = (
        "from datetime import datetime, timezone\n"
        "from backend.app.ingestion.bronze_storage import BronzeStorage\n"
        f"s = BronzeStorage(base_dir={str(bronze_dir)!r})\n"
        "for i in range(5):\n"
        "    s.commit_sensor_progress(\n"
        "        sensor_id=2000 + i,\n"
        "        latest_timestamp=datetime(2026, 12, 10, 10 + i, 0, tzinfo=timezone.utc),\n"
        "        new_dedup_keys=[f'oaq-key-{i}'],\n"
        "        zone_ids=['peenya'],\n"
        "    )\n"
    )
    openmeteo_worker = (
        "from backend.app.ingestion.bronze_storage import BronzeStorage\n"
        f"s = BronzeStorage(base_dir={str(bronze_dir)!r})\n"
        "for i in range(5):\n"
        "    s.record_forecast_payload_hash(\n"
        "        source='openmeteo_weather',\n"
        "        zone_id=f'zone_{i}',\n"
        "        payload_hash=f'hash-{i}',\n"
        "    )\n"
    )

    p1 = subprocess.Popen([sys.executable, "-c", openaq_worker], stderr=subprocess.PIPE, stdout=subprocess.PIPE)
    p2 = subprocess.Popen([sys.executable, "-c", openmeteo_worker], stderr=subprocess.PIPE, stdout=subprocess.PIPE)
    out1, err1 = p1.communicate(timeout=30)
    out2, err2 = p2.communicate(timeout=30)

    assert p1.returncode == 0, f"openaq worker failed: {out1!r} {err1!r}"
    assert p2.returncode == 0, f"openmeteo worker failed: {out2!r} {err2!r}"

    final_state = json.loads((bronze_dir / "_state" / "ingestion_state.json").read_text(encoding="utf-8"))
    assert "seed-key" in final_state["seen_dedup_keys"]
    for i in range(5):
        assert str(2000 + i) in final_state["sensor_watermarks"]
        assert f"oaq-key-{i}" in final_state["seen_dedup_keys"]
        assert final_state["forecast_payload_hashes"][f"openmeteo_weather:zone_{i}"] == f"hash-{i}"
    assert list((bronze_dir / "_state").glob(".tmp_*")) == []
