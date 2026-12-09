"""Idempotent SQLAlchemy repository operations for Silver, Gold, and audit tables."""

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from backend.app.database.models import (
    GoldHourlyAirQuality,
    GoldHourlyWeather,
    GoldZoneSummary,
    MedallionRun,
    SilverMeasurement,
    SilverRejectedRecord,
)

_CHUNK_SIZE = 200


def _ensure_utc(dt: datetime | None) -> datetime | None:
    """Ensure datetimes read from SQLite or PostgreSQL are timezone-aware UTC."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _dialect_insert(session: Session, model: type[Any]):
    """Return dialect-specific INSERT statement supporting ON CONFLICT."""
    dialect_name = session.bind.dialect.name if session.bind is not None else "sqlite"
    if dialect_name == "postgresql":
        return pg_insert(model)
    if dialect_name == "sqlite":
        return sqlite_insert(model)
    raise ValueError(f"Unsupported database dialect for idempotent upsert: {dialect_name}")


def _chunks(items: Sequence[dict[str, Any]], size: int = _CHUNK_SIZE):
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def upsert_silver_measurements(
    session: Session,
    rows: Sequence[dict[str, Any]],
) -> tuple[int, int, int]:
    """Idempotently insert or update Silver measurements.

    - Exact duplicate deliveries (same or older `ingestion_timestamp_utc`) are
      skipped without modification.
    - Model forecasts (`model_forecast`) update when a newer Bronze
      `ingestion_timestamp_utc` arrives for the same natural `record_key`.
    - Ground observations (`ground_observation`) ignore identical duplicates and
      only update if a newer `ingestion_timestamp_utc` supplies a corrected
      value, unit, or missingness state.

    Returns:
        Tuple of (inserted_count, updated_count, skipped_count).
    """
    if not rows:
        return 0, 0, 0

    # Intra-batch deduplication by record_key (keep newest ingestion_timestamp_utc)
    deduped_by_key: dict[str, dict[str, Any]] = {}
    intra_batch_skipped = 0
    for row in rows:
        key = row["record_key"]
        existing_in_batch = deduped_by_key.get(key)
        if existing_in_batch is None:
            deduped_by_key[key] = row
        else:
            intra_batch_skipped += 1
            inc_ts = _ensure_utc(row["ingestion_timestamp_utc"])
            prev_ts = _ensure_utc(existing_in_batch["ingestion_timestamp_utc"])
            if inc_ts is not None and prev_ts is not None and inc_ts > prev_ts:
                deduped_by_key[key] = row

    keys = list(deduped_by_key.keys())
    existing_map: dict[str, tuple[datetime, float | None, str | None, bool]] = {}
    for idx in range(0, len(keys), _CHUNK_SIZE):
        key_chunk = keys[idx : idx + _CHUNK_SIZE]
        stmt = select(
            SilverMeasurement.record_key,
            SilverMeasurement.ingestion_timestamp_utc,
            SilverMeasurement.value,
            SilverMeasurement.unit,
            SilverMeasurement.is_missing,
        ).where(SilverMeasurement.record_key.in_(key_chunk))
        for rec_key, ing_ts, val, unit, is_missing in session.execute(stmt):
            normalized_ts = _ensure_utc(ing_ts)
            if normalized_ts is not None:
                existing_map[rec_key] = (normalized_ts, val, unit, is_missing)

    to_insert: list[dict[str, Any]] = []
    to_update: list[dict[str, Any]] = []
    skipped = intra_batch_skipped

    for key, row in deduped_by_key.items():
        existing_info = existing_map.get(key)
        if existing_info is None:
            to_insert.append(row)
            continue

        existing_ts, existing_val, existing_unit, existing_missing = existing_info
        incoming_ts = _ensure_utc(row["ingestion_timestamp_utc"])
        if incoming_ts is None or incoming_ts <= existing_ts:
            skipped += 1
            continue

        if row.get("source_type") == "model_forecast":
            to_update.append(row)
            continue

        # Allow newer legitimate ground-observation corrections (e.g., null backfill or revised value)
        if (
            row.get("source_type") == "ground_observation"
            and (
                row.get("value") != existing_val
                or row.get("unit") != existing_unit
                or bool(row.get("is_missing")) != bool(existing_missing)
            )
        ):
            updated_row = dict(row)
            note = updated_row.get("validation_notes")
            correction_note = "Updated from newer provider observation."
            updated_row["validation_notes"] = (
                f"{note}; {correction_note}" if note else correction_note
            )
            to_update.append(updated_row)
            continue

        skipped += 1

    if to_insert:
        for chunk in _chunks(to_insert):
            stmt = _dialect_insert(session, SilverMeasurement).values(chunk)
            stmt = stmt.on_conflict_do_nothing(index_elements=["record_key"])
            session.execute(stmt)

    if to_update:
        now_utc = datetime.now(timezone.utc)
        for chunk in _chunks(to_update):
            stmt = _dialect_insert(session, SilverMeasurement).values(chunk)
            stmt = stmt.on_conflict_do_update(
                index_elements=["record_key"],
                set_={
                    "value": stmt.excluded.value,
                    "unit": stmt.excluded.unit,
                    "raw_unit": stmt.excluded.raw_unit,
                    "is_missing": stmt.excluded.is_missing,
                    "validation_status": stmt.excluded.validation_status,
                    "validation_notes": stmt.excluded.validation_notes,
                    "ingestion_timestamp_utc": stmt.excluded.ingestion_timestamp_utc,
                    "run_id": stmt.excluded.run_id,
                    "bronze_file": stmt.excluded.bronze_file,
                    "updated_at_utc": now_utc,
                },
            )
            session.execute(stmt)

    return len(to_insert), len(to_update), skipped


def insert_rejected_records(
    session: Session,
    rows: Sequence[dict[str, Any]],
) -> tuple[int, int]:
    """Idempotently persist rejected Silver records using `rejection_key`.

    Returns:
        Tuple of (inserted_count, skipped_count).
    """
    if not rows:
        return 0, 0

    deduped: dict[str, dict[str, Any]] = {}
    intra_skipped = 0
    for row in rows:
        key = row["rejection_key"]
        if key in deduped:
            intra_skipped += 1
        else:
            deduped[key] = row

    keys = list(deduped.keys())
    existing_keys: set[str] = set()
    for idx in range(0, len(keys), _CHUNK_SIZE):
        key_chunk = keys[idx : idx + _CHUNK_SIZE]
        stmt = select(SilverRejectedRecord.rejection_key).where(
            SilverRejectedRecord.rejection_key.in_(key_chunk)
        )
        existing_keys.update(session.scalars(stmt).all())

    to_insert = [row for key, row in deduped.items() if key not in existing_keys]
    skipped = intra_skipped + (len(deduped) - len(to_insert))

    for chunk in _chunks(to_insert):
        stmt = _dialect_insert(session, SilverRejectedRecord).values(chunk)
        stmt = stmt.on_conflict_do_nothing(index_elements=["rejection_key"])
        session.execute(stmt)

    return len(to_insert), skipped


def _upsert_gold_table(
    session: Session,
    model: type[Any],
    rows: Sequence[dict[str, Any]],
    *,
    conflict_columns: list[str],
    update_columns: list[str],
) -> int:
    """Shared dialect-aware Gold aggregate upsert helper."""
    if not rows:
        return 0

    now_utc = datetime.now(timezone.utc)
    prepared = [{**row, "updated_at_utc": now_utc} for row in rows]
    for chunk in _chunks(prepared):
        stmt = _dialect_insert(session, model).values(chunk)
        update_mapping = {col: getattr(stmt.excluded, col) for col in update_columns}
        update_mapping["updated_at_utc"] = now_utc
        stmt = stmt.on_conflict_do_update(
            index_elements=conflict_columns,
            set_=update_mapping,
        )
        session.execute(stmt)
    return len(prepared)


def upsert_gold_hourly_air_quality(session: Session, rows: Sequence[dict[str, Any]]) -> int:
    """Idempotently upsert Gold hourly air-quality aggregate rows."""
    return _upsert_gold_table(
        session,
        GoldHourlyAirQuality,
        rows,
        conflict_columns=["zone_id", "hour_utc", "parameter", "unit", "source", "source_type"],
        update_columns=[
            "zone_name",
            "avg_value",
            "min_value",
            "max_value",
            "measurement_count",
            "missing_count",
            "expected_count",
            "completeness_ratio",
            "data_quality_flag",
        ],
    )


def upsert_gold_hourly_weather(session: Session, rows: Sequence[dict[str, Any]]) -> int:
    """Idempotently upsert Gold hourly weather aggregate rows."""
    return _upsert_gold_table(
        session,
        GoldHourlyWeather,
        rows,
        conflict_columns=["zone_id", "hour_utc", "parameter", "unit", "source", "source_type"],
        update_columns=[
            "zone_name",
            "avg_value",
            "min_value",
            "max_value",
            "measurement_count",
            "missing_count",
            "expected_count",
            "completeness_ratio",
            "data_quality_flag",
        ],
    )


def upsert_gold_zone_summaries(session: Session, rows: Sequence[dict[str, Any]]) -> int:
    """Idempotently upsert Gold daily zone-level summary rows."""
    return _upsert_gold_table(
        session,
        GoldZoneSummary,
        rows,
        conflict_columns=[
            "zone_id",
            "summary_date_utc",
            "parameter",
            "unit",
            "source",
            "source_type",
        ],
        update_columns=[
            "zone_name",
            "avg_value",
            "min_value",
            "max_value",
            "measurement_count",
            "missing_count",
            "hours_with_data",
            "completeness_ratio",
            "data_quality_flag",
        ],
    )


def record_medallion_run(session: Session, run_data: dict[str, Any]) -> MedallionRun:
    """Persist a Medallion execution audit record."""
    run_record = MedallionRun(**run_data)
    session.add(run_record)
    session.flush()
    return run_record


def fetch_gold_hourly_air_quality(
    session: Session,
    *,
    sources: Sequence[str] | None = None,
    source_types: Sequence[str] | None = None,
    zones: Sequence[str] | None = None,
    parameters: Sequence[str] | None = None,
) -> list[GoldHourlyAirQuality]:
    """Query Gold hourly air-quality records with optional deterministic filters."""
    stmt = select(GoldHourlyAirQuality)
    if sources:
        stmt = stmt.where(GoldHourlyAirQuality.source.in_(list(sources)))
    if source_types:
        stmt = stmt.where(GoldHourlyAirQuality.source_type.in_(list(source_types)))
    if zones:
        stmt = stmt.where(GoldHourlyAirQuality.zone_id.in_(list(zones)))
    if parameters:
        stmt = stmt.where(GoldHourlyAirQuality.parameter.in_(list(parameters)))
    stmt = stmt.order_by(
        GoldHourlyAirQuality.zone_id,
        GoldHourlyAirQuality.source,
        GoldHourlyAirQuality.source_type,
        GoldHourlyAirQuality.parameter,
        GoldHourlyAirQuality.hour_utc,
    )
    return list(session.scalars(stmt).all())


def fetch_gold_hourly_weather(
    session: Session,
    *,
    sources: Sequence[str] | None = None,
    source_types: Sequence[str] | None = None,
    zones: Sequence[str] | None = None,
    parameters: Sequence[str] | None = None,
) -> list[GoldHourlyWeather]:
    """Query Gold hourly weather records with optional deterministic filters."""
    stmt = select(GoldHourlyWeather)
    if sources:
        stmt = stmt.where(GoldHourlyWeather.source.in_(list(sources)))
    if source_types:
        stmt = stmt.where(GoldHourlyWeather.source_type.in_(list(source_types)))
    if zones:
        stmt = stmt.where(GoldHourlyWeather.zone_id.in_(list(zones)))
    if parameters:
        stmt = stmt.where(GoldHourlyWeather.parameter.in_(list(parameters)))
    stmt = stmt.order_by(
        GoldHourlyWeather.zone_id,
        GoldHourlyWeather.source,
        GoldHourlyWeather.source_type,
        GoldHourlyWeather.parameter,
        GoldHourlyWeather.hour_utc,
    )
    return list(session.scalars(stmt).all())


def fetch_gold_zone_summaries(
    session: Session,
    *,
    sources: Sequence[str] | None = None,
    source_types: Sequence[str] | None = None,
    zones: Sequence[str] | None = None,
) -> list[GoldZoneSummary]:
    """Query Gold daily zone summaries ordered deterministically."""
    stmt = select(GoldZoneSummary)
    if sources:
        stmt = stmt.where(GoldZoneSummary.source.in_(list(sources)))
    if source_types:
        stmt = stmt.where(GoldZoneSummary.source_type.in_(list(source_types)))
    if zones:
        stmt = stmt.where(GoldZoneSummary.zone_id.in_(list(zones)))
    stmt = stmt.order_by(
        GoldZoneSummary.zone_id,
        GoldZoneSummary.summary_date_utc,
        GoldZoneSummary.parameter,
        GoldZoneSummary.source,
        GoldZoneSummary.source_type,
    )
    return list(session.scalars(stmt).all())


def fetch_silver_quality_overview(session: Session) -> dict[str, Any]:
    """Read lightweight Silver record, rejected, and Medallion duplicate/skip counts."""
    silver_total = session.scalar(select(func.count()).select_from(SilverMeasurement)) or 0
    silver_missing = (
        session.scalar(
            select(func.count())
            .select_from(SilverMeasurement)
            .where(SilverMeasurement.is_missing.is_(True))
        )
        or 0
    )
    rejected_total = session.scalar(select(func.count()).select_from(SilverRejectedRecord)) or 0
    duplicates_skipped_total = (
        session.scalar(select(func.coalesce(func.sum(MedallionRun.silver_records_skipped), 0)))
        or 0
    )
    return {
        "silver_total_rows": int(silver_total),
        "silver_missing_rows": int(silver_missing),
        "silver_rejected_rows": int(rejected_total),
        "medallion_duplicates_skipped_total": int(duplicates_skipped_total),
    }
