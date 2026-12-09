"""SQLAlchemy ORM models for AirPulse Silver, Gold, and Medallion audit tables."""

from datetime import date, datetime, timezone

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Engine,
    Float,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all AirPulse database tables."""


class SilverMeasurement(Base):
    """Cleaned, validated, provenance-preserving Silver layer records."""

    __tablename__ = "silver_measurements"
    __table_args__ = (
        UniqueConstraint("record_key", name="uq_silver_record_key"),
        Index(
            "ix_silver_zone_param_observed",
            "zone_id",
            "parameter",
            "observed_at_utc",
        ),
        Index(
            "ix_silver_source_type_zone_observed",
            "source",
            "source_type",
            "zone_id",
            "observed_at_utc",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    record_key: Mapped[str] = mapped_column(String(64), nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    zone_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    zone_name: Mapped[str] = mapped_column(String(128), nullable=False)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    station_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    station_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    sensor_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    parameter: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    raw_parameter: Mapped[str] = mapped_column(String(64), nullable=False)
    value: Mapped[float | None] = mapped_column(Float, nullable=True)
    unit: Mapped[str | None] = mapped_column(String(32), nullable=True)
    raw_unit: Mapped[str | None] = mapped_column(String(64), nullable=True)
    is_missing: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    validation_status: Mapped[str] = mapped_column(String(32), nullable=False)
    validation_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    observed_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )
    original_timestamp: Mapped[str] = mapped_column(String(64), nullable=False)
    ingestion_timestamp_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    bronze_file: Mapped[str] = mapped_column(String(512), nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )
    updated_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
    )


class SilverRejectedRecord(Base):
    """Idempotent audit log of records that failed Silver validation."""

    __tablename__ = "silver_rejected_records"
    __table_args__ = (
        UniqueConstraint("rejection_key", name="uq_silver_rejection_key"),
        Index("ix_rejected_source_zone", "source", "zone_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    rejection_key: Mapped[str] = mapped_column(String(64), nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    source_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    zone_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    station_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    sensor_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    raw_parameter: Mapped[str | None] = mapped_column(String(64), nullable=True)
    raw_value: Mapped[str | None] = mapped_column(String(255), nullable=True)
    raw_unit: Mapped[str | None] = mapped_column(String(64), nullable=True)
    original_timestamp: Mapped[str | None] = mapped_column(String(64), nullable=True)
    rejection_reason: Mapped[str] = mapped_column(String(255), nullable=False)
    raw_payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    bronze_file: Mapped[str] = mapped_column(String(512), nullable=False)
    ingestion_timestamp_utc: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    processed_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )


class GoldHourlyAirQuality(Base):
    """Analytics-ready hourly air-quality aggregates separated by source and unit."""

    __tablename__ = "gold_hourly_air_quality"
    __table_args__ = (
        UniqueConstraint(
            "zone_id",
            "hour_utc",
            "parameter",
            "unit",
            "source",
            "source_type",
            name="uq_gold_aq_bucket",
        ),
        Index("ix_gold_aq_zone_hour", "zone_id", "hour_utc"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    zone_id: Mapped[str] = mapped_column(String(64), nullable=False)
    zone_name: Mapped[str] = mapped_column(String(128), nullable=False)
    hour_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    parameter: Mapped[str] = mapped_column(String(64), nullable=False)
    unit: Mapped[str] = mapped_column(String(32), nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    avg_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    min_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    measurement_count: Mapped[int] = mapped_column(Integer, nullable=False)
    missing_count: Mapped[int] = mapped_column(Integer, nullable=False)
    expected_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completeness_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    data_quality_flag: Mapped[str] = mapped_column(String(32), nullable=False)
    updated_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
    )


class GoldHourlyWeather(Base):
    """Analytics-ready hourly weather aggregates separated by source and unit."""

    __tablename__ = "gold_hourly_weather"
    __table_args__ = (
        UniqueConstraint(
            "zone_id",
            "hour_utc",
            "parameter",
            "unit",
            "source",
            "source_type",
            name="uq_gold_weather_bucket",
        ),
        Index("ix_gold_weather_zone_hour", "zone_id", "hour_utc"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    zone_id: Mapped[str] = mapped_column(String(64), nullable=False)
    zone_name: Mapped[str] = mapped_column(String(128), nullable=False)
    hour_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    parameter: Mapped[str] = mapped_column(String(64), nullable=False)
    unit: Mapped[str] = mapped_column(String(32), nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    avg_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    min_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    measurement_count: Mapped[int] = mapped_column(Integer, nullable=False)
    missing_count: Mapped[int] = mapped_column(Integer, nullable=False)
    expected_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completeness_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    data_quality_flag: Mapped[str] = mapped_column(String(32), nullable=False)
    updated_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
    )


class GoldZoneSummary(Base):
    """Daily zone-level summary metrics separated by parameter, unit, and source type."""

    __tablename__ = "gold_zone_summaries"
    __table_args__ = (
        UniqueConstraint(
            "zone_id",
            "summary_date_utc",
            "parameter",
            "unit",
            "source",
            "source_type",
            name="uq_gold_zone_summary_bucket",
        ),
        Index("ix_gold_zone_summary_zone_date", "zone_id", "summary_date_utc"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    zone_id: Mapped[str] = mapped_column(String(64), nullable=False)
    zone_name: Mapped[str] = mapped_column(String(128), nullable=False)
    summary_date_utc: Mapped[date] = mapped_column(Date, nullable=False)
    parameter: Mapped[str] = mapped_column(String(64), nullable=False)
    unit: Mapped[str] = mapped_column(String(32), nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    avg_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    min_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    measurement_count: Mapped[int] = mapped_column(Integer, nullable=False)
    missing_count: Mapped[int] = mapped_column(Integer, nullable=False)
    hours_with_data: Mapped[int] = mapped_column(Integer, nullable=False)
    completeness_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    data_quality_flag: Mapped[str] = mapped_column(String(32), nullable=False)
    updated_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
    )


class MedallionRun(Base):
    """Execution audit history for Medallion pipeline runs."""

    __tablename__ = "medallion_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    started_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    completed_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    source_filter: Mapped[str | None] = mapped_column(String(128), nullable=True)
    bronze_files_scanned: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    bronze_files_succeeded: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    bronze_files_failed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    silver_records_processed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    silver_records_inserted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    silver_records_updated: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    silver_records_skipped: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    silver_records_rejected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    gold_aq_rows_upserted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    gold_weather_rows_upserted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    gold_zone_summaries_upserted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


def init_db(engine: Engine) -> None:
    """Create all AirPulse database tables using SQLAlchemy metadata."""
    Base.metadata.create_all(bind=engine)
