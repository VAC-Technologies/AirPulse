"""Initial Medallion Silver, Gold, and audit schema.

Revision ID: 0001_initial_medallion
Revises:
Create Date: 2026-12-09 21:45:00+00:00
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0001_initial_medallion"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "silver_measurements",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("record_key", sa.String(length=64), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("zone_id", sa.String(length=64), nullable=False),
        sa.Column("zone_name", sa.String(length=128), nullable=False),
        sa.Column("latitude", sa.Float(), nullable=True),
        sa.Column("longitude", sa.Float(), nullable=True),
        sa.Column("station_id", sa.String(length=64), nullable=True),
        sa.Column("station_name", sa.String(length=255), nullable=True),
        sa.Column("sensor_id", sa.String(length=64), nullable=True),
        sa.Column("parameter", sa.String(length=64), nullable=False),
        sa.Column("raw_parameter", sa.String(length=64), nullable=False),
        sa.Column("value", sa.Float(), nullable=True),
        sa.Column("unit", sa.String(length=32), nullable=True),
        sa.Column("raw_unit", sa.String(length=64), nullable=True),
        sa.Column("is_missing", sa.Boolean(), nullable=False),
        sa.Column("validation_status", sa.String(length=32), nullable=False),
        sa.Column("validation_notes", sa.Text(), nullable=True),
        sa.Column("observed_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("original_timestamp", sa.String(length=64), nullable=False),
        sa.Column("ingestion_timestamp_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("run_id", sa.String(length=64), nullable=False),
        sa.Column("bronze_file", sa.String(length=512), nullable=False),
        sa.Column("created_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("record_key", name="uq_silver_record_key"),
    )
    op.create_index("ix_silver_measurements_observed_at_utc", "silver_measurements", ["observed_at_utc"])
    op.create_index("ix_silver_measurements_parameter", "silver_measurements", ["parameter"])
    op.create_index("ix_silver_measurements_source", "silver_measurements", ["source"])
    op.create_index("ix_silver_measurements_source_type", "silver_measurements", ["source_type"])
    op.create_index("ix_silver_measurements_zone_id", "silver_measurements", ["zone_id"])
    op.create_index(
        "ix_silver_zone_param_observed",
        "silver_measurements",
        ["zone_id", "parameter", "observed_at_utc"],
    )
    op.create_index(
        "ix_silver_source_type_zone_observed",
        "silver_measurements",
        ["source", "source_type", "zone_id", "observed_at_utc"],
    )

    op.create_table(
        "silver_rejected_records",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("rejection_key", sa.String(length=64), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=True),
        sa.Column("zone_id", sa.String(length=64), nullable=True),
        sa.Column("station_id", sa.String(length=64), nullable=True),
        sa.Column("sensor_id", sa.String(length=64), nullable=True),
        sa.Column("raw_parameter", sa.String(length=64), nullable=True),
        sa.Column("raw_value", sa.String(length=255), nullable=True),
        sa.Column("raw_unit", sa.String(length=64), nullable=True),
        sa.Column("original_timestamp", sa.String(length=64), nullable=True),
        sa.Column("rejection_reason", sa.String(length=255), nullable=False),
        sa.Column("raw_payload_json", sa.Text(), nullable=False),
        sa.Column("run_id", sa.String(length=64), nullable=True),
        sa.Column("bronze_file", sa.String(length=512), nullable=False),
        sa.Column("ingestion_timestamp_utc", sa.DateTime(timezone=True), nullable=True),
        sa.Column("processed_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("rejection_key", name="uq_silver_rejection_key"),
    )
    op.create_index("ix_rejected_source_zone", "silver_rejected_records", ["source", "zone_id"])

    op.create_table(
        "gold_hourly_air_quality",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("zone_id", sa.String(length=64), nullable=False),
        sa.Column("zone_name", sa.String(length=128), nullable=False),
        sa.Column("hour_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("parameter", sa.String(length=64), nullable=False),
        sa.Column("unit", sa.String(length=32), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("avg_value", sa.Float(), nullable=True),
        sa.Column("min_value", sa.Float(), nullable=True),
        sa.Column("max_value", sa.Float(), nullable=True),
        sa.Column("measurement_count", sa.Integer(), nullable=False),
        sa.Column("missing_count", sa.Integer(), nullable=False),
        sa.Column("expected_count", sa.Integer(), nullable=True),
        sa.Column("completeness_ratio", sa.Float(), nullable=True),
        sa.Column("data_quality_flag", sa.String(length=32), nullable=False),
        sa.Column("updated_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "zone_id",
            "hour_utc",
            "parameter",
            "unit",
            "source",
            "source_type",
            name="uq_gold_aq_bucket",
        ),
    )
    op.create_index("ix_gold_aq_zone_hour", "gold_hourly_air_quality", ["zone_id", "hour_utc"])

    op.create_table(
        "gold_hourly_weather",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("zone_id", sa.String(length=64), nullable=False),
        sa.Column("zone_name", sa.String(length=128), nullable=False),
        sa.Column("hour_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("parameter", sa.String(length=64), nullable=False),
        sa.Column("unit", sa.String(length=32), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("avg_value", sa.Float(), nullable=True),
        sa.Column("min_value", sa.Float(), nullable=True),
        sa.Column("max_value", sa.Float(), nullable=True),
        sa.Column("measurement_count", sa.Integer(), nullable=False),
        sa.Column("missing_count", sa.Integer(), nullable=False),
        sa.Column("expected_count", sa.Integer(), nullable=True),
        sa.Column("completeness_ratio", sa.Float(), nullable=True),
        sa.Column("data_quality_flag", sa.String(length=32), nullable=False),
        sa.Column("updated_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "zone_id",
            "hour_utc",
            "parameter",
            "unit",
            "source",
            "source_type",
            name="uq_gold_weather_bucket",
        ),
    )
    op.create_index("ix_gold_weather_zone_hour", "gold_hourly_weather", ["zone_id", "hour_utc"])

    op.create_table(
        "gold_zone_summaries",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("zone_id", sa.String(length=64), nullable=False),
        sa.Column("zone_name", sa.String(length=128), nullable=False),
        sa.Column("summary_date_utc", sa.Date(), nullable=False),
        sa.Column("parameter", sa.String(length=64), nullable=False),
        sa.Column("unit", sa.String(length=32), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("avg_value", sa.Float(), nullable=True),
        sa.Column("min_value", sa.Float(), nullable=True),
        sa.Column("max_value", sa.Float(), nullable=True),
        sa.Column("measurement_count", sa.Integer(), nullable=False),
        sa.Column("missing_count", sa.Integer(), nullable=False),
        sa.Column("hours_with_data", sa.Integer(), nullable=False),
        sa.Column("completeness_ratio", sa.Float(), nullable=True),
        sa.Column("data_quality_flag", sa.String(length=32), nullable=False),
        sa.Column("updated_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "zone_id",
            "summary_date_utc",
            "parameter",
            "unit",
            "source",
            "source_type",
            name="uq_gold_zone_summary_bucket",
        ),
    )
    op.create_index(
        "ix_gold_zone_summary_zone_date",
        "gold_zone_summaries",
        ["zone_id", "summary_date_utc"],
    )

    op.create_table(
        "medallion_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.String(length=64), nullable=False),
        sa.Column("started_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("duration_seconds", sa.Float(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("source_filter", sa.String(length=128), nullable=True),
        sa.Column("bronze_files_scanned", sa.Integer(), nullable=False),
        sa.Column("bronze_files_succeeded", sa.Integer(), nullable=False),
        sa.Column("bronze_files_failed", sa.Integer(), nullable=False),
        sa.Column("silver_records_processed", sa.Integer(), nullable=False),
        sa.Column("silver_records_inserted", sa.Integer(), nullable=False),
        sa.Column("silver_records_updated", sa.Integer(), nullable=False),
        sa.Column("silver_records_skipped", sa.Integer(), nullable=False),
        sa.Column("silver_records_rejected", sa.Integer(), nullable=False),
        sa.Column("gold_aq_rows_upserted", sa.Integer(), nullable=False),
        sa.Column("gold_weather_rows_upserted", sa.Integer(), nullable=False),
        sa.Column("gold_zone_summaries_upserted", sa.Integer(), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("run_id", name="uq_medallion_run_id"),
    )


def downgrade() -> None:
    op.drop_table("medallion_runs")
    op.drop_index("ix_gold_zone_summary_zone_date", table_name="gold_zone_summaries")
    op.drop_table("gold_zone_summaries")
    op.drop_index("ix_gold_weather_zone_hour", table_name="gold_hourly_weather")
    op.drop_table("gold_hourly_weather")
    op.drop_index("ix_gold_aq_zone_hour", table_name="gold_hourly_air_quality")
    op.drop_table("gold_hourly_air_quality")
    op.drop_index("ix_rejected_source_zone", table_name="silver_rejected_records")
    op.drop_table("silver_rejected_records")
    op.drop_index("ix_silver_source_type_zone_observed", table_name="silver_measurements")
    op.drop_index("ix_silver_zone_param_observed", table_name="silver_measurements")
    op.drop_index("ix_silver_measurements_zone_id", table_name="silver_measurements")
    op.drop_index("ix_silver_measurements_source_type", table_name="silver_measurements")
    op.drop_index("ix_silver_measurements_source", table_name="silver_measurements")
    op.drop_index("ix_silver_measurements_parameter", table_name="silver_measurements")
    op.drop_index("ix_silver_measurements_observed_at_utc", table_name="silver_measurements")
    op.drop_table("silver_measurements")
