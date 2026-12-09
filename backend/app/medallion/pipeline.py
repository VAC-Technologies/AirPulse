"""End-to-end Medallion (Bronze -> Silver -> Gold) pipeline coordinator."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
import time
import uuid

from sqlalchemy import Engine

from backend.app.config import Settings, get_settings
from backend.app.database.connection import (
    create_db_engine,
    create_session_factory,
    session_scope,
)
from backend.app.database.models import init_db
from backend.app.database.repositories import record_medallion_run
from backend.app.medallion.bronze_reader import read_bronze_batches
from backend.app.medallion.gold_aggregator import GoldAggregationSummary, GoldAggregator
from backend.app.medallion.silver_processor import SilverProcessingSummary, SilverProcessor

logger = logging.getLogger(__name__)


@dataclass
class MedallionPipelineSummary:
    """Structured execution report for one Medallion pipeline run."""

    run_id: str
    started_at_utc: datetime
    completed_at_utc: datetime
    duration_seconds: float
    status: str
    sources: tuple[str, ...] | None
    silver: SilverProcessingSummary = field(default_factory=SilverProcessingSummary)
    gold: GoldAggregationSummary = field(default_factory=GoldAggregationSummary)


class MedallionPipeline:
    """Orchestrates Bronze -> Silver -> Gold database processing idempotently."""

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        bronze_dir: str | Path | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.engine = engine or create_db_engine(self.settings.database_url)
        self.session_factory = create_session_factory(self.engine)
        self.bronze_dir = Path(bronze_dir or self.settings.bronze_data_dir)
        self.silver_processor = SilverProcessor()
        self.gold_aggregator = GoldAggregator()

    def ensure_schema(self) -> None:
        """Create tables if they do not yet exist (handy for local SQLite runs)."""
        init_db(self.engine)

    def run(
        self,
        *,
        sources: Sequence[str] | None = None,
        run_silver: bool = True,
        run_gold: bool = True,
        auto_init_db: bool = False,
    ) -> MedallionPipelineSummary:
        """Execute Bronze -> Silver -> Gold stages and record an audit entry."""
        if auto_init_db:
            self.ensure_schema()

        run_id = uuid.uuid4().hex
        started_at = datetime.now(timezone.utc)
        t0 = time.monotonic()
        selected_sources = tuple(sources) if sources else None

        silver_summary = SilverProcessingSummary()
        gold_summary = GoldAggregationSummary()

        with session_scope(self.session_factory) as session:
            if run_silver:
                read_result = read_bronze_batches(self.bronze_dir, sources=selected_sources)
                silver_summary = self.silver_processor.process_bronze_result(session, read_result)

            if run_gold:
                gold_summary = self.gold_aggregator.aggregate(session, sources=selected_sources)

            completed_at = datetime.now(timezone.utc)
            duration = round(time.monotonic() - t0, 4)

            if (
                run_silver
                and silver_summary.files_scanned > 0
                and silver_summary.files_succeeded == 0
                and silver_summary.files_failed > 0
            ):
                status = "failed"
            elif silver_summary.files_failed > 0 or silver_summary.records_rejected > 0:
                status = "partial_success"
            else:
                status = "success"

            notes = "; ".join(silver_summary.failed_files) if silver_summary.failed_files else None
            record_medallion_run(
                session,
                {
                    "run_id": run_id,
                    "started_at_utc": started_at,
                    "completed_at_utc": completed_at,
                    "duration_seconds": duration,
                    "status": status,
                    "source_filter": ",".join(selected_sources) if selected_sources else None,
                    "bronze_files_scanned": silver_summary.files_scanned,
                    "bronze_files_succeeded": silver_summary.files_succeeded,
                    "bronze_files_failed": silver_summary.files_failed,
                    "silver_records_processed": silver_summary.records_processed,
                    "silver_records_inserted": silver_summary.records_inserted,
                    "silver_records_updated": silver_summary.records_updated,
                    "silver_records_skipped": silver_summary.records_skipped,
                    "silver_records_rejected": silver_summary.records_rejected,
                    "gold_aq_rows_upserted": gold_summary.aq_rows_upserted,
                    "gold_weather_rows_upserted": gold_summary.weather_rows_upserted,
                    "gold_zone_summaries_upserted": gold_summary.zone_summary_rows_upserted,
                    "notes": notes,
                },
            )

        logger.info(
            "Medallion pipeline run %s finished with status=%s in %.3fs.",
            run_id,
            status,
            duration,
        )
        return MedallionPipelineSummary(
            run_id=run_id,
            started_at_utc=started_at,
            completed_at_utc=completed_at,
            duration_seconds=duration,
            status=status,
            sources=selected_sources,
            silver=silver_summary,
            gold=gold_summary,
        )
