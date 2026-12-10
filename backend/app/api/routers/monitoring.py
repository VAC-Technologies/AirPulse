"""Model monitoring report endpoints backed by M7 ModelMonitoringService."""

from fastapi import APIRouter, Depends, Query, status

from backend.app.api.dependencies import get_monitoring_service, validate_api_source_type
from backend.app.api.errors import COMMON_ERROR_RESPONSES, AirPulseAPIError
from backend.app.api.schemas import (
    MonitoringHistoryItem,
    MonitoringHistoryResponse,
    MonitoringLatestAllResponse,
    MonitoringReportResponse,
)
from backend.app.models.data import VALID_SOURCE_TYPES
from backend.app.monitoring.service import ModelMonitoringService

router = APIRouter(prefix="/api/v1", tags=["Monitoring"], responses=COMMON_ERROR_RESPONSES)


@router.get(
    "/monitoring/latest",
    response_model=MonitoringLatestAllResponse,
    summary="Read latest saved M7 monitoring reports",
    description=(
        "Reads persisted M7 monitoring JSON snapshots cleanly without triggering expensive "
        "recomputations on dashboard requests. Keeps ground_observation and model_forecast separate."
    ),
)
def get_latest_monitoring(
    source_type: str | None = Query(
        default=None,
        description="Optional source filter: ground_observation or model_forecast.",
    ),
    service: ModelMonitoringService = Depends(get_monitoring_service),
) -> MonitoringLatestAllResponse:
    """Return latest persisted M7 monitoring reports for all or one source_type."""
    targets = (validate_api_source_type(source_type),) if source_type is not None else VALID_SOURCE_TYPES
    reports: dict[str, MonitoringReportResponse] = {}
    missing: list[str] = []

    for st in targets:
        raw = service.load_latest_report(source_type=st)
        if raw is None:
            missing.append(st)
        else:
            reports[st] = MonitoringReportResponse(**raw)

    if not reports:
        raise AirPulseAPIError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="monitoring_report_not_found",
            message=(
                f"No saved monitoring reports found for {list(targets)}. "
                "Run scripts/run_monitoring.py first."
            ),
            details={"missing_sources": missing},
        )

    return MonitoringLatestAllResponse(reports=reports, missing_sources=missing)


@router.get(
    "/monitoring/latest/{source_type}",
    response_model=MonitoringReportResponse,
    summary="Read the latest saved M7 monitoring report for a single source_type",
)
def get_latest_monitoring_by_source(
    source_type: str,
    service: ModelMonitoringService = Depends(get_monitoring_service),
) -> MonitoringReportResponse:
    """Return latest persisted M7 monitoring snapshot for one source_type."""
    validated_source = validate_api_source_type(source_type)
    raw = service.load_latest_report(source_type=validated_source)
    if raw is None:
        raise AirPulseAPIError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="monitoring_report_not_found",
            message=(
                f"No saved monitoring report found for source_type={validated_source!r}. "
                "Run scripts/run_monitoring.py first."
            ),
            details={"source_type": validated_source},
        )
    return MonitoringReportResponse(**raw)


@router.get(
    "/monitoring/history",
    response_model=MonitoringHistoryResponse,
    summary="List recent saved M7 monitoring snapshots",
)
def get_monitoring_history(
    source_type: str | None = Query(
        default=None,
        description="Optional filter: ground_observation or model_forecast.",
    ),
    limit: int = Query(default=20, ge=1, le=100, description="Maximum history items to return."),
    service: ModelMonitoringService = Depends(get_monitoring_service),
) -> MonitoringHistoryResponse:
    """List saved M7 monitoring report summaries ordered newest first."""
    validated_source = validate_api_source_type(source_type) if source_type is not None else None
    items = service.list_monitoring_reports(source_type=validated_source, limit=limit)
    parsed_items = [MonitoringHistoryItem(**item) for item in items if "error" not in item]
    return MonitoringHistoryResponse(
        count=len(parsed_items),
        source_type_filter=validated_source,
        reports=parsed_items,
    )
