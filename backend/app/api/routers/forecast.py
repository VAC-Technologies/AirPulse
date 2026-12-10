"""PM2.5 3-hour forecasting endpoints backed by PM25Predictor and M4 features."""

from typing import Any

from fastapi import APIRouter, Depends, Query, status
import pandas as pd
from sqlalchemy import Engine

from backend.app.api.dependencies import (
    get_app_settings,
    get_artifact_store,
    get_db_engine,
    validate_api_model_name,
    validate_api_source_type,
    validate_zone_id,
)
from backend.app.api.errors import COMMON_ERROR_RESPONSES, AirPulseAPIError
from backend.app.api.schemas import ForecastRequest, ForecastResponse
from backend.app.config import Settings
from backend.app.features.pipeline import FeatureEngineeringPipeline
from backend.app.models.artifacts import ModelArtifactStore
from backend.app.models.data import InsufficientDataError
from backend.app.models.predictor import InvalidFeatureInputError, PM25Predictor

router = APIRouter(prefix="/api/v1", tags=["Forecasting"], responses=COMMON_ERROR_RESPONSES)

_SUPPORTED_HORIZON_HOURS = 3


def _validate_horizon(horizon_hours: int) -> int:
    if horizon_hours != _SUPPORTED_HORIZON_HOURS:
        raise AirPulseAPIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="unsupported_horizon",
            message=(
                f"Unsupported forecast horizon {horizon_hours}h; "
                f"only {_SUPPORTED_HORIZON_HOURS}h forecasts are supported."
            ),
            details={"supported_horizon_hours": _SUPPORTED_HORIZON_HOURS},
        )
    return horizon_hours


def _select_gold_feature_row(
    *,
    engine: Engine,
    settings: Settings,
    zone_id: str,
    source_type: str,
    horizon_hours: int,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    fp = FeatureEngineeringPipeline(engine=engine, settings=settings)
    result = fp.build(
        source_types=(source_type,),
        zones=(zone_id,),
        horizon_hours=horizon_hours,
        drop_missing_target=False,
        save_outputs=False,
    )
    df = result.dataframe
    if df.empty:
        raise InsufficientDataError(
            f"No Gold PM2.5 feature rows are available for zone_id={zone_id!r}, "
            f"source_type={source_type!r}."
        )

    scoped = df[
        (df["zone_id"].astype(str) == zone_id)
        & (df["aq_source_type"].astype(str) == source_type)
    ].copy()
    if scoped.empty:
        raise InsufficientDataError(
            f"No Gold feature rows matched zone_id={zone_id!r}, source_type={source_type!r}."
        )

    scoped["timestamp_utc"] = pd.to_datetime(scoped["timestamp_utc"], utc=True, errors="coerce")
    scoped = scoped.dropna(subset=["timestamp_utc"]).sort_values("timestamp_utc")
    if scoped.empty:
        raise InsufficientDataError(
            f"No valid timestamp rows exist in Gold features for zone_id={zone_id!r}."
        )

    if timestamp_utc is not None:
        parsed_ts = pd.to_datetime(timestamp_utc, utc=True, errors="coerce")
        if pd.isna(parsed_ts):
            raise InvalidFeatureInputError(f"Invalid timestamp_utc parameter: {timestamp_utc!r}.")
        matched = scoped[scoped["timestamp_utc"] == parsed_ts]
        if matched.empty:
            raise InsufficientDataError(
                f"No feature row found at timestamp_utc={parsed_ts.isoformat()} for "
                f"zone_id={zone_id!r}, source_type={source_type!r}."
            )
        selected = matched.iloc[-1]
    else:
        selected = scoped.iloc[-1]

    return selected.to_dict()


def _to_forecast_response(
    *,
    predictor: PM25Predictor,
    row: dict[str, Any],
    feature_source: str,
) -> ForecastResponse:
    prediction = predictor.predict_one(row)
    artifact_meta = predictor.metadata
    eval_test = (artifact_meta.get("evaluation_metrics") or {}).get("test")
    has_valid_eval = bool(
        isinstance(eval_test, dict)
        and eval_test.get("mae") is not None
        and eval_test.get("rmse") is not None
    )
    production_eligible = bool(
        artifact_meta.get("is_dataset_sufficient", False) and has_valid_eval
    )
    warnings = list(prediction.metadata.get("warnings") or [])

    return ForecastResponse(
        zone_id=prediction.zone_id,
        origin_timestamp_utc=prediction.origin_timestamp_utc,
        prediction_timestamp_utc=prediction.prediction_timestamp_utc,
        horizon_hours=prediction.horizon_hours,
        source_type=prediction.source_type,  # type: ignore[arg-type]
        predicted_pm2_5=prediction.predicted_pm2_5,
        unit=prediction.unit,
        model_name=prediction.model_name,
        model_version=prediction.model_version,
        production_eligible=production_eligible,
        feature_source=feature_source,
        warnings=warnings,
        metadata=prediction.metadata,
    )


@router.get(
    "/forecast/{zone}",
    response_model=ForecastResponse,
    summary="Generate a 3-hour PM2.5 forecast from latest Gold features for a zone",
    description=(
        "Builds M4 features read-only from Gold tables for the requested zone and source_type, "
        "loads the requested model artifact without silent substitution, and returns a +3h forecast."
    ),
)
def get_zone_forecast(
    zone: str,
    source_type: str = Query(
        ...,
        description="Required strict source classification: ground_observation or model_forecast.",
    ),
    model_name: str = Query(
        default="random_forest",
        description="Forecasting model to run: persistence, linear_regression, or random_forest.",
    ),
    model_version: str = Query(
        default="latest",
        description="Artifact version identifier or 'latest'.",
    ),
    horizon_hours: int = Query(
        default=_SUPPORTED_HORIZON_HOURS,
        description="Forecast horizon in hours (3h supported).",
    ),
    timestamp_utc: str | None = Query(
        default=None,
        description="Optional exact UTC origin timestamp (defaults to latest available row).",
    ),
    settings: Settings = Depends(get_app_settings),
    engine: Engine = Depends(get_db_engine),
    store: ModelArtifactStore = Depends(get_artifact_store),
) -> ForecastResponse:
    """Serve a +3h PM2.5 forecast using Gold DB features and a saved M5 artifact."""
    validated_zone = validate_zone_id(zone)
    validated_source = validate_api_source_type(source_type)
    validated_model = validate_api_model_name(model_name)
    validated_horizon = _validate_horizon(horizon_hours)

    artifact = store.load_artifact(
        source_type=validated_source,
        model_name=validated_model,
        version=model_version,
    )
    predictor = PM25Predictor(artifact)
    if predictor.horizon_hours != validated_horizon:
        raise AirPulseAPIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="horizon_mismatch",
            message=(
                f"Loaded artifact predicts {predictor.horizon_hours}h ahead, "
                f"which does not match requested {validated_horizon}h."
            ),
        )

    row = _select_gold_feature_row(
        engine=engine,
        settings=settings,
        zone_id=validated_zone,
        source_type=validated_source,
        horizon_hours=validated_horizon,
        timestamp_utc=timestamp_utc,
    )
    return _to_forecast_response(
        predictor=predictor,
        row=row,
        feature_source="gold_database",
    )


@router.post(
    "/forecast",
    response_model=ForecastResponse,
    summary="Generate a 3-hour PM2.5 forecast from supplied features or Gold DB",
    description=(
        "Validates zone, source_type, model selection, and input features strictly before "
        "calling PM25Predictor. Never mixes ground_observation and model_forecast inputs."
    ),
)
def post_forecast(
    payload: ForecastRequest,
    settings: Settings = Depends(get_app_settings),
    engine: Engine = Depends(get_db_engine),
    store: ModelArtifactStore = Depends(get_artifact_store),
) -> ForecastResponse:
    """Serve a +3h PM2.5 forecast from a structured JSON request."""
    validated_zone = validate_zone_id(payload.zone_id)
    validated_source = validate_api_source_type(payload.source_type)
    validated_model = validate_api_model_name(payload.model_name)
    validated_horizon = _validate_horizon(payload.horizon_hours)

    artifact = store.load_artifact(
        source_type=validated_source,
        model_name=validated_model,
        version=payload.model_version,
    )
    predictor = PM25Predictor(artifact)
    if predictor.horizon_hours != validated_horizon:
        raise AirPulseAPIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="horizon_mismatch",
            message=(
                f"Loaded artifact predicts {predictor.horizon_hours}h ahead, "
                f"which does not match requested {validated_horizon}h."
            ),
        )

    if payload.features is not None:
        row = dict(payload.features)
        if "zone_id" in row and str(row["zone_id"]).strip() != validated_zone:
            raise AirPulseAPIError(
                status_code=status.HTTP_400_BAD_REQUEST,
                code="zone_mismatch",
                message=(
                    f"features.zone_id={row['zone_id']!r} conflicts with payload.zone_id={validated_zone!r}."
                ),
            )
        row.setdefault("zone_id", validated_zone)
        row.setdefault("aq_source_type", validated_source)
        if payload.timestamp_utc and "timestamp_utc" not in row:
            row["timestamp_utc"] = payload.timestamp_utc
        feature_source = "request_payload"
    else:
        row = _select_gold_feature_row(
            engine=engine,
            settings=settings,
            zone_id=validated_zone,
            source_type=validated_source,
            horizon_hours=validated_horizon,
            timestamp_utc=payload.timestamp_utc,
        )
        feature_source = "gold_database"

    return _to_forecast_response(
        predictor=predictor,
        row=row,
        feature_source=feature_source,
    )
