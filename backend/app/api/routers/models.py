"""Model inventory, metadata, and production eligibility endpoints."""

from fastapi import APIRouter, Depends, Query

from backend.app.api.dependencies import (
    get_artifact_store,
    validate_api_model_name,
    validate_api_source_type,
)
from backend.app.api.errors import COMMON_ERROR_RESPONSES
from backend.app.api.schemas import (
    AllModelsCatalogResponse,
    ModelDetailResponse,
    SourceModelsResponse,
)
from backend.app.models.artifacts import ModelArtifactError, ModelArtifactStore, ModelNotFoundError
from backend.app.models.data import VALID_SOURCE_TYPES
from backend.app.models.evaluation import assess_artifact_from_store
from backend.app.monitoring.model_health import evaluate_model_health

router = APIRouter(prefix="/api/v1", tags=["Models"], responses=COMMON_ERROR_RESPONSES)


def _build_model_detail(
    *,
    store: ModelArtifactStore,
    source_type: str,
    model_name: str,
    raise_on_missing: bool = False,
) -> ModelDetailResponse:
    health_summary = evaluate_model_health(
        source_type=source_type,
        models_dir=store.base_dir,
        model_names=(model_name,),
    )
    single = health_summary.models[model_name]

    metadata: dict = {}
    if single.artifact_available and single.metadata_valid:
        try:
            loaded = store.load_artifact(
                source_type=source_type,
                model_name=model_name,
                version="latest",
            )
            metadata = loaded.metadata
        except (ModelNotFoundError, ModelArtifactError):
            metadata = {}
    elif raise_on_missing and not single.artifact_available:
        raise ModelNotFoundError(
            f"No saved artifact found for source_type={source_type!r}, model_name={model_name!r}."
        )

    return ModelDetailResponse(
        model_name=model_name,
        source_type=source_type,  # type: ignore[arg-type]
        status=single.status,
        artifact_exists=single.artifact_available,
        metadata_valid=single.metadata_valid,
        load_succeeded=single.load_succeeded,
        source_type_compatible=single.source_type_compatible,
        feature_compatible=single.feature_compatible,
        has_sufficient_evaluation_evidence=bool(
            single.is_dataset_sufficient and single.has_valid_evaluation
        ),
        production_eligible=single.production_eligible,
        quality_status=single.quality_status,
        pilot_eligible=single.pilot_eligible,
        quality_reasons=single.quality_reasons,
        degradation_status=single.degradation_status,
        model_version=single.model_version,
        training_timestamp_utc=single.training_timestamp_utc,
        horizon_hours=metadata.get("horizon_hours"),
        feature_columns=list(metadata.get("feature_columns") or []),
        zones_trained=single.zones_trained,
        uncovered_zones=single.uncovered_zones,
        data_time_range=metadata.get("data_time_range"),
        dataset_row_counts=metadata.get("dataset_row_counts"),
        evaluation_metrics=metadata.get("evaluation_metrics"),
        warnings=single.warnings,
        errors=single.errors,
    )


def _build_source_models_response(
    *,
    store: ModelArtifactStore,
    source_type: str,
) -> SourceModelsResponse:
    summary = evaluate_model_health(
        source_type=source_type,
        models_dir=store.base_dir,
    )
    detailed_models = {
        mname: _build_model_detail(
            store=store,
            source_type=source_type,
            model_name=mname,
            raise_on_missing=False,
        )
        for mname in summary.models
    }
    return SourceModelsResponse(
        source_type=source_type,  # type: ignore[arg-type]
        status=summary.status,
        models_dir=summary.models_dir,
        available_model_count=summary.available_model_count,
        production_eligible_count=summary.production_eligible_count,
        unhealthy_model_count=summary.unhealthy_model_count,
        degradation_status=summary.degradation_status,
        models=detailed_models,
        warnings=summary.warnings,
        errors=summary.errors,
    )


@router.get(
    "/models",
    response_model=AllModelsCatalogResponse,
    summary="List forecasting models grouped strictly by source_type",
    description=(
        "Inspects saved artifacts separately for ground_observation and model_forecast, "
        "distinguishing existence, loadability, evaluation sufficiency, and production eligibility."
    ),
)
def list_all_models(
    store: ModelArtifactStore = Depends(get_artifact_store),
) -> AllModelsCatalogResponse:
    """Return isolated model inventories across both AirPulse source types."""
    return AllModelsCatalogResponse(
        sources={
            st: _build_source_models_response(store=store, source_type=st)
            for st in VALID_SOURCE_TYPES
        }
    )


@router.get(
    "/models/{source_type}",
    response_model=SourceModelsResponse,
    summary="List forecasting models and readiness for one source_type",
)
def list_models_by_source(
    source_type: str,
    store: ModelArtifactStore = Depends(get_artifact_store),
) -> SourceModelsResponse:
    """Return artifact inventory and health for ground_observation or model_forecast."""
    validated_source = validate_api_source_type(source_type)
    return _build_source_models_response(store=store, source_type=validated_source)


@router.get(
    "/models/{source_type}/{model_name}",
    response_model=ModelDetailResponse,
    summary="Inspect artifact metadata and eligibility for a specific model",
)
def get_model_detail(
    source_type: str,
    model_name: str,
    version: str = Query(default="latest", description="Version check (currently checks latest)."),
    store: ModelArtifactStore = Depends(get_artifact_store),
) -> ModelDetailResponse:
    """Inspect a single `(source_type, model_name)` model artifact."""
    validated_source = validate_api_source_type(source_type)
    validated_model = validate_api_model_name(model_name)
    if version != "latest":
        loaded = store.load_artifact(
            source_type=validated_source,
            model_name=validated_model,
            version=version,
        )
        meta = loaded.metadata
        load_succeeded = hasattr(loaded.estimator, "predict")
        source_ok = meta.get("source_type") == validated_source
        feature_ok = bool(meta.get("feature_columns"))
        eval_test = (meta.get("evaluation_metrics") or {}).get("test")
        has_valid_eval = bool(
            isinstance(eval_test, dict)
            and eval_test.get("mae") is not None
            and eval_test.get("rmse") is not None
        )
        is_sufficient = bool(meta.get("is_dataset_sufficient", False))

        assessment = assess_artifact_from_store(
            store,
            source_type=validated_source,
            model_name=validated_model,
            metadata=meta,
        )
        is_compatible = bool(load_succeeded and source_ok and feature_ok)
        prod_ok = bool(is_compatible and assessment.production_eligible)
        pilot_ok = bool(is_compatible and assessment.pilot_eligible)
        if not is_compatible:
            status_value = "unhealthy"
        elif prod_ok:
            status_value = "healthy"
        elif assessment.quality_status == "early_pilot":
            status_value = "early_pilot"
        elif assessment.quality_status == "benchmark_only":
            status_value = "benchmark_only"
        else:
            status_value = "unvalidated_artifact"
        warnings = list(dict.fromkeys([*list(meta.get("sufficiency_warnings") or []), *assessment.warnings]))
        return ModelDetailResponse(
            model_name=validated_model,
            source_type=validated_source,  # type: ignore[arg-type]
            status=status_value,
            artifact_exists=True,
            metadata_valid=True,
            load_succeeded=load_succeeded,
            source_type_compatible=source_ok,
            feature_compatible=feature_ok,
            has_sufficient_evaluation_evidence=bool(is_sufficient and has_valid_eval),
            production_eligible=prod_ok,
            quality_status=assessment.quality_status,
            pilot_eligible=pilot_ok,
            quality_reasons=assessment.reasons,
            degradation_status=(
                "validated_baseline_available"
                if prod_ok
                else (
                    "pilot_quality_validation_warnings"
                    if pilot_ok
                    else "undetermined_insufficient_ground_truth"
                )
            ),
            model_version=loaded.model_version,
            training_timestamp_utc=meta.get("training_timestamp_utc"),
            horizon_hours=meta.get("horizon_hours"),
            feature_columns=list(meta.get("feature_columns") or []),
            zones_trained=assessment.zones_trained,
            uncovered_zones=assessment.uncovered_zones,
            data_time_range=meta.get("data_time_range"),
            dataset_row_counts=meta.get("dataset_row_counts"),
            evaluation_metrics=meta.get("evaluation_metrics"),
            warnings=warnings,
            errors=[],
        )

    return _build_model_detail(
        store=store,
        source_type=validated_source,
        model_name=validated_model,
        raise_on_missing=True,
    )
