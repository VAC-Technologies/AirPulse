"""Consistent FastAPI error types and exception handlers for AirPulse."""

import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from backend.app.models.artifacts import ModelArtifactError, ModelNotFoundError
from backend.app.models.data import (
    ForecastDataError,
    InsufficientDataError,
    SourceTypeError,
)
from backend.app.models.predictor import (
    InvalidFeatureInputError,
    PredictionError,
    SourceTypeMismatchError,
)

logger = logging.getLogger(__name__)


class AirPulseAPIError(Exception):
    """Domain HTTP exception mapped deterministically to ErrorResponse."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or {}


def error_json_response(
    *,
    status_code: int,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    """Build a uniform JSON error response without exposing internal stack traces."""
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "status_code": status_code,
                "details": details or {},
            }
        },
    )


COMMON_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"description": "Invalid zone, source type, model name, or feature request."},
    404: {"description": "Requested model artifact or monitoring report not found."},
    422: {"description": "Request schema or parameter validation failed."},
    503: {"description": "Required data, database, or valid artifact is unavailable."},
    500: {"description": "Unexpected internal server error."},
}


def register_exception_handlers(app: FastAPI) -> None:
    """Attach centralized JSON error handlers onto the FastAPI instance."""

    @app.exception_handler(AirPulseAPIError)
    def handle_api_error(_request: Request, exc: AirPulseAPIError) -> JSONResponse:
        return error_json_response(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            details=exc.details,
        )

    @app.exception_handler(RequestValidationError)
    def handle_validation_error(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid input.")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return error_json_response(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="validation_error",
            message="Request validation failed.",
            details={"errors": sanitized_errors},
        )

    @app.exception_handler(HTTPException)
    def handle_http_exception(_request: Request, exc: HTTPException) -> JSONResponse:
        return error_json_response(
            status_code=exc.status_code,
            code="http_error",
            message=str(exc.detail),
        )

    @app.exception_handler(ModelNotFoundError)
    def handle_model_not_found(_request: Request, exc: ModelNotFoundError) -> JSONResponse:
        return error_json_response(
            status_code=status.HTTP_404_NOT_FOUND,
            code="model_artifact_not_found",
            message=str(exc),
        )

    @app.exception_handler(ModelArtifactError)
    def handle_model_artifact_error(
        _request: Request,
        exc: ModelArtifactError,
    ) -> JSONResponse:
        return error_json_response(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="model_artifact_load_error",
            message=str(exc),
        )

    @app.exception_handler(InsufficientDataError)
    def handle_insufficient_data(
        _request: Request,
        exc: InsufficientDataError,
    ) -> JSONResponse:
        return error_json_response(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="insufficient_data",
            message=str(exc),
        )

    def handle_bad_forecast_input(_request: Request, exc: Exception) -> JSONResponse:
        code = "invalid_source_type" if isinstance(exc, (SourceTypeError, SourceTypeMismatchError)) else "invalid_forecast_input"
        return error_json_response(
            status_code=status.HTTP_400_BAD_REQUEST,
            code=code,
            message=str(exc),
        )

    for exc_type in (
        SourceTypeError,
        SourceTypeMismatchError,
        InvalidFeatureInputError,
        ForecastDataError,
    ):
        app.add_exception_handler(exc_type, handle_bad_forecast_input)

    @app.exception_handler(PredictionError)
    def handle_prediction_error(_request: Request, exc: PredictionError) -> JSONResponse:
        logger.warning("Prediction failed cleanly: %s", exc)
        return error_json_response(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="prediction_failed",
            message=str(exc),
        )

    @app.exception_handler(SQLAlchemyError)
    def handle_database_error(_request: Request, _exc: SQLAlchemyError) -> JSONResponse:
        logger.exception("Database operation failed while serving API request.")
        return error_json_response(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="database_unavailable",
            message="Database query failed or required AirPulse tables are unavailable.",
        )

    @app.exception_handler(Exception)
    def handle_unexpected_error(_request: Request, _exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error during FastAPI request.")
        return error_json_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="internal_server_error",
            message="An unexpected internal server error occurred.",
        )
