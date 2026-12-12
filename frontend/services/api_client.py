"""Reusable HTTP client communicating exclusively with the AirPulse FastAPI backend."""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx

from frontend.config import FrontendConfig, get_frontend_config
from frontend.utils.data_validation import validate_source_type


@dataclass
class APIResult:
    """Structured outcome returned by AirPulseAPIClient calls without crashing UI."""

    ok: bool
    status_code: int | None
    data: dict[str, Any] | None
    error_code: str | None
    error_message: str | None
    retrieved_at_utc: str


class AirPulseAPIClient:
    """Centralized httpx client wrapping AirPulse FastAPI v1 routes."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        timeout_seconds: float | None = None,
        transport: httpx.BaseTransport | None = None,
        config: FrontendConfig | None = None,
    ) -> None:
        cfg = config or get_frontend_config()
        self.base_url = (base_url or cfg.api_url).rstrip("/")
        self.timeout_seconds = timeout_seconds or cfg.api_timeout_seconds
        self._transport = transport

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> APIResult:
        retrieved_iso = datetime.now(timezone.utc).isoformat()
        cleaned_params = (
            {k: v for k, v in params.items() if v is not None}
            if params is not None
            else None
        )
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                transport=self._transport,
            ) as client:
                response = client.request(
                    method=method,
                    url=path,
                    params=cleaned_params,
                    json=json_body,
                )
        except httpx.TimeoutException:
            return APIResult(
                ok=False,
                status_code=None,
                data=None,
                error_code="api_timeout",
                error_message=(
                    f"Backend request timed out after {self.timeout_seconds:.1f}s ({path})."
                ),
                retrieved_at_utc=retrieved_iso,
            )
        except httpx.RequestError:
            return APIResult(
                ok=False,
                status_code=None,
                data=None,
                error_code="api_unavailable",
                error_message=(
                    f"Unable to reach AirPulse FastAPI backend at {self.base_url}. "
                    "Verify uvicorn is running."
                ),
                retrieved_at_utc=retrieved_iso,
            )

        try:
            payload = response.json()
        except ValueError:
            return APIResult(
                ok=False,
                status_code=response.status_code,
                data=None,
                error_code="invalid_json_response",
                error_message=f"Backend returned non-JSON response (HTTP {response.status_code}).",
                retrieved_at_utc=retrieved_iso,
            )

        if response.is_success:
            if not isinstance(payload, dict):
                return APIResult(
                    ok=False,
                    status_code=response.status_code,
                    data=None,
                    error_code="unexpected_response_shape",
                    error_message="Backend returned an unexpected non-object JSON payload.",
                    retrieved_at_utc=retrieved_iso,
                )
            return APIResult(
                ok=True,
                status_code=response.status_code,
                data=payload,
                error_code=None,
                error_message=None,
                retrieved_at_utc=retrieved_iso,
            )

        err_block = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(err_block, dict):
            err_code = str(err_block.get("code") or f"http_{response.status_code}")
            err_msg = str(err_block.get("message") or f"Request failed (HTTP {response.status_code}).")
        else:
            detail = payload.get("detail") if isinstance(payload, dict) else None
            err_code = f"http_{response.status_code}"
            err_msg = str(detail or f"Request failed with HTTP {response.status_code}.")

        return APIResult(
            ok=False,
            status_code=response.status_code,
            data=payload if isinstance(payload, dict) else None,
            error_code=err_code,
            error_message=err_msg,
            retrieved_at_utc=retrieved_iso,
        )

    def get_health(self) -> APIResult:
        return self._request("GET", "/api/v1/health")

    def get_zones(self) -> APIResult:
        return self._request("GET", "/api/v1/zones")

    def get_data_coverage(self) -> APIResult:
        return self._request("GET", "/api/v1/data/coverage")

    def get_data_observations(
        self,
        *,
        zone_id: str | None = None,
        source_type: str | None = None,
        limit_hours: int = 48,
    ) -> APIResult:
        if source_type is not None:
            validate_source_type(source_type)
        return self._request(
            "GET",
            "/api/v1/data/observations",
            params={
                "zone_id": zone_id,
                "source_type": source_type,
                "limit_hours": limit_hours,
            },
        )

    def get_models(self, *, source_type: str | None = None) -> APIResult:
        if source_type is not None:
            validated = validate_source_type(source_type)
            return self._request("GET", f"/api/v1/models/{validated}")
        return self._request("GET", "/api/v1/models")

    def get_model_detail(self, *, source_type: str, model_name: str) -> APIResult:
        validated = validate_source_type(source_type)
        return self._request("GET", f"/api/v1/models/{validated}/{model_name}")

    def get_zone_forecast(
        self,
        *,
        zone_id: str,
        source_type: str,
        model_name: str = "random_forest",
        model_version: str = "latest",
        horizon_hours: int = 3,
        evaluation_only: bool = False,
    ) -> APIResult:
        validated = validate_source_type(source_type)
        params: dict[str, Any] = {
            "source_type": validated,
            "model_name": model_name,
            "model_version": model_version,
            "horizon_hours": horizon_hours,
        }
        if evaluation_only:
            params["evaluation_only"] = "true"
        return self._request(
            "GET",
            f"/api/v1/forecast/{zone_id}",
            params=params,
        )

    def post_forecast(
        self,
        *,
        zone_id: str,
        source_type: str,
        model_name: str = "random_forest",
        horizon_hours: int = 3,
        features: dict[str, Any] | None = None,
        timestamp_utc: str | None = None,
        evaluation_only: bool = False,
    ) -> APIResult:
        validated = validate_source_type(source_type)
        body: dict[str, Any] = {
            "zone_id": zone_id,
            "source_type": validated,
            "model_name": model_name,
            "horizon_hours": horizon_hours,
        }
        if evaluation_only:
            body["evaluation_only"] = True
        if features is not None:
            body["features"] = features
        if timestamp_utc is not None:
            body["timestamp_utc"] = timestamp_utc
        return self._request("POST", "/api/v1/forecast", json_body=body)

    def get_monitoring_latest(self, *, source_type: str | None = None) -> APIResult:
        if source_type is not None:
            validated = validate_source_type(source_type)
            return self._request("GET", f"/api/v1/monitoring/latest/{validated}")
        return self._request("GET", "/api/v1/monitoring/latest")

    def get_monitoring_history(
        self,
        *,
        source_type: str | None = None,
        limit: int = 20,
    ) -> APIResult:
        if source_type is not None:
            validate_source_type(source_type)
        return self._request(
            "GET",
            "/api/v1/monitoring/history",
            params={"source_type": source_type, "limit": limit},
        )
