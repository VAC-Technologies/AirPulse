"""Versioned model artifact persistence and loading for AirPulse Milestone 5."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any
from uuid import uuid4

import joblib

from backend.app.models.data import VALID_SOURCE_TYPES, validate_source_type


class ModelArtifactError(RuntimeError):
    """Base error for model artifact persistence and validation."""


class ModelNotFoundError(ModelArtifactError):
    """Raised when a requested model artifact or version does not exist."""


@dataclass
class LoadedModelArtifact:
    """Loaded estimator paired with its saved metadata and paths."""

    estimator: Any
    metadata: dict[str, Any]
    artifact_dir: Path
    model_path: Path
    metadata_path: Path

    @property
    def model_name(self) -> str:
        return str(self.metadata["model_name"])

    @property
    def model_version(self) -> str:
        return str(self.metadata["model_version"])

    @property
    def source_type(self) -> str:
        return str(self.metadata["source_type"])


def _atomic_write_text(target_path: Path, content: str) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=".tmp_",
            suffix=target_path.suffix,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
        return target_path
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _atomic_joblib_dump(obj: Any, target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=".tmp_",
            suffix=target_path.suffix,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        joblib.dump(obj, tmp_path)
        os.replace(tmp_path, target_path)
        return target_path
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def generate_model_version(now_utc: datetime | None = None) -> str:
    """Create a deterministic-format unique model version identifier."""
    ts = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return f"v{ts.strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"


class ModelArtifactStore:
    """Manages versioned forecasting model artifacts under `models/<source_type>/<model_name>/`."""

    def __init__(self, base_dir: str | Path = "models") -> None:
        self.base_dir = Path(base_dir)

    def model_root(self, source_type: str, model_name: str) -> Path:
        validated_type = validate_source_type(source_type)
        cleaned_name = str(model_name or "").strip()
        if not cleaned_name:
            raise ModelArtifactError("model_name must be non-empty.")
        return self.base_dir / validated_type / cleaned_name

    def save_artifact(
        self,
        *,
        estimator: Any,
        metadata: dict[str, Any],
        source_type: str,
        model_name: str,
        version: str | None = None,
    ) -> LoadedModelArtifact:
        """Persist a trained estimator and JSON metadata atomically."""
        validated_type = validate_source_type(source_type)
        resolved_version = version or str(metadata.get("model_version") or "").strip()
        if not resolved_version:
            resolved_version = generate_model_version()

        model_dir = self.model_root(validated_type, model_name)
        version_dir = model_dir / resolved_version
        version_dir.mkdir(parents=True, exist_ok=True)

        full_metadata = dict(metadata)
        full_metadata["source_type"] = validated_type
        full_metadata["model_name"] = model_name
        full_metadata["model_version"] = resolved_version

        model_path = _atomic_joblib_dump(estimator, version_dir / "model.joblib")
        metadata_path = _atomic_write_text(
            version_dir / "metadata.json",
            json.dumps(full_metadata, indent=2) + "\n",
        )

        latest_payload = {
            "source_type": validated_type,
            "model_name": model_name,
            "model_version": resolved_version,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_filename": "model.joblib",
            "metadata_filename": "metadata.json",
        }
        _atomic_write_text(model_dir / "latest.json", json.dumps(latest_payload, indent=2) + "\n")

        return LoadedModelArtifact(
            estimator=estimator,
            metadata=full_metadata,
            artifact_dir=version_dir,
            model_path=model_path,
            metadata_path=metadata_path,
        )

    def load_artifact_from_dir(self, artifact_dir: str | Path) -> LoadedModelArtifact:
        """Load a model artifact and its metadata from an explicit version directory."""
        resolved_dir = Path(artifact_dir)
        model_path = resolved_dir / "model.joblib"
        metadata_path = resolved_dir / "metadata.json"
        if not resolved_dir.exists() or not model_path.exists() or not metadata_path.exists():
            raise ModelNotFoundError(
                f"Model artifact directory {str(resolved_dir)!r} is missing model.joblib or metadata.json."
            )
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelArtifactError(
                f"Failed to read metadata at {str(metadata_path)!r}: {exc}"
            ) from exc

        for required_key in (
            "model_name",
            "model_version",
            "source_type",
            "horizon_hours",
            "feature_columns",
        ):
            if required_key not in metadata:
                raise ModelArtifactError(
                    f"Model metadata {str(metadata_path)!r} missing required key {required_key!r}."
                )

        if metadata["source_type"] not in VALID_SOURCE_TYPES:
            raise ModelArtifactError(
                f"Invalid source_type {metadata['source_type']!r} in {str(metadata_path)!r}."
            )

        try:
            estimator = joblib.load(model_path)
        except Exception as exc:
            raise ModelArtifactError(
                f"Failed to load serialized model {str(model_path)!r}: {exc}"
            ) from exc

        return LoadedModelArtifact(
            estimator=estimator,
            metadata=metadata,
            artifact_dir=resolved_dir,
            model_path=model_path,
            metadata_path=metadata_path,
        )

    def load_artifact(
        self,
        *,
        source_type: str,
        model_name: str,
        version: str = "latest",
    ) -> LoadedModelArtifact:
        """Load the latest or specified version of a `(source_type, model_name)` model."""
        validated_type = validate_source_type(source_type)
        model_dir = self.model_root(validated_type, model_name)
        if not model_dir.exists():
            raise ModelNotFoundError(
                f"No trained artifacts found for source_type={validated_type!r}, "
                f"model_name={model_name!r} under {str(self.base_dir)!r}."
            )

        if version == "latest":
            latest_path = model_dir / "latest.json"
            if not latest_path.exists():
                raise ModelNotFoundError(
                    f"No latest.json pointer found for source_type={validated_type!r}, "
                    f"model_name={model_name!r}."
                )
            try:
                latest_data = json.loads(latest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ModelArtifactError(
                    f"Corrupt latest.json at {str(latest_path)!r}: {exc}"
                ) from exc
            resolved_version = str(latest_data.get("model_version") or "").strip()
            if not resolved_version:
                raise ModelArtifactError(
                    f"latest.json at {str(latest_path)!r} does not specify 'model_version'."
                )
        else:
            resolved_version = version

        return self.load_artifact_from_dir(model_dir / resolved_version)
