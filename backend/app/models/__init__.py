"""Machine learning forecasting models, evaluation, artifacts, and prediction interface."""

from backend.app.models.artifacts import (
    LoadedModelArtifact,
    ModelArtifactError,
    ModelArtifactStore,
    ModelNotFoundError,
)
from backend.app.models.data import (
    VALID_SOURCE_TYPES,
    DataPreparationSummary,
    ForecastDataError,
    InsufficientDataError,
    SourceTypeError,
    TimeSplitResult,
    chronological_train_val_test_split,
    prepare_forecasting_dataset,
    select_training_features,
    split_dataset_by_source_type,
)
from backend.app.models.estimators import (
    SUPPORTED_MODEL_NAMES,
    PersistenceForecastModel,
    build_model_spec,
)
from backend.app.models.evaluation import (
    assess_dataset_sufficiency,
    compute_regression_metrics,
    compute_zone_metrics,
)
from backend.app.models.predictor import (
    InvalidFeatureInputError,
    PM25Predictor,
    PredictionError,
    PredictionResult,
    SourceTypeMismatchError,
)
from backend.app.models.trainer import (
    ForecastTrainingPipeline,
    SourceTrainingReport,
    TrainedModelOutcome,
    TrainingConfig,
)
from backend.app.models.tracking import (
    MLflowExperimentTracker,
    SourceTrackingSummary,
    TrackedRunSummary,
    experiment_name_for_source,
    resolve_tracking_uri,
)

__all__ = [
    "DataPreparationSummary",
    "ForecastDataError",
    "ForecastTrainingPipeline",
    "InsufficientDataError",
    "InvalidFeatureInputError",
    "LoadedModelArtifact",
    "MLflowExperimentTracker",
    "ModelArtifactError",
    "ModelArtifactStore",
    "ModelNotFoundError",
    "PM25Predictor",
    "PersistenceForecastModel",
    "PredictionError",
    "PredictionResult",
    "SUPPORTED_MODEL_NAMES",
    "SourceTrackingSummary",
    "SourceTrainingReport",
    "SourceTypeError",
    "SourceTypeMismatchError",
    "TimeSplitResult",
    "TrackedRunSummary",
    "TrainedModelOutcome",
    "TrainingConfig",
    "VALID_SOURCE_TYPES",
    "assess_dataset_sufficiency",
    "build_model_spec",
    "chronological_train_val_test_split",
    "compute_regression_metrics",
    "compute_zone_metrics",
    "experiment_name_for_source",
    "prepare_forecasting_dataset",
    "resolve_tracking_uri",
    "select_training_features",
    "split_dataset_by_source_type",
]
