"""Forecasting model builders for AirPulse Milestone 5."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SUPPORTED_MODEL_NAMES: tuple[str, ...] = (
    "persistence",
    "linear_regression",
    "random_forest",
)


class PersistenceForecastModel:
    """Baseline PM2.5 forecaster predicting future values from latest `pm2_5_current`."""

    def __init__(self, source_column: str = "pm2_5_current") -> None:
        self.source_column = source_column
        self.is_fitted_: bool = False

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "PersistenceForecastModel":
        """Validate required persistence column without memorizing target leakage."""
        if self.source_column not in X.columns:
            raise ValueError(f"Missing required column {self.source_column!r} for persistence fit.")
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict PM2.5 concentration as the latest observed `pm2_5_current`."""
        if not self.is_fitted_:
            raise RuntimeError("PersistenceForecastModel must be fitted before calling predict().")
        if self.source_column not in X.columns:
            raise ValueError(f"Missing required column {self.source_column!r} for prediction.")
        values = pd.to_numeric(X[self.source_column], errors="coerce").to_numpy(dtype=np.float64)
        if np.isnan(values).any() or not np.isfinite(values).all():
            raise ValueError(
                f"Input column {self.source_column!r} contains missing or non-finite values."
            )
        return values


@dataclass(frozen=True)
class ModelSpec:
    """Model metadata and scikit-learn pipeline factory output."""

    name: str
    estimator: Any
    config: dict[str, Any]


def _build_preprocessor(
    *,
    categorical_features: list[str],
    numeric_features: list[str],
    scale_numeric: bool,
) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, Any, list[str]]] = [
        ("numeric", Pipeline(steps=numeric_steps), list(numeric_features)),
    ]
    if categorical_features:
        cat_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("categorical", cat_pipeline, list(categorical_features)))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_model_spec(
    model_name: str,
    *,
    categorical_features: list[str],
    numeric_features: list[str],
    random_seed: int = 42,
) -> ModelSpec:
    """Construct a deterministic forecasting estimator and configuration dictionary."""
    if model_name == "persistence":
        return ModelSpec(
            name="persistence",
            estimator=PersistenceForecastModel(source_column="pm2_5_current"),
            config={"strategy": "latest_observation", "source_column": "pm2_5_current"},
        )

    if model_name == "linear_regression":
        preprocessor = _build_preprocessor(
            categorical_features=categorical_features,
            numeric_features=numeric_features,
            scale_numeric=True,
        )
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", LinearRegression()),
            ]
        )
        return ModelSpec(
            name="linear_regression",
            estimator=pipeline,
            config={
                "estimator": "sklearn.linear_model.LinearRegression",
                "numeric_imputer": "median",
                "numeric_scaler": "StandardScaler",
                "categorical_encoder": "OneHotEncoder(handle_unknown='ignore')",
            },
        )

    if model_name == "random_forest":
        preprocessor = _build_preprocessor(
            categorical_features=categorical_features,
            numeric_features=numeric_features,
            scale_numeric=False,
        )
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=100,
                        max_depth=10,
                        min_samples_leaf=3,
                        random_state=random_seed,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        return ModelSpec(
            name="random_forest",
            estimator=pipeline,
            config={
                "estimator": "sklearn.ensemble.RandomForestRegressor",
                "n_estimators": 100,
                "max_depth": 10,
                "min_samples_leaf": 3,
                "random_state": random_seed,
                "numeric_imputer": "median",
                "categorical_encoder": "OneHotEncoder(handle_unknown='ignore')",
            },
        )

    raise ValueError(
        f"Unsupported model_name {model_name!r}; expected one of {SUPPORTED_MODEL_NAMES}."
    )
