"""CLI runner for AirPulse Milestone 5 3-hour PM2.5 prediction inference.

Examples:
    python scripts/predict_pm25.py --zone central_bengaluru --source-type model_forecast --model random_forest
    python scripts/predict_pm25.py --zone vijayanagar --source-type ground_observation --from-db --model persistence
"""

import argparse
from collections.abc import Sequence
import json
import logging
from pathlib import Path
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings  # noqa: E402
from backend.app.config.zones import ZONES_BY_ID  # noqa: E402
from backend.app.features.pipeline import FeatureEngineeringPipeline  # noqa: E402
from backend.app.models.artifacts import ModelArtifactError, ModelNotFoundError  # noqa: E402
from backend.app.models.data import VALID_SOURCE_TYPES  # noqa: E402
from backend.app.models.estimators import SUPPORTED_MODEL_NAMES  # noqa: E402
from backend.app.models.predictor import PM25Predictor, PredictionError  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for M5 PM2.5 forecasting inference."""
    parser = argparse.ArgumentParser(
        description="Generate a 3-hour PM2.5 prediction using a trained AirPulse M5 model artifact.",
    )
    parser.add_argument(
        "--zone",
        required=True,
        choices=sorted(ZONES_BY_ID.keys()),
        help="Bengaluru target zone ID to forecast.",
    )
    parser.add_argument(
        "--source-type",
        required=True,
        choices=list(VALID_SOURCE_TYPES),
        help="Model source classification (ground_observation or model_forecast).",
    )
    parser.add_argument(
        "--model",
        default="random_forest",
        choices=list(SUPPORTED_MODEL_NAMES),
        help="Trained model name to load (default: random_forest).",
    )
    parser.add_argument(
        "--version",
        default="latest",
        help="Saved artifact version to load (default: latest).",
    )
    parser.add_argument(
        "--models-dir",
        default=None,
        help="Root directory of saved model artifacts (default: MODEL_ARTIFACTS_DIR=models).",
    )
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--input-csv",
        default=None,
        help="Feature CSV from which to pull the latest feature row for the zone.",
    )
    input_group.add_argument(
        "--from-db",
        action="store_true",
        help="Build M4 features read-only from Gold database tables without writing files.",
    )
    input_group.add_argument(
        "--features-json",
        default=None,
        help="Inline JSON object or path to a JSON file supplying prediction input features.",
    )
    parser.add_argument(
        "--timestamp-utc",
        default=None,
        help="Optional exact origin timestamp (UTC ISO) when reading from CSV or DB (default: latest row).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output the complete structured prediction payload as JSON.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    return parser


def _load_features_row_from_json(raw_arg: str, zone_id: str, source_type: str) -> dict[str, Any]:
    candidate_path = Path(raw_arg)
    raw_text = (
        candidate_path.read_text(encoding="utf-8")
        if candidate_path.exists()
        else raw_arg
    )
    payload = json.loads(raw_text)
    if not isinstance(payload, dict):
        raise ValueError("--features-json must decode to a JSON object.")
    row = dict(payload)
    row.setdefault("zone_id", zone_id)
    row.setdefault("aq_source_type", source_type)
    return row


def _select_latest_row_from_frame(
    df: pd.DataFrame,
    *,
    zone_id: str,
    source_type: str,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    if df.empty:
        raise ValueError("Feature dataset is empty; no row available for prediction.")
    scoped = df[
        (df["zone_id"].astype(str) == zone_id)
        & (df["aq_source_type"].astype(str) == source_type)
    ].copy()
    if scoped.empty:
        raise ValueError(
            f"No rows available for zone_id={zone_id!r} and aq_source_type={source_type!r}."
        )
    scoped["timestamp_utc"] = pd.to_datetime(scoped["timestamp_utc"], utc=True, errors="coerce")
    scoped = scoped.dropna(subset=["timestamp_utc"]).sort_values("timestamp_utc")
    if scoped.empty:
        raise ValueError("No rows with valid UTC timestamps found for selection.")

    if timestamp_utc is not None:
        target_ts = pd.to_datetime(timestamp_utc, utc=True, errors="coerce")
        if pd.isna(target_ts):
            raise ValueError(f"Invalid --timestamp-utc value: {timestamp_utc!r}.")
        matched = scoped[scoped["timestamp_utc"] == target_ts]
        if matched.empty:
            raise ValueError(
                f"No feature row found at timestamp_utc={target_ts.isoformat()} "
                f"for zone_id={zone_id!r}."
            )
        selected = matched.iloc[-1]
    else:
        selected = scoped.iloc[-1]

    return selected.to_dict()


def main(
    argv: Sequence[str] | None = None,
    *,
    feature_pipeline: FeatureEngineeringPipeline | None = None,
) -> int:
    """CLI entrypoint for generating an M5 PM2.5 prediction."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    settings = get_settings()
    models_dir = args.models_dir or settings.model_artifacts_dir

    try:
        predictor = PM25Predictor.from_store(
            source_type=args.source_type,
            model_name=args.model,
            version=args.version,
            models_dir=models_dir,
            settings=settings,
        )
    except (ModelNotFoundError, ModelArtifactError) as exc:
        print(f"Model loading failed: {exc}", file=sys.stderr)
        return 1

    try:
        if args.features_json:
            row = _load_features_row_from_json(
                args.features_json,
                args.zone,
                args.source_type,
            )
        elif args.from_db:
            fp = feature_pipeline or FeatureEngineeringPipeline(settings=settings)
            df = fp.build(
                source_types=(args.source_type,),
                zones=(args.zone,),
                horizon_hours=predictor.horizon_hours,
                drop_missing_target=False,
                save_outputs=False,
            ).dataframe
            row = _select_latest_row_from_frame(
                df,
                zone_id=args.zone,
                source_type=args.source_type,
                timestamp_utc=args.timestamp_utc,
            )
        else:
            csv_path = Path(
                args.input_csv
                or (Path(settings.features_output_dir) / f"pm25_{predictor.horizon_hours}h_features.csv")
            )
            if not csv_path.exists():
                print(
                    f"Feature CSV not found: {csv_path}. Provide --features-json or --from-db.",
                    file=sys.stderr,
                )
                return 1
            df = pd.read_csv(csv_path)
            row = _select_latest_row_from_frame(
                df,
                zone_id=args.zone,
                source_type=args.source_type,
                timestamp_utc=args.timestamp_utc,
            )

        prediction = predictor.predict_one(row)
    except (PredictionError, ValueError, json.JSONDecodeError) as exc:
        print(f"Prediction failed: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(prediction.to_dict(), indent=2))
    else:
        print(
            f"AirPulse Forecast | zone={prediction.zone_id} | source_type={prediction.source_type} | "
            f"model={prediction.model_name} ({prediction.model_version})"
        )
        print(f"  Origin UTC     : {prediction.origin_timestamp_utc}")
        print(
            f"  Forecast +{prediction.horizon_hours}h  : {prediction.prediction_timestamp_utc} -> "
            f"{prediction.predicted_pm2_5:.2f} {prediction.unit}"
        )
        warnings = prediction.metadata.get("warnings") or []
        for warning in warnings:
            print(f"  WARNING        : {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
