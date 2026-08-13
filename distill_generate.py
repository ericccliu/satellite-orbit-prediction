"""Generate a contract-bearing distilled trajectory artifact for student training.

The artifact always stores absolute ECI states in km and km/s.  Its embedded
contract records that representation, the teacher mode, and label provenance so
downstream code never has to infer meaning from state magnitudes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from config import config, logger
from data_acquisition import CelestrakClient, TLEParser
from data_preprocessing import DataPreprocessor
from graph_construction import SatelliteGraphBuilder
from prediction_service import SatellitePredictionService


DISTILLATION_CONTRACT_VERSION = 2
STATE_COLUMNS = ("x", "y", "z", "vx", "vy", "vz")


def build_distillation_contract(
    teacher_mode: str,
    label_source: str,
    horizon: int,
    teacher_checkpoints: Optional[Sequence[str]] = None,
    teacher_checkpoint_representation: str = "absolute",
) -> dict[str, Any]:
    """Return the explicit, serializable contract for one distilled artifact."""
    if teacher_mode not in {"model", "sgp4"}:
        raise ValueError(f"Unsupported teacher_mode: {teacher_mode}")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if teacher_checkpoint_representation not in {"absolute", "residual", "unknown"}:
        raise ValueError(
            "teacher_checkpoint_representation must be absolute, residual, or unknown"
        )

    return {
        "contract_version": DISTILLATION_CONTRACT_VERSION,
        "artifact_type": "distilled_teacher_trajectories",
        "teacher_mode": teacher_mode,
        "label_source": label_source,
        # This is the checkpoint's declared training representation, while
        # state_representation below describes the already-restored labels.
        "teacher_checkpoint_representation": teacher_checkpoint_representation,
        "history_source": "sgp4_absolute",
        "input_history_source": "sgp4",
        "target_source": label_source,
        "baseline_source": "sgp4",
        "graph_state_source": "sgp4_absolute",
        "forecast_origin_definition": "last_history_timestamp_utc",
        "future_covariate_source": (
            "space_weather_timeline" if config.INCLUDE_SPACE_WEATHER_FEATURES else "none"
        ),
        "state_representation": "absolute",
        "state_units": {"position": "km", "velocity": "km/s"},
        "normalization": {
            "storage_normalized": False,
            "position_scale_km": float(config.SCALE.POS_LEO_MEAN),
            "velocity_scale_km_s": float(config.SCALE.VEL_LEO_MEAN),
        },
        "sequence": {
            "seq_len": int(config.SEQ_LEN),
            "pred_len": int(horizon),
            "time_step_hours": float(config.TIME_STEP_HOURS),
        },
        "teacher_checkpoints": [str(path) for path in (teacher_checkpoints or [])],
    }


def _canonical_contract_json(contract: dict[str, Any]) -> str:
    return json.dumps(contract, sort_keys=True, separators=(",", ":"))


def _attach_contract_columns(df: pd.DataFrame, contract: dict[str, Any]) -> pd.DataFrame:
    """Embed a complete contract and convenient provenance fields in every row."""
    artifact = df.copy()
    normalization = contract["normalization"]
    artifact["contract_version"] = int(contract["contract_version"])
    artifact["teacher_mode"] = contract["teacher_mode"]
    artifact["label_source"] = contract["label_source"]
    artifact["teacher_checkpoint_representation"] = contract[
        "teacher_checkpoint_representation"
    ]
    artifact["state_representation"] = contract["state_representation"]
    artifact["state_units"] = _canonical_contract_json(contract["state_units"])
    artifact["normalization_applied"] = bool(normalization["storage_normalized"])
    artifact["position_scale_km"] = float(normalization["position_scale_km"])
    artifact["velocity_scale_km_s"] = float(normalization["velocity_scale_km_s"])
    artifact["distillation_contract"] = _canonical_contract_json(contract)
    artifact.attrs["distillation_contract"] = contract
    return artifact


def write_distillation_artifact(
    df: pd.DataFrame,
    output_path: str | Path,
    output_format: str,
    contract: dict[str, Any],
) -> Path:
    """Write data plus redundant metadata without relying on parquet-only attrs."""
    path = Path(output_path)
    if output_format not in {"parquet", "csv"}:
        raise ValueError(f"Unsupported distilled output format: {output_format}")

    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = _attach_contract_columns(df, contract)
    if output_format == "parquet":
        artifact.to_parquet(path, index=False)
    else:
        artifact.to_csv(path, index=False)

    # The embedded column is the authoritative in-file metadata.  This sidecar
    # makes the contract easy to inspect before loading a large artifact.
    metadata_path = path.with_name(f"{path.name}.metadata.json")
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(contract, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return metadata_path


def _load_satellites(groups=None, tle_file: str | None = None):
    groups = groups or ["starlink", "oneweb"]
    tle_dict_all = {}
    if tle_file:
        with open(tle_file, "r", encoding="utf-8") as handle:
            tle_dict_all.update(TLEParser.parse_tle_string(handle.read()))
    else:
        client = CelestrakClient()
        for group in groups:
            tle_str = asyncio.run(client.fetch_tle_by_group(group))
            if not tle_str:
                logger.warning("Unable to fetch TLE data for group %s", group)
                continue
            tle_dict_all.update(TLEParser.parse_tle_string(tle_str))
    if not tle_dict_all:
        raise RuntimeError("No usable TLE data was loaded")

    satellites_df = DataPreprocessor.tle_to_eci_sequence(tle_dict_all)
    if satellites_df.empty:
        raise RuntimeError("Unable to generate ECI sequences from TLE data")
    return satellites_df


def _sgp4_state_arrays(row: pd.Series, satellite_id) -> tuple[np.ndarray, np.ndarray]:
    """Return finite SGP4 states without relabelling numerical truth as history."""
    if {"sgp4_positions", "sgp4_velocities"}.issubset(set(row.index)):
        position_key, velocity_key = "sgp4_positions", "sgp4_velocities"
    else:
        source = str(row.get("label_source", "")).strip().lower()
        if source != "sgp4_absolute":
            raise ValueError(
                f"Satellite {satellite_id!r} has no explicit SGP4 baseline columns; "
                "refusing to use numerical/unknown positions as SGP4 history"
            )
        position_key, velocity_key = "positions", "velocities"

    positions = np.asarray(row[position_key], dtype=np.float32)
    velocities = np.asarray(row[velocity_key], dtype=np.float32)
    if (
        positions.ndim != 2
        or positions.shape[1:] != (3,)
        or velocities.shape != positions.shape
        or not np.isfinite(positions).all()
        or not np.isfinite(velocities).all()
    ):
        raise ValueError(
            f"Satellite {satellite_id!r} has invalid SGP4 state arrays: "
            f"positions={positions.shape}, velocities={velocities.shape}"
        )
    return positions, velocities


def _predict_absolute_for_all(
    sat_df: pd.DataFrame,
    service: SatellitePredictionService,
    horizon: int,
) -> pd.DataFrame:
    """Generate histories plus absolute model predictions for every satellite.

    ``SatellitePredictionService.predict_orbits`` has an explicit public output
    contract: absolute ECI state in km and km/s.  Do not alter its values based
    on magnitude; residual restoration and de-normalization belong to that
    service and are already completed before this function receives a result.
    """
    if config.ENABLE_SHELL_IDENTIFICATION and "shell_id" not in sat_df.columns:
        try:
            sat_df = sat_df.copy()
            sat_df["shell_id"] = DataPreprocessor.identify_orbit_shells(sat_df)
        except Exception as exc:  # pragma: no cover - optional enrichment
            logger.warning("Shell identification failed during distillation: %s", exc)

    results: list[pd.DataFrame] = []
    seq_len = int(config.SEQ_LEN)
    satellite_ids = sat_df.index.tolist()
    batch_size = 64

    for start in range(0, len(satellite_ids), batch_size):
        batch_ids = satellite_ids[start : start + batch_size]
        predictions = service.predict_orbits(batch_ids, prediction_horizon=horizon)

        for satellite_id in batch_ids:
            row = sat_df.loc[satellite_id]
            positions, velocities = _sgp4_state_arrays(row, satellite_id)
            if len(positions) < seq_len or len(velocities) < seq_len:
                logger.warning(
                    "Satellite %s has fewer than seq_len=%d history states; skipping",
                    satellite_id,
                    seq_len,
                )
                continue

            trajectory = predictions.get(str(satellite_id))
            if trajectory is None:
                logger.warning("No teacher prediction for satellite %s; skipping", satellite_id)
                continue
            predicted_states = np.asarray(trajectory.get("mean_trajectory"), dtype=np.float32)
            if predicted_states.ndim != 2 or predicted_states.shape != (horizon, 6):
                logger.warning(
                    "Teacher trajectory for satellite %s violates shape contract: %s",
                    satellite_id,
                    predicted_states.shape,
                )
                continue
            if not np.isfinite(predicted_states).all():
                logger.warning("Teacher trajectory for satellite %s contains non-finite values", satellite_id)
                continue

            history_states = np.concatenate(
                [positions[:seq_len], velocities[:seq_len]], axis=-1
            )
            sequence = np.concatenate([history_states, predicted_states], axis=0)
            sequence_df = pd.DataFrame(sequence, columns=STATE_COLUMNS)
            sequence_df["satellite_id"] = satellite_id
            if "shell_id" in sat_df.columns:
                sequence_df["shell_id"] = row.get("shell_id", -1)
            sequence_df["timestamp"] = [
                step * config.TIME_STEP_HOURS for step in range(len(sequence_df))
            ]
            sequence_df["is_prediction"] = [False] * seq_len + [True] * horizon
            results.append(sequence_df)

    if not results:
        raise RuntimeError("The teacher did not produce any valid distilled sequences")
    return pd.concat(results, axis=0, ignore_index=True)


def _extract_sgp4_teacher_sequences(sat_df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Use explicit SGP4 absolute trajectories as a teacher when requested."""
    seq_len = int(config.SEQ_LEN)
    rows: list[pd.DataFrame] = []

    for satellite_id, row in sat_df.iterrows():
        positions, velocities = _sgp4_state_arrays(row, satellite_id)
        if len(positions) < seq_len + horizon or len(velocities) < seq_len + horizon:
            logger.warning(
                "Satellite %s has insufficient SGP4 sequence length for %d + %d steps",
                satellite_id,
                seq_len,
                horizon,
            )
            continue

        history = np.concatenate([positions[:seq_len], velocities[:seq_len]], axis=-1)
        future = np.concatenate(
            [
                positions[seq_len : seq_len + horizon],
                velocities[seq_len : seq_len + horizon],
            ],
            axis=-1,
        )
        sequence = np.concatenate([history, future], axis=0)
        sequence_df = pd.DataFrame(sequence, columns=STATE_COLUMNS)
        sequence_df["satellite_id"] = satellite_id
        if "shell_id" in sat_df.columns:
            sequence_df["shell_id"] = row.get("shell_id", -1)
        sequence_df["timestamp"] = [
            step * config.TIME_STEP_HOURS for step in range(len(sequence_df))
        ]
        sequence_df["is_prediction"] = [False] * seq_len + [True] * horizon
        rows.append(sequence_df)

    if not rows:
        raise RuntimeError("SGP4 teacher mode produced no valid sequences")
    return pd.concat(rows, axis=0, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate contract-bearing distilled teacher data")
    parser.add_argument("--groups", nargs="+", default=["starlink", "oneweb"])
    parser.add_argument("--tle-file", type=str, default=None)
    parser.add_argument(
        "--out",
        type=str,
        default=getattr(config, "DISTILLED_OUTPUT_PATH", "data/distilled.parquet"),
    )
    parser.add_argument(
        "--format",
        type=str,
        default=getattr(config, "DISTILLED_OUTPUT_FORMAT", "parquet"),
        choices=["parquet", "csv"],
    )
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--teacher-checkpoint", action="append")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--teacher-mode", choices=["model", "sgp4"], default="model")
    args = parser.parse_args()

    horizon = int(args.horizon or config.PRED_LEN)
    original_output_mode = getattr(config, "INFERENCE_OUTPUT_MODE", "absolute")
    original_decouple = getattr(config, "PREDICTION_DECOUPLE_BASELINE", False)
    teacher_paths: list[str] = []

    try:
        # The prediction service restores its model output to absolute state.
        # These settings make the intended source explicit for older checkpoints.
        config.INFERENCE_OUTPUT_MODE = "absolute"
        config.PREDICTION_DECOUPLE_BASELINE = False
        satellites_df = _load_satellites(groups=args.groups, tle_file=args.tle_file)

        if args.teacher_mode == "sgp4":
            distilled_df = _extract_sgp4_teacher_sequences(satellites_df, horizon)
            label_source = "sgp4_propagated_absolute"
            teacher_checkpoint_representation = "absolute"
        else:
            teacher_paths = args.teacher_checkpoint or list(
                getattr(config, "SOTA_TEACHER_MODEL_PATHS", ())
            )
            if not teacher_paths:
                raise ValueError("Provide --teacher-checkpoint or configure SOTA_TEACHER_MODEL_PATHS")
            service = SatellitePredictionService(
                model_paths=teacher_paths,
                graph_builder=SatelliteGraphBuilder(strategy="hybrid", max_distance=config.MAX_DISTANCE),
                device=args.device,
                force_absolute=False,
            )
            service.satellite_db = satellites_df
            distilled_df = _predict_absolute_for_all(satellites_df, service, horizon)
            label_source = "teacher_model_absolute"
            checkpoint_contract = getattr(service, "_normalization_contract", None)
            teacher_checkpoint_representation = (
                checkpoint_contract.get("representation", "unknown")
                if isinstance(checkpoint_contract, dict)
                else "unknown"
            )
            if teacher_checkpoint_representation not in {"absolute", "residual"}:
                teacher_checkpoint_representation = "unknown"

        contract = build_distillation_contract(
            teacher_mode=args.teacher_mode,
            label_source=label_source,
            horizon=horizon,
            teacher_checkpoints=teacher_paths,
            teacher_checkpoint_representation=teacher_checkpoint_representation,
        )
        metadata_path = write_distillation_artifact(
            distilled_df,
            output_path=args.out,
            output_format=args.format,
            contract=contract,
        )
    finally:
        config.INFERENCE_OUTPUT_MODE = original_output_mode
        config.PREDICTION_DECOUPLE_BASELINE = original_decouple

    logger.info(
        "Wrote %d distilled rows to %s (teacher_mode=%s, label_source=%s, metadata=%s)",
        len(distilled_df),
        args.out,
        contract["teacher_mode"],
        contract["label_source"],
        metadata_path,
    )


if __name__ == "__main__":
    main()
