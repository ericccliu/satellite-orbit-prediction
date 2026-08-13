"""Contract-aware dataset utilities for distilled teacher trajectories."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from config import config, logger
from graph_construction import SatelliteGraphBuilder


DISTILLATION_CONTRACT_VERSION = 2
STATE_COLUMNS = ("x", "y", "z", "vx", "vy", "vz")
LEGACY_CONTRACT_CHOICES = ("absolute", "normalized", "residual")


class DistilledSotaDataset:
    """Load one explicitly-described distilled artifact into a PyG graph.

    Generated artifacts embed a JSON data contract in every row.  Older files
    have no reliable representation metadata, so callers must explicitly choose
    ``legacy_contract='absolute'`` or ``legacy_contract='normalized'``; this
    class intentionally never guesses from state magnitudes.  A legacy
    residual selection is rejected because an old artifact lacks the future
    baseline needed to restore residual labels safely.
    """

    def __init__(
        self,
        distilled_file: Optional[str] = None,
        seq_len: Optional[int] = None,
        pred_len: Optional[int] = None,
        graph_builder: Optional[SatelliteGraphBuilder] = None,
        legacy_contract: Optional[str] = None,
    ) -> None:
        self.distilled_path = Path(distilled_file or config.DISTILLED_OUTPUT_PATH)
        if not self.distilled_path.exists():
            raise FileNotFoundError(f"Distilled data file does not exist: {self.distilled_path}")
        if legacy_contract not in (None, *LEGACY_CONTRACT_CHOICES):
            raise ValueError(
                f"legacy_contract must be one of {LEGACY_CONTRACT_CHOICES}, got {legacy_contract!r}"
            )

        self.legacy_contract = legacy_contract
        self.graph_builder = graph_builder or SatelliteGraphBuilder(
            strategy="knn", max_distance=config.MAX_DISTANCE
        )
        self.node_ids: List[str] = []
        self._raw_dataframe = self._load_dataframe()
        self.data_contract = self._load_data_contract(self._raw_dataframe)
        self._is_legacy_contract = bool(self.data_contract.get("legacy", False))
        sequence = self.data_contract["sequence"]
        self.seq_len = self._resolve_sequence_length(
            requested=seq_len,
            contract_value=sequence["seq_len"],
            name="seq_len",
            allow_requested_override=self._is_legacy_contract,
        )
        self.pred_len = self._resolve_sequence_length(
            requested=pred_len,
            contract_value=sequence["pred_len"],
            name="pred_len",
            allow_requested_override=self._is_legacy_contract,
        )
        if self._is_legacy_contract:
            # Old artifacts did not persist sequence metadata.  The caller's
            # explicit shape selection becomes part of the in-memory contract
            # that will subsequently be recorded in the student checkpoint.
            self.data_contract["sequence"]["seq_len"] = self.seq_len
            self.data_contract["sequence"]["pred_len"] = self.pred_len

        normalization = self.data_contract["normalization"]
        self.position_scale_km = float(normalization["position_scale_km"])
        self.velocity_scale_km_s = float(normalization["velocity_scale_km_s"])
        self.student_normalized = bool(getattr(config.SCALE, "NORMALIZE_STATE", True))
        self.state_scales = {
            "position_scale_km": self.position_scale_km,
            "velocity_scale_km_s": self.velocity_scale_km_s,
        }
        self._data = self._build_graph(self._raw_dataframe)

    @staticmethod
    def _resolve_sequence_length(
        requested: Optional[int],
        contract_value: Any,
        name: str,
        allow_requested_override: bool = False,
    ) -> int:
        value = int(contract_value)
        if value <= 0:
            raise ValueError(f"Distillation contract has invalid {name}={contract_value!r}")
        if requested is not None and int(requested) <= 0:
            raise ValueError(f"Requested {name} must be positive")
        if requested is not None and not allow_requested_override and int(requested) != value:
            raise ValueError(
                f"Requested {name}={requested} conflicts with distilled artifact contract {name}={value}"
            )
        return int(requested) if requested is not None else value

    def _load_dataframe(self) -> pd.DataFrame:
        suffix = self.distilled_path.suffix.lower()
        if suffix == ".parquet":
            dataframe = pd.read_parquet(self.distilled_path)
        elif suffix == ".csv":
            dataframe = pd.read_csv(self.distilled_path)
        else:
            raise ValueError(f"Unsupported distilled file format: {suffix}")

        required_columns = {"satellite_id", *STATE_COLUMNS, "timestamp", "is_prediction"}
        missing = required_columns - set(dataframe.columns)
        if missing:
            raise ValueError(f"Distilled file is missing required columns: {sorted(missing)}")
        return dataframe

    @staticmethod
    def _canonical_contract(contract: dict[str, Any]) -> str:
        return json.dumps(contract, sort_keys=True, separators=(",", ":"))

    def _read_embedded_contract(self, dataframe: pd.DataFrame) -> Optional[dict[str, Any]]:
        if "distillation_contract" not in dataframe.columns:
            return None
        serialized = dataframe["distillation_contract"].dropna().astype(str).unique().tolist()
        if not serialized:
            return None
        if len(serialized) != 1:
            raise ValueError("Distilled file contains more than one data contract")
        try:
            contract = json.loads(serialized[0])
        except json.JSONDecodeError as exc:
            raise ValueError("Distilled file has invalid embedded data-contract JSON") from exc
        if not isinstance(contract, dict):
            raise ValueError("Embedded distilled data contract must be a JSON object")
        return contract

    def _read_sidecar_contract(self) -> Optional[dict[str, Any]]:
        metadata_path = self.distilled_path.with_name(f"{self.distilled_path.name}.metadata.json")
        if not metadata_path.exists():
            return None
        try:
            with metadata_path.open("r", encoding="utf-8") as handle:
                contract = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unable to read distilled metadata sidecar: {metadata_path}") from exc
        if not isinstance(contract, dict):
            raise ValueError("Distilled metadata sidecar must contain a JSON object")
        return contract

    def _legacy_data_contract(self) -> dict[str, Any]:
        if self.legacy_contract is None:
            raise ValueError(
                "This distilled file has no explicit data contract. Choose its representation explicitly "
                "with legacy_contract='absolute' or legacy_contract='normalized' (or regenerate it "
                "with distill_generate.py)."
            )
        if self.legacy_contract == "residual":
            raise ValueError(
                "A metadata-free residual distilled artifact cannot be restored safely because "
                "its future SGP4 baseline and residual scales are unknown. Regenerate it with "
                "distill_generate.py instead of guessing."
            )
        warning = (
            f"Legacy distilled artifact {self.distilled_path} has no embedded metadata; using the "
            f"caller-selected legacy_contract={self.legacy_contract!r} as an absolute-state "
            f"representation. Regenerate the artifact to "
            "persist teacher provenance and scales."
        )
        warnings.warn(warning, RuntimeWarning, stacklevel=3)
        logger.warning(warning)
        return {
            "contract_version": 0,
            "artifact_type": "legacy_distilled_teacher_trajectories",
            "teacher_mode": "legacy_unknown",
            "label_source": "legacy_unknown",
            "history_source": "legacy_unknown",
            "state_representation": self.legacy_contract,
            "state_units": {"position": "km", "velocity": "km/s"},
            "normalization": {
                "storage_normalized": self.legacy_contract == "normalized",
                "position_scale_km": float(config.SCALE.POS_LEO_MEAN),
                "velocity_scale_km_s": float(config.SCALE.VEL_LEO_MEAN),
            },
            "sequence": {
                "seq_len": int(config.SEQ_LEN),
                "pred_len": int(config.PRED_LEN),
                "time_step_hours": float(config.TIME_STEP_HOURS),
            },
            "legacy": True,
        }

    def _load_data_contract(self, dataframe: pd.DataFrame) -> dict[str, Any]:
        embedded = self._read_embedded_contract(dataframe)
        sidecar = self._read_sidecar_contract()
        if embedded is not None and sidecar is not None:
            if self._canonical_contract(embedded) != self._canonical_contract(sidecar):
                raise ValueError("Embedded distilled data contract conflicts with its metadata sidecar")
        contract = embedded or sidecar or self._legacy_data_contract()
        self._validate_data_contract(contract, dataframe)
        return contract

    @staticmethod
    def _validate_data_contract(contract: dict[str, Any], dataframe: pd.DataFrame) -> None:
        required = {
            "contract_version",
            "artifact_type",
            "teacher_mode",
            "label_source",
            "history_source",
            "state_representation",
            "state_units",
            "normalization",
            "sequence",
        }
        missing = required - set(contract)
        if missing:
            raise ValueError(f"Distillation contract is missing fields: {sorted(missing)}")
        version = contract["contract_version"]
        if version not in {0, 1, DISTILLATION_CONTRACT_VERSION}:
            raise ValueError(f"Unsupported distillation contract version: {version!r}")
        if contract["state_representation"] not in {"absolute", "normalized"}:
            raise ValueError("Distillation contract state_representation must be 'absolute' or 'normalized'")
        if contract["state_units"] != {"position": "km", "velocity": "km/s"}:
            raise ValueError("Student training only supports ECI state units km and km/s")

        normalization = contract["normalization"]
        if not isinstance(normalization, dict):
            raise ValueError("Distillation contract normalization must be a mapping")
        storage_normalized = normalization.get("storage_normalized")
        if not isinstance(storage_normalized, bool):
            raise ValueError("Distillation contract must declare boolean normalization.storage_normalized")
        expected_normalized = contract["state_representation"] == "normalized"
        if storage_normalized != expected_normalized:
            raise ValueError("state_representation and normalization.storage_normalized disagree")
        for key in ("position_scale_km", "velocity_scale_km_s"):
            try:
                scale = float(normalization[key])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Distillation contract has invalid normalization.{key}") from exc
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Distillation contract normalization.{key} must be positive and finite")

        sequence = contract["sequence"]
        if not isinstance(sequence, dict):
            raise ValueError("Distillation contract sequence must be a mapping")
        for key in ("seq_len", "pred_len"):
            if not isinstance(sequence.get(key), (int, np.integer)) or int(sequence[key]) <= 0:
                raise ValueError(f"Distillation contract sequence.{key} must be a positive integer")

        # Generated artifacts repeat these fields in the table for easy audit.
        # If they exist, they must agree with the authoritative JSON contract.
        expected_columns = {
            "contract_version": contract["contract_version"],
            "teacher_mode": contract["teacher_mode"],
            "label_source": contract["label_source"],
            "state_representation": contract["state_representation"],
        }
        if "teacher_checkpoint_representation" in contract:
            expected_columns["teacher_checkpoint_representation"] = contract[
                "teacher_checkpoint_representation"
            ]
        for column, expected in expected_columns.items():
            if column not in dataframe.columns:
                continue
            values = dataframe[column].dropna().unique().tolist()
            if len(values) != 1 or str(values[0]) != str(expected):
                raise ValueError(f"Distilled column {column!r} conflicts with its data contract")

        if "state_units" in dataframe.columns:
            values = dataframe["state_units"].dropna().astype(str).unique().tolist()
            if len(values) != 1:
                raise ValueError("Distilled column 'state_units' must have one explicit value")
            try:
                table_units = json.loads(values[0])
            except json.JSONDecodeError as exc:
                raise ValueError("Distilled column 'state_units' is not valid JSON") from exc
            if table_units != contract["state_units"]:
                raise ValueError("Distilled column 'state_units' conflicts with its data contract")

        if "normalization_applied" in dataframe.columns:
            values = dataframe["normalization_applied"].dropna().astype(str).str.lower().unique().tolist()
            expected = str(storage_normalized).lower()
            if len(values) != 1 or values[0] != expected:
                raise ValueError(
                    "Distilled column 'normalization_applied' conflicts with its data contract"
                )
        for column, key in (
            ("position_scale_km", "position_scale_km"),
            ("velocity_scale_km_s", "velocity_scale_km_s"),
        ):
            if column not in dataframe.columns:
                continue
            values = pd.to_numeric(dataframe[column], errors="coerce").dropna().unique()
            if len(values) != 1 or not np.isclose(float(values[0]), float(normalization[key])):
                raise ValueError(f"Distilled column {column!r} conflicts with its data contract")

    @staticmethod
    def _prediction_mask(values: pd.Series) -> np.ndarray:
        if pd.api.types.is_bool_dtype(values):
            return values.to_numpy(dtype=bool)
        lowered = values.astype(str).str.strip().str.lower()
        valid = {"true": True, "false": False, "1": True, "0": False}
        if not lowered.isin(valid).all():
            raise ValueError("is_prediction must contain explicit boolean values")
        return lowered.map(valid).to_numpy(dtype=bool)

    def _to_absolute(self, states: np.ndarray) -> np.ndarray:
        if self.data_contract["state_representation"] == "absolute":
            return states.copy()
        absolute = states.copy()
        absolute[:, :3] *= self.position_scale_km
        absolute[:, 3:] *= self.velocity_scale_km_s
        return absolute

    def _to_student_representation(self, absolute_states: np.ndarray) -> np.ndarray:
        if not self.student_normalized:
            return absolute_states.copy()
        normalized = absolute_states.copy()
        normalized[:, :3] /= self.position_scale_km
        normalized[:, 3:] /= self.velocity_scale_km_s
        return normalized

    def _split_sequences(
        self, dataframe: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        histories: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        absolute_histories: list[np.ndarray] = []
        satellite_ids: List[str] = []
        required_steps = self.seq_len + self.pred_len

        for satellite_id, group in dataframe.groupby("satellite_id", sort=True):
            ordered = group.sort_values("timestamp", kind="stable")
            stored_states = ordered.loc[:, STATE_COLUMNS].to_numpy(dtype=np.float32)
            prediction_mask = self._prediction_mask(ordered["is_prediction"])
            if len(stored_states) < required_steps:
                logger.warning(
                    "Skipping satellite %s: only %d states for contract requirement %d",
                    satellite_id,
                    len(stored_states),
                    required_steps,
                )
                continue
            if not np.isfinite(stored_states[:required_steps]).all():
                logger.warning("Skipping satellite %s: non-finite state values", satellite_id)
                continue

            history_mask = prediction_mask[: self.seq_len]
            future_mask = prediction_mask[self.seq_len : required_steps]
            if history_mask.any() or not future_mask.all():
                logger.warning("Skipping satellite %s: history/future provenance mask is invalid", satellite_id)
                continue

            absolute = self._to_absolute(stored_states[:required_steps])
            absolute_history = absolute[: self.seq_len]
            absolute_future = absolute[self.seq_len : required_steps]
            histories.append(self._to_student_representation(absolute_history))
            labels.append(self._to_student_representation(absolute_future))
            absolute_histories.append(absolute_history)
            satellite_ids.append(str(satellite_id))

        if not histories:
            raise ValueError("No valid distilled sequences remain after contract validation")
        return (
            np.stack(histories, axis=0),
            np.stack(labels, axis=0),
            np.stack(absolute_histories, axis=0),
            satellite_ids,
        )

    def _build_graph(self, dataframe: pd.DataFrame) -> Data:
        history, labels, absolute_history, satellite_ids = self._split_sequences(dataframe)
        self.node_ids = satellite_ids
        num_nodes = history.shape[0]

        graph_dataframe = pd.DataFrame(
            {
                "positions": list(absolute_history[:, :, :3]),
                "velocities": list(absolute_history[:, :, 3:]),
                "plane_id": np.arange(num_nodes, dtype=np.int64),
            },
            index=satellite_ids,
        )
        edge_index, edge_attr = self.graph_builder.build_graph_edges(
            graph_dataframe,
            timestep=self.seq_len - 1,
            positions_key="positions",
        )

        data = Data()
        data.x_history = torch.tensor(history, dtype=torch.float32)
        data.y_teacher_labels = torch.tensor(labels, dtype=torch.float32)
        data.edge_index = edge_index
        data.edge_attr = edge_attr
        data.node_ids = satellite_ids
        data.num_nodes = num_nodes
        # Mapping values are graph-level metadata, not a node feature to shard.
        data.state_scales = dict(self.state_scales)
        data.student_normalized = self.student_normalized
        return data

    def get_full_graph_data(self) -> Data:
        return self._data

    def __repr__(self) -> str:  # pragma: no cover - helper
        return (
            "DistilledSotaDataset("
            f"num_nodes={self._data.num_nodes}, seq_len={self.seq_len}, pred_len={self.pred_len}, "
            f"contract_version={self.data_contract['contract_version']})"
        )
