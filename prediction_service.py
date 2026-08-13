"""
Utility helpers for running teacher-model inference during distillation.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import config, logger
from dataset import SatelliteDataset, collate_fn
from graph_construction import SatelliteGraphBuilder
from train_model import create_model
from data_acquisition import CelestrakClient, TLEParser
from data_preprocessing import DataPreprocessor


@dataclass
class _CheckpointResult:
    path: str
    strict: bool


@dataclass
class _CheckpointCompatibility:
    """Compatibility report produced before any checkpoint weights are loaded."""

    matched: Dict[str, torch.Tensor]
    missing_model_keys: List[str]
    unexpected_checkpoint_keys: List[str]
    shape_mismatches: Dict[str, tuple[tuple[int, ...], tuple[int, ...]]]
    non_tensor_keys: List[str]

    @property
    def checkpoint_tensor_count(self) -> int:
        return (
            len(self.matched)
            + len(self.unexpected_checkpoint_keys)
            + len(self.shape_mismatches)
            + len(self.non_tensor_keys)
        )


class SatellitePredictionService:
    """
    Lightweight prediction helper that loads a (teacher) checkpoint once and
    performs batched forward passes to generate trajectories.
    """

    def __init__(
        self,
        model_paths: Sequence[str],
        graph_builder: SatelliteGraphBuilder,
        device: Optional[str] = None,
        force_absolute: bool = False,
    ) -> None:
        fallback_paths = list(getattr(config, "SOTA_TEACHER_MODEL_PATHS", ()))
        self._candidate_paths = list(model_paths or fallback_paths)
        self.graph_builder = graph_builder
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.force_absolute = force_absolute
        configured_ratio = float(getattr(config, "MIN_CHECKPOINT_LOAD_RATIO", 0.60))
        # A count-only threshold of 60% can leave an inference model mostly
        # random.  Partial loads are allowed only for non-forward-critical
        # compatibility cases and must still cover almost the whole model.
        self._min_checkpoint_load_ratio = min(1.0, max(0.95, configured_ratio))

        self._satellite_df = None
        self._model = None
        self._dataset_cache: dict[tuple[int, int, str, str], SatelliteDataset] = {}
        self._prediction_cache: dict[int, Dict[str, Dict[str, list]]] = {}
        self._node_ids: List = []
        self._model_seq_len: Optional[int] = None
        self._model_pred_len: Optional[int] = None
        self._expected_input_dim: Optional[int] = None
        self._expected_edge_attr_dim: Optional[int] = None
        self._inference_config: dict[str, object] = {}
        self._checkpoint_path: Optional[str] = None
        self._normalization_contract: Optional[dict[str, object]] = None
        self._data_contract: Optional[dict[str, object]] = None
        self._legacy_representation: Optional[str] = None

    @property
    def satellite_db(self):
        return self._satellite_df

    @satellite_db.setter
    def satellite_db(self, value):
        if value is None or value.empty:
            raise ValueError("satellite_db 不能为空")
        self._satellite_df = value.copy()
        self._node_ids = list(self._satellite_df.index)
        self._dataset_cache.clear()
        self._prediction_cache.clear()
        # Do not leave a previously loaded model attached to a new satellite
        # database if the replacement checkpoint fails contract validation.
        self._model = None
        self._model_seq_len = None
        self._model_pred_len = None
        self._expected_input_dim = None
        self._expected_edge_attr_dim = None
        self._inference_config = {}
        self._checkpoint_path = None
        self._normalization_contract = None
        self._data_contract = None
        self._legacy_representation = None
        self._load_teacher_model()

    @staticmethod
    def _extract_model_weights(state):
        if isinstance(state, dict):
            if "model_state_dict" in state:
                return state["model_state_dict"]
            if "state_dict" in state:
                return state["state_dict"]
        return state

    @staticmethod
    def _extract_model_summary(state) -> dict:
        if isinstance(state, dict):
            summary = state.get("model_summary")
            if isinstance(summary, dict):
                return summary
        return {}

    @staticmethod
    def _extract_normalization_contract(state) -> Optional[dict[str, object]]:
        """Read and validate the normalization contract saved with new checkpoints."""
        if not isinstance(state, dict):
            return None
        manifest = state.get("manifest")
        normalization = state.get("normalization")
        if normalization is None and isinstance(manifest, dict):
            normalization = manifest.get("normalization")
        if normalization is None:
            return None
        if not isinstance(normalization, dict):
            raise RuntimeError("checkpoint normalization contract must be a mapping")

        enabled = normalization.get("enabled")
        if not isinstance(enabled, bool):
            raise RuntimeError("checkpoint normalization contract is missing boolean 'enabled'")
        representation = normalization.get("representation")
        if representation not in {"residual", "absolute"}:
            residual_learning = state.get("residual_learning")
            if isinstance(residual_learning, bool):
                representation = "residual" if residual_learning else "absolute"
                logger.warning(
                    "checkpoint normalization contract lacks representation; inferred %s from residual_learning",
                    representation,
                )
            else:
                raise RuntimeError(
                    "checkpoint normalization contract is missing representation "
                    "('residual' or 'absolute')"
                )

        scales = {}
        for key in ("position_scale_km", "velocity_scale_km_s"):
            value = normalization.get(key)
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise RuntimeError(
                    f"checkpoint normalization contract is missing numeric {key}"
                ) from None
            if not math.isfinite(value) or value <= 0:
                raise RuntimeError(
                    f"checkpoint normalization contract has invalid {key}={value!r}"
                )
            scales[key] = value

        return {
            "enabled": enabled,
            "representation": representation,
            **scales,
        }

    @staticmethod
    def _extract_data_contract(state) -> Optional[dict[str, object]]:
        """Return checkpoint sampling/unit metadata when present."""
        if not isinstance(state, dict):
            return None
        manifest = state.get("manifest")
        contract = state.get("data_contract")
        if contract is None and isinstance(manifest, dict):
            contract = manifest.get("data_contract")
        if contract is None:
            return None
        if not isinstance(contract, dict):
            raise RuntimeError("checkpoint data_contract must be a mapping")
        return dict(contract)

    @staticmethod
    def _utc_timestamp(value):
        """Parse a supported timestamp without silently substituting wall time."""
        import pandas as pd

        if hasattr(value, "utc_datetime"):
            value = value.utc_datetime()
        elif hasattr(value, "to_datetime"):
            value = value.to_datetime()
        try:
            timestamp = pd.Timestamp(value)
        except Exception as exc:
            raise ValueError(f"Unsupported satellite timestamp: {value!r}") from exc
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        else:
            timestamp = timestamp.tz_convert("UTC")
        return timestamp

    @classmethod
    def _validate_satellite_time_contract(cls, satellites_df, data_contract) -> None:
        if not data_contract or "time_step_hours" not in data_contract:
            return
        try:
            expected = float(data_contract["time_step_hours"])
        except (TypeError, ValueError) as exc:
            raise RuntimeError("checkpoint time_step_hours must be numeric") from exc
        if not math.isfinite(expected) or expected <= 0:
            raise RuntimeError("checkpoint time_step_hours must be positive and finite")
        reference_timeline = None
        reference_row = None
        for row_index, row in satellites_df.iterrows():
            timestamps = list(row.get("timestamps", []))
            if len(timestamps) < 2:
                raise RuntimeError(
                    f"satellite {row_index!r} needs at least two timestamps for "
                    "contract validation"
                )
            for state_column in (
                "positions",
                "velocities",
                "sgp4_positions",
                "sgp4_velocities",
            ):
                if state_column in row.index and len(row[state_column]) != len(timestamps):
                    raise RuntimeError(
                        f"satellite {row_index!r} {state_column} length "
                        f"{len(row[state_column])} does not match timestamp length "
                        f"{len(timestamps)}"
                    )
            parsed = [cls._utc_timestamp(value) for value in timestamps]
            timeline = tuple(int(value.value) for value in parsed)
            if reference_timeline is None:
                reference_timeline = timeline
                reference_row = row_index
            elif timeline != reference_timeline:
                raise RuntimeError(
                    f"satellite {row_index!r} UTC timeline differs from satellite "
                    f"{reference_row!r}; inference requires one shared time grid"
                )
            for index, (left, right) in enumerate(zip(parsed, parsed[1:])):
                actual = (right - left).total_seconds() / 3600.0
                if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9):
                    raise RuntimeError(
                        "Satellite sampling interval conflicts with checkpoint data contract: "
                        f"checkpoint={expected}h, data={actual}h at "
                        f"satellite={row_index!r}, transition={index}"
                    )

    def _validate_graph_data_contract(self, data_contract) -> None:
        if not data_contract:
            return
        saved_strategy = data_contract.get("graph_strategy")
        actual_strategy = getattr(self.graph_builder, "strategy_name", None)
        if saved_strategy is not None and str(saved_strategy) != str(actual_strategy):
            raise RuntimeError(
                "Graph strategy conflicts with checkpoint data contract: "
                f"checkpoint={saved_strategy}, builder={actual_strategy}"
            )
        if data_contract.get("max_distance_km") is not None:
            actual_distance = getattr(self.graph_builder, "max_distance", None)
            if actual_distance is None or not math.isclose(
                float(data_contract["max_distance_km"]),
                float(actual_distance),
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise RuntimeError(
                    "Graph max_distance conflicts with checkpoint data contract: "
                    f"checkpoint={data_contract['max_distance_km']}, builder={actual_distance}"
                )
        if saved_strategy == "knn" and data_contract.get("knn_k") is not None:
            actual_k = getattr(self.graph_builder, "knn_k", None)
            if int(data_contract["knn_k"]) != actual_k:
                raise RuntimeError(
                    "Graph KNN k conflicts with checkpoint data contract: "
                    f"checkpoint={data_contract['knn_k']}, builder={actual_k}"
                )
        if data_contract.get("incremental_graph_update") is not None:
            actual_incremental = getattr(
                self.graph_builder, "incremental_graph_update", None
            )
            if bool(data_contract["incremental_graph_update"]) != actual_incremental:
                raise RuntimeError(
                    "Incremental graph mode conflicts with checkpoint data contract"
                )

        graph_source = data_contract.get("graph_state_source")
        if graph_source is not None and graph_source != "sgp4_absolute":
            raise RuntimeError(
                "Online inference requires graph_state_source='sgp4_absolute'; "
                f"checkpoint declares {graph_source!r}"
            )

    @staticmethod
    def _input_mode_from_contract(data_contract, representation: str) -> str:
        if isinstance(data_contract, dict) and data_contract.get("input_mode") is not None:
            mode = str(data_contract["input_mode"]).strip().lower()
        else:
            mode = "residual_history" if representation == "residual" else "target_absolute"
            logger.warning(
                "Legacy checkpoint has no input_mode contract; preserving historical %s semantics",
                mode,
            )
        if mode not in {"sgp4_absolute", "residual_history", "target_absolute"}:
            raise RuntimeError(f"Unsupported checkpoint input_mode={mode!r}")
        return mode

    @staticmethod
    def _validate_input_source_contract(satellites_df, data_contract, representation: str) -> str:
        """Prove that the runtime history can satisfy the checkpoint's causal input contract."""
        mode = SatellitePredictionService._input_mode_from_contract(
            data_contract, representation
        )
        columns = set(satellites_df.columns)
        if mode in {"sgp4_absolute", "residual_history"}:
            required = {"sgp4_positions", "sgp4_velocities"}
            missing = sorted(required - columns)
            if missing:
                raise RuntimeError(
                    f"Checkpoint input_mode={mode!r} requires missing columns: {missing}"
                )
        if mode == "residual_history":
            required = {"positions", "velocities"}
            missing = sorted(required - columns)
            if missing:
                raise RuntimeError(
                    "Observation-assisted residual history is unavailable; missing "
                    f"columns: {missing}"
                )
            has_observed_residual = False
            for _, row in satellites_df.iterrows():
                try:
                    position = np.asarray(row["positions"], dtype=float)
                    velocity = np.asarray(row["velocities"], dtype=float)
                    base_position = np.asarray(row["sgp4_positions"], dtype=float)
                    base_velocity = np.asarray(row["sgp4_velocities"], dtype=float)
                    count = min(len(position), len(velocity), len(base_position), len(base_velocity))
                    if count <= 0:
                        continue
                    pos_delta = np.max(np.abs(position[:count] - base_position[:count]))
                    vel_delta = np.max(np.abs(velocity[:count] - base_velocity[:count]))
                    if pos_delta > 1e-9 or vel_delta > 1e-12:
                        has_observed_residual = True
                        break
                except (TypeError, ValueError, KeyError):
                    continue
            if not has_observed_residual:
                raise RuntimeError(
                    "This checkpoint requires real observed/numerical residual history, but the "
                    "runtime data contains only SGP4 (positions == sgp4_positions). Refusing an "
                    "all-zero residual input. Retrain with input_mode='sgp4_absolute' for TLE-only "
                    "deployment, or provide observation-assisted history."
                )
        if mode == "target_absolute" and representation == "residual":
            raise RuntimeError(
                "Residual checkpoint declares target_absolute input without an explicit supported "
                "deployment contract"
            )
        input_normalization = (
            data_contract.get("input_normalization")
            if isinstance(data_contract, dict)
            else None
        )
        if input_normalization is not None:
            if not isinstance(input_normalization, dict):
                raise RuntimeError("checkpoint input_normalization must be a mapping")
            if input_normalization.get("representation") != mode:
                raise RuntimeError(
                    "checkpoint input_normalization representation conflicts with input_mode"
                )
            if not isinstance(input_normalization.get("enabled"), bool):
                raise RuntimeError("checkpoint input_normalization requires boolean enabled")
            for key in ("position_scale_km", "velocity_scale_km_s"):
                try:
                    scale = float(input_normalization[key])
                except (KeyError, TypeError, ValueError):
                    raise RuntimeError(
                        f"checkpoint input_normalization requires numeric {key}"
                    ) from None
                if not math.isfinite(scale) or scale <= 0:
                    raise RuntimeError(
                        f"checkpoint input_normalization has invalid {key}={scale!r}"
                    )
        task_mode = (
            str(data_contract.get("task_mode", "tracking_assisted")).strip().lower()
            if isinstance(data_contract, dict)
            else "tracking_assisted"
        )
        if task_mode == "tle_only" and mode != "sgp4_absolute":
            raise RuntimeError(
                f"task_mode='tle_only' is incompatible with input_mode={mode!r}"
            )
        return mode

    @staticmethod
    def _validate_state_reference_contract(data_contract) -> None:
        """Reject checkpoints whose state axes/time scale differ from live Skyfield data."""
        if not data_contract:
            return
        frame = data_contract.get("coordinate_frame")
        if frame is not None:
            normalized = str(frame).strip().lower()
            if normalized in {"eci_unspecified", "unknown", ""}:
                logger.warning(
                    "Legacy checkpoint does not identify its coordinate frame (%r); "
                    "assuming GCRS only for backward compatibility.",
                    frame,
                )
            elif normalized != "gcrs":
                raise RuntimeError(
                    "Checkpoint coordinate frame is incompatible with live Skyfield GCRS "
                    f"states: {frame!r}. Convert the checkpoint/data explicitly."
                )
        time_scale = data_contract.get("time_scale")
        if time_scale is not None and str(time_scale).strip().lower() != "utc":
            raise RuntimeError(
                "Checkpoint time scale is incompatible with the UTC inference timeline: "
                f"{time_scale!r}"
            )
        if "state_units" in data_contract and data_contract.get("state_units") != {
            "position": "km",
            "velocity": "km/s",
        }:
            raise RuntimeError(
                "Only checkpoint state units position=km and velocity=km/s are supported"
            )

    @staticmethod
    def _normalize_checkpoint_keys(raw_weights: dict) -> dict:
        """Normalize common wrapper prefixes without guessing at key mappings."""
        if not isinstance(raw_weights, dict) or not raw_weights:
            raise RuntimeError("checkpoint 权重必须是非空 state_dict")
        if not all(isinstance(key, str) for key in raw_weights):
            raise RuntimeError("checkpoint state_dict 包含非字符串权重名，无法安全加载")

        normalized = dict(raw_weights)
        removed_prefixes = []
        for prefix in ("module.", "_orig_mod."):
            while normalized and all(key.startswith(prefix) for key in normalized):
                normalized = {
                    key[len(prefix):]: value for key, value in normalized.items()
                }
                removed_prefixes.append(prefix)

        if len(normalized) != len(raw_weights):
            raise RuntimeError("checkpoint 权重名前缀归一化后发生冲突")
        if removed_prefixes:
            logger.info("checkpoint 权重名已移除统一前缀: %s", removed_prefixes)
        return normalized

    @staticmethod
    def _detect_architecture(state, raw_weights: dict, summary: dict) -> str:
        if isinstance(state, dict):
            arch = state.get("model_architecture")
            if isinstance(arch, str):
                arch = arch.strip().lower()
                if arch in {"orbital_transformer", "stgnn"}:
                    return arch

        model_type = str(summary.get("model_type", "")).strip().lower()
        if "orbitaltransformer" in model_type or "orbital_transformer" in model_type:
            return "orbital_transformer"
        if "stgnn" in model_type or "satellitestgnn" in model_type:
            return "stgnn"
        if "conv_types" in summary or "use_transformer" in summary:
            return "stgnn"

        is_orbital_transformer = any(
            isinstance(k, str)
            and (k.startswith("encoder_blocks.") or k.startswith("decoder.pred_queries"))
            for k in raw_weights.keys()
        )
        return "orbital_transformer" if is_orbital_transformer else "stgnn"

    @staticmethod
    def _infer_checkpoint_meta(raw_weights: dict, architecture: str, summary: dict) -> dict:
        meta = {
            "input_dim": summary.get("input_dim"),
            "edge_attr_dim": summary.get("edge_attr_dim"),
            "hidden_dim": summary.get("hidden_dim"),
            "num_layers": summary.get("num_layers"),
            "seq_len": summary.get("seq_len"),
            "pred_len": summary.get("pred_len"),
            "conv_type": None,
            "heads": summary.get("heads"),
        }

        conv_types = summary.get("conv_types")
        if isinstance(conv_types, (list, tuple)) and conv_types:
            meta["conv_type"] = str(conv_types[0])

        st_layer_indices = set()
        ot_layer_indices = set()

        for key, value in raw_weights.items():
            if not isinstance(key, str) or not torch.is_tensor(value):
                continue
            if meta["input_dim"] is None and key.endswith("input_proj.weight"):
                meta["input_dim"] = int(value.shape[1])
            if meta["hidden_dim"] is None and key.endswith("input_proj.weight"):
                meta["hidden_dim"] = int(value.shape[0])

            if meta["edge_attr_dim"] is None:
                if key.endswith("spatial_conv.lin_edge.weight"):
                    meta["edge_attr_dim"] = int(value.shape[1])
                elif "spatial_conv.conv.lin_edge.weight" in key:
                    meta["edge_attr_dim"] = int(value.shape[1])

            if key.startswith("st_blocks."):
                parts = key.split(".")
                if len(parts) > 1 and parts[1].isdigit():
                    st_layer_indices.add(int(parts[1]))
            if key.startswith("encoder_blocks."):
                parts = key.split(".")
                if len(parts) > 1 and parts[1].isdigit():
                    ot_layer_indices.add(int(parts[1]))

            if (
                meta.get("heads") is None
                and key == "st_blocks.0.spatial_conv.lin.weight"
                and isinstance(meta.get("hidden_dim"), int)
                and meta["hidden_dim"] > 0
            ):
                out_dim = int(value.shape[0])
                hidden = int(meta["hidden_dim"])
                if out_dim % hidden == 0:
                    inferred_heads = out_dim // hidden
                    if inferred_heads > 0:
                        meta["heads"] = inferred_heads

            if meta["pred_len"] is None and key == "decoder.pred_queries" and value.ndim >= 2:
                meta["pred_len"] = int(value.shape[0])

        if meta["num_layers"] is None:
            if architecture == "stgnn" and st_layer_indices:
                meta["num_layers"] = max(st_layer_indices) + 1
            if architecture == "orbital_transformer" and ot_layer_indices:
                meta["num_layers"] = max(ot_layer_indices) + 1

        return meta

    @staticmethod
    def _edge_dim_to_feature_config(edge_attr_dim: Optional[int]) -> tuple[Optional[str], Optional[bool]]:
        mapping = {
            7: ("r", False),
            8: ("r", True),
            14: ("rv", False),
            15: ("rv", True),
            20: ("rv_rtn", False),
            21: ("rv_rtn", True),
        }
        if edge_attr_dim in mapping:
            return mapping[edge_attr_dim]
        return None, None

    @staticmethod
    def _input_dim_to_feature_config(input_dim: Optional[int]) -> Optional[bool]:
        """Map a checkpoint input width to the supported feature schema."""
        if not isinstance(input_dim, int) or isinstance(input_dim, bool) or input_dim <= 0:
            return None
        if input_dim == 6:
            return False
        weather_width = len(tuple(getattr(config, "SPACE_WEATHER_FEATURES", ("f107", "Ap"))))
        if input_dim == 6 + weather_width:
            return True
        return None

    @staticmethod
    def _infer_model_input_dim(model) -> Optional[int]:
        try:
            value = int(model.input_proj.in_features)
            return value if value > 0 else None
        except (AttributeError, TypeError, ValueError):
            return None

    @staticmethod
    def _infer_model_edge_dim(model) -> Optional[int]:
        edge_attr_dim = getattr(model, "edge_attr_dim", None)
        if isinstance(edge_attr_dim, int) and edge_attr_dim > 0:
            return edge_attr_dim

        try:
            lin = model.st_blocks[0].spatial_conv.lin_edge
            if hasattr(lin, "weight"):
                return int(lin.weight.shape[1])
        except Exception:
            pass

        try:
            lin = model.encoder_blocks[0].spatial_conv.conv.lin_edge
            if hasattr(lin, "weight"):
                return int(lin.weight.shape[1])
        except Exception:
            pass

        return None

    @staticmethod
    def _analyze_checkpoint_compatibility(
        raw_weights: dict,
        current_state_dict: dict,
    ) -> _CheckpointCompatibility:
        matched: Dict[str, torch.Tensor] = {}
        unexpected_checkpoint_keys: List[str] = []
        shape_mismatches: Dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        non_tensor_keys: List[str] = []

        for key, value in raw_weights.items():
            if not torch.is_tensor(value):
                non_tensor_keys.append(str(key))
            elif key not in current_state_dict:
                unexpected_checkpoint_keys.append(key)
            elif tuple(current_state_dict[key].shape) == tuple(value.shape):
                matched[key] = value
            else:
                shape_mismatches[key] = (
                    tuple(value.shape),
                    tuple(current_state_dict[key].shape),
                )

        missing_model_keys = [key for key in current_state_dict if key not in matched]
        return _CheckpointCompatibility(
            matched=matched,
            missing_model_keys=missing_model_keys,
            unexpected_checkpoint_keys=unexpected_checkpoint_keys,
            shape_mismatches=shape_mismatches,
            non_tensor_keys=non_tensor_keys,
        )

    @staticmethod
    def _matchable_state_dict(raw_weights: dict, current_state_dict: dict) -> tuple[dict, list]:
        """Backward-compatible wrapper for callers of this private helper."""
        report = SatellitePredictionService._analyze_checkpoint_compatibility(
            raw_weights, current_state_dict
        )
        skipped = (
            report.unexpected_checkpoint_keys
            + list(report.shape_mismatches)
            + report.non_tensor_keys
        )
        return report.matched, skipped

    @staticmethod
    def _is_forward_critical_key(key: str) -> bool:
        """Return whether a missing state key would affect the inference path."""
        return key.startswith(
            (
                "input_proj.",
                "encoder_blocks.",
                "st_blocks.",
                "temporal_transformer.",
                "decoder.",
                "output_layer.",
                "decoder_proj.",
                "hierarchical_decoder.",
            )
        )

    @staticmethod
    def _preview_keys(keys: Sequence[str], limit: int = 5) -> str:
        preview = list(keys)[:limit]
        suffix = " ..." if len(keys) > limit else ""
        return ", ".join(preview) + suffix

    def _validate_checkpoint_compatibility(
        self,
        report: _CheckpointCompatibility,
        current_state_dict: dict,
        checkpoint_path: str,
        *,
        node_embeddings_are_required: bool = False,
    ) -> None:
        checkpoint_coverage = len(report.matched) / max(1, report.checkpoint_tensor_count)
        model_coverage = len(report.matched) / max(1, len(current_state_dict))
        critical_missing = [
            key for key in report.missing_model_keys if self._is_forward_critical_key(key)
        ]
        if node_embeddings_are_required and "node_embedding.weight" in report.missing_model_keys:
            critical_missing.append("node_embedding.weight")

        if critical_missing:
            raise RuntimeError(
                "checkpoint 缺少或形状不匹配推理关键权重，拒绝部分加载: "
                f"{self._preview_keys(critical_missing)}; path={checkpoint_path}"
            )

        if (
            checkpoint_coverage < self._min_checkpoint_load_ratio
            or model_coverage < self._min_checkpoint_load_ratio
        ):
            raise RuntimeError(
                "checkpoint 兼容性不足，拒绝部分加载: "
                f"matched={len(report.matched)}, "
                f"checkpoint_coverage={checkpoint_coverage:.1%}, "
                f"model_coverage={model_coverage:.1%}, "
                f"required={self._min_checkpoint_load_ratio:.1%}, "
                f"shape_mismatches={self._preview_keys(list(report.shape_mismatches)) or 'none'}, "
                f"missing={self._preview_keys(report.missing_model_keys) or 'none'}, "
                f"path={checkpoint_path}"
            )

        if (
            report.unexpected_checkpoint_keys
            or report.shape_mismatches
            or report.non_tensor_keys
            or report.missing_model_keys
        ):
            logger.warning(
                "接受受限的 checkpoint 部分加载: matched=%d checkpoint_coverage=%.1f%% "
                "model_coverage=%.1f%% unexpected=%s shape_mismatches=%s "
                "missing=%s non_tensor=%s",
                len(report.matched),
                checkpoint_coverage * 100,
                model_coverage * 100,
                self._preview_keys(report.unexpected_checkpoint_keys) or "none",
                self._preview_keys(list(report.shape_mismatches)) or "none",
                self._preview_keys(report.missing_model_keys) or "none",
                self._preview_keys(report.non_tensor_keys) or "none",
            )

    def _require_model_seq_len(self) -> int:
        value = self._model_seq_len
        if value is None and self._model is not None:
            value = getattr(self._model, "seq_len", None)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise RuntimeError("无法从已加载模型确定有效的 seq_len")
        return int(value)

    def _require_model_pred_len(self) -> int:
        value = self._model_pred_len
        if value is None and self._model is not None:
            value = getattr(self._model, "pred_len", None)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise RuntimeError("无法从已加载模型确定固定预测长度 pred_len")
        return int(value)

    def _require_model_input_dim(self) -> int:
        value = self._expected_input_dim
        if value is None and self._model is not None:
            value = self._infer_model_input_dim(self._model)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise RuntimeError("无法从已加载模型确定输入特征维度")
        return int(value)

    def _require_model_edge_dim(self) -> int:
        value = self._expected_edge_attr_dim
        if value is None and self._model is not None:
            value = self._infer_model_edge_dim(self._model)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise RuntimeError("无法从已加载模型确定边特征维度")
        return int(value)

    @staticmethod
    def _require_input_feature_dim(x: torch.Tensor, expected_in: int) -> torch.Tensor:
        if not torch.is_tensor(x) or x.ndim != 4:
            raise ValueError("input_features 必须是形状为 [B, T, N, F] 的张量")
        if x.shape[-1] != expected_in:
            raise ValueError(
                "输入特征维度不匹配: "
                f"dataset={x.shape[-1]}, checkpoint/model={expected_in}; "
                "拒绝静默裁剪或零填充。"
            )
        return x

    @staticmethod
    def _require_edge_attr_dim(edge_attr: torch.Tensor, expected_dim: int) -> torch.Tensor:
        if not torch.is_tensor(edge_attr) or edge_attr.ndim != 2:
            raise ValueError("edge_attr 必须是形状为 [E, D] 的张量")
        if edge_attr.shape[-1] != expected_dim:
            raise ValueError(
                "边特征维度不匹配: "
                f"graph={edge_attr.shape[-1]}, checkpoint/model={expected_dim}; "
                "拒绝静默裁剪或零填充。"
            )
        return edge_attr

    @staticmethod
    def _align_input_feature_dim(x: torch.Tensor, expected_in: int) -> torch.Tensor:
        """Compatibility alias that now validates instead of modifying features."""
        return SatellitePredictionService._require_input_feature_dim(x, expected_in)

    @staticmethod
    def _align_edge_attr_dim(edge_attr: torch.Tensor, expected_dim: Optional[int]) -> torch.Tensor:
        """Compatibility alias that now validates instead of modifying features."""
        if expected_dim is None:
            raise RuntimeError("无法验证边特征维度：模型未声明 edge_attr_dim")
        return SatellitePredictionService._require_edge_attr_dim(edge_attr, expected_dim)

    @contextmanager
    def _inference_config_context(self):
        """Use the checkpoint's feature and normalization schemas during inference."""
        if not self._inference_config and self._normalization_contract is None:
            yield
            return
        original_values = {
            key: getattr(config, key) for key in self._inference_config
        }
        scale_original_values = None
        try:
            for key, value in self._inference_config.items():
                setattr(config, key, value)
            if self._normalization_contract is not None:
                scale_original_values = {
                    "NORMALIZE_STATE": config.SCALE.NORMALIZE_STATE,
                    "POS_RESIDUAL_STD": config.SCALE.POS_RESIDUAL_STD,
                    "VEL_RESIDUAL_STD": config.SCALE.VEL_RESIDUAL_STD,
                    "POS_LEO_MEAN": config.SCALE.POS_LEO_MEAN,
                    "VEL_LEO_MEAN": config.SCALE.VEL_LEO_MEAN,
                }
                contract = self._normalization_contract
                config.SCALE.NORMALIZE_STATE = bool(contract["enabled"])
                if contract["representation"] == "residual":
                    config.SCALE.POS_RESIDUAL_STD = float(contract["position_scale_km"])
                    config.SCALE.VEL_RESIDUAL_STD = float(contract["velocity_scale_km_s"])
                else:
                    config.SCALE.POS_LEO_MEAN = float(contract["position_scale_km"])
                    config.SCALE.VEL_LEO_MEAN = float(contract["velocity_scale_km_s"])
                input_contract = (
                    self._data_contract.get("input_normalization")
                    if isinstance(self._data_contract, dict)
                    else None
                )
                if isinstance(input_contract, dict):
                    input_mode = str(input_contract.get("representation", ""))
                    if input_mode == "sgp4_absolute":
                        config.SCALE.POS_LEO_MEAN = float(input_contract["position_scale_km"])
                        config.SCALE.VEL_LEO_MEAN = float(input_contract["velocity_scale_km_s"])
            yield
        finally:
            if scale_original_values is not None:
                for key, value in scale_original_values.items():
                    setattr(config.SCALE, key, value)
            for key, value in original_values.items():
                setattr(config, key, value)

    def _resolve_prediction_horizon(self, prediction_horizon: int) -> tuple[int, int]:
        """Validate a request and return (requested prefix, fixed model horizon)."""
        if isinstance(prediction_horizon, bool) or not isinstance(prediction_horizon, int):
            raise ValueError("prediction_horizon 必须是正整数")
        if prediction_horizon <= 0:
            raise ValueError("prediction_horizon 必须大于 0")

        model_horizon = self._require_model_pred_len()
        if prediction_horizon > model_horizon:
            raise ValueError(
                "请求的 prediction_horizon 超过 checkpoint 的固定 pred_len: "
                f"requested={prediction_horizon}, model_pred_len={model_horizon}; "
                "该服务不会静默截断或自动外推。"
            )
        if prediction_horizon < model_horizon:
            logger.info(
                "请求 horizon=%d 将从 checkpoint 固定输出 pred_len=%d 中安全截取前缀；"
                "返回长度仍严格等于请求值。",
                prediction_horizon,
                model_horizon,
            )
        return prediction_horizon, model_horizon

    def _forward_batch(
        self,
        batch: dict,
        requested_horizon: int,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run one batch after enforcing horizon and feature-shape contracts."""
        if self._model is None:
            raise RuntimeError("教师模型尚未加载")
        requested_horizon, model_horizon = self._resolve_prediction_horizon(requested_horizon)

        x = batch.get("input_features")
        node_mask = batch.get("node_mask")
        if not torch.is_tensor(x):
            raise ValueError("推理批次缺少 input_features 张量")
        if not torch.is_tensor(node_mask):
            raise ValueError("推理批次缺少 node_mask 张量")
        x = x.to(self.device)
        node_mask = node_mask.to(self.device)
        self._require_input_feature_dim(x, self._require_model_input_dim())

        model_seq_len = self._require_model_seq_len()
        if x.shape[1] != model_seq_len:
            raise ValueError(
                "输入时间窗口长度不匹配: "
                f"dataset={x.shape[1]}, checkpoint/model={model_seq_len}"
            )
        if node_mask.ndim != 2 or node_mask.shape != (x.shape[0], x.shape[2]):
            raise ValueError(
                "node_mask 形状不匹配: "
                f"got={tuple(node_mask.shape)}, expected={(x.shape[0], x.shape[2])}"
            )

        raw_edge_indices = batch.get("edge_index_seq")
        raw_edge_attrs = batch.get("edge_attr_seq")
        if not isinstance(raw_edge_indices, (list, tuple)) or not isinstance(raw_edge_attrs, (list, tuple)):
            raise ValueError("推理批次缺少 edge_index_seq 或 edge_attr_seq")
        if len(raw_edge_indices) != x.shape[1] or len(raw_edge_attrs) != x.shape[1]:
            raise ValueError(
                "图时间步数量不匹配: "
                f"edge_index={len(raw_edge_indices)}, edge_attr={len(raw_edge_attrs)}, input={x.shape[1]}"
            )

        edge_index_seq = []
        edge_attr_seq = []
        expected_edge_dim = self._require_model_edge_dim()
        for time_idx, (edges, attrs) in enumerate(zip(raw_edge_indices, raw_edge_attrs)):
            if not isinstance(edges, (list, tuple)) or len(edges) != 1:
                raise ValueError(
                    f"edge_index_seq[{time_idx}] 必须包含一个 batch_size=1 的图"
                )
            if not isinstance(attrs, (list, tuple)) or len(attrs) != 1:
                raise ValueError(
                    f"edge_attr_seq[{time_idx}] 必须包含一个 batch_size=1 的图"
                )
            edge_index = edges[0].to(self.device)
            edge_attr = attrs[0].to(self.device)
            if edge_index.ndim != 2 or edge_index.shape[0] != 2:
                raise ValueError(f"edge_index_seq[{time_idx}] 必须是 [2, E] 张量")
            self._require_edge_attr_dim(edge_attr, expected_edge_dim)
            if edge_attr.shape[0] != edge_index.shape[1]:
                raise ValueError(
                    f"edge_index/edge_attr 行数不匹配 at t={time_idx}: "
                    f"edges={edge_index.shape[1]}, attrs={edge_attr.shape[0]}"
                )
            edge_index_seq.append(edge_index)
            edge_attr_seq.append(edge_attr)

        preds = self._model(x, edge_index_seq, edge_attr_seq, node_mask)
        if not torch.is_tensor(preds) or preds.ndim != 4:
            raise RuntimeError("模型输出必须是形状为 [B, T, N, 6] 的张量")
        expected_pred_shape = (x.shape[0], model_horizon, x.shape[2], 6)
        if tuple(preds.shape) != expected_pred_shape:
            raise RuntimeError(
                "模型输出违反固定 horizon 契约: "
                f"got={tuple(preds.shape)}, expected={expected_pred_shape}"
            )

        baseline_target = batch.get("baseline_target_features")
        if baseline_target is not None:
            if not torch.is_tensor(baseline_target):
                raise ValueError("baseline_target_features 必须是张量")
            baseline_target = baseline_target.to(self.device)
            expected_baseline_shape = (
                x.shape[0], requested_horizon, x.shape[2], expected_pred_shape[-1]
            )
            if tuple(baseline_target.shape) != expected_baseline_shape:
                raise ValueError(
                    "baseline_target_features 形状不匹配: "
                    f"got={tuple(baseline_target.shape)}, expected={expected_baseline_shape}"
                )

        return preds[:, :requested_horizon], baseline_target

    async def update_satellite_data(self, groups: List[str], max_satellites: Optional[int] = None):
        """
        获取指定卫星组的最新TLE数据并转换为ECI轨道序列
        
        Args:
            groups: 卫星组名称列表（例如 ['starlink', 'oneweb']）
            max_satellites: 每个组的最大卫星数量限制
        """
        logger.info(f"🛰️  开始获取卫星组数据: {groups}")
        
        client = CelestrakClient()
        tle_dict_all = {}
        
        for group in groups:
            try:
                tle_str = await client.fetch_tle_by_group(group, max_satellites=max_satellites)
                if tle_str:
                    tle_dict = TLEParser.parse_tle_string(tle_str)
                    tle_dict_all.update(tle_dict)
                    logger.info(f"✅ {group}: 获取 {len(tle_dict)} 颗卫星")
                else:
                    logger.warning(f"⚠️  {group}: 未获取到数据")
            except Exception as e:
                logger.error(f"❌ {group}: 获取失败 - {e}")
        
        if not tle_dict_all:
            raise RuntimeError("未能获取任何卫星数据")
        
        logger.info(f"📊 总计获取 {len(tle_dict_all)} 颗卫星，正在转换为ECI轨道序列...")
        checkpoint = self._find_checkpoint()
        if checkpoint is None:
            raise FileNotFoundError("No usable teacher-model checkpoint was found")
        checkpoint_state = torch.load(checkpoint.path, map_location="cpu")
        data_contract = self._extract_data_contract(checkpoint_state)
        checkpoint_step = None if data_contract is None else data_contract.get("time_step_hours")
        original_time_step = config.TIME_STEP_HOURS
        original_use_hpop = bool(getattr(config, "USE_HPOP_LABELS", False))
        try:
            if checkpoint_step is not None:
                checkpoint_step = float(checkpoint_step)
                if not math.isfinite(checkpoint_step) or checkpoint_step <= 0:
                    raise RuntimeError("checkpoint time_step_hours must be positive and finite")
                config.TIME_STEP_HOURS = checkpoint_step
            # Online inference has TLE observations but no future numerical
            # truth.  Always acquire SGP4 states/baselines here; a residual
            # checkpoint consumes the explicit baseline contract downstream.
            config.USE_HPOP_LABELS = False
            satellites_df = DataPreprocessor.tle_to_eci_sequence(tle_dict_all)
        finally:
            config.TIME_STEP_HOURS = original_time_step
            config.USE_HPOP_LABELS = original_use_hpop
        
        logger.info(f"✅ ECI轨道序列生成完成: {len(satellites_df)} 颗卫星")
        self.satellite_db = satellites_df
        
        return satellites_df

    def _load_teacher_model(self):
        """Load a checkpoint only after proving it matches the inference model."""
        if self._satellite_df is None:
            raise RuntimeError("satellite_db must be set before loading a teacher model")
        checkpoint = self._find_checkpoint()
        if checkpoint is None:
            raise FileNotFoundError("No usable teacher-model checkpoint was found")

        state = torch.load(checkpoint.path, map_location=self.device)
        raw_weights = self._extract_model_weights(state)
        raw_weights = self._normalize_checkpoint_keys(raw_weights)
        summary = self._extract_model_summary(state)
        architecture = self._detect_architecture(state, raw_weights, summary)
        meta = self._infer_checkpoint_meta(raw_weights, architecture, summary)
        normalization_contract = self._extract_normalization_contract(state)
        legacy_representation = None
        if normalization_contract is None and isinstance(state, dict):
            residual_flag = state.get("residual_learning")
            if isinstance(residual_flag, bool):
                legacy_representation = "residual" if residual_flag else "absolute"
                if self.force_absolute and legacy_representation != "absolute":
                    raise RuntimeError(
                        "force_absolute conflicts with legacy checkpoint residual_learning=True"
                    )
        data_contract = self._extract_data_contract(state)
        manifest = state.get("manifest") if isinstance(state, dict) else None
        checkpoint_version = (
            state.get("checkpoint_version")
            if isinstance(state, dict)
            else None
        )
        if checkpoint_version is None and isinstance(manifest, dict):
            checkpoint_version = manifest.get("checkpoint_version")
        if (
            checkpoint_version is not None
            and int(checkpoint_version) >= 3
            and (
                not isinstance(data_contract, dict)
                or not isinstance(data_contract.get("input_normalization"), dict)
            )
        ):
            raise RuntimeError(
                "checkpoint version 3+ requires an explicit input_normalization contract"
            )
        checkpoint_representation = (
            normalization_contract["representation"]
            if normalization_contract is not None
            else legacy_representation
            or ("absolute" if self.force_absolute else "residual")
        )
        self._validate_input_source_contract(
            self._satellite_df, data_contract, checkpoint_representation
        )
        self._validate_satellite_time_contract(self._satellite_df, data_contract)
        self._validate_graph_data_contract(data_contract)
        self._validate_state_reference_contract(data_contract)
        if normalization_contract is None:
            logger.warning(
                "Legacy checkpoint has no normalization contract; using the dataset's explicit "
                "runtime scale only for backward compatibility: %s",
                checkpoint.path,
            )
        else:
            logger.info(
                "Checkpoint normalization contract: enabled=%s representation=%s "
                "position_scale_km=%s velocity_scale_km_s=%s",
                normalization_contract["enabled"],
                normalization_contract["representation"],
                normalization_contract["position_scale_km"],
                normalization_contract["velocity_scale_km_s"],
            )
            if self.force_absolute and normalization_contract["representation"] != "absolute":
                raise RuntimeError(
                    "force_absolute conflicts with the checkpoint normalization contract: "
                    f"checkpoint representation={normalization_contract['representation']}"
                )

        original_values = {
            "INCLUDE_SPACE_WEATHER_FEATURES": getattr(config, "INCLUDE_SPACE_WEATHER_FEATURES", False),
            "EDGE_FEATURE_SET": getattr(config, "EDGE_FEATURE_SET", "r"),
            "INCLUDE_RANGE_RATE": getattr(config, "INCLUDE_RANGE_RATE", False),
            "MODEL_ARCHITECTURE": getattr(config, "MODEL_ARCHITECTURE", "orbital_transformer"),
            "HIDDEN_DIM": getattr(config, "HIDDEN_DIM", 128),
            "NUM_LAYERS": getattr(config, "NUM_LAYERS", 4),
            "SEQ_LEN": getattr(config, "SEQ_LEN", 6),
            "PRED_LEN": getattr(config, "PRED_LEN", 24),
            "MODEL_CONV_TYPE": getattr(config, "MODEL_CONV_TYPE", "GAT"),
            "HEADS": getattr(config, "HEADS", 4),
            "USE_SMALL_MODEL": getattr(config, "USE_SMALL_MODEL", False),
            "OT_USE_NODE_EMBEDDING": getattr(config, "OT_USE_NODE_EMBEDDING", False),
        }

        try:
            input_dim = meta.get("input_dim")
            input_feature_config = self._input_dim_to_feature_config(input_dim)
            if isinstance(input_dim, int) and not isinstance(input_dim, bool) and input_dim > 0:
                if input_feature_config is None:
                    raise RuntimeError(
                        "Checkpoint input_dim cannot be represented by the supported feature schema: "
                        f"{input_dim}. Refusing to pad or truncate input features."
                    )
                config.INCLUDE_SPACE_WEATHER_FEATURES = input_feature_config

            edge_dim = meta.get("edge_attr_dim")
            edge_feature_set, include_range_rate = self._edge_dim_to_feature_config(edge_dim)
            if isinstance(edge_dim, int) and not isinstance(edge_dim, bool) and edge_dim > 0:
                saved_feature_set = (
                    data_contract.get("edge_feature_set")
                    if data_contract is not None
                    else None
                )
                if saved_feature_set is not None:
                    saved_feature_set = str(saved_feature_set)
                    if saved_feature_set not in {"r", "rv", "rv_rtn", "rv_rtn_dyn"}:
                        raise RuntimeError(
                            f"Unsupported checkpoint edge_feature_set={saved_feature_set!r}"
                        )
                    edge_feature_set = saved_feature_set
                    include_range_rate = bool(
                        data_contract.get("include_range_rate", False)
                    )
                if edge_feature_set is None or include_range_rate is None:
                    raise RuntimeError(
                        "Checkpoint edge_attr_dim cannot be represented by the supported graph schema: "
                        f"{edge_dim}. Refusing to pad or truncate edge features."
                    )
                config.EDGE_FEATURE_SET = edge_feature_set
                config.INCLUDE_RANGE_RATE = include_range_rate
                if data_contract is not None:
                    from graph_construction import get_edge_attr_dim

                    if get_edge_attr_dim() != edge_dim:
                        raise RuntimeError(
                            "Checkpoint edge feature contract conflicts with its weight dimensions: "
                            f"contract_dim={get_edge_attr_dim()}, weights_dim={edge_dim}"
                        )

            config.MODEL_ARCHITECTURE = architecture
            config.USE_SMALL_MODEL = False
            for config_name, meta_name in (
                ("HIDDEN_DIM", "hidden_dim"),
                ("NUM_LAYERS", "num_layers"),
                ("SEQ_LEN", "seq_len"),
                ("PRED_LEN", "pred_len"),
                ("HEADS", "heads"),
            ):
                value = meta.get(meta_name)
                if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                    setattr(config, config_name, int(value))
            if meta.get("conv_type"):
                config.MODEL_CONV_TYPE = str(meta["conv_type"])

            if architecture == "orbital_transformer":
                node_embedding_setting = summary.get("use_node_embedding")
                if isinstance(node_embedding_setting, bool):
                    config.OT_USE_NODE_EMBEDDING = node_embedding_setting
                elif node_embedding_setting is None:
                    # Earlier OrbitalTransformer checkpoints did not record this
                    # setting and the constructor default was True.  Preserve that
                    # legacy behavior explicitly instead of silently using the new
                    # default, which is False.
                    config.OT_USE_NODE_EMBEDDING = True
                    logger.warning(
                        "Legacy OrbitalTransformer checkpoint lacks use_node_embedding metadata; "
                        "assuming True for compatibility. Verify the training configuration."
                    )
                else:
                    raise RuntimeError(
                        "Checkpoint model_summary.use_node_embedding must be a boolean"
                    )

            logger.info(
                "Rebuilding checkpoint-compatible model: arch=%s input=%s edge=%s hidden=%s layers=%s",
                architecture,
                meta.get("input_dim"),
                meta.get("edge_attr_dim"),
                meta.get("hidden_dim"),
                meta.get("num_layers"),
            )
            model = create_model(len(self._satellite_df))
            current_state_dict = model.state_dict()
            report = self._analyze_checkpoint_compatibility(raw_weights, current_state_dict)
            self._validate_checkpoint_compatibility(
                report,
                current_state_dict,
                checkpoint.path,
                node_embeddings_are_required=bool(getattr(model, "use_node_embed", False)),
            )

            model_input_dim = self._infer_model_input_dim(model)
            model_edge_dim = self._infer_model_edge_dim(model)
            model_seq_len = getattr(model, "seq_len", None)
            model_pred_len = getattr(model, "pred_len", None)
            contract_values = (model_input_dim, model_edge_dim, model_seq_len, model_pred_len)
            if any(
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
                for value in contract_values
            ):
                raise RuntimeError(
                    "Rebuilt model does not expose a complete inference contract: "
                    f"input={model_input_dim}, edge={model_edge_dim}, "
                    f"seq={model_seq_len}, pred={model_pred_len}"
                )
            if isinstance(input_dim, int) and input_dim > 0 and input_dim != model_input_dim:
                raise RuntimeError(
                    f"Checkpoint/model input dimension mismatch: checkpoint={input_dim}, model={model_input_dim}"
                )
            if isinstance(edge_dim, int) and edge_dim > 0 and edge_dim != model_edge_dim:
                raise RuntimeError(
                    f"Checkpoint/model edge dimension mismatch: checkpoint={edge_dim}, model={model_edge_dim}"
                )

            load_result = model.load_state_dict(report.matched, strict=False)
            if load_result.unexpected_keys:
                raise RuntimeError(
                    "Filtered checkpoint still contains unexpected keys: "
                    f"{self._preview_keys(load_result.unexpected_keys)}"
                )
            if set(load_result.missing_keys) != set(report.missing_model_keys):
                raise RuntimeError(
                    "Checkpoint load diagnostics disagree with PyTorch; refusing ambiguous partial load"
                )

            inference_config = {
                "INCLUDE_SPACE_WEATHER_FEATURES": bool(config.INCLUDE_SPACE_WEATHER_FEATURES),
                "EDGE_FEATURE_SET": config.EDGE_FEATURE_SET,
                "INCLUDE_RANGE_RATE": bool(config.INCLUDE_RANGE_RATE),
                "SEQ_LEN": int(model_seq_len),
                "PRED_LEN": int(model_pred_len),
            }
            if normalization_contract is not None:
                inference_config["RESIDUAL_LEARNING"] = (
                    normalization_contract["representation"] == "residual"
                )
            elif legacy_representation is not None:
                inference_config["RESIDUAL_LEARNING"] = (
                    legacy_representation == "residual"
                )
            if data_contract is not None and data_contract.get("time_step_hours") is not None:
                inference_config["TIME_STEP_HOURS"] = float(data_contract["time_step_hours"])
        finally:
            for key, value in original_values.items():
                setattr(config, key, value)

        self._model = model.to(self.device)
        self._model.eval()
        self._model_seq_len = int(model_seq_len)
        self._model_pred_len = int(model_pred_len)
        self._expected_input_dim = int(model_input_dim)
        self._expected_edge_attr_dim = int(model_edge_dim)
        self._inference_config = inference_config
        self._checkpoint_path = checkpoint.path
        self._normalization_contract = normalization_contract
        self._data_contract = data_contract
        self._legacy_representation = legacy_representation
        self._prediction_cache.clear()
        logger.info(
            "Teacher model loaded: %s (arch=%s, input=%d, edge=%d, seq_len=%d, pred_len=%d, matched=%d)",
            checkpoint.path,
            architecture,
            self._expected_input_dim,
            self._expected_edge_attr_dim,
            self._model_seq_len,
            self._model_pred_len,
            len(report.matched),
        )

    def _find_checkpoint(self) -> Optional[_CheckpointResult]:
        from pathlib import Path

        for path in self._candidate_paths:
            if not path:
                continue
            p = Path(path)
            if p.exists() and p.is_file():
                return _CheckpointResult(str(p), True)
        return None

    def _dataset_representation(self) -> str:
        """Select inference representation from an explicit checkpoint/runtime contract."""
        if self._normalization_contract is not None:
            return str(self._normalization_contract["representation"])
        if self._legacy_representation is not None:
            return self._legacy_representation
        if self.force_absolute:
            return "absolute"
        return "residual" if bool(getattr(config, "RESIDUAL_LEARNING", False)) else "absolute"

    def _dataset_input_mode(self) -> str:
        return self._input_mode_from_contract(
            self._data_contract, self._dataset_representation()
        )

    def _get_dataset(self, pred_len: int) -> SatelliteDataset:
        model_seq_len = self._require_model_seq_len()
        model_pred_len = self._require_model_pred_len()
        if pred_len <= 0 or pred_len > model_pred_len:
            raise ValueError(
                "Inference dataset horizon must be within the checkpoint's fixed pred_len: "
                f"requested={pred_len}, model_pred_len={model_pred_len}"
            )
        if self._satellite_df is None:
            raise RuntimeError("satellite_db must be set before building an inference dataset")
        representation = self._dataset_representation()
        input_mode = self._dataset_input_mode()
        cache_key = (model_seq_len, pred_len, representation, input_mode)
        if cache_key in self._dataset_cache:
            return self._dataset_cache[cache_key]
        dataset = SatelliteDataset(
            satellites_df=self._satellite_df,
            graph_builder=self.graph_builder,
            seq_len=model_seq_len,
            pred_len=pred_len,
            force_absolute=self.force_absolute,
            inference_representation=representation,
            input_mode=input_mode,
        )
        self._dataset_cache[cache_key] = dataset
        return dataset

    def _state_scales_for_dataset(self, dataset: SatelliteDataset) -> tuple[float, float]:
        normalization = self._normalization_contract
        if normalization is not None:
            expected_representation = normalization["representation"]
            actual_representation = getattr(dataset, "data_representation", None)
            if actual_representation != expected_representation:
                raise RuntimeError(
                    "Dataset representation conflicts with checkpoint normalization contract: "
                    f"checkpoint={expected_representation}, dataset={actual_representation}"
                )
            expected_enabled = bool(normalization["enabled"])
            if bool(getattr(dataset, "normalize_state", True)) != expected_enabled:
                raise RuntimeError(
                    "Dataset normalization mode conflicts with checkpoint normalization contract: "
                    f"checkpoint={expected_enabled}, dataset={getattr(dataset, 'normalize_state', None)}"
                )
            if not expected_enabled:
                return 1.0, 1.0

            expected_pos = float(normalization["position_scale_km"])
            expected_vel = float(normalization["velocity_scale_km_s"])
            actual_pos = float(getattr(dataset, "position_scale", float("nan")))
            actual_vel = float(getattr(dataset, "velocity_scale", float("nan")))
            if not math.isclose(actual_pos, expected_pos, rel_tol=1e-9, abs_tol=1e-12):
                raise RuntimeError(
                    "Dataset position scale conflicts with checkpoint normalization contract: "
                    f"checkpoint={expected_pos}, dataset={actual_pos}"
                )
            if not math.isclose(actual_vel, expected_vel, rel_tol=1e-9, abs_tol=1e-12):
                raise RuntimeError(
                    "Dataset velocity scale conflicts with checkpoint normalization contract: "
                    f"checkpoint={expected_vel}, dataset={actual_vel}"
                )
            input_contract = (
                self._data_contract.get("input_normalization")
                if isinstance(self._data_contract, dict)
                else None
            )
            if isinstance(input_contract, dict):
                expected_input_mode = str(input_contract.get("representation", ""))
                if getattr(dataset, "input_mode", None) != expected_input_mode:
                    raise RuntimeError(
                        "Dataset input mode conflicts with checkpoint input normalization: "
                        f"checkpoint={expected_input_mode}, dataset={getattr(dataset, 'input_mode', None)}"
                    )
                for field, attribute in (
                    ("position_scale_km", "input_position_scale"),
                    ("velocity_scale_km_s", "input_velocity_scale"),
                ):
                    expected = float(input_contract[field])
                    actual = float(getattr(dataset, attribute))
                    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12):
                        raise RuntimeError(
                            f"Dataset {attribute} conflicts with checkpoint input normalization: "
                            f"checkpoint={expected}, dataset={actual}"
                        )
            return expected_pos, expected_vel

        if getattr(dataset, "normalize_state", True) is False:
            return 1.0, 1.0
        pos_scale = getattr(dataset, "position_scale", config.SCALE.POSITION_SCALE)
        vel_scale = getattr(dataset, "velocity_scale", config.SCALE.VELOCITY_SCALE)
        return float(pos_scale), float(vel_scale)

    def _restore_absolute(
        self,
        state: torch.Tensor,
        baseline: torch.Tensor | None,
        pos_scale: float,
        vel_scale: float,
        add_baseline: bool,
    ) -> torch.Tensor:
        scale = state.new_tensor([pos_scale] * 3 + [vel_scale] * 3)
        abs_state = state[..., :6] * scale
        if add_baseline and baseline is not None:
            abs_state = abs_state + baseline[..., :6]
        return abs_state

    def predict_orbits(self, satellite_ids: Sequence, prediction_horizon: int):
        """Predict an exact requested prefix of the loaded model's fixed horizon."""
        if self._model is None:
            raise RuntimeError("Teacher model has not been loaded")
        requested_horizon, model_horizon = self._resolve_prediction_horizon(prediction_horizon)

        if requested_horizon in self._prediction_cache:
            cached = self._prediction_cache[requested_horizon]
            requested = [str(s) for s in satellite_ids] if satellite_ids else list(cached.keys())
            return {sid: cached[sid] for sid in requested if sid in cached}

        with self._inference_config_context():
            # The model always executes at its trained fixed horizon. A shorter
            # request supplies an equally short baseline/target window, while the
            # model output is validated at its fixed length before slicing.
            dataset = self._get_dataset(requested_horizon)
            pos_scale, vel_scale = self._state_scales_for_dataset(dataset)
            add_baseline = not getattr(config, "PREDICTION_DECOUPLE_BASELINE", False)
            loader = DataLoader(
                dataset,
                batch_size=1,
                shuffle=False,
                num_workers=0,
                collate_fn=collate_fn,
            )

            results = {}
            with torch.no_grad():
                for batch in loader:
                    preds, baseline_target = self._forward_batch(batch, requested_horizon)
                    use_baseline = (
                        add_baseline
                        and baseline_target is not None
                        and getattr(dataset, "data_representation", None) == "residual"
                    )
                    preds = self._restore_absolute(
                        preds,
                        baseline_target,
                        pos_scale,
                        vel_scale,
                        add_baseline=use_baseline,
                    )
                    preds_np = preds[0].detach().cpu().numpy()
                    if preds_np.shape[0] != requested_horizon:
                        raise RuntimeError(
                            "Prediction result length violates the caller contract: "
                            f"got={preds_np.shape[0]}, requested={requested_horizon}"
                        )
                    for idx, sat_id in enumerate(self._node_ids):
                        results[str(sat_id)] = {
                            "mean_trajectory": preds_np[:, idx, :].tolist()
                        }
                    break  # one origin window is the public one-shot prediction contract

        if not results:
            raise RuntimeError(
                "No valid inference window is available for the loaded model's "
                f"seq_len={self._require_model_seq_len()} and pred_len={model_horizon}"
            )
        self._prediction_cache[requested_horizon] = results
        requested = [str(s) for s in satellite_ids] if satellite_ids else list(results.keys())
        return {sid: results[sid] for sid in requested if sid in results}

    def initialize_state(self, satellite_ids: Sequence, group_name: Optional[str] = None):
        """
        初始化滚动预测状态
        
        Args:
            satellite_ids: 要预测的卫星ID列表
            group_name: 卫星组名称（用于日志）
        """
        import numpy as np
        
        if self._model is None:
            raise RuntimeError("Teacher model has not been loaded")
        model_seq_len = self._require_model_seq_len()
        
        if self._satellite_df is None:
            raise RuntimeError("请先调用 update_satellite_data 获取卫星数据")
        
        # 筛选指定的卫星
        valid_ids = [sid for sid in satellite_ids if sid in self._satellite_df.index]
        if not valid_ids:
            raise ValueError("没有有效的卫星ID")
        
        self._current_sat_ids = valid_ids
        self._current_time_idx = 0
        
        # 初始化状态缓存：存储每颗卫星的历史窗口 [SEQ_LEN, 6]
        self._state_history = {}
        for sat_id in valid_ids:
            positions = np.array(self._satellite_df.loc[sat_id]['positions'])
            velocities = np.array(self._satellite_df.loc[sat_id]['velocities'])
            
            # 取前 SEQ_LEN 个时间步作为初始状态
            if positions.shape[0] < model_seq_len or velocities.shape[0] < model_seq_len:
                raise ValueError(
                    f"Satellite {sat_id} has fewer history points than checkpoint seq_len={model_seq_len}"
                )
            seq_len = model_seq_len
            init_pos = positions[:seq_len]  # [seq_len, 3]
            init_vel = velocities[:seq_len]  # [seq_len, 3]
            init_state = np.concatenate([init_pos, init_vel], axis=1)  # [seq_len, 6]
            
            self._state_history[sat_id] = init_state
        
        logger.info(f"✅ 初始化滚动预测状态: {len(valid_ids)} 颗卫星，窗口长度 {seq_len}")
    
    @staticmethod
    def _rolling_segment(values, start: int, length: int, fallback):
        """Return a fixed-length state segment, repeating a known final state if needed."""
        import numpy as np

        array = np.asarray(values, dtype=np.float32)
        fallback = np.asarray(fallback, dtype=np.float32)
        if array.ndim != 2 or fallback.ndim != 2 or array.shape[1] != fallback.shape[1]:
            raise ValueError("Rolling inference states must be two-dimensional with matching widths")
        if length <= 0 or fallback.shape[0] == 0:
            raise ValueError("Rolling inference requires a positive segment length and fallback state")

        segment = array[max(0, start): max(0, start) + length]
        if segment.shape[0] >= length:
            return segment[:length]
        tail = segment[-1:] if segment.shape[0] else fallback[-1:]
        return np.concatenate(
            [segment, np.repeat(tail, length - segment.shape[0], axis=0)], axis=0
        )

    def _rolling_timestamps(self, values, start: int, length: int) -> list[str]:
        """Return a UTC timeline, extrapolating only at the checkpoint cadence."""
        import pandas as pd

        timestamps = [] if values is None else list(values)
        if not timestamps:
            raise ValueError("Rolling inference requires source timestamps")
        step_hours = (
            float(self._data_contract["time_step_hours"])
            if self._data_contract is not None
            and self._data_contract.get("time_step_hours") is not None
            else float(config.TIME_STEP_HOURS)
        )
        if not math.isfinite(step_hours) or step_hours <= 0:
            raise ValueError("Rolling inference requires a positive finite time step")
        last_source_index = len(timestamps) - 1
        last_source_time = self._utc_timestamp(timestamps[-1])
        result = []
        for index in range(start, start + length):
            if index < len(timestamps):
                timestamp = self._utc_timestamp(timestamps[index])
            else:
                timestamp = last_source_time + pd.Timedelta(
                    hours=step_hours * (index - last_source_index)
                )
            result.append(timestamp.isoformat())
        return result

    def predict_step(self):
        """Perform one rolling step while preserving the fixed-horizon model contract."""
        import numpy as np
        import pandas as pd

        if not hasattr(self, "_current_sat_ids") or not hasattr(self, "_state_history"):
            raise RuntimeError("Call initialize_state before predict_step")
        if self._model is None:
            raise RuntimeError("Teacher model has not been loaded")

        requested_horizon, _ = self._resolve_prediction_horizon(1)
        model_seq_len = self._require_model_seq_len()
        current_time_idx = int(getattr(self, "_current_time_idx", 0))
        temp_data = []

        for sat_id in self._current_sat_ids:
            history = np.asarray(self._state_history[sat_id], dtype=np.float32)
            if history.shape != (model_seq_len, 6):
                raise ValueError(
                    f"Rolling history for {sat_id} has shape {history.shape}; "
                    f"expected {(model_seq_len, 6)}"
                )
            original = self._satellite_df.loc[sat_id]
            source_pos = original.get("positions", history[:, :3])
            source_vel = original.get("velocities", history[:, 3:])
            source_baseline_pos = original.get("sgp4_positions", source_pos)
            source_baseline_vel = original.get("sgp4_velocities", source_vel)

            target_start = current_time_idx + model_seq_len
            target_pos = self._rolling_segment(
                source_pos, target_start, requested_horizon, history[:, :3]
            )
            target_vel = self._rolling_segment(
                source_vel, target_start, requested_horizon, history[:, 3:]
            )
            baseline_history_pos = self._rolling_segment(
                source_baseline_pos, current_time_idx, model_seq_len, history[:, :3]
            )
            baseline_history_vel = self._rolling_segment(
                source_baseline_vel, current_time_idx, model_seq_len, history[:, 3:]
            )
            baseline_target_pos = self._rolling_segment(
                source_baseline_pos, target_start, requested_horizon, baseline_history_pos
            )
            baseline_target_vel = self._rolling_segment(
                source_baseline_vel, target_start, requested_horizon, baseline_history_vel
            )

            rolling_record = {
                    "positions": np.concatenate([history[:, :3], target_pos], axis=0),
                    "velocities": np.concatenate([history[:, 3:], target_vel], axis=0),
                    "sgp4_positions": np.concatenate(
                        [baseline_history_pos, baseline_target_pos], axis=0
                    ),
                    "sgp4_velocities": np.concatenate(
                        [baseline_history_vel, baseline_target_vel], axis=0
                    ),
                    "timestamps": self._rolling_timestamps(
                        original.get("timestamps", []),
                        current_time_idx,
                        model_seq_len + requested_horizon,
                    ),
                }
            for metadata_key in (
                "plane_id",
                "sat_id",
                "raan",
                "inclination",
                "eccentricity",
                "semi_major_axis_km",
            ):
                if metadata_key in original.index:
                    rolling_record[metadata_key] = original[metadata_key]
            temp_data.append(rolling_record)

        temp_df = pd.DataFrame(temp_data, index=self._current_sat_ids)
        with self._inference_config_context():
            temp_dataset = SatelliteDataset(
                satellites_df=temp_df,
                graph_builder=self.graph_builder,
                seq_len=model_seq_len,
                pred_len=requested_horizon,
                force_absolute=self.force_absolute,
                inference_representation=self._dataset_representation(),
                input_mode=self._dataset_input_mode(),
            )
            pos_scale, vel_scale = self._state_scales_for_dataset(temp_dataset)
            add_baseline = not getattr(config, "PREDICTION_DECOUPLE_BASELINE", False)
            loader = DataLoader(
                temp_dataset,
                batch_size=1,
                shuffle=False,
                num_workers=0,
                collate_fn=collate_fn,
            )

            results = {}
            with torch.no_grad():
                for batch in loader:
                    preds, baseline_target = self._forward_batch(batch, requested_horizon)
                    use_baseline = (
                        add_baseline
                        and baseline_target is not None
                        and getattr(temp_dataset, "data_representation", None) == "residual"
                    )
                    preds = self._restore_absolute(
                        preds,
                        baseline_target,
                        pos_scale,
                        vel_scale,
                        add_baseline=use_baseline,
                    )
                    preds_np = preds[0].detach().cpu().numpy()
                    if preds_np.shape != (requested_horizon, len(self._current_sat_ids), 6):
                        raise RuntimeError(
                            "Rolling model output violates the one-step contract: "
                            f"got={preds_np.shape}"
                        )
                    for idx, sat_id in enumerate(self._current_sat_ids):
                        pred_state = preds_np[:, idx, :]
                        results[str(sat_id)] = {"mean_trajectory": pred_state.tolist()}
                        self._state_history[sat_id] = np.vstack(
                            [self._state_history[sat_id][1:], pred_state]
                        )
                    break

        if not results:
            raise RuntimeError("No valid rolling inference window is available")
        self._current_time_idx = current_time_idx + 1
        return results
