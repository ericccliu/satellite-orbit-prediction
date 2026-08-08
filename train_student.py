"""Train the lightweight student model on contract-bearing distilled data."""

from __future__ import annotations

import argparse
import copy
import os
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.backends import cudnn
from torch.optim import AdamW
from torch_geometric.loader import ClusterData, ClusterLoader, DataLoader

from config import config, logger
from distilled_dataset import DistilledSotaDataset, LEGACY_CONTRACT_CHOICES
from graph_construction import SatelliteGraphBuilder
from student_model import LightweightStudentSTGNN


STUDENT_CHECKPOINT_VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train lightweight student model on distilled data")
    parser.add_argument("--distill-file", type=str, default=config.STUDENT_DISTILL_FILE)
    parser.add_argument("--epochs", type=int, default=config.STUDENT_EPOCHS)
    parser.add_argument("--lr", type=float, default=config.STUDENT_LR)
    parser.add_argument("--weight-decay", type=float, default=config.STUDENT_WEIGHT_DECAY)
    parser.add_argument("--hidden-dim", type=int, default=config.STUDENT_HIDDEN_DIM)
    parser.add_argument("--cluster-parts", type=int, default=config.STUDENT_CLUSTER_PARTS)
    parser.add_argument("--cluster-batch-size", type=int, default=config.STUDENT_CLUSTER_BATCH_SIZE)
    parser.add_argument("--model-out", type=str, default=config.STUDENT_MODEL_PATH)
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="Must match artifact metadata; omit to use the contract value.",
    )
    parser.add_argument(
        "--pred-len",
        type=int,
        default=None,
        help="Must match artifact metadata; omit to use the contract value.",
    )
    parser.add_argument("--device", type=str, default=None, help="cpu/cuda; defaults to auto")
    parser.add_argument("--amp", dest="amp", action="store_true", help="Enable mixed precision")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable mixed precision")
    parser.add_argument(
        "--legacy-contract",
        choices=LEGACY_CONTRACT_CHOICES,
        default=None,
        help="Required only for old metadata-free data: explicitly declare absolute or normalized storage.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(getattr(config, "RANDOM_SEED", 42)),
        help="Seed for the satellite-disjoint split and training RNGs.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Satellite-level validation fraction; each satellite belongs to exactly one split.",
    )
    parser.add_argument(
        "--grad-acc-steps",
        type=int,
        default=getattr(config, "STUDENT_GRAD_ACC_STEPS", 1),
    )
    parser.add_argument(
        "--pos-loss-weight",
        type=float,
        default=getattr(config, "STUDENT_POS_LOSS_WEIGHT", 1.0),
    )
    parser.add_argument(
        "--vel-loss-weight",
        type=float,
        default=getattr(config, "STUDENT_VEL_LOSS_WEIGHT", 1.0),
    )
    parser.set_defaults(amp=None)
    return parser.parse_args()


def setup_student_reproducibility(seed: int) -> int:
    """Seed student training and honor the repository deterministic settings."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    deterministic = bool(getattr(config, "DETERMINISTIC_TRAINING", True))
    cudnn.deterministic = deterministic
    cudnn.benchmark = bool(getattr(config, "CUDNN_BENCHMARK", False)) and not deterministic
    try:
        torch.use_deterministic_algorithms(
            deterministic,
            warn_only=bool(getattr(config, "DETERMINISTIC_WARN_ONLY", True)),
        )
    except (AttributeError, RuntimeError, TypeError) as exc:  # pragma: no cover - older torch/backends
        logger.warning("Unable to configure deterministic student training: %s", exc)
    return seed


def _subset_graph_data(full_graph, indices: torch.Tensor):
    """Return a node-induced graph with nodes reindexed to ``0..len(indices)-1``."""
    if indices.ndim != 1 or indices.numel() == 0:
        raise ValueError("A graph subset must contain at least one node index")
    if indices.min().item() < 0 or indices.max().item() >= full_graph.num_nodes:
        raise IndexError("Graph subset indices are out of range")

    subset = copy.copy(full_graph)
    indices = indices.to(dtype=torch.long, device=full_graph.x_history.device)
    subset.x_history = full_graph.x_history.index_select(0, indices)
    subset.y_teacher_labels = full_graph.y_teacher_labels.index_select(0, indices)
    source_ids = list(getattr(full_graph, "node_ids", range(full_graph.num_nodes)))
    subset.node_ids = [source_ids[index] for index in indices.cpu().tolist()]

    edge_index = full_graph.edge_index
    if edge_index is not None and edge_index.numel() > 0:
        edge_index = edge_index.to(indices.device)
        lookup = torch.full(
            (full_graph.num_nodes,), -1, dtype=torch.long, device=indices.device
        )
        lookup[indices] = torch.arange(indices.numel(), device=indices.device)
        remapped_source = lookup[edge_index[0]]
        remapped_target = lookup[edge_index[1]]
        keep = (remapped_source >= 0) & (remapped_target >= 0)
        subset.edge_index = torch.stack(
            [remapped_source[keep], remapped_target[keep]], dim=0
        )
        if getattr(full_graph, "edge_attr", None) is not None:
            subset.edge_attr = full_graph.edge_attr[keep]
    else:
        subset.edge_index = torch.empty((2, 0), dtype=torch.long, device=indices.device)
        if getattr(full_graph, "edge_attr", None) is not None:
            subset.edge_attr = full_graph.edge_attr[:0]
    subset.num_nodes = int(indices.numel())
    return subset


def _split_graph_data(
    full_graph,
    val_ratio: float = 0.15,
    seed: Optional[int] = None,
):
    """Create a reproducible, satellite-disjoint train/validation split.

    Each graph node is a satellite trajectory window. This function groups
    nodes by satellite ID, draws a seeded satellite-group permutation, assigns
    whole satellites to one split only, and induces separate graphs. It does
    *not* split timesteps within a satellite, so teacher trajectories cannot
    leak from training into validation.
    """
    num_nodes = int(full_graph.x_history.size(0))
    if num_nodes < 2:
        raise ValueError("Student validation requires at least two satellite nodes")
    if not 0.0 < float(val_ratio) < 1.0:
        raise ValueError("val_ratio must be strictly between 0 and 1")

    node_ids = list(getattr(full_graph, "node_ids", range(num_nodes)))
    if len(node_ids) != num_nodes:
        raise ValueError("full_graph.node_ids must align one-to-one with graph nodes")
    satellite_groups: dict[str, list[int]] = {}
    for node_index, satellite_id in enumerate(node_ids):
        satellite_groups.setdefault(str(satellite_id), []).append(node_index)
    if len(satellite_groups) < 2:
        raise ValueError("Student validation requires at least two distinct satellite IDs")

    # Grouping first protects future multi-window datasets as well as today's
    # one-node-per-satellite artifact: all windows of a satellite stay together.
    ordered_groups = [
        satellite_groups[satellite_id] for satellite_id in sorted(satellite_groups)
    ]
    target_validation_nodes = min(
        num_nodes - 1, max(1, int(round(num_nodes * float(val_ratio))))
    )
    split_seed = int(getattr(config, "RANDOM_SEED", 42) if seed is None else seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(split_seed)
    group_permutation = torch.randperm(len(ordered_groups), generator=generator).tolist()
    validation_groups: list[list[int]] = []
    validation_count = 0
    for group_position in group_permutation:
        # Keep at least one entire satellite group for training.
        if len(validation_groups) >= len(ordered_groups) - 1:
            break
        if validation_count < target_validation_nodes:
            group = ordered_groups[group_position]
            validation_groups.append(group)
            validation_count += len(group)
    if not validation_groups:  # defensive for future ratio/rounding changes
        validation_groups.append(ordered_groups[group_permutation[0]])

    validation_index_list = sorted(index for group in validation_groups for index in group)
    validation_index_set = set(validation_index_list)
    training_index_list = [index for index in range(num_nodes) if index not in validation_index_set]
    validation_indices = torch.tensor(validation_index_list, dtype=torch.long)
    training_indices = torch.tensor(training_index_list, dtype=torch.long)
    train_graph = _subset_graph_data(full_graph, training_indices)
    validation_graph = _subset_graph_data(full_graph, validation_indices)

    overlap = set(train_graph.node_ids).intersection(validation_graph.node_ids)
    if overlap:
        raise RuntimeError(f"Satellite split leakage detected: {sorted(overlap)!r}")
    return train_graph, validation_graph


def _state_scale_vector(
    state_scales: Any,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build [x,y,z,vx,vy,vz] scales from explicit checkpoint/data metadata."""
    if isinstance(state_scales, torch.Tensor):
        scales = state_scales.to(device=device, dtype=dtype).flatten()
        if scales.numel() == 6:
            return scales
        if scales.numel() == 2:
            return torch.cat([scales[:1].repeat(3), scales[1:].repeat(3)])
        raise ValueError("state_scales tensor must contain two or six values")
    if not isinstance(state_scales, Mapping):
        raise ValueError("Restored-unit evaluation requires explicit state_scales metadata")
    try:
        position_scale = float(state_scales["position_scale_km"])
        velocity_scale = float(state_scales["velocity_scale_km_s"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("state_scales must provide position_scale_km and velocity_scale_km_s") from exc
    if not np.isfinite(position_scale) or not np.isfinite(velocity_scale):
        raise ValueError("state scales must be finite")
    return torch.tensor(
        [position_scale, position_scale, position_scale, velocity_scale, velocity_scale, velocity_scale],
        device=device,
        dtype=dtype,
    )


def evaluate(
    model,
    data,
    device: torch.device,
    *,
    state_scales: Optional[Mapping[str, float] | torch.Tensor] = None,
    student_normalized: Optional[bool] = None,
) -> tuple[float, dict[str, float]]:
    """Evaluate normalized loss plus restored-unit 3D position/velocity RMS."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        batch = data.to(device)
        prediction = model(batch)
        target = batch.y_teacher_labels
        loss = F.mse_loss(prediction, target)
        normalized_rmse = torch.sqrt(loss)

        if student_normalized is None:
            student_normalized = bool(getattr(batch, "student_normalized", True))
        if student_normalized:
            scales = _state_scale_vector(
                state_scales if state_scales is not None else getattr(batch, "state_scales", None),
                device=prediction.device,
                dtype=prediction.dtype,
            )
            error = (prediction - target) * scales
        else:
            error = prediction - target

        position_rms = torch.sqrt(torch.sum(error[..., :3].square(), dim=-1).mean())
        velocity_rms = torch.sqrt(torch.sum(error[..., 3:].square(), dim=-1).mean())
    model.train(was_training)
    return float(loss.item()), {
        "normalized_rmse": float(normalized_rmse.item()),
        "position_rms_km": float(position_rms.item()),
        "velocity_rms_km_s": float(velocity_rms.item()),
    }


def build_student_checkpoint(
    model: LightweightStudentSTGNN,
    dataset: DistilledSotaDataset,
    *,
    epoch: int,
    metrics: Mapping[str, float],
    split_seed: int,
    val_ratio: float,
) -> dict[str, Any]:
    """Persist weights with the scales and data contract needed to interpret them."""
    return {
        "checkpoint_version": STUDENT_CHECKPOINT_VERSION,
        "model_state_dict": model.state_dict(),
        "model_config": {
            "input_dim": int(model.input_dim),
            "seq_len": int(model.seq_len),
            "pred_len": int(model.pred_len),
            "hidden_dim": int(model.hidden_dim),
        },
        "training_representation": "normalized" if dataset.student_normalized else "absolute",
        "state_scales": dict(dataset.state_scales),
        "data_contract": copy.deepcopy(dataset.data_contract),
        "split": {
            "strategy": "seeded_satellite_disjoint",
            "seed": int(split_seed),
            "val_ratio": float(val_ratio),
        },
        "epoch": int(epoch),
        "metrics": dict(metrics),
    }


def main() -> None:
    args = parse_args()
    split_seed = setup_student_reproducibility(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Student training: device=%s, seed=%d", device, split_seed)

    dataset = DistilledSotaDataset(
        distilled_file=args.distill_file,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        graph_builder=SatelliteGraphBuilder(strategy=getattr(config, "GRAPH_STRATEGY", "hybrid")),
        legacy_contract=args.legacy_contract,
    )
    full_graph = dataset.get_full_graph_data()
    train_graph, validation_graph = _split_graph_data(
        full_graph,
        val_ratio=args.val_ratio,
        seed=split_seed,
    )
    logger.info(
        "Student satellite-disjoint split: train_nodes=%d, validation_nodes=%d, contract=%s",
        train_graph.num_nodes,
        validation_graph.num_nodes,
        dataset.data_contract["contract_version"],
    )

    num_workers = 0 if os.name == "nt" else min(4, os.cpu_count() or 2)
    try:
        cluster_data = ClusterData(
            train_graph, num_parts=args.cluster_parts, recursive=False, save_dir=None
        )
        train_loader = ClusterLoader(
            cluster_data,
            batch_size=args.cluster_batch_size,
            shuffle=True,
            num_workers=num_workers,
        )
        logger.info("Using ClusterData student training (%d parts)", args.cluster_parts)
    except ImportError:
        logger.warning("ClusterData dependencies are unavailable; using full-graph training")
        train_loader = DataLoader([train_graph], batch_size=1, shuffle=True, num_workers=num_workers)

    model = LightweightStudentSTGNN(
        input_dim=train_graph.x_history.size(-1),
        seq_len=train_graph.x_history.size(1),
        pred_len=train_graph.y_teacher_labels.size(1),
        hidden_dim=args.hidden_dim,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    use_amp = (
        args.amp if args.amp is not None else getattr(config, "USE_MIXED_PRECISION", False)
    ) and device.type == "cuda"
    grad_acc_steps = max(1, int(args.grad_acc_steps))
    position_weight = max(0.0, float(args.pos_loss_weight))
    velocity_weight = max(0.0, float(args.vel_loss_weight))
    if position_weight + velocity_weight == 0:
        logger.warning("Both student loss weights were zero; restoring 1.0/1.0")
        position_weight = velocity_weight = 1.0

    try:
        from torch.amp import GradScaler as StudentGradScaler
        from torch.amp import autocast as student_autocast

        amp_new_api = True
    except ImportError:  # pragma: no cover - PyTorch < 2.0
        from torch.cuda.amp import GradScaler as StudentGradScaler
        from torch.cuda.amp import autocast as student_autocast

        amp_new_api = False
    scaler = StudentGradScaler(enabled=use_amp)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=15, min_lr=1e-7
    )
    early_stop_patience = max(30, args.epochs // 10)
    best_loss = float("inf")
    best_path = Path(args.model_out)
    best_path.parent.mkdir(parents=True, exist_ok=True)
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader):
            batch = batch.to(device)
            autocast_context = (
                student_autocast(device_type=device.type, enabled=use_amp)
                if amp_new_api
                else student_autocast(enabled=use_amp)
            )
            with autocast_context:
                prediction = model(batch)
                target = batch.y_teacher_labels
                position_loss = F.mse_loss(prediction[..., :3], target[..., :3])
                velocity_loss = F.mse_loss(prediction[..., 3:], target[..., 3:])
                loss = position_weight * position_loss + velocity_weight * velocity_loss

            scaler.scale(loss / grad_acc_steps).backward()
            should_step = (step + 1) % grad_acc_steps == 0 or (step + 1) == len(train_loader)
            if should_step:
                if use_amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.item())

        train_loss = total_loss / max(1, len(train_loader))
        validation_loss, validation_metrics = evaluate(
            model,
            validation_graph,
            device,
            state_scales=dataset.state_scales,
            student_normalized=dataset.student_normalized,
        )
        scheduler.step(validation_loss)
        logger.info(
            "Epoch %03d | train_loss=%.6f | val_loss=%.6f | val_rmse_norm=%.6f | "
            "val_position_3d_rms=%.6f km | val_velocity_3d_rms=%.9f km/s | lr=%.2e",
            epoch,
            train_loss,
            validation_loss,
            validation_metrics["normalized_rmse"],
            validation_metrics["position_rms_km"],
            validation_metrics["velocity_rms_km_s"],
            optimizer.param_groups[0]["lr"],
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            patience_counter = 0
            checkpoint_metrics = {"validation_loss_normalized": validation_loss, **validation_metrics}
            checkpoint = build_student_checkpoint(
                model,
                dataset,
                epoch=epoch,
                metrics=checkpoint_metrics,
                split_seed=split_seed,
                val_ratio=args.val_ratio,
            )
            torch.save(checkpoint, best_path)
            logger.info("Saved contract-bearing student checkpoint to %s", best_path)
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                logger.info("Early stopping at epoch %d", epoch)
                break

    logger.info("Student training complete; best normalized validation loss=%.6f", best_loss)


if __name__ == "__main__":
    main()
