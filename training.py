import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import hashlib
import os  # Used for model/checkpoint path handling.
import platform
import sys
from datetime import datetime, timezone
from config import logger, config
from physics_constraints import physics_loss
import numpy as np
import json, tempfile
import math


CHECKPOINT_VERSION = 3
POSITION_METRIC_NAME = "rms_3d_position_km"

try:
    from torch.amp import autocast as _autocast_impl, GradScaler  # PyTorch >= 2.0 preferred API
    _AMP_SUPPORTS_DEVICE_TYPE = True
except ImportError:  # fallback for older versions
    from torch.cuda.amp import autocast as _autocast_impl, GradScaler
    _AMP_SUPPORTS_DEVICE_TYPE = False


def _autocast(device_type: str, enabled: bool = True):
    """Compatibility wrapper for torch autocast APIs."""
    if _AMP_SUPPORTS_DEVICE_TYPE:
        return _autocast_impl(device_type=device_type, enabled=enabled)
    return _autocast_impl(enabled=enabled)

# Read configurable values at runtime so CLI overrides are respected.
def _get_phy_weight():
    return float(getattr(config, 'PHYSICS_LOSS_WEIGHT', 0.1))

def _get_maneuver_weight():
    return float(getattr(config, 'MANEUVER_LOSS_WEIGHT', 0.01))

def _get_huber_delta():
    return float(getattr(config, 'HUBER_DELTA', 0.5))

def _get_grad_clip():
    return float(getattr(config, 'GRADIENT_CLIP', 1.0))

def _get_use_huber():
    return bool(getattr(config, 'USE_HUBER_LOSS', False))

def _get_temporal_weight_mode() -> str:
    mode = getattr(config, 'TEMPORAL_WEIGHT_MODE', None)
    if mode is None:
        mode = getattr(config, 'LOSS_TEMPORAL_WEIGHTING', 'none')
    return str(mode).strip().lower()

def _build_adamw(model, device):
    kwargs = dict(
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    use_fused = getattr(device, 'type', str(device)) == 'cuda'
    if use_fused:
        try:
            return torch.optim.AdamW(model.parameters(), fused=True, **kwargs)
        except Exception as exc:
            logger.warning("AdamW fused unavailable, fallback to standard AdamW: %s", exc)
    return torch.optim.AdamW(model.parameters(), **kwargs)

class SatelliteTrainer:
    def __init__(self, model, train_loader, val_loader, device, **kwargs):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.autocast_device_type = 'cuda' if getattr(device, 'type', str(device)) == 'cuda' else 'cpu'
        self._amp_enabled = bool(getattr(config, 'USE_MIXED_PRECISION', False) and self.autocast_device_type == 'cuda')
        
        # Core training parameters.
        self.max_epochs = kwargs.get('max_epochs', config.MAX_EPOCHS)
        self.patience = kwargs.get('patience', config.PATIENCE)
        self.grad_acc_steps = max(1, int(getattr(config, 'GRAD_ACC_STEPS', 1)))
        
        # Optimizer setup.
        self.optimizer = _build_adamw(model, device)
        
        scheduler_factor = float(getattr(config, 'LR_SCHEDULER_FACTOR', 0.5))
        scheduler_patience = int(getattr(config, 'LR_SCHEDULER_PATIENCE', 8))
        scheduler_min_lr = float(getattr(config, 'LR_SCHEDULER_MIN_LR', 1e-7))
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=scheduler_factor,
            patience=scheduler_patience,
            min_lr=scheduler_min_lr
        )
        
        self.scaler = GradScaler(enabled=self._amp_enabled)
        
        # Mutable training state.
        self.best_rmse = float('inf')
        self.epoch = 0
        self.patience_counter = 0
        self.full_pred_len = getattr(self.model, "pred_len", config.PRED_LEN)
        self.checkpoint_path = kwargs.get('checkpoint_path')
        self.final_checkpoint_path = kwargs.get('final_checkpoint_path')

        # Cache frequently used loss weights.
        self._loss_weights = {
            'pos': float(getattr(config, 'POSITION_LOSS_WEIGHT', 1.0)),
            'vel': float(getattr(config, 'VELOCITY_LOSS_WEIGHT', 0.5)),
            'real_pos': float(getattr(config, 'REAL_POS_LOSS_WEIGHT', 0.0))
        }

        self.use_normalization = bool(getattr(config.SCALE, "NORMALIZE_STATE", True))
        if self.use_normalization:
            self.pos_scale = float(config.SCALE.POS_RESIDUAL_STD if config.RESIDUAL_LEARNING else config.SCALE.POS_LEO_MEAN)
            self.vel_scale = float(config.SCALE.VEL_RESIDUAL_STD if config.RESIDUAL_LEARNING else config.SCALE.VEL_LEO_MEAN)
        else:
            self.pos_scale = 1.0
            self.vel_scale = 1.0

        self.preload_graph_to_device = bool(
            getattr(config, 'PRELOAD_GRAPH_TO_DEVICE', self.autocast_device_type == 'cuda')
        )
        self._scale_tensor_cache = None
        self._scale_tensor_cache_device = None
        self._scale_tensor_cache_dtype = None
        self._warned_missing_maneuver_labels = False
        
        logger.info("OptimizedTrainer initialized (grad_acc=%s)", self.grad_acc_steps)
    
    def _state_scale_tensor(self, reference: torch.Tensor) -> torch.Tensor:
        if (
            self._scale_tensor_cache is None
            or self._scale_tensor_cache_device != reference.device
            or self._scale_tensor_cache_dtype != reference.dtype
        ):
            self._scale_tensor_cache = reference.new_tensor([self.pos_scale] * 3 + [self.vel_scale] * 3)
            self._scale_tensor_cache_device = reference.device
            self._scale_tensor_cache_dtype = reference.dtype
        return self._scale_tensor_cache

    def _to_device(self, tensor: torch.Tensor | None):
        if tensor is None:
            return None
        return tensor.to(self.device, non_blocking=True)

    def _prepare_graph_seq(self, sequence):
        if not self.preload_graph_to_device:
            return sequence

        def _move_item(item):
            if torch.is_tensor(item):
                return item.to(self.device, non_blocking=True)
            if isinstance(item, tuple):
                return tuple(_move_item(v) for v in item)
            if isinstance(item, list):
                return [_move_item(v) for v in item]
            return item

        return [_move_item(step) for step in sequence]

    def _prepare_batch(self, batch):
        x = self._to_device(batch['input_features'])
        y = self._to_device(batch['target_features'])
        baseline_input = self._to_device(batch.get('baseline_input_features'))
        baseline_target = self._to_device(batch.get('baseline_target_features'))
        horizon_mask = self._to_device(batch.get('target_horizon_mask'))
        node_mask = self._to_device(batch['node_mask'])
        edge_index_seq = self._prepare_graph_seq(batch['edge_index_seq'])
        edge_attr_seq = self._prepare_graph_seq(batch['edge_attr_seq'])
        return x, y, baseline_input, baseline_target, horizon_mask, node_mask, edge_index_seq, edge_attr_seq

    def _restore_absolute_state(self, state: torch.Tensor, baseline: torch.Tensor | None) -> torch.Tensor:
        """Denormalize tensors back to km/km_s and optionally add baseline for residual models."""
        state_f = state[..., :6].float()
        scale = self._state_scale_tensor(state_f)
        abs_state = state_f * scale
        if baseline is not None:
            abs_state = abs_state + baseline[..., :6].float()
        return abs_state

    def _reduce_with_mask(self, values: torch.Tensor, node_mask: torch.Tensor | None, horizon_mask: torch.Tensor | None) -> torch.Tensor:
        mask = None
        if node_mask is not None:
            mask = node_mask.unsqueeze(1).unsqueeze(-1).to(values.dtype)
        if horizon_mask is not None:
            hm = horizon_mask.unsqueeze(-1).unsqueeze(-1).to(values.dtype)
            mask = hm if mask is None else mask * hm
        if mask is not None:
            values = values * mask
            denom = mask.sum() * values.size(-1)
        else:
            denom = values.numel()
        return values.sum() / denom.clamp_min(1.0)

    def _masked_sse_and_count(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        node_mask: torch.Tensor | None,
        horizon_mask: torch.Tensor | None,
        *,
        vector_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return additive error totals for unbiased cross-batch aggregation."""
        squared = (pred - target) ** 2
        valid = torch.ones(squared.shape[:-1], dtype=squared.dtype, device=squared.device)
        if node_mask is not None:
            valid = valid * node_mask.to(squared.dtype).unsqueeze(1)
        if horizon_mask is not None:
            valid = valid * horizon_mask.to(squared.dtype).unsqueeze(-1)

        if vector_norm:
            sse = (squared.sum(dim=-1) * valid).sum()
            count = valid.sum()
        else:
            sse = (squared * valid.unsqueeze(-1)).sum()
            count = valid.sum() * squared.shape[-1]
        return sse, count

    def _masked_rmse(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        node_mask: torch.Tensor | None,
        horizon_mask: torch.Tensor | None,
        *,
        vector_norm: bool = False,
    ) -> torch.Tensor:
        sse, count = self._masked_sse_and_count(
            pred,
            target,
            node_mask,
            horizon_mask,
            vector_norm=vector_norm,
        )
        return torch.sqrt(sse / count.clamp_min(1.0))

    def evaluate(self):
        """Load best checkpoint and run validation once."""
        if self.val_loader is None or len(self.val_loader) == 0:
            raise ValueError("val_loader is empty, cannot evaluate model")

        model_path = "models/best_model_residual.pth" if config.RESIDUAL_LEARNING else "models/best_model_absolute.pth"
        if not os.path.exists(model_path):
            model_path = model_path.replace('.pth', '_simplified.pth')
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model file not found: {model_path}")

        logger.info("Loading model: %s", model_path)
        checkpoint = torch.load(model_path, map_location=self.device)
        self._validate_checkpoint_contract(checkpoint, model_path)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
            ckpt_epoch = checkpoint.get("epoch", "unknown")
            ckpt_best = checkpoint.get("best_rmse", None)
            if isinstance(ckpt_best, (float, int)):
                logger.info("Checkpoint epoch=%s, best_rmse=%.4f km", ckpt_epoch, ckpt_best)
            else:
                logger.info("Checkpoint epoch=%s", ckpt_epoch)
        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["state_dict"])
        else:
            self.model.load_state_dict(checkpoint)

        logger.info("Start evaluation")
        val_rmse_real, val_rmse_norm, metrics = self.validate(force_full_horizon=True)

        logger.info("Evaluation result: real_rmse=%.4f km, norm_rmse=%.6f", val_rmse_real, val_rmse_norm)
        if metrics:
            short_parts = [f"{k}={v:.4f} km" for k, v in metrics.items() if k.startswith("rmse@")]
            if short_parts:
                logger.info("Evaluation short-horizon metrics: %s", " | ".join(short_parts))
        return val_rmse_real, val_rmse_norm    
    def train_epoch(self, epoch):
        """Run one training epoch with gradient accumulation and robust guards."""
        if self.train_loader is None:
            raise ValueError("train_loader is None, cannot train")

        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        if num_batches == 0:
            logger.warning("train_loader is empty, skipping epoch")
            return float('inf')

        effective_pred_len = self._get_effective_pred_len(self.epoch)
        original_pred_len = self.model.pred_len
        self.model.pred_len = effective_pred_len

        self.optimizer.zero_grad(set_to_none=True)

        successful_batches = 0
        skipped_updates = 0
        accumulated_batches = 0

        def flush_accumulated_gradients(batch_idx: int) -> None:
            """Average the batches that actually backpropagated, then update once."""
            nonlocal accumulated_batches, skipped_updates
            if accumulated_batches == 0:
                return
            self.scaler.unscale_(self.optimizer)
            inv_count = 1.0 / float(accumulated_batches)
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(inv_count)
            grad_clip = _get_grad_clip()
            if grad_clip > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                if not torch.isfinite(grad_norm):
                    logger.warning(
                        "skip optimizer step due to non-finite grad norm at batch %s",
                        batch_idx,
                    )
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scaler.update()
                    accumulated_batches = 0
                    skipped_updates += 1
                    return
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            accumulated_batches = 0

        try:
            for batch_idx, batch in enumerate(self.train_loader):
                should_flush = (
                    (batch_idx + 1) % self.grad_acc_steps == 0
                    or batch_idx == num_batches - 1
                )
                try:
                    x, y, baseline_input, baseline_target, horizon_mask, node_mask, edge_index_seq, edge_attr_seq = self._prepare_batch(batch)

                    with _autocast(self.autocast_device_type, enabled=self._amp_enabled):
                        predictions = self.model(x, edge_index_seq, edge_attr_seq, node_mask)
                        loss = self._compute_loss(
                            predictions,
                            y,
                            node_mask=node_mask,
                            baseline_target=baseline_target,
                            baseline_input=baseline_input,
                            input_features=x,
                            horizon_mask=horizon_mask,
                        )

                    if not torch.isfinite(loss):
                        logger.warning("skip non-finite loss at batch %s", batch_idx)
                        if should_flush:
                            flush_accumulated_gradients(batch_idx)
                        continue

                    self.scaler.scale(loss).backward()
                    accumulated_batches += 1
                    if should_flush:
                        flush_accumulated_gradients(batch_idx)

                    total_loss += float(loss.detach().item())
                    successful_batches += 1

                except Exception as e:
                    logger.exception(f"batch {batch_idx} failed: {e}")
                    # Backward failures can leave partially written gradients;
                    # discard only the current accumulation window explicitly.
                    self.optimizer.zero_grad(set_to_none=True)
                    accumulated_batches = 0
                    continue
        finally:
            self.model.pred_len = original_pred_len

        if skipped_updates > 0:
            logger.warning("skipped %s optimizer updates due to invalid gradients", skipped_updates)

        if successful_batches == 0:
            logger.error("all batches failed in this epoch")
            return float('inf')

        return total_loss / successful_batches    
    def _compute_loss(
        self,
        pred,
        y,
        node_mask=None,
        baseline_target=None,
        baseline_input=None,
        input_features=None,
        horizon_mask=None,
        maneuver_targets=None,
    ):
        """Compute composite loss, applying physics constraints in absolute space."""
        if pred.size(1) != y.size(1):
            min_steps = min(pred.size(1), y.size(1))
            pred = pred[:, :min_steps]
            y = y[:, :min_steps]
            if baseline_target is not None:
                baseline_target = baseline_target[:, :min_steps]
            if horizon_mask is not None:
                horizon_mask = horizon_mask[:, :min_steps]

        if _get_use_huber():
            base = F.smooth_l1_loss(pred, y, beta=_get_huber_delta(), reduction='none')
        else:
            base = (pred - y) ** 2

        if self._loss_weights['pos'] != 1.0 or self._loss_weights['vel'] != 1.0:
            w = pred.new_tensor([self._loss_weights['pos']] * 3 + [self._loss_weights['vel']] * 3)
            if pred.size(-1) > 6:
                w = torch.cat([w, torch.ones(pred.size(-1) - 6, device=pred.device)])
            base = base * w.view(1, 1, 1, -1)

        weight_mode = _get_temporal_weight_mode()
        if weight_mode != 'none' and pred.size(1) > 1:
            T = pred.size(1)
            w_max = float(getattr(config, 'TEMPORAL_WEIGHT_MAX', 2.0))
            if weight_mode == 'exp_front':
                beta = float(getattr(config, 'TEMPORAL_EXP_BETA', 0.15))
                t = torch.arange(T, device=pred.device, dtype=torch.float32)
                T_minus_1 = torch.tensor(T - 1, device=pred.device, dtype=torch.float32)
                exp_t = torch.exp(-beta * t)
                exp_T = torch.exp(-beta * T_minus_1)
                denom = (1.0 - exp_T).clamp_min(1e-6)
                weights = 1.0 + (exp_t - exp_T) * (w_max - 1.0) / denom
            elif weight_mode == 'exp_back':
                beta = float(getattr(config, 'TEMPORAL_EXP_BETA', 0.15))
                t = torch.arange(T, device=pred.device, dtype=torch.float32)
                exp_t = torch.exp(beta * t)
                exp_0 = torch.exp(beta * torch.tensor(0.0, device=pred.device))
                exp_T = torch.exp(beta * torch.tensor(T - 1, device=pred.device, dtype=torch.float32))
                denom = (exp_T - exp_0).clamp_min(1e-6)
                weights = 1.0 + (exp_t - exp_0) * (w_max - 1.0) / denom
            else:
                weights = torch.linspace(1.0, w_max, T, device=pred.device)
            base = base * weights.view(1, T, 1, 1)

        core_loss = self._reduce_with_mask(base, node_mask, horizon_mask)

        abs_pred = self._restore_absolute_state(pred, baseline_target)
        abs_target = self._restore_absolute_state(y, baseline_target)

        real_pos_weight = float(self._loss_weights.get('real_pos', 0.0))
        if real_pos_weight > 0:
            real_pos_loss = self._reduce_with_mask(
                (abs_pred[..., :3] - abs_target[..., :3]) ** 2, node_mask, horizon_mask
            )
            core_loss = core_loss + real_pos_weight * real_pos_loss

        physics_loss_val = 0.0
        phys_scale_extra = 1.0
        abs_initial_states = None
        if input_features is not None:
            # Physics constraints start at the final observed state, immediately
            # before the forecast horizon (not the first history sample).
            init_state = input_features[:, -1, :, :6]
            init_baseline = baseline_input[:, -1] if baseline_input is not None else None
            abs_initial_states = self._restore_absolute_state(init_state, init_baseline)

        if self.epoch >= getattr(config, 'PHYSICS_LOSS_WARMUP_EPOCHS', 10) and _get_phy_weight() > 0 and abs_initial_states is not None:
            try:
                physics_loss_val = physics_loss(
                    abs_pred,
                    abs_initial_states,
                    input_features,
                    states_are_absolute=True,
                    node_mask=node_mask,
                    horizon_mask=horizon_mask,
                )
                if not torch.isfinite(physics_loss_val):
                    raise FloatingPointError("physics loss became non-finite")
                if getattr(config, 'ADAPTIVE_PHYSICS_CONSTRAINTS', False):
                    try:
                        radii = torch.linalg.vector_norm(abs_initial_states[..., :3], dim=-1)  # (B,N)
                        altitudes = radii - 6378.137  # (B,N)
                        low_th = getattr(config, 'SHELL_ALTITUDE_LOW_KM', 600.0)
                        high_th = getattr(config, 'SHELL_ALTITUDE_HIGH_KM', 700.0)
                        weights_cfg = getattr(config, 'SHELL_PHYSICS_WEIGHTS', {})
                        if getattr(config, 'PER_NODE_PHYSICS_SCALING', False):
                            categories = torch.where(
                                altitudes < low_th,
                                torch.full_like(altitudes, 0),  # low
                                torch.where(
                                    altitudes > high_th,
                                    torch.full_like(altitudes, 2),  # high
                                    torch.full_like(altitudes, 1)   # mid
                                )
                            )  # 0=low,1=mid,2=high
                            scale_map = {
                                0: float(weights_cfg.get('low_altitude', {}).get('PHYSICS_SCALE', 1.0)),
                                1: float(weights_cfg.get('mid_altitude', {}).get('PHYSICS_SCALE', 1.0)),
                                2: float(weights_cfg.get('high_altitude', {}).get('PHYSICS_SCALE', 1.0)),
                            }
                            node_scales = torch.zeros_like(altitudes, dtype=altitudes.dtype)
                            for k, v in scale_map.items():
                                node_scales = node_scales + (categories == k).to(node_scales.dtype) * v
                            valid_scale_mask = (
                                node_mask.to(dtype=torch.bool)
                                if node_mask is not None
                                else torch.ones_like(node_scales, dtype=torch.bool)
                            )
                            if bool(valid_scale_mask.any()):
                                phys_scale_extra = node_scales[valid_scale_mask].mean().item()
                            else:
                                phys_scale_extra = 1.0
                            if self.epoch == getattr(config, 'PHYSICS_LOSS_WARMUP_EPOCHS', 10):
                                logger.info("Adaptive physics scale (node-level): mean_scale=%.2f", phys_scale_extra)
                        else:
                            valid_alt_mask = (
                                node_mask.to(dtype=torch.bool)
                                if node_mask is not None
                                else torch.ones_like(altitudes, dtype=torch.bool)
                            )
                            mean_alt = (
                                altitudes[valid_alt_mask].mean().item()
                                if bool(valid_alt_mask.any())
                                else 0.0
                            )
                            if mean_alt < low_th:
                                category = 'low_altitude'
                            elif mean_alt > high_th:
                                category = 'high_altitude'
                            else:
                                category = 'mid_altitude'
                            phys_scale_extra = float(weights_cfg.get(category, {}).get('PHYSICS_SCALE', 1.0))
                            if self.epoch == getattr(config, 'PHYSICS_LOSS_WARMUP_EPOCHS', 10):
                                logger.info(
                                    "Adaptive physics scale (batch-level): mean_alt=%.1f km, category=%s, scale=%.2f",
                                    mean_alt,
                                    category,
                                    phys_scale_extra,
                                )
                    except Exception as e_alt:
                        logger.warning("Adaptive physics scaling failed: %s", e_alt)
            except ValueError:
                raise
            except Exception as e:
                logger.warning("Physics loss computation failed: %s", e)

        maneuver_loss = pred.new_zeros(())
        maneuver_weight = _get_maneuver_weight()
        if maneuver_weight > 0 and maneuver_targets is None:
            if not self._warned_missing_maneuver_labels:
                logger.warning(
                    "MANEUVER_LOSS_WEIGHT is non-zero but the batch has no maneuver labels; "
                    "maneuver loss is disabled instead of training against synthetic all-zero targets"
                )
                self._warned_missing_maneuver_labels = True
        elif (
            maneuver_weight > 0
            and hasattr(self.model, 'maneuver_head')
            and self.model.last_hidden_state is not None
        ):
            try:
                maneuver_logits = self.model.maneuver_head(self.model.last_hidden_state)
                maneuver_loss = F.binary_cross_entropy_with_logits(
                    maneuver_logits,
                    maneuver_targets.to(device=maneuver_logits.device, dtype=maneuver_logits.dtype),
                )
                maneuver_loss = torch.nan_to_num(maneuver_loss, nan=0.0)
            except Exception as exc:
                raise RuntimeError("failed to compute supervised maneuver loss") from exc

        total_loss = core_loss + _get_phy_weight() * phys_scale_extra * physics_loss_val + maneuver_weight * maneuver_loss
        return torch.where(torch.isnan(total_loss), core_loss, total_loss)
    
    def validate(self, force_full_horizon: bool | None = None):
        """Run validation with globally aggregated, mask-aware error metrics."""
        self.model.eval()
        total_real_sse = 0.0
        total_real_count = 0.0
        total_velocity_sse = 0.0
        total_velocity_count = 0.0
        total_norm_sse = 0.0
        total_norm_count = 0.0
        total_baseline_sse = 0.0
        total_baseline_count = 0.0
        num_batches = len(self.val_loader)
        short_error_totals: dict[int, list[float]] = {}
        short_steps = sorted(
            {
                int(s)
                for s in getattr(config, "SHORT_RMSE_STEPS", ())
                if isinstance(s, (int, float)) and int(s) > 0
            }
        )
        log_short_rmse = bool(getattr(config, "LOG_SHORT_RMSE", False)) and len(short_steps) > 0

        if num_batches == 0:
            logger.warning("validation loader is empty, skip validation")
            return float('inf'), float('inf'), {}

        original_pred_len = self.model.pred_len
        if force_full_horizon is None:
            validate_full_horizon = bool(getattr(config, "VALIDATE_FULL_HORIZON", True))
        else:
            validate_full_horizon = bool(force_full_horizon)
        self.model.pred_len = (
            self.full_pred_len or original_pred_len
            if validate_full_horizon
            else min(self.full_pred_len or original_pred_len, self._get_effective_pred_len(self.epoch))
        )

        try:
            with torch.inference_mode():
                for batch in self.val_loader:
                    x, y, baseline_input, baseline_target, horizon_mask, node_mask, edge_index_seq, edge_attr_seq = self._prepare_batch(batch)

                    with _autocast(self.autocast_device_type, enabled=self._amp_enabled):
                        pred = self.model(x, edge_index_seq, edge_attr_seq, node_mask)

                    min_steps = min(pred.size(1), y.size(1))
                    pred = pred[:, :min_steps]
                    y = y[:, :min_steps]
                    if baseline_target is not None:
                        baseline_target = baseline_target[:, :min_steps]
                    if horizon_mask is not None:
                        horizon_mask = horizon_mask[:, :min_steps]

                    abs_pred = self._restore_absolute_state(pred, baseline_target)
                    abs_target = self._restore_absolute_state(y, baseline_target)

                    norm_sse, norm_count = self._masked_sse_and_count(
                        pred, y, node_mask, horizon_mask
                    )
                    real_sse, real_count = self._masked_sse_and_count(
                        abs_pred[..., :3],
                        abs_target[..., :3],
                        node_mask,
                        horizon_mask,
                        vector_norm=True,
                    )
                    velocity_sse, velocity_count = self._masked_sse_and_count(
                        abs_pred[..., 3:6],
                        abs_target[..., 3:6],
                        node_mask,
                        horizon_mask,
                        vector_norm=True,
                    )
                    total_norm_sse += float(norm_sse.item())
                    total_norm_count += float(norm_count.item())
                    total_real_sse += float(real_sse.item())
                    total_real_count += float(real_count.item())
                    total_velocity_sse += float(velocity_sse.item())
                    total_velocity_count += float(velocity_count.item())

                    if baseline_target is not None:
                        baseline_abs = baseline_target[..., :6]
                        baseline_sse, baseline_count = self._masked_sse_and_count(
                            baseline_abs[..., :3],
                            abs_target[..., :3],
                            node_mask,
                            horizon_mask,
                            vector_norm=True,
                        )
                        total_baseline_sse += float(baseline_sse.item())
                        total_baseline_count += float(baseline_count.item())

                    if log_short_rmse:
                        for step in short_steps:
                            if min_steps < step:
                                continue
                            hmask_short = horizon_mask[:, :step] if horizon_mask is not None else None
                            short_sse, short_count = self._masked_sse_and_count(
                                abs_pred[:, :step, :, :3],
                                abs_target[:, :step, :, :3],
                                node_mask,
                                hmask_short,
                                vector_norm=True,
                            )
                            totals = short_error_totals.setdefault(step, [0.0, 0.0])
                            totals[0] += float(short_sse.item())
                            totals[1] += float(short_count.item())
        finally:
            self.model.pred_len = original_pred_len

        model_rmse = (
            math.sqrt(total_real_sse / total_real_count)
            if total_real_count > 0
            else float('inf')
        )
        norm_rmse = (
            math.sqrt(total_norm_sse / total_norm_count)
            if total_norm_count > 0
            else float('inf')
        )

        metrics = {}
        if total_velocity_count > 0:
            metrics["velocity_rms_km_s"] = math.sqrt(
                total_velocity_sse / total_velocity_count
            )
        for step in short_steps:
            sse, count = short_error_totals.get(step, (0.0, 0.0))
            if count > 0:
                metrics[f"rmse@{step}"] = math.sqrt(sse / count)

        if total_baseline_count > 0:
            baseline_rmse = math.sqrt(total_baseline_sse / total_baseline_count)
            metrics["baseline_rmse"] = baseline_rmse
            metrics["delta_vs_baseline"] = model_rmse - baseline_rmse

        return model_rmse, norm_rmse, metrics
    def train(self):
        """Main training loop with early stopping and checkpointing."""
        logger.info("Start training (max_epochs=%s)", self.max_epochs)

        if self.train_loader is None or len(self.train_loader) == 0:
            raise ValueError("train_loader is empty, cannot train")
        if self.val_loader is None or len(self.val_loader) == 0:
            raise ValueError("val_loader is empty, cannot train")

        logger.info("training start state: best_rmse=%.4f km, epoch=%s", self.best_rmse, self.epoch)

        start_epoch = int(self.epoch)
        if start_epoch >= self.max_epochs:
            logger.info("checkpoint epoch (%s) already reached max_epochs (%s), skip training", start_epoch, self.max_epochs)
            return

        last_epoch = start_epoch - 1
        for epoch in range(start_epoch, self.max_epochs):
            self.epoch = epoch
            last_epoch = epoch
            logger.info("Epoch %s/%s", epoch, self.max_epochs - 1)

            train_loss = self.train_epoch(epoch)
            if not math.isfinite(train_loss):
                raise RuntimeError(f"training loss became non-finite at epoch {epoch}: {train_loss}")

            val_rmse_real, val_rmse_norm, metrics = self.validate()
            if not math.isfinite(val_rmse_real) or not math.isfinite(val_rmse_norm):
                raise RuntimeError(
                    "validation produced a non-finite metric at epoch "
                    f"{epoch}: {POSITION_METRIC_NAME}={val_rmse_real}, normalized_rmse={val_rmse_norm}"
                )

            current_lr = float(self.optimizer.param_groups[0]['lr'])
            logger.info(
                "Epoch %03d | Train Loss: %.6f | Val RMS 3D: %.4f km | Val RMSE (Norm/component): %.6f | LR: %.3e",
                epoch,
                train_loss,
                val_rmse_real,
                val_rmse_norm,
                current_lr,
            )
            if metrics:
                short_parts = [f"{k}={v:.4f} km" for k, v in metrics.items() if k.startswith("rmse@")]
                if short_parts:
                    logger.info("Epoch %03d | Short RMSE | %s", epoch, " | ".join(short_parts))
                if "baseline_rmse" in metrics and "delta_vs_baseline" in metrics:
                    logger.info(
                        "Epoch %03d | Baseline RMSE: %.4f km | Δ(model-baseline): %+.4f km",
                        epoch,
                        metrics["baseline_rmse"],
                        metrics["delta_vs_baseline"],
                    )

            self.scheduler.step(val_rmse_real)

            if val_rmse_real < self.best_rmse:
                old_best = self.best_rmse
                self.best_rmse = val_rmse_real
                self.patience_counter = 0
                logger.info("new best RMSE: %.4f -> %.4f km", old_best, val_rmse_real)
                self._save_checkpoint(path=self.checkpoint_path)
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    logger.info("early stop at epoch %s (patience=%s)", epoch, self.patience)
                    break

        if last_epoch == self.max_epochs - 1:
            final_path = (
                self.final_checkpoint_path
                or f"models/final_model_epoch{last_epoch}.pth"
            )
            self._save_checkpoint(path=final_path)

        logger.info("training completed, best RMSE: %.4f km", self.best_rmse)

    def _training_dataset(self):
        dataset = getattr(self.train_loader, 'dataset', None)
        seen = set()
        while dataset is not None and hasattr(dataset, 'dataset') and id(dataset) not in seen:
            seen.add(id(dataset))
            dataset = dataset.dataset
        return dataset

    def _observed_label_provenance(self) -> dict:
        """Describe labels actually present in the training dataset, not a global flag."""
        dataset = self._training_dataset()
        frame = getattr(dataset, 'satellites_df', None)

        def uniform_value(column: str):
            if frame is None or column not in frame.columns:
                return None
            values = {
                str(value).strip()
                for value in frame[column].dropna().tolist()
                if str(value).strip()
            }
            return next(iter(values)) if len(values) == 1 else ('mixed' if values else None)

        sources = []
        if frame is not None and 'label_source' in frame.columns:
            sources = sorted(
                {
                    str(value).strip().lower()
                    for value in frame['label_source'].dropna().tolist()
                    if str(value).strip()
                }
            )
        source = sources[0] if len(sources) == 1 else ('mixed' if sources else 'unknown')
        uses_hpop = source == 'hpop'
        force_fingerprints = []
        if frame is not None and 'force_model_fingerprint' in frame.columns:
            force_fingerprints = sorted(
                {
                    str(value).strip()
                    for value in frame['force_model_fingerprint'].dropna().tolist()
                    if str(value).strip()
                }
            )
        fingerprint_set_hash = (
            hashlib.sha256('\n'.join(force_fingerprints).encode('ascii')).hexdigest()
            if force_fingerprints
            else None
        )
        return {
            'source': source,
            'sources': sources,
            'label_quality': uniform_value('label_quality'),
            'backend': uniform_value('propagator_backend'),
            'backend_version': uniform_value('propagator_backend_version'),
            'state_frame': uniform_value('state_frame'),
            'native_state_frame': uniform_value('native_state_frame'),
            'native_residual_frame': uniform_value('native_residual_frame'),
            'baseline_frame': uniform_value('baseline_frame'),
            'frame_transform': uniform_value('frame_transform'),
            'alignment_check_is_orbit_truth_validation': uniform_value(
                'alignment_check_is_orbit_truth_validation'
            ),
            'time_scale': uniform_value('time_scale'),
            'state_units': uniform_value('state_units'),
            'force_model_fingerprint': uniform_value('force_model_fingerprint'),
            'force_model_fingerprints': force_fingerprints,
            'force_model_fingerprint_set_hash': fingerprint_set_hash,
            'hpop_backend': str(config.HPOP_BACKEND) if uses_hpop else None,
            'include_j2': bool(config.HPOP_INCLUDE_J2) if uses_hpop else None,
            'include_drag': bool(config.HPOP_INCLUDE_DRAG) if uses_hpop else None,
            'include_srp': bool(config.HPOP_INCLUDE_SRP) if uses_hpop else None,
            'include_third_body': bool(config.HPOP_INCLUDE_THIRD_BODY) if uses_hpop else None,
        }

    def _checkpoint_manifest(self) -> dict:
        """Describe the data/model contract required to interpret the weights."""
        model_summary = self.model.get_architecture() if hasattr(self.model, 'get_architecture') else None
        label_provenance = self._observed_label_provenance()
        state_frame = label_provenance.get('state_frame') or str(
            getattr(config, 'COORDINATE_FRAME', 'ECI_unspecified')
        )
        time_scale = label_provenance.get('time_scale') or str(
            getattr(config, 'TIME_SCALE', 'UTC')
        )
        dataset = self._training_dataset()
        input_mode = str(
            getattr(dataset, 'input_mode', getattr(config, 'MODEL_INPUT_MODE', 'sgp4_absolute'))
        )
        task_mode = str(getattr(dataset, 'task_mode', getattr(config, 'TASK_MODE', 'tle_only')))
        graph_state_source = str(
            getattr(dataset, 'graph_state_source', 'sgp4_absolute')
        )
        input_position_scale = float(
            getattr(dataset, 'input_position_scale', config.SCALE.POS_LEO_MEAN)
        )
        input_velocity_scale = float(
            getattr(dataset, 'input_velocity_scale', config.SCALE.VEL_LEO_MEAN)
        )
        return {
            'checkpoint_version': CHECKPOINT_VERSION,
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'metric': {
                'name': POSITION_METRIC_NAME,
                'aggregation': 'global_sse_over_valid_state_vectors',
            },
            'normalization': {
                'enabled': self.use_normalization,
                'position_scale_km': self.pos_scale,
                'velocity_scale_km_s': self.vel_scale,
                'representation': 'residual' if config.RESIDUAL_LEARNING else 'absolute',
            },
            'data_contract': {
                'seq_len': int(getattr(self.model, 'seq_len', config.SEQ_LEN)),
                'pred_len': int(self.full_pred_len or getattr(self.model, 'pred_len', config.PRED_LEN)),
                'time_step_hours': float(config.TIME_STEP_HOURS),
                'allow_partial_horizon': bool(
                    getattr(config, 'ALLOW_PARTIAL_HORIZON', False)
                ),
                'min_effective_pred_ratio': float(
                    getattr(config, 'MIN_EFFECTIVE_PRED_RATIO', 0.5)
                ),
                'coordinate_frame': state_frame,
                'time_scale': time_scale,
                'state_units': {'position': 'km', 'velocity': 'km/s'},
                'task_mode': task_mode,
                'input_mode': input_mode,
                'input_history_source': {
                    'sgp4_absolute': 'sgp4',
                    'residual_history': 'observed_or_numerical_minus_sgp4',
                    'target_absolute': 'observed_or_numerical_absolute',
                }[input_mode],
                'target_representation': (
                    'residual' if config.RESIDUAL_LEARNING else 'absolute'
                ),
                'target_source': label_provenance.get('source'),
                'baseline_source': 'sgp4',
                'graph_state_source': graph_state_source,
                'forecast_origin_definition': 'last_input_timestamp_utc',
                'future_covariate_source': (
                    'space_weather_timeline'
                    if config.INCLUDE_SPACE_WEATHER_FEATURES else 'none'
                ),
                'input_normalization': {
                    'enabled': self.use_normalization,
                    'representation': input_mode,
                    'position_scale_km': input_position_scale,
                    'velocity_scale_km_s': input_velocity_scale,
                },
                'input_dim': int(getattr(self.model, 'input_dim', config.NODE_FEATURE_DIM)),
                'edge_attr_dim': int(getattr(self.model, 'edge_attr_dim', config.EDGE_ATTR_DIM)),
                'edge_feature_set': str(config.EDGE_FEATURE_SET),
                'include_range_rate': bool(config.INCLUDE_RANGE_RATE),
                'include_space_weather_features': bool(config.INCLUDE_SPACE_WEATHER_FEATURES),
                'graph_strategy': str(config.GRAPH_STRATEGY),
                'max_distance_km': float(config.MAX_DISTANCE),
                'knn_k': int(config.KNN_K),
                'incremental_graph_update': bool(config.INCREMENTAL_GRAPH_UPDATE),
                'phase_threshold_deg': float(config.PHASE_THRESHOLD_DEG),
                'altitude_threshold_km': float(config.ALTITUDE_THRESHOLD_KM),
                'split_group_column': getattr(config, 'SPLIT_GROUP_COLUMN', None),
            },
            'label_provenance': label_provenance,
            'split_contract': {
                'mode': str(config.SPLIT_MODE),
                'satellite_level_isolation': bool(
                    getattr(config, 'SATELLITE_LEVEL_ISOLATION', True)
                ),
                'group_column': getattr(config, 'SPLIT_GROUP_COLUMN', None),
                'seed': int(getattr(config, 'RANDOM_SEED', 42)),
            },
            'model': model_summary,
            'runtime': {
                'python': platform.python_version(),
                'torch': str(torch.__version__),
                'cuda': torch.version.cuda,
                'platform': sys.platform,
                'reproducibility': {
                    'seed': int(getattr(config, 'RANDOM_SEED', 42)),
                    'deterministic_training': bool(
                        getattr(config, 'DETERMINISTIC_TRAINING', True)
                    ),
                    'deterministic_algorithms_enabled': bool(
                        torch.are_deterministic_algorithms_enabled()
                    ),
                    'deterministic_warn_only': bool(
                        torch.is_deterministic_algorithms_warn_only_enabled()
                        if hasattr(torch, 'is_deterministic_algorithms_warn_only_enabled')
                        else getattr(config, 'DETERMINISTIC_WARN_ONLY', True)
                    ),
                    'cudnn_deterministic': bool(torch.backends.cudnn.deterministic),
                    'cudnn_benchmark': bool(torch.backends.cudnn.benchmark),
                    'float32_matmul_precision': (
                        torch.get_float32_matmul_precision()
                        if hasattr(torch, 'get_float32_matmul_precision') else None
                    ),
                    'cuda_sdp': {
                        'flash': bool(torch.backends.cuda.flash_sdp_enabled()),
                        'memory_efficient': bool(
                            torch.backends.cuda.mem_efficient_sdp_enabled()
                        ),
                        'math': bool(torch.backends.cuda.math_sdp_enabled()),
                    } if all(
                        hasattr(torch.backends.cuda, name)
                        for name in (
                            'flash_sdp_enabled',
                            'mem_efficient_sdp_enabled',
                            'math_sdp_enabled',
                        )
                    ) else None,
                },
            },
            'seed': int(getattr(config, 'RANDOM_SEED', 42)),
        }

    def _validate_checkpoint_contract(self, checkpoint: dict, path: str = '<memory>') -> None:
        """Reject checkpoints that would be interpreted with incompatible scales."""
        if not isinstance(checkpoint, dict):
            return

        checkpoint_residual = checkpoint.get('residual_learning')
        if checkpoint_residual is not None and bool(checkpoint_residual) != bool(config.RESIDUAL_LEARNING):
            raise ValueError(
                f"checkpoint representation mismatch for {path}: "
                f"checkpoint residual_learning={checkpoint_residual}, current={config.RESIDUAL_LEARNING}"
            )

        manifest = checkpoint.get('manifest') or {}
        normalization = checkpoint.get('normalization') or manifest.get('normalization')
        if not isinstance(normalization, dict):
            logger.warning("legacy checkpoint has no normalization contract: %s", path)
            return

        checkpoint_enabled = bool(normalization.get('enabled', True))
        if checkpoint_enabled != self.use_normalization:
            raise ValueError(
                f"checkpoint normalization mode mismatch for {path}: "
                f"checkpoint enabled={checkpoint_enabled}, current={self.use_normalization}"
            )

        expected_scales = (
            ('position_scale_km', self.pos_scale),
            ('velocity_scale_km_s', self.vel_scale),
        )
        for key, current_value in expected_scales:
            saved_value = normalization.get(key)
            if saved_value is None:
                raise ValueError(f"checkpoint normalization contract is missing {key}: {path}")
            if not math.isclose(float(saved_value), float(current_value), rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(
                    f"checkpoint {key} mismatch for {path}: "
                    f"checkpoint={saved_value}, current={current_value}"
                )

        data_contract = checkpoint.get('data_contract') or manifest.get('data_contract')
        if isinstance(data_contract, dict):
            observed_provenance = self._observed_label_provenance()
            current_frame = str(
                observed_provenance.get('state_frame')
                or getattr(config, 'COORDINATE_FRAME', 'GCRS')
            ).strip().lower()
            current_time_scale = str(
                observed_provenance.get('time_scale')
                or getattr(config, 'TIME_SCALE', 'UTC')
            ).strip().lower()
            current_contract = {
                'seq_len': int(getattr(self.model, 'seq_len', config.SEQ_LEN)),
                'pred_len': int(self.full_pred_len or getattr(self.model, 'pred_len', config.PRED_LEN)),
                'input_dim': int(getattr(self.model, 'input_dim', config.NODE_FEATURE_DIM)),
                'edge_attr_dim': int(getattr(self.model, 'edge_attr_dim', config.EDGE_ATTR_DIM)),
            }
            for key, current_value in current_contract.items():
                if key in data_contract and int(data_contract[key]) != current_value:
                    raise ValueError(
                        f"checkpoint {key} mismatch for {path}: "
                        f"checkpoint={data_contract[key]}, current={current_value}"
                    )
            saved_step = data_contract.get('time_step_hours')
            if saved_step is not None and not math.isclose(
                float(saved_step), float(config.TIME_STEP_HOURS), rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError(
                    f"checkpoint time_step_hours mismatch for {path}: "
                    f"checkpoint={saved_step}, current={config.TIME_STEP_HOURS}"
                )
            saved_frame = data_contract.get('coordinate_frame')
            if saved_frame is not None and str(saved_frame).strip().lower() != current_frame:
                raise ValueError(
                    f"checkpoint coordinate_frame mismatch for {path}: "
                    f"checkpoint={saved_frame}, current={current_frame}"
                )
            saved_time_scale = data_contract.get('time_scale')
            if (
                saved_time_scale is not None
                and str(saved_time_scale).strip().lower() != current_time_scale
            ):
                raise ValueError(
                    f"checkpoint time_scale mismatch for {path}: "
                    f"checkpoint={saved_time_scale}, current={current_time_scale}"
                )
            exact_contract = {
                'edge_feature_set': str(config.EDGE_FEATURE_SET),
                'include_range_rate': bool(config.INCLUDE_RANGE_RATE),
                'graph_strategy': str(config.GRAPH_STRATEGY),
                'knn_k': int(config.KNN_K),
                'incremental_graph_update': bool(config.INCREMENTAL_GRAPH_UPDATE),
                'allow_partial_horizon': bool(
                    getattr(config, 'ALLOW_PARTIAL_HORIZON', False)
                ),
            }
            dataset = self._training_dataset()
            if dataset is not None:
                exact_contract.update({
                    'task_mode': str(getattr(dataset, 'task_mode', config.TASK_MODE)),
                    'input_mode': str(getattr(dataset, 'input_mode', config.MODEL_INPUT_MODE)),
                    'graph_state_source': str(
                        getattr(dataset, 'graph_state_source', 'sgp4_absolute')
                    ),
                })
            for key, current_value in exact_contract.items():
                if key in data_contract and data_contract[key] != current_value:
                    raise ValueError(
                        f"checkpoint {key} mismatch for {path}: "
                        f"checkpoint={data_contract[key]}, current={current_value}"
                    )
            saved_distance = data_contract.get('max_distance_km')
            if saved_distance is not None and not math.isclose(
                float(saved_distance), float(config.MAX_DISTANCE), rel_tol=1e-9, abs_tol=1e-9
            ):
                raise ValueError(
                    f"checkpoint max_distance_km mismatch for {path}: "
                    f"checkpoint={saved_distance}, current={config.MAX_DISTANCE}"
                )
            saved_min_pred_ratio = data_contract.get('min_effective_pred_ratio')
            if saved_min_pred_ratio is not None and not math.isclose(
                float(saved_min_pred_ratio),
                float(getattr(config, 'MIN_EFFECTIVE_PRED_RATIO', 0.5)),
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"checkpoint min_effective_pred_ratio mismatch for {path}: "
                    f"checkpoint={saved_min_pred_ratio}, "
                    f"current={getattr(config, 'MIN_EFFECTIVE_PRED_RATIO', 0.5)}"
                )
            state_units = data_contract.get('state_units')
            if state_units is not None and state_units != {
                'position': 'km', 'velocity': 'km/s'
            }:
                raise ValueError(f"checkpoint state_units are unsupported for {path}: {state_units}")
            input_normalization = data_contract.get('input_normalization')
            if isinstance(input_normalization, dict) and dataset is not None:
                current_input_mode = str(
                    getattr(dataset, 'input_mode', getattr(config, 'MODEL_INPUT_MODE', 'sgp4_absolute'))
                )
                if current_input_mode == 'residual_history':
                    default_input_position_scale = config.SCALE.POS_RESIDUAL_STD
                    default_input_velocity_scale = config.SCALE.VEL_RESIDUAL_STD
                else:
                    default_input_position_scale = config.SCALE.POS_LEO_MEAN
                    default_input_velocity_scale = config.SCALE.VEL_LEO_MEAN
                expected_input_contract = {
                    'enabled': bool(getattr(dataset, 'normalize_state', True)),
                    'representation': current_input_mode,
                    'position_scale_km': float(
                        getattr(dataset, 'input_position_scale', default_input_position_scale)
                    ),
                    'velocity_scale_km_s': float(
                        getattr(dataset, 'input_velocity_scale', default_input_velocity_scale)
                    ),
                }
                for key, current_value in expected_input_contract.items():
                    if key not in input_normalization:
                        raise ValueError(
                            f"checkpoint input_normalization is missing {key}: {path}"
                        )
                    saved_value = input_normalization[key]
                    if isinstance(current_value, float):
                        matches = math.isclose(
                            float(saved_value), current_value, rel_tol=1e-9, abs_tol=1e-12
                        )
                    else:
                        matches = saved_value == current_value
                    if not matches:
                        raise ValueError(
                            f"checkpoint input_normalization.{key} mismatch for {path}: "
                            f"checkpoint={saved_value}, current={current_value}"
                        )

        saved_provenance = checkpoint.get('label_provenance') or manifest.get(
            'label_provenance'
        )
        if isinstance(saved_provenance, dict):
            current_provenance = self._observed_label_provenance()
            saved_source = str(saved_provenance.get('source') or '').strip().lower()
            current_source = str(current_provenance.get('source') or '').strip().lower()
            if saved_source not in {'', 'unknown'}:
                if current_source in {'', 'unknown'}:
                    raise ValueError(
                        f"cannot validate checkpoint label provenance for {path}: "
                        "the current training dataset has no label_source"
                    )
                provenance_keys = (
                    'source',
                    'backend',
                    'backend_version',
                    'state_frame',
                    'native_state_frame',
                    'native_residual_frame',
                    'baseline_frame',
                    'frame_transform',
                    'time_scale',
                    'state_units',
                    'force_model_fingerprint_set_hash',
                )
                for key in provenance_keys:
                    saved_value = saved_provenance.get(key)
                    if saved_value in (None, ''):
                        continue
                    current_value = current_provenance.get(key)
                    if str(current_value).strip().lower() != str(saved_value).strip().lower():
                        raise ValueError(
                            f"checkpoint label_provenance.{key} mismatch for {path}: "
                            f"checkpoint={saved_value}, current={current_value}"
                        )
        elif manifest:
            logger.warning("checkpoint manifest has no label provenance contract: %s", path)

        model_contract = checkpoint.get('model_summary') or manifest.get('model')
        if hasattr(self.model, 'use_node_embed'):
            if isinstance(model_contract, dict) and 'use_node_embedding' in model_contract:
                saved_node_embedding = bool(model_contract['use_node_embedding'])
                if saved_node_embedding != bool(self.model.use_node_embed):
                    raise ValueError(
                        f"checkpoint use_node_embedding mismatch for {path}: "
                        f"checkpoint={saved_node_embedding}, current={self.model.use_node_embed}"
                    )
            else:
                logger.warning(
                    "legacy OrbitalTransformer checkpoint does not declare use_node_embedding: %s",
                    path,
                )

    def _save_checkpoint(self, path: str = None):
        """
        Atomically persist a full training checkpoint.
        Args:
            path: Optional output path.
                  - residual mode: models/best_model_residual.pth
                  - absolute mode: models/best_model_absolute.pth
        """
        if path is None:
            # Auto-name based on training mode.
            if config.RESIDUAL_LEARNING:
                path = "models/best_model_residual.pth"
                logger.info("Saving residual-learning checkpoint")
            else:
                path = "models/best_model_absolute.pth"
                logger.info("Saving absolute-mode checkpoint")
        
        checkpoint_dir = os.path.dirname(path) or "."
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        manifest = self._checkpoint_manifest()
        checkpoint = {
            'checkpoint_version': CHECKPOINT_VERSION,
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict() if self._amp_enabled else None,
            'best_rmse': self.best_rmse,
            'metric_name': POSITION_METRIC_NAME,
            'residual_learning': config.RESIDUAL_LEARNING,  # Record training mode.
            'model_architecture': config.MODEL_ARCHITECTURE,  # Record model architecture type.
            'model_summary': manifest['model'],
            'normalization': manifest['normalization'],
            'data_contract': manifest['data_contract'],
            'manifest': manifest,
        }
        
        # Atomic write via temporary file then replace.
        with tempfile.NamedTemporaryFile('wb', dir=checkpoint_dir, delete=False) as f:
            temp_path = f.name
            torch.save(checkpoint, temp_path)
        
        try:
            os.replace(temp_path, path)
            logger.info("Model checkpoint saved: %s (epoch=%s)", path, self.epoch)
            # Flush handlers so logs are visible immediately.
            for h in logging.getLogger().handlers:
                try:
                    if hasattr(h, 'flush'):
                        h.flush()
                except Exception:
                    pass
        except Exception as e:
            logger.exception("Checkpoint replace failed: %s", e)
            # Fallback: write directly to target path.
            try:
                torch.save(checkpoint, path)
                logger.info("Model checkpoint saved via fallback: %s (epoch=%s)", path, self.epoch)
            except Exception as e2:
                logger.exception("Fallback checkpoint save failed: %s", e2)

        # Save a lightweight checkpoint that still preserves interpretation metadata.
        try:
            simp_path = path.replace('.pth', '_simplified.pth')
            torch.save(
                {
                    'checkpoint_version': CHECKPOINT_VERSION,
                    'model_state_dict': self.model.state_dict(),
                    'metric_name': POSITION_METRIC_NAME,
                    'residual_learning': config.RESIDUAL_LEARNING,
                    'model_architecture': config.MODEL_ARCHITECTURE,
                    'model_summary': manifest['model'],
                    'normalization': manifest['normalization'],
                    'data_contract': manifest['data_contract'],
                    'manifest': manifest,
                },
                simp_path,
            )
            logger.info("Simplified model checkpoint saved: %s (epoch=%s)", simp_path, self.epoch)
            for h in logging.getLogger().handlers:
                try:
                    if hasattr(h, 'flush'):
                        h.flush()
                except Exception:
                    pass
        except Exception:
            logger.exception("Failed to save simplified checkpoint")

    def _get_effective_pred_len(self, epoch: int) -> int:
        try:
            full_len = self.full_pred_len or self.model.pred_len
            short_len = max(1, min(getattr(config, "CURRICULUM_SHORT_PRED_LEN", full_len), full_len))
            medium_len = max(
                short_len,
                min(getattr(config, "CURRICULUM_MEDIUM_PRED_LEN", full_len), full_len),
            )
            stage_one = getattr(config, "CURRICULUM_EPOCHS", 0)
            stage_two = getattr(config, "CURRICULUM_STAGE2_EPOCHS", 0)
            if epoch < stage_one:
                return short_len
            if epoch < stage_one + stage_two:
                return medium_len
            return full_len
        except Exception:
            return getattr(self.model, "pred_len", 1)
    
    def load_checkpoint(self, path: str) -> None:
        if not os.path.exists(path):
            logger.warning("checkpoint file does not exist: %s, training will start from scratch", path)
            return

        try:
            checkpoint = torch.load(path, map_location=self.device)
            if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
                raise ValueError("resume checkpoint must contain model_state_dict and optimizer state")
            self._validate_checkpoint_contract(checkpoint, path)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

            scheduler_state = checkpoint.get("scheduler_state_dict")
            if isinstance(scheduler_state, dict):
                try:
                    self.scheduler.load_state_dict(scheduler_state)
                except Exception as exc:
                    logger.warning("failed to restore scheduler state: %s", exc)

            scaler_state = checkpoint.get("scaler_state_dict")
            if self._amp_enabled and isinstance(scaler_state, dict):
                try:
                    self.scaler.load_state_dict(scaler_state)
                except Exception as exc:
                    logger.warning("failed to restore scaler state: %s", exc)

            self.epoch = int(checkpoint.get("epoch", 0)) + 1
            if checkpoint.get("metric_name") == POSITION_METRIC_NAME:
                self.best_rmse = float(checkpoint.get("best_rmse", float("inf")))
            else:
                self.best_rmse = float("inf")
                logger.warning(
                    "checkpoint uses a legacy or unknown validation metric; "
                    "best_rmse is reset so it is not compared with %s",
                    POSITION_METRIC_NAME,
                )
            logger.info("checkpoint restored from %s, resume at epoch %s", path, self.epoch)
        except Exception as exc:
            logger.exception("failed to load checkpoint %s", path)
            raise RuntimeError(f"failed to load checkpoint {path}") from exc

