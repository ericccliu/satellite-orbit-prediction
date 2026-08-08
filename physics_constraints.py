"""
Physics loss utilities used to regularise orbital predictions.
"""

import torch
import torch.nn.functional as F

from config import config


class PhysicsConstraint:
    """Thin wrapper around physics_loss for compatibility with the prediction service."""

    def __init__(self, mode: str | None = None):
        self.mode = mode or getattr(config, "PHYSICS_LOSS_MODE", "derivative")

    def __call__(
        self,
        pred_states,
        initial_states,
        features=None,
        mode: str | None = None,
        node_mask=None,
        horizon_mask=None,
        states_are_absolute: bool = False,
    ):
        return physics_loss(
            pred_states,
            initial_states,
            features,
            mode or self.mode,
            states_are_absolute=states_are_absolute,
            node_mask=node_mask,
            horizon_mask=horizon_mask,
        )

    def compute(self, pred_states, initial_states, features=None, mode: str | None = None, **kwargs):
        return self.__call__(pred_states, initial_states, features, mode, **kwargs)


def calculate_orbital_energy(positions: torch.Tensor, velocities: torch.Tensor, gm: float = config.GM) -> torch.Tensor:
    """Return specific orbital energy."""
    # A sub-millimetre radius is non-physical and can overflow even float32.
    # Invalid/padded nodes are masked later, but intermediate values must stay finite.
    r = torch.norm(positions, dim=-1).clamp_min(1e-6)
    v = torch.norm(velocities, dim=-1)
    return 0.5 * (v**2) - (gm / r)


def calculate_angular_momentum(positions: torch.Tensor, velocities: torch.Tensor) -> torch.Tensor:
    """Return specific angular momentum vector."""
    return torch.cross(positions, velocities, dim=-1)


def _masked_mse(
    error: torch.Tensor,
    node_mask: torch.Tensor | None,
    horizon_mask: torch.Tensor | None,
    *,
    transition_mask: bool = False,
) -> torch.Tensor:
    """Return an MSE over valid nodes/times without letting padding contribute."""
    if error.numel() == 0:
        return error.sum() * 0.0

    has_feature_axis = error.ndim == 4
    base_shape = error.shape[:-1] if has_feature_axis else error.shape
    mask = torch.ones(base_shape, dtype=error.dtype, device=error.device)

    if node_mask is not None:
        nm = node_mask.to(device=error.device, dtype=error.dtype)
        mask = mask * nm.unsqueeze(1)

    if horizon_mask is not None:
        hm = horizon_mask.to(device=error.device, dtype=error.dtype)
        if transition_mask:
            hm = hm[:, 1:] * hm[:, :-1]
        hm = hm[:, : base_shape[1]]
        mask = mask * hm.unsqueeze(-1)

    valid = mask > 0
    if has_feature_axis:
        safe_error = torch.where(valid.unsqueeze(-1), error, torch.zeros_like(error))
        numerator = safe_error.square().sum()
        denominator = mask.sum() * error.shape[-1]
    else:
        safe_error = torch.where(valid, error, torch.zeros_like(error))
        numerator = safe_error.square().sum()
        denominator = mask.sum()
    return numerator / denominator.clamp_min(1.0)


def physics_loss(
    pred_states,
    initial_states,
    features,
    mode=None,
    states_are_absolute: bool = False,
    node_mask: torch.Tensor | None = None,
    horizon_mask: torch.Tensor | None = None,
):
    """
    Compute physics-based losses.

    Args:
        pred_states: (B, T, N, 6) predicted states.
        initial_states: (B, N, 6) starting states.
        features: placeholder for API compatibility (unused).
        mode: 'conservation' | 'derivative'. If None, falls back to config.
        states_are_absolute: when True, inputs are already in km/km_s and no rescaling is applied.
        node_mask: optional (B, N) validity mask.
        horizon_mask: optional (B, T) validity mask. Derivative mode only
            accepts transitions whose two endpoints are both valid.
    """
    mode = mode or getattr(config, "PHYSICS_LOSS_MODE", "derivative")

    pos_scale = 1.0 if states_are_absolute else config.SCALE.POSITION_SCALE
    vel_scale = 1.0 if states_are_absolute else config.SCALE.VELOCITY_SCALE

    # Physics in half precision is unsafe at orbital scales (GM/r and squared
    # residuals). Casting preserves autograd while keeping intermediates finite.
    pred_states_f = pred_states.float()
    initial_states_f = initial_states.float()
    pred_pos_real = pred_states_f[..., :3] * pos_scale
    pred_vel_real = pred_states_f[..., 3:] * vel_scale

    if mode == "conservation":
        initial_pos_real = initial_states_f[..., :3] * pos_scale
        initial_vel_real = initial_states_f[..., 3:] * vel_scale

        initial_energy = calculate_orbital_energy(initial_pos_real, initial_vel_real).unsqueeze(1)
        pred_energy = calculate_orbital_energy(pred_pos_real, pred_vel_real)

        return _masked_mse(
            pred_energy - initial_energy.expand_as(pred_energy),
            node_mask,
            horizon_mask,
        )

    if mode == "derivative":
        delta_t = config.TIME_STEP_HOURS * 3600.0
        if delta_t <= 0:
            raise ValueError("TIME_STEP_HOURS must be positive for derivative physics loss")

        initial_pos_real = initial_states_f[..., :3] * pos_scale
        initial_vel_real = initial_states_f[..., 3:] * vel_scale
        all_positions = torch.cat([initial_pos_real.unsqueeze(1), pred_pos_real], dim=1)
        all_velocities = torch.cat([initial_vel_real.unsqueeze(1), pred_vel_real], dim=1)
        est_vel_real = (all_positions[:, 1:] - all_positions[:, :-1]) / delta_t
        target_vel_real = all_velocities[:, :-1]

        transition_horizon_mask = horizon_mask
        if horizon_mask is not None:
            hm = horizon_mask.to(device=pred_states.device)
            transition_horizon_mask = torch.cat(
                [hm[:, :1], hm[:, 1:] * hm[:, :-1]], dim=1
            )

        return _masked_mse(
            est_vel_real - target_vel_real,
            node_mask,
            transition_horizon_mask,
        )

    raise ValueError(f"Unsupported physics loss mode: {mode!r}")
