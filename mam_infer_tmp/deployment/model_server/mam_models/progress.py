"""Build dual MAM windows from an STPM progress prediction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MasConditioning:
    long_value: np.ndarray
    long_mask: np.ndarray
    short_value: np.ndarray
    short_mask: np.ndarray
    anchor_indices: np.ndarray
    anchor_progress: np.ndarray


def _window(reference: np.ndarray, anchor: int, offsets: np.ndarray) -> np.ndarray:
    indices = np.clip(anchor + offsets, 0, reference.shape[0] - 1)
    return reference[indices]


def build_mas_conditioning(
    reference: np.ndarray,
    reference_mask: np.ndarray,
    current_progress: float,
    *,
    obs_horizon: int,
    trajectory_length: int,
    long_backward: int,
    long_forward: int,
    short_horizon: int,
) -> MasConditioning:
    """Match ``build_dual_mas_window_condition_batch`` from training."""
    reference = np.asarray(reference, dtype=np.float32)
    reference_mask = np.asarray(reference_mask, dtype=np.float32)
    if reference.ndim != 2 or reference.shape[1] != 8:
        raise ValueError(f"reference MAS must have shape [T,8], got {reference.shape}")
    if reference_mask.shape != reference.shape:
        raise ValueError("reference MAS mask shape differs from reference")
    if trajectory_length <= 0 or obs_horizon <= 0:
        raise ValueError("trajectory_length and obs_horizon must be positive")
    if min(long_backward, long_forward, short_horizon) < 0:
        raise ValueError("MAS horizons must be non-negative")
    delta = 0.0 if trajectory_length == 1 else 1.0 / float(trajectory_length - 1)
    anchor_progress = np.clip(
        float(current_progress)
        + (np.arange(obs_horizon, dtype=np.float32) - (obs_horizon - 1)) * delta,
        0.0,
        1.0,
    )
    anchor_indices = np.asarray(
        [int(np.argmin(np.abs(reference[:, -1] - p))) for p in anchor_progress],
        dtype=np.int64,
    )
    long_offsets = np.arange(-long_backward, long_forward, dtype=np.int64)
    short_offsets = np.arange(short_horizon, dtype=np.int64)
    long_value = np.stack(
        [_window(reference, idx, long_offsets) for idx in anchor_indices], axis=0
    ) if long_offsets.size else np.empty((obs_horizon, 0, 8), dtype=np.float32)
    long_mask = np.stack(
        [_window(reference_mask, idx, long_offsets) for idx in anchor_indices], axis=0
    ) if long_offsets.size else np.empty_like(long_value)
    short_value = np.stack(
        [_window(reference, idx, short_offsets) for idx in anchor_indices], axis=0
    ) if short_offsets.size else np.empty((obs_horizon, 0, 8), dtype=np.float32)
    short_mask = np.stack(
        [_window(reference_mask, idx, short_offsets) for idx in anchor_indices], axis=0
    ) if short_offsets.size else np.empty_like(short_value)
    return MasConditioning(
        long_value=long_value.reshape(obs_horizon, -1),
        long_mask=long_mask.reshape(obs_horizon, -1),
        short_value=short_value.reshape(obs_horizon, -1),
        short_mask=short_mask.reshape(obs_horizon, -1),
        anchor_indices=anchor_indices,
        anchor_progress=anchor_progress,
    )
