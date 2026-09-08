"""Absolute-XYZ and row-based rotation-6D action helpers."""

from __future__ import annotations

import numpy as np

from pose_umi import (
    _finite,
    intrinsic_xyz_to_matrix,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)


SOURCE_ACTION_DIM = 7
ABS6D_ACTION_DIM = 10
ABS6D_MAS_STEP_DIM = 11


def matrix_to_intrinsic_xyz(matrix: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to the canonical intrinsic-XYZ Euler branch."""

    rotation = _finite(matrix, (3, 3), "rotation_matrix")
    sy = np.clip(rotation[..., 0, 2], -1.0, 1.0)
    ry = np.arcsin(sy)
    regular = np.abs(np.cos(ry)) > 1e-7
    rx = np.where(
        regular,
        np.arctan2(-rotation[..., 1, 2], rotation[..., 2, 2]),
        np.arctan2(rotation[..., 2, 1], rotation[..., 1, 1]),
    )
    rz = np.where(
        regular,
        np.arctan2(-rotation[..., 0, 1], rotation[..., 0, 0]),
        0.0,
    )
    return np.stack((rx, ry, rz), axis=-1).astype(np.float32)


def absolute_euler_action_to_abs6d(absolute_action: np.ndarray) -> np.ndarray:
    """Convert absolute ``[xyz, intrinsic-XYZ Euler, gripper]`` to 10D."""

    action = _finite(absolute_action, (SOURCE_ACTION_DIM,), "absolute_euler_action")
    rotation = intrinsic_xyz_to_matrix(action[..., 3:6])
    return np.concatenate(
        (action[..., :3], matrix_to_rotation_6d(rotation), action[..., 6:7]),
        axis=-1,
    ).astype(np.float32)


def absolute_abs6d_to_matrix(
    absolute_action: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return absolute position, projected rotation matrix, and gripper."""

    action = _finite(absolute_action, (ABS6D_ACTION_DIM,), "absolute_abs6d_action")
    return (
        action[..., :3].astype(np.float32),
        rotation_6d_to_matrix(action[..., 3:9]).astype(np.float32),
        action[..., 9:10].astype(np.float32),
    )


def absolute_abs6d_to_euler_action(absolute_action: np.ndarray) -> np.ndarray:
    """Decode 10D absolute rotation-6D to the legacy physical 7D action."""

    position, rotation, gripper = absolute_abs6d_to_matrix(absolute_action)
    return np.concatenate(
        (position, matrix_to_intrinsic_xyz(rotation), gripper), axis=-1
    ).astype(np.float32)


def normalize_abs6d_action(
    action: np.ndarray,
    position_min: np.ndarray,
    position_max: np.ndarray,
) -> np.ndarray:
    """Robust-normalize absolute xyz; leave row-6D and gripper unchanged."""

    result = _finite(action, (ABS6D_ACTION_DIM,), "absolute_abs6d_action").astype(
        np.float32, copy=True
    )
    lower = np.asarray(position_min, dtype=np.float32).reshape(3)
    upper = np.asarray(position_max, dtype=np.float32).reshape(3)
    width = upper - lower
    if np.any(width <= 1e-8):
        raise ValueError("absolute xyz normalization has a zero-width dimension")
    result[..., :3] = 2.0 * (np.clip(result[..., :3], lower, upper) - lower) / width - 1.0
    return result


def denormalize_abs6d_action(
    action: np.ndarray,
    position_min: np.ndarray,
    position_max: np.ndarray,
) -> np.ndarray:
    """Undo absolute xyz normalization; leave row-6D and gripper unchanged."""

    result = _finite(action, (ABS6D_ACTION_DIM,), "normalized_abs6d_action").astype(
        np.float32, copy=True
    )
    lower = np.asarray(position_min, dtype=np.float32).reshape(3)
    upper = np.asarray(position_max, dtype=np.float32).reshape(3)
    if np.any(upper - lower <= 1e-8):
        raise ValueError("absolute xyz normalization has a zero-width dimension")
    result[..., :3] = lower + 0.5 * (result[..., :3] + 1.0) * (upper - lower)
    return result


def expand_absolute_mask_to_abs6d(mask: np.ndarray) -> np.ndarray:
    """Map complete xyz/Euler groups from 7D to absolute rotation-6D 10D."""

    source = np.asarray(mask)
    if source.shape[-1] != SOURCE_ACTION_DIM:
        raise ValueError(f"absolute mask must end in 7 dimensions, got {source.shape}")
    source_bool = source > 0.5
    pos_any = np.any(source_bool[..., :3], axis=-1)
    pos_all = np.all(source_bool[..., :3], axis=-1)
    rot_any = np.any(source_bool[..., 3:6], axis=-1)
    rot_all = np.all(source_bool[..., 3:6], axis=-1)
    if np.any(pos_any != pos_all):
        raise ValueError("absolute rotation-6D does not support a partially masked xyz group")
    if np.any(rot_any != rot_all):
        raise ValueError("absolute rotation-6D does not support a partially masked Euler group")
    result = np.zeros(source.shape[:-1] + (ABS6D_ACTION_DIM,), dtype=np.float32)
    result[..., :3] = pos_all[..., None]
    result[..., 3:9] = rot_all[..., None]
    result[..., 9] = source_bool[..., 6]
    return result
