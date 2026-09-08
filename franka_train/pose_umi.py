"""Pure NumPy SE(3) and row-based rotation-6D helpers for the UMI pipeline."""

from __future__ import annotations

import numpy as np


SOURCE_ACTION_DIM = 7
UMI_ACTION_DIM = 10
UMI_MAS_STEP_DIM = 11


def _finite(value, shape_tail: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape[-len(shape_tail) :] != shape_tail or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must end with shape {shape_tail} and be finite, got {array.shape}")
    return array


def quaternion_wxyz_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    q = _finite(quaternion, (4,), "quaternion_wxyz")
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("quaternion_wxyz contains a zero quaternion")
    w, x, y, z = np.moveaxis(q / norm, -1, 0)
    matrix = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    matrix[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    matrix[..., 0, 1] = 2.0 * (x * y - z * w)
    matrix[..., 0, 2] = 2.0 * (x * z + y * w)
    matrix[..., 1, 0] = 2.0 * (x * y + z * w)
    matrix[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    matrix[..., 1, 2] = 2.0 * (y * z - x * w)
    matrix[..., 2, 0] = 2.0 * (x * z - y * w)
    matrix[..., 2, 1] = 2.0 * (y * z + x * w)
    matrix[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return matrix


def intrinsic_xyz_to_matrix(euler_xyz: np.ndarray) -> np.ndarray:
    """Return ``Rx(rx) @ Ry(ry) @ Rz(rz)``."""

    euler = _finite(euler_xyz, (3,), "intrinsic_xyz")
    rx, ry, rz = np.moveaxis(euler, -1, 0)
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    matrix = np.empty(euler.shape[:-1] + (3, 3), dtype=np.float64)
    matrix[..., 0, 0] = cy * cz
    matrix[..., 0, 1] = -cy * sz
    matrix[..., 0, 2] = sy
    matrix[..., 1, 0] = sx * sy * cz + cx * sz
    matrix[..., 1, 1] = -sx * sy * sz + cx * cz
    matrix[..., 1, 2] = -sx * cy
    matrix[..., 2, 0] = -cx * sy * cz + sx * sz
    matrix[..., 2, 1] = cx * sy * sz + sx * cz
    matrix[..., 2, 2] = cx * cy
    return matrix


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    """UMI convention: flatten the first two rows of a rotation matrix."""

    rotation = _finite(matrix, (3, 3), "rotation_matrix")
    return rotation[..., :2, :].reshape(rotation.shape[:-2] + (6,))


def rotation_6d_to_matrix(rotation_6d: np.ndarray) -> np.ndarray:
    """Project row-based 6D vectors onto SO(3) with Gram--Schmidt."""

    value = _finite(rotation_6d, (6,), "rotation_6d")
    a1, a2 = value[..., :3], value[..., 3:6]
    n1 = np.linalg.norm(a1, axis=-1, keepdims=True)
    if np.any(n1 < 1e-6):
        raise ValueError("rotation_6d first row is degenerate")
    b1 = a1 / n1
    orthogonal = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    n2 = np.linalg.norm(orthogonal, axis=-1, keepdims=True)
    if np.any(n2 < 1e-6):
        raise ValueError("rotation_6d rows are collinear")
    b2 = orthogonal / n2
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-2)


def absolute_action_to_relative_umi(
    absolute_action: np.ndarray,
    anchor_tcp_pose_wxyz: np.ndarray,
) -> np.ndarray:
    """Convert absolute intrinsic-XYZ actions to one-anchor UMI actions."""

    action = _finite(absolute_action, (SOURCE_ACTION_DIM,), "absolute_action")
    anchor = _finite(anchor_tcp_pose_wxyz, (7,), "anchor_tcp_pose_wxyz")
    anchor_rotation = quaternion_wxyz_to_matrix(anchor[..., 3:7])
    target_rotation = intrinsic_xyz_to_matrix(action[..., 3:6])
    relative_position = np.einsum(
        "...ji,...j->...i", anchor_rotation, action[..., :3] - anchor[..., :3]
    )
    relative_rotation = np.einsum(
        "...ji,...jk->...ik", anchor_rotation, target_rotation
    )
    return np.concatenate(
        (
            relative_position,
            matrix_to_rotation_6d(relative_rotation),
            action[..., 6:7],
        ),
        axis=-1,
    ).astype(np.float32)


def relative_umi_to_absolute_matrix(
    relative_action: np.ndarray,
    anchor_tcp_pose_wxyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return absolute position, rotation matrix and gripper."""

    action = _finite(relative_action, (UMI_ACTION_DIM,), "relative_umi_action")
    anchor = _finite(anchor_tcp_pose_wxyz, (7,), "anchor_tcp_pose_wxyz")
    anchor_rotation = quaternion_wxyz_to_matrix(anchor[..., 3:7])
    relative_rotation = rotation_6d_to_matrix(action[..., 3:9])
    absolute_position = anchor[..., :3] + np.einsum(
        "...ij,...j->...i", anchor_rotation, action[..., :3]
    )
    absolute_rotation = np.einsum(
        "...ij,...jk->...ik", anchor_rotation, relative_rotation
    )
    return (
        absolute_position.astype(np.float32),
        absolute_rotation.astype(np.float32),
        action[..., 9:10].astype(np.float32),
    )


def normalize_umi_action(
    action: np.ndarray,
    position_min: np.ndarray,
    position_max: np.ndarray,
) -> np.ndarray:
    result = _finite(action, (UMI_ACTION_DIM,), "umi_action").astype(np.float32, copy=True)
    lower = np.asarray(position_min, dtype=np.float32).reshape(3)
    upper = np.asarray(position_max, dtype=np.float32).reshape(3)
    width = upper - lower
    if np.any(width <= 1e-8):
        raise ValueError("UMI relative-position normalization has a zero-width dimension")
    clipped = np.clip(result[..., :3], lower, upper)
    result[..., :3] = 2.0 * (clipped - lower) / width - 1.0
    return result


def denormalize_umi_action(
    action: np.ndarray,
    position_min: np.ndarray,
    position_max: np.ndarray,
) -> np.ndarray:
    result = _finite(action, (UMI_ACTION_DIM,), "normalized_umi_action").astype(
        np.float32, copy=True
    )
    lower = np.asarray(position_min, dtype=np.float32).reshape(3)
    upper = np.asarray(position_max, dtype=np.float32).reshape(3)
    result[..., :3] = lower + 0.5 * (result[..., :3] + 1.0) * (upper - lower)
    return result


def expand_absolute_mask_to_umi(mask: np.ndarray) -> np.ndarray:
    """Map complete xyz/Euler groups from 7D to 10D; reject partial groups."""

    source = np.asarray(mask)
    if source.shape[-1] != SOURCE_ACTION_DIM:
        raise ValueError(f"absolute mask must end in 7 dimensions, got {source.shape}")
    source_bool = source > 0.5
    pos_any = np.any(source_bool[..., :3], axis=-1)
    pos_all = np.all(source_bool[..., :3], axis=-1)
    rot_any = np.any(source_bool[..., 3:6], axis=-1)
    rot_all = np.all(source_bool[..., 3:6], axis=-1)
    if np.any(pos_any != pos_all):
        raise ValueError("UMI does not support a partially masked xyz group")
    if np.any(rot_any != rot_all):
        raise ValueError("UMI does not support a partially masked Euler group")
    result = np.zeros(source.shape[:-1] + (UMI_ACTION_DIM,), dtype=np.float32)
    result[..., :3] = pos_all[..., None]
    result[..., 3:9] = rot_all[..., None]
    result[..., 9] = source_bool[..., 6]
    return result
