"""Create an absolute row-rotation6D-ready Franka HDF5."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

import preprocess_franka as base
from common import list_traj_keys
from pose_abs6d import (
    ABS6D_ACTION_DIM,
    ABS6D_MAS_STEP_DIM,
    absolute_euler_action_to_abs6d,
    expand_absolute_mask_to_abs6d,
)


def _raw_action_map(source_h5: Path) -> dict[int, np.ndarray]:
    result: dict[int, np.ndarray] = {}
    with h5py.File(source_h5, "r") as source:
        for key in list_traj_keys(source):
            episode_id = int(key.split("_")[-1])
            action = np.asarray(source[key]["actions"], dtype=np.float32)
            if action.ndim != 2 or action.shape[1] != 7:
                raise ValueError(f"{key}/actions must have shape [T,7], got {action.shape}")
            result[episode_id] = action
    return result


def add_abs6d_metadata(
    output_h5: Path,
    *,
    source_h5: Path,
    position_robust_margin: float,
) -> None:
    if not 0.0 <= position_robust_margin < 0.5:
        raise ValueError("abs6d-position-robust-margin must be in [0,0.5)")
    source_actions = _raw_action_map(source_h5)
    all_positions: list[np.ndarray] = []
    with h5py.File(output_h5, "r+") as handle:
        meta = handle["meta"]
        if int(meta["action_dim"][()]) != 7:
            raise ValueError("absolute rotation-6D preprocessing requires a 7D source HDF5")
        if not bool(meta["actions_normalized"][()]):
            raise ValueError("source preprocessing must contain normalized absolute actions")
        for key in list_traj_keys(handle):
            trajectory = handle[key]
            episode_id = int(trajectory["source_episode_id"][()])
            absolute = source_actions.get(episode_id)
            if absolute is None:
                raise KeyError(f"source trajectory traj_{episode_id} is missing")
            length = int(trajectory["actions"].shape[0])
            if absolute.shape != (length, 7):
                raise ValueError(
                    f"{key} source action shape {absolute.shape} != preprocessed {(length, 7)}"
                )
            expand_absolute_mask_to_abs6d(
                np.asarray(trajectory["mask"], dtype=np.float32)[..., :7]
            )
            converted = absolute_euler_action_to_abs6d(absolute)
            all_positions.append(converted[:, :3])
            for dataset_name in ("abs6d_source_actions", "abs6d_actions"):
                if dataset_name in trajectory:
                    del trajectory[dataset_name]
            trajectory.create_dataset("abs6d_source_actions", data=absolute)
            trajectory.create_dataset("abs6d_actions", data=converted)
        if not all_positions:
            raise ValueError("no absolute rotation-6D actions were generated")
        positions = np.concatenate(all_positions, axis=0)
        lower = np.quantile(positions, position_robust_margin, axis=0).astype(np.float32)
        upper = np.quantile(positions, 1.0 - position_robust_margin, axis=0).astype(np.float32)
        if np.any(upper - lower <= 1e-8):
            raise ValueError(f"invalid absolute xyz range: {lower} .. {upper}")
        values = {
            "abs6d_action_dim": np.int32(ABS6D_ACTION_DIM),
            "abs6d_mas_step_dim": np.int32(ABS6D_MAS_STEP_DIM),
            "abs6d_position_robust_margin": np.float32(position_robust_margin),
            "abs6d_position_q01": lower,
            "abs6d_position_q99": upper,
            "abs6d_schema_version": np.int32(1),
        }
        for name, value in values.items():
            if name in meta:
                del meta[name]
            meta.create_dataset(name, data=value)
        for name, value in {
            "abs6d_action_representation": "absolute_xyz_row_rotation6d_gripper",
            "abs6d_coordinate_frame": "robot_base",
            "abs6d_normalized_dims": "[0,1,2]",
            "abs6d_source_action_representation": "absolute_xyz_intrinsic_XYZ_gripper",
        }.items():
            if name in meta:
                del meta[name]
            meta.create_dataset(name, data=np.bytes_(value))


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output-h5", type=Path, required=True)
    parser.add_argument("--input-h5", type=Path, required=True)
    parser.add_argument("--abs6d-position-robust-margin", type=float, default=0.01)
    abs6d_args, remaining = parser.parse_known_args()
    if "abs6d" not in abs6d_args.output_h5.stem.lower():
        raise ValueError("--output-h5 filename must contain 'abs6d' to prevent pipeline mixing")
    old_argv = sys.argv
    try:
        sys.argv = [
            old_argv[0],
            "--input-h5",
            str(abs6d_args.input_h5),
            "--output-h5",
            str(abs6d_args.output_h5),
            *remaining,
        ]
        base.main()
    finally:
        sys.argv = old_argv
    add_abs6d_metadata(
        abs6d_args.output_h5,
        source_h5=abs6d_args.input_h5,
        position_robust_margin=abs6d_args.abs6d_position_robust_margin,
    )
    print(f"[abs6d] prepared {abs6d_args.output_h5}")


if __name__ == "__main__":
    main()
