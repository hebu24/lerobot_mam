"""Create a UMI-ready Franka HDF5 without changing the existing preprocessor."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

import preprocess_franka as base
from common import list_traj_keys
from pose_umi import absolute_action_to_relative_umi, expand_absolute_mask_to_umi


def _decode(value) -> str:
    value = np.asarray(value)
    if value.shape == ():
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return str(value)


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


def add_umi_metadata(
    output_h5: Path,
    *,
    source_h5: Path,
    obs_horizon: int,
    pred_horizon: int,
    position_robust_margin: float,
) -> None:
    if not 0.0 <= position_robust_margin < 0.5:
        raise ValueError("umi-position-robust-margin must be in [0,0.5)")
    source_actions = _raw_action_map(source_h5)
    relative_positions: list[np.ndarray] = []
    with h5py.File(output_h5, "r+") as handle:
        meta = handle["meta"]
        if int(meta["action_dim"][()]) != 7:
            raise ValueError("UMI source preprocessing requires a 7D absolute action HDF5")
        if not bool(meta["actions_normalized"][()]):
            raise ValueError("UMI source HDF5 must contain normalized absolute actions")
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
            expand_absolute_mask_to_umi(
                np.asarray(trajectory["mask"], dtype=np.float32)[..., :7]
            )
            if "umi_absolute_actions" in trajectory:
                del trajectory["umi_absolute_actions"]
            trajectory.create_dataset("umi_absolute_actions", data=absolute)
            tcp = np.asarray(trajectory["obs/extra/tcp_pose"], dtype=np.float32)
            if tcp.shape != (length + 1, 7):
                raise ValueError(f"{key}/obs/extra/tcp_pose must have shape [T+1,7]")
            for start in range(-(obs_horizon - 1), length - obs_horizon):
                anchor_index = int(np.clip(start + obs_horizon - 1, 0, length))
                action_indices = np.clip(
                    np.arange(start, start + pred_horizon), 0, length - 1
                )
                converted = absolute_action_to_relative_umi(
                    absolute[action_indices], tcp[anchor_index]
                )
                relative_positions.append(converted[:, :3])
        if not relative_positions:
            raise ValueError("no UMI training windows were generated")
        positions = np.concatenate(relative_positions, axis=0)
        q01 = np.quantile(positions, position_robust_margin, axis=0).astype(np.float32)
        q99 = np.quantile(positions, 1.0 - position_robust_margin, axis=0).astype(np.float32)
        if np.any(q99 - q01 <= 1e-8):
            raise ValueError(f"invalid UMI relative-position range: {q01} .. {q99}")
        values = {
            "umi_action_dim": np.int32(10),
            "umi_mas_step_dim": np.int32(11),
            "umi_obs_horizon": np.int32(obs_horizon),
            "umi_pred_horizon": np.int32(pred_horizon),
            "umi_position_robust_margin": np.float32(position_robust_margin),
            "umi_position_q01": q01,
            "umi_position_q99": q99,
            "umi_schema_version": np.int32(1),
        }
        for name, value in values.items():
            if name in meta:
                del meta[name]
            meta.create_dataset(name, data=value)
        for name, value in {
            "umi_action_representation": "relative_se3_row_rotation6d_gripper",
            "umi_anchor": "last_observation_tcp_pose",
            "umi_relative_transform": "inverse(T_anchor)@T_target",
            "umi_normalized_dims": "[0,1,2]",
            "umi_source_action_representation": "absolute_xyz_intrinsic_XYZ_gripper",
        }.items():
            if name in meta:
                del meta[name]
            meta.create_dataset(name, data=np.bytes_(value))


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output-h5", type=Path, required=True)
    parser.add_argument("--input-h5", type=Path, required=True)
    parser.add_argument("--umi-obs-horizon", type=int, default=2)
    parser.add_argument("--umi-pred-horizon", type=int, default=16)
    parser.add_argument("--umi-position-robust-margin", type=float, default=0.01)
    umi_args, remaining = parser.parse_known_args()
    if "umi" not in umi_args.output_h5.stem.lower():
        raise ValueError("--output-h5 filename must contain 'umi' to prevent pipeline mixing")
    if umi_args.umi_obs_horizon <= 0 or umi_args.umi_pred_horizon < umi_args.umi_obs_horizon:
        raise ValueError("invalid UMI observation/prediction horizons")
    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0], "--input-h5", str(umi_args.input_h5), "--output-h5", str(umi_args.output_h5), *remaining]
        base.main()
    finally:
        sys.argv = old_argv
    add_umi_metadata(
        umi_args.output_h5,
        source_h5=umi_args.input_h5,
        obs_horizon=umi_args.umi_obs_horizon,
        pred_horizon=umi_args.umi_pred_horizon,
        position_robust_margin=umi_args.umi_position_robust_margin,
    )
    print(f"[umi] prepared {umi_args.output_h5}")


if __name__ == "__main__":
    main()
