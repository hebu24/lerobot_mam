"""Dynamic one-anchor UMI view over a separately preprocessed Franka HDF5."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
import torch

from common import list_traj_keys
from pose_umi import (
    UMI_ACTION_DIM,
    UMI_MAS_STEP_DIM,
    absolute_action_to_relative_umi,
    expand_absolute_mask_to_umi,
    normalize_umi_action,
)


@contextmanager
def _source_dimensions(mam_mod):
    old_action_dim = mam_mod.args.action_dim
    old_mas_action_dim = mam_mod.MAS_ACTION_DIM
    old_mas_step_dim = mam_mod.MAS_STEP_DIM
    mam_mod.args.action_dim = 7
    mam_mod.configure_mas_dimensions(7)
    try:
        yield
    finally:
        mam_mod.args.action_dim = old_action_dim
        mam_mod.MAS_ACTION_DIM = old_mas_action_dim
        mam_mod.MAS_STEP_DIM = old_mas_step_dim


def _selected_keys(path: str, num_traj, traj_indices) -> list[str]:
    with h5py.File(path, "r") as handle:
        keys = list_traj_keys(handle)
    if traj_indices is not None:
        return [keys[int(index)] for index in traj_indices]
    if num_traj is not None:
        return keys[: int(num_traj)]
    return keys


def _meta_vector(meta: h5py.Group, name: str, size: int) -> np.ndarray:
    if name not in meta:
        raise KeyError(f"UMI dataset is missing meta/{name}; run preprocess_franka_umi.py")
    value = np.asarray(meta[name], dtype=np.float32).reshape(-1)
    if value.shape != (size,) or not np.all(np.isfinite(value)):
        raise ValueError(f"meta/{name} must have shape [{size}], got {value.shape}")
    return value


def make_umi_dataset_class(mam_mod):
    class UmiFrankaDataset(mam_mod.SmallDemoDataset_MasWindowDiffusionPolicy):
        def __init__(
            self,
            data_path,
            obs_process_fn,
            obs_space,
            device,
            num_traj,
            traj_indices=None,
            state_obs_extractor=None,
        ):
            keys = _selected_keys(data_path, num_traj, traj_indices)
            with h5py.File(data_path, "r") as handle:
                meta = handle["meta"]
                if int(meta.get("umi_schema_version", np.asarray(0))[()]) != 1:
                    raise ValueError("not a UMI-preprocessed HDF5")
                if int(meta["umi_action_dim"][()]) != UMI_ACTION_DIM:
                    raise ValueError("UMI action dimension contract mismatch")
                if int(meta["umi_obs_horizon"][()]) != int(mam_mod.args.obs_horizon):
                    raise ValueError("training obs_horizon differs from UMI preprocessing")
                if int(meta["umi_pred_horizon"][()]) != int(mam_mod.args.pred_horizon):
                    raise ValueError("training pred_horizon differs from UMI preprocessing")
                self.umi_position_q01 = _meta_vector(meta, "umi_position_q01", 3)
                self.umi_position_q99 = _meta_vector(meta, "umi_position_q99", 3)
                self.umi_absolute_actions = [
                    np.asarray(handle[key]["umi_absolute_actions"], dtype=np.float32)
                    for key in keys
                ]
                self.umi_tcp_pose = [
                    np.asarray(handle[key]["obs/extra/tcp_pose"], dtype=np.float32)
                    for key in keys
                ]
            with _source_dimensions(mam_mod):
                super().__init__(
                    data_path=data_path,
                    obs_process_fn=obs_process_fn,
                    obs_space=obs_space,
                    device=device,
                    num_traj=num_traj,
                    traj_indices=traj_indices,
                    state_obs_extractor=state_obs_extractor,
                )

        def _convert_mas(self, value: torch.Tensor, mask: torch.Tensor, traj_idx: int, anchor):
            if value.numel() == 0:
                shape = (self.obs_horizon, 0)
                return value.new_empty(shape), mask.new_empty(shape)
            value_np = value.detach().cpu().numpy().reshape(self.obs_horizon, -1, 8)
            mask_np = mask.detach().cpu().numpy().reshape(value_np.shape)
            progress = np.clip(value_np[..., 7], 0.0, 1.0)
            length = self.umi_absolute_actions[traj_idx].shape[0]
            indices = np.rint(progress * max(length - 1, 0)).astype(np.int64)
            absolute = self.umi_absolute_actions[traj_idx][indices]
            converted = absolute_action_to_relative_umi(absolute, anchor)
            converted = normalize_umi_action(
                converted, self.umi_position_q01, self.umi_position_q99
            )
            converted_mask = expand_absolute_mask_to_umi(mask_np[..., :7])
            converted *= converted_mask
            output_value = np.concatenate((converted, progress[..., None]), axis=-1)
            output_mask = np.concatenate((converted_mask, progress[..., None]), axis=-1)
            return (
                torch.as_tensor(output_value.reshape(self.obs_horizon, -1), dtype=value.dtype),
                torch.as_tensor(output_mask.reshape(self.obs_horizon, -1), dtype=mask.dtype),
            )

        def __getitem__(self, index):
            with _source_dimensions(mam_mod):
                sample = super().__getitem__(index)
            traj_idx, start, _end = self.slices[index]
            absolute = self.umi_absolute_actions[traj_idx]
            length = absolute.shape[0]
            anchor_index = int(np.clip(start + self.obs_horizon - 1, 0, length))
            anchor = self.umi_tcp_pose[traj_idx][anchor_index]
            indices = np.clip(
                np.arange(start, start + self.pred_horizon), 0, length - 1
            )
            action = absolute[indices]
            action = absolute_action_to_relative_umi(action, anchor)
            action = normalize_umi_action(
                action, self.umi_position_q01, self.umi_position_q99
            )
            action_mask = expand_absolute_mask_to_umi(
                sample["action_mask"].detach().cpu().numpy()
            )
            observations = sample["observations"]
            for prefix in ("mas_long_window", "mas_short_window"):
                converted_value, converted_mask = self._convert_mas(
                    observations[prefix], observations[f"{prefix}_mask"], traj_idx, anchor
                )
                observations[prefix] = converted_value
                observations[f"{prefix}_mask"] = converted_mask
            sample["actions"] = torch.as_tensor(action, dtype=torch.float32)
            sample["action_mask"] = torch.as_tensor(action_mask, dtype=torch.float32)
            if sample["actions"].shape != (self.pred_horizon, UMI_ACTION_DIM):
                raise RuntimeError("UMI action shape invariant failed")
            for prefix, horizon in (
                ("mas_long_window", self.long_window_horizon if self.enable_long_window else 0),
                ("mas_short_window", self.short_window_horizon if self.enable_short_window else 0),
            ):
                expected = (self.obs_horizon, horizon * UMI_MAS_STEP_DIM)
                if tuple(observations[prefix].shape) != expected:
                    raise RuntimeError(
                        f"{prefix} shape {tuple(observations[prefix].shape)} != {expected}"
                    )
            return sample

    return UmiFrankaDataset
