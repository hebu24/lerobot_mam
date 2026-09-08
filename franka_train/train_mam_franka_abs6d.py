"""Train the isolated 10D absolute-XYZ/row-rotation6D Franka MAM pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
import tyro

from common import (
    build_open_loop_validator,
    build_policy_env_stub,
    export_run_normalization_jsons,
    make_obs_process_fn,
    make_run_name,
    seed_everything,
    split_train_validation_traj_indices,
    train_no_eval,
)
from dataset_abs6d import make_abs6d_dataset_class
from pose_abs6d import ABS6D_ACTION_DIM, ABS6D_MAS_STEP_DIM
from train_mam_franka import (
    Args as BaseArgs,
    build_mam_training_contract as build_base_contract,
    mam_mod,
    patch_mam_module,
)


@dataclass
class Args(BaseArgs):
    demo_path: str = "franka_train/data/franka_real_abs6d_train.h5"
    action_norm_path: Optional[str] = None
    action_dim: Optional[int] = ABS6D_ACTION_DIM
    demo_type: Optional[str] = "franka_real_mam_abs6d"
    noise_model: str = "Unet"
    vision_encoder: str = "dino2"


def configure_abs6d_args(args: Args) -> None:
    if int(args.action_dim or -1) != ABS6D_ACTION_DIM:
        raise ValueError(f"absolute rotation-6D action_dim is fixed at {ABS6D_ACTION_DIM}")
    args.action_dim = ABS6D_ACTION_DIM
    if args.action_norm_path not in (None, "", args.demo_path):
        raise ValueError("absolute xyz statistics must come from --demo-path")
    args.action_norm_path = args.demo_path
    if args.noise_model != "Unet":
        raise ValueError("absolute rotation-6D deployment currently requires noise_model=Unet")
    if args.vision_encoder not in ("dino2", "dino3"):
        raise ValueError("absolute rotation-6D deployment requires dino2 or dino3")
    if int(args.mas_long_conv_output_dim) <= 0:
        raise ValueError("absolute rotation-6D deployment requires the long MAS branch")
    if args.long_window_backward_length is None:
        args.long_window_backward_length = 0
    if args.long_window_forward_length is None:
        args.long_window_forward_length = args.pred_horizon
    args.long_window_backward_length = int(args.long_window_backward_length)
    args.long_window_forward_length = int(args.long_window_forward_length)
    args.long_window_horizon = (
        args.long_window_backward_length + args.long_window_forward_length
    )
    if args.obs_horizon + args.act_horizon - 1 > args.pred_horizon:
        raise ValueError("obs_horizon + act_horizon - 1 must be <= pred_horizon")
    if not 0.0 <= float(args.loss_mask_area_weight) <= 1.0:
        raise ValueError("loss_mask_area_weight must be in [0,1]")
    with h5py.File(args.demo_path, "r") as handle:
        meta = handle["meta"]
        if int(meta.get("abs6d_schema_version", np.asarray(0))[()]) != 1:
            raise ValueError("--demo-path was not produced by preprocess_franka_abs6d.py")


def load_abs6d_position_stats(path: str) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as handle:
        lower = np.asarray(handle["meta/abs6d_position_q01"], dtype=np.float32)
        upper = np.asarray(handle["meta/abs6d_position_q99"], dtype=np.float32)
    if lower.shape != (3,) or upper.shape != (3,) or np.any(upper - lower <= 1e-8):
        raise ValueError("invalid absolute xyz normalization contract")
    return lower, upper


def build_abs6d_training_contract(args: Args, policy, lower, upper) -> dict:
    contract = build_base_contract(args, policy, lower, upper)
    contract["contract_type"] = "franka_mam_abs6d_training"
    contract["schema_version"] = 1
    contract["model"]["action_dim"] = ABS6D_ACTION_DIM
    contract["model"]["mas_step_dim"] = ABS6D_MAS_STEP_DIM
    contract["normalization"].update(
        {
            "normalized_action_dims": [0, 1, 2],
            "position_q01": np.asarray(lower, dtype=np.float32).tolist(),
            "position_q99": np.asarray(upper, dtype=np.float32).tolist(),
            "rotation_normalized": False,
        }
    )
    contract["action_representation"] = {
        "name": "absolute_xyz_row_rotation6d_gripper",
        "coordinate_frame": "robot_base",
        "dimensions": [
            "x", "y", "z", "r00", "r01", "r02", "r10", "r11", "r12", "gripper"
        ],
    }
    return contract


def export_abs6d_normalization_jsons(
    *, run_name: str, args: Args, dataset, lower: np.ndarray, upper: np.ndarray
) -> None:
    with h5py.File(args.demo_path, "r") as handle:
        position_margin = float(handle["meta/abs6d_position_robust_margin"][()])
    export_run_normalization_jsons(
        run_name=run_name,
        data_path=args.demo_path,
        action_data_path=args.demo_path,
        action_min=lower,
        action_max=upper,
        state_min=dataset.state_min,
        state_max=dataset.state_max,
        final_step=args.total_iters,
        action_metadata_overrides={
            "action_dim": ABS6D_ACTION_DIM,
            "normalized_action_dims": [0, 1, 2],
            "normalization_method": "absolute_position_robust_min_max_rotation6d",
            "action_representation": "absolute_xyz_row_rotation6d_gripper",
            "coordinate_frame": "robot_base",
            "position_robust_margin": position_margin,
            "action_quantile_lower": [position_margin] * 3,
            "action_quantile_upper": [1.0 - position_margin] * 3,
            "position_q01": np.asarray(lower, dtype=np.float32).tolist(),
            "position_q99": np.asarray(upper, dtype=np.float32).tolist(),
            "rotation_normalized": False,
            "gripper_normalized": False,
        },
    )


def build_components(args: Args, device: torch.device, traj_indices, raw_obs_space, include_depth):
    mam_mod.args = args
    mam_mod.device = device
    mam_mod.MAS_ACTION_DIM = ABS6D_ACTION_DIM
    mam_mod.MAS_STEP_DIM = ABS6D_MAS_STEP_DIM
    patch_mam_module(raw_obs_space)
    dataset_class = make_abs6d_dataset_class(mam_mod)
    return dataset_class(
        data_path=args.demo_path,
        obs_process_fn=make_obs_process_fn(include_depth),
        obs_space=raw_obs_space,
        device=device,
        num_traj=args.num_demos if traj_indices is None else None,
        traj_indices=traj_indices,
        state_obs_extractor=None,
    )


def main() -> None:
    args = tyro.cli(Args)
    configure_abs6d_args(args)
    run_name = make_run_name(Path(__file__).stem, args.env_id, args.exp_name, args.seed)
    seed_everything(args.seed, args.torch_deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    env, raw_obs_space, _include_rgb, include_depth = build_policy_env_stub(
        args.demo_path,
        action_dim=ABS6D_ACTION_DIM,
        obs_horizon=args.obs_horizon,
        obs_mode=args.obs_mode,
    )
    train_indices, val_indices = split_train_validation_traj_indices(
        args.demo_path, args.num_demos, args.num_validation_set, args.seed
    )
    dataset = build_components(args, device, train_indices, raw_obs_space, include_depth)
    dataset.debug_print_sample(0)
    val_dataset = (
        build_components(args, device, val_indices, raw_obs_space, include_depth)
        if val_indices
        else None
    )
    mam_mod.MAS_ACTION_DIM = ABS6D_ACTION_DIM
    mam_mod.MAS_STEP_DIM = ABS6D_MAS_STEP_DIM
    lower, upper = load_abs6d_position_stats(args.demo_path)
    agent = mam_mod.Agent(env, args).to(device)
    ema_agent = mam_mod.Agent(env, args).to(device)
    agent.set_action_denormalizer(lower, upper, device)
    ema_agent.set_action_denormalizer(lower, upper, device)
    if dataset.state_min is not None and dataset.state_max is not None:
        agent.set_state_normalizer(dataset.state_min, dataset.state_max, device)
        ema_agent.set_state_normalizer(dataset.state_min, dataset.state_max, device)
    contract = build_abs6d_training_contract(args, agent, lower, upper)
    validate_fn = (
        build_open_loop_validator(dataset=val_dataset, device=device)
        if val_dataset is not None
        else None
    )

    def compute_loss(model, batch):
        return model.compute_loss(
            obs_seq=batch["observations"],
            action_seq=batch["actions"],
            action_mask=batch["action_mask"],
        )

    train_no_eval(
        run_name=run_name,
        args=args,
        dataset=dataset,
        agent=agent,
        ema_agent=ema_agent,
        device=device,
        compute_loss=compute_loss,
        validate_fn=validate_fn,
        checkpoint_contract=contract,
    )
    export_abs6d_normalization_jsons(
        run_name=run_name,
        args=args,
        dataset=dataset,
        lower=lower,
        upper=upper,
    )
    env.close()


if __name__ == "__main__":
    main()
