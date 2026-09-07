"""DDP entrypoint for the isolated Franka UMI MAM pipeline."""

from __future__ import annotations

from pathlib import Path

import torch
import tyro

from common import build_open_loop_validator, build_policy_env_stub, make_run_name, seed_everything
from pose_umi import UMI_ACTION_DIM, UMI_MAS_STEP_DIM
from train_mam_franka_multigpu import (
    _cleanup_distributed,
    _select_mam_indices,
    _setup_distributed,
    _shard_indices,
    _train,
)
from train_mam_franka_umi import (
    Args,
    build_components,
    build_umi_training_contract,
    configure_umi_args,
    export_umi_normalization_jsons,
    load_umi_position_stats,
    mam_mod,
)


def main() -> None:
    args = tyro.cli(Args)
    configure_umi_args(args)
    distributed, rank, local_rank, world_size = _setup_distributed(args)
    try:
        run_name = make_run_name(Path(__file__).stem, args.env_id, args.exp_name, args.seed)
        seed_everything(int(args.seed) + rank, args.torch_deterministic)
        device = torch.device(
            f"cuda:{local_rank}" if torch.cuda.is_available() and args.cuda else "cpu"
        )
        mam_mod.args = args
        mam_mod.device = device
        mam_mod.MAS_ACTION_DIM = UMI_ACTION_DIM
        mam_mod.MAS_STEP_DIM = UMI_MAS_STEP_DIM
        env, raw_obs_space, _include_rgb, include_depth = build_policy_env_stub(
            args.demo_path,
            action_dim=UMI_ACTION_DIM,
            obs_horizon=args.obs_horizon,
            obs_mode=args.obs_mode,
        )
        train_indices, val_indices, mask_slots = _select_mam_indices(args)
        local_indices = _shard_indices(
            train_indices,
            rank=rank,
            world_size=world_size,
            seed=int(args.seed),
            labels=mask_slots,
        )
        dataset = build_components(
            args, device, local_indices, raw_obs_space, include_depth
        )
        if rank == 0:
            dataset.debug_print_sample(0)
            print(
                f"[umi-ddp] world_size={world_size}, per_gpu={args.batch_size}, "
                f"global={int(args.batch_size) * world_size}"
            )
        validate_fn = None
        if val_indices and rank == 0:
            val_dataset = build_components(
                args, device, val_indices, raw_obs_space, include_depth
            )
            validate_fn = build_open_loop_validator(dataset=val_dataset, device=device)
        mam_mod.MAS_ACTION_DIM = UMI_ACTION_DIM
        mam_mod.MAS_STEP_DIM = UMI_MAS_STEP_DIM
        lower, upper = load_umi_position_stats(args.demo_path)
        policy = mam_mod.Agent(env, args).to(device)
        ema_agent = mam_mod.Agent(env, args).to(device)
        policy.set_action_denormalizer(lower, upper, device)
        ema_agent.set_action_denormalizer(lower, upper, device)
        if dataset.state_min is not None and dataset.state_max is not None:
            policy.set_state_normalizer(dataset.state_min, dataset.state_max, device)
            ema_agent.set_state_normalizer(dataset.state_min, dataset.state_max, device)
        contract = (
            build_umi_training_contract(args, policy, lower, upper)
            if rank == 0
            else None
        )
        if distributed:
            torch.distributed.barrier()
        _train(
            run_name=run_name,
            args=args,
            dataset=dataset,
            policy=policy,
            ema_agent=ema_agent,
            device=device,
            validate_fn=validate_fn,
            distributed=distributed,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            checkpoint_contract=contract,
        )
        if rank == 0:
            export_umi_normalization_jsons(
                run_name=run_name,
                args=args,
                dataset=dataset,
                lower=lower,
                upper=upper,
            )
        if distributed:
            torch.distributed.barrier()
        env.close()
    finally:
        _cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
