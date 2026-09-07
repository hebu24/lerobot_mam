from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import tyro
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.sampler import BatchSampler, RandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from common import (
    IterationBasedBatchSampler,
    build_open_loop_validator,
    build_policy_env_stub,
    export_run_normalization_jsons,
    load_action_stats_from_h5,
    make_obs_process_fn,
    make_run_name,
    save_checkpoint,
    save_latest_checkpoint,
    seed_everything,
    should_save_periodic,
    worker_init_fn,
)
from train_mam_franka import (
    Args,
    build_mam_training_contract,
    configure_args,
    mam_mod,
    patch_mam_module,
)


class MamLossModule(nn.Module):
    """Expose MAM loss through forward so DDP owns the synchronized pass."""

    def __init__(self, policy: nn.Module):
        super().__init__()
        self.policy = policy

    def forward(self, observations, actions, action_mask):
        return self.policy.compute_loss(
            obs_seq=observations,
            action_seq=actions,
            action_mask=action_mask,
        )


def _setup_distributed(args: Args) -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        if not args.cuda or not torch.cuda.is_available():
            raise RuntimeError("Franka MAM DDP requires CUDA on every rank")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    return distributed, rank, local_rank, world_size


def _cleanup_distributed(distributed: bool) -> None:
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def _move_batch_to_device(batch, device):
    out = {}
    for key, value in batch.items():
        if isinstance(value, dict):
            out[key] = _move_batch_to_device(value, device)
        elif torch.is_tensor(value):
            out[key] = value.to(device, non_blocking=True)
        else:
            out[key] = value
    return out


def _select_mam_indices(args: Args) -> tuple[list[int], list[int], list[str]]:
    """Select source demos without splitting copies of one demo across train/val."""

    mask_types = mam_mod.load_traj_mask_types(args.demo_path, num_traj=None)
    mask_slots = mam_mod.load_traj_mask_type_slots(args.demo_path, num_traj=None)
    source_ids = mam_mod.load_source_episode_ids(args.demo_path, num_traj=None)
    assign_mode = mam_mod.load_mask_assign_mode(args.demo_path)
    composition = mam_mod.load_target_mask_composition_entries(args.demo_path)
    selected = mam_mod.select_mam_demo_indices(
        labels=mask_slots if len(mask_slots) == len(mask_types) else mask_types,
        mask_types=mask_types,
        mask_type_slots=mask_slots,
        source_episode_ids=source_ids,
        num_select=args.num_demos,
        seed=int(args.seed),
        target_composition_entries=composition if assign_mode == "composition" else None,
        mask_assign_mode=assign_mode,
    )
    if not selected:
        raise ValueError("MAM demo selection is empty")

    validation_sources = int(args.num_validation_set or 0)
    if validation_sources <= 0:
        return selected, [], mask_slots

    ordered_sources = list(dict.fromkeys(int(source_ids[idx]) for idx in selected))
    if validation_sources >= len(ordered_sources):
        raise ValueError(
            "num_validation_set counts source demos for MAM and must be smaller "
            f"than the selected source count: {validation_sources} >= {len(ordered_sources)}"
        )
    rng = np.random.default_rng(int(args.seed))
    shuffled_sources = np.asarray(ordered_sources, dtype=np.int64)
    rng.shuffle(shuffled_sources)
    val_source_set = set(int(value) for value in shuffled_sources[:validation_sources])
    val_indices = [idx for idx in selected if int(source_ids[idx]) in val_source_set]
    train_indices = [idx for idx in selected if int(source_ids[idx]) not in val_source_set]
    return train_indices, val_indices, mask_slots


def _shard_indices(
    indices: list[int],
    *,
    rank: int,
    world_size: int,
    seed: int,
    labels: list[str] | None = None,
) -> list[int]:
    """Balance eager HDF5 loading while mixing mask slots on every rank."""

    rng = np.random.default_rng(int(seed))
    if labels is None:
        shuffled = np.asarray(indices, dtype=np.int64)
        rng.shuffle(shuffled)
        local = [int(value) for value in shuffled[rank::world_size].tolist()]
    else:
        grouped: dict[str, list[int]] = {}
        for idx in indices:
            grouped.setdefault(str(labels[idx]), []).append(int(idx))
        local = []
        rank_offset = 0
        for label in sorted(grouped):
            group = np.asarray(grouped[label], dtype=np.int64)
            rng.shuffle(group)
            for position, value in enumerate(group.tolist()):
                if (rank_offset + position) % world_size == rank:
                    local.append(int(value))
            rank_offset = (rank_offset + len(group)) % world_size
    if not local:
        raise ValueError(
            f"rank {rank} received no trajectories from {len(indices)} selected rows"
        )
    return sorted(local)


def _build_writer(run_name: str, args: Args, world_size: int):
    writer = SummaryWriter(str(Path("runs") / run_name))
    config = dict(vars(args))
    config.update(
        world_size=int(world_size),
        per_gpu_batch_size=int(args.batch_size),
        global_batch_size=int(args.batch_size) * int(world_size),
    )
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s"
        % "\n".join(f"|{key}|{value}|" for key, value in config.items()),
    )
    return writer


def _train(
    *,
    run_name: str,
    args: Args,
    dataset,
    policy: nn.Module,
    ema_agent: nn.Module,
    device: torch.device,
    validate_fn,
    distributed: bool,
    rank: int,
    local_rank: int,
    world_size: int,
    checkpoint_contract: dict | None,
) -> None:
    is_main = rank == 0
    writer = _build_writer(run_name, args, world_size) if is_main else None
    sampler = RandomSampler(dataset, replacement=False)
    batch_sampler = BatchSampler(
        sampler,
        batch_size=int(args.batch_size),
        drop_last=True,
    )
    batch_sampler = IterationBasedBatchSampler(batch_sampler, int(args.total_iters))
    train_dataloader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=int(args.num_dataload_workers),
        worker_init_fn=lambda worker_id: worker_init_fn(
            worker_id,
            base_seed=int(args.seed) + rank * 1000,
        ),
        persistent_workers=(int(args.num_dataload_workers) > 0),
        pin_memory=(device.type == "cuda"),
    )

    loss_module = MamLossModule(policy).to(device)
    train_model = (
        DDP(
            loss_module,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
        if distributed
        else loss_module
    )
    optimizer = torch.optim.AdamW(
        params=train_model.parameters(),
        lr=float(args.lr),
        betas=(0.95, 0.999),
        weight_decay=1e-6,
    )
    lr_scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=int(args.total_iters),
    )
    ema = EMAModel(parameters=policy.parameters(), power=0.75)

    policy.train()
    pbar = tqdm(total=int(args.total_iters), disable=not is_main)
    last_loss = None
    last_saved_step = None
    for zero_based_iter, data_batch in enumerate(train_dataloader):
        step = zero_based_iter + 1
        data_batch = _move_batch_to_device(data_batch, device)

        optimizer.zero_grad(set_to_none=True)
        total_loss = train_model(
            data_batch["observations"],
            data_batch["actions"],
            data_batch["action_mask"],
        )
        total_loss.backward()
        optimizer.step()
        lr_scheduler.step()
        ema.step(policy.parameters())

        reduced_loss = total_loss.detach().clone()
        if distributed:
            dist.all_reduce(reduced_loss, op=dist.ReduceOp.SUM)
            reduced_loss /= world_size
        last_loss = float(reduced_loss.item())

        if is_main and writer is not None and step % int(args.log_freq) == 0:
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], step)
            writer.add_scalar("losses/total_loss", last_loss, step)

        valid_freq = int(args.valid_freq or 0)
        validate_now = valid_freq > 0 and step % valid_freq == 0
        if validate_now:
            if distributed:
                dist.barrier()
            if is_main and validate_fn is not None:
                ema.copy_to(ema_agent.parameters())
                metrics = validate_fn(ema_agent)
                if writer is not None:
                    for key, value in metrics.items():
                        writer.add_scalar(key, value, step)
                print(
                    "[validation] "
                    + ", ".join(f"{key}={value:.6g}" for key, value in metrics.items())
                    + f", step={step}"
                )
            if distributed:
                dist.barrier()
            policy.train()

        save_now = should_save_periodic(step, args.save_start_iter, args.save_freq)
        if distributed and save_now:
            dist.barrier()
        if is_main and save_now:
            save_checkpoint(
                run_name,
                str(step),
                policy,
                ema,
                ema_agent,
                checkpoint_contract=checkpoint_contract,
            )
            save_latest_checkpoint(
                run_name,
                policy,
                ema,
                ema_agent,
                checkpoint_contract=checkpoint_contract,
            )
            last_saved_step = step
            print(f"[checkpoint] saved step={step}")
        if distributed and save_now:
            dist.barrier()

        if is_main:
            pbar.update(1)
            pbar.set_postfix({"loss": last_loss})

    if distributed:
        dist.barrier()
    if is_main:
        if writer is not None and last_loss is not None:
            writer.add_scalar("losses/total_loss", last_loss, int(args.total_iters))
        if last_saved_step != int(args.total_iters):
            save_latest_checkpoint(
                run_name,
                policy,
                ema,
                ema_agent,
                checkpoint_contract=checkpoint_contract,
            )
            print(f"[checkpoint] saved latest at final step={args.total_iters}")
        if writer is not None:
            writer.close()
        pbar.close()
    if distributed:
        dist.barrier()


def main() -> None:
    args = tyro.cli(Args)
    configure_args(args)
    distributed, rank, local_rank, world_size = _setup_distributed(args)
    try:
        run_name = make_run_name(
            Path(__file__).stem,
            args.env_id,
            args.exp_name,
            args.seed,
        )
        seed_everything(int(args.seed) + rank, args.torch_deterministic)
        device = torch.device(
            f"cuda:{local_rank}"
            if torch.cuda.is_available() and args.cuda
            else "cpu"
        )
        mam_mod.args = args
        mam_mod.device = device

        env, raw_obs_space, _include_rgb, include_depth = build_policy_env_stub(
            args.demo_path,
            action_dim=args.action_dim,
            obs_horizon=args.obs_horizon,
            obs_mode=args.obs_mode,
        )
        patch_mam_module(raw_obs_space)
        obs_process_fn = make_obs_process_fn(include_depth)
        train_indices, val_indices, mask_slots = _select_mam_indices(args)
        local_indices = _shard_indices(
            train_indices,
            rank=rank,
            world_size=world_size,
            seed=int(args.seed),
            labels=mask_slots,
        )
        local_slot_counts: dict[str, int] = {}
        for idx in local_indices:
            slot = str(mask_slots[idx])
            local_slot_counts[slot] = local_slot_counts.get(slot, 0) + 1
        print(
            f"[ddp-data] rank={rank}/{world_size}, local_trajectories={len(local_indices)}, "
            f"global_trajectories={len(train_indices)}, local_mask_slots={local_slot_counts}"
        )

        dataset = mam_mod.SmallDemoDataset_MasWindowDiffusionPolicy(
            data_path=args.demo_path,
            obs_process_fn=obs_process_fn,
            obs_space=raw_obs_space,
            device=device,
            num_traj=None,
            traj_indices=local_indices,
            state_obs_extractor=None,
        )
        if rank == 0:
            dataset.debug_print_sample(0)
            print(
                f"[ddp-batch] world_size={world_size}, "
                f"per_gpu={args.batch_size}, global={int(args.batch_size) * world_size}"
            )

        val_dataset = None
        validate_fn = None
        if val_indices and rank == 0:
            val_dataset = mam_mod.SmallDemoDataset_MasWindowDiffusionPolicy(
                data_path=args.demo_path,
                obs_process_fn=obs_process_fn,
                obs_space=raw_obs_space,
                device=device,
                num_traj=None,
                traj_indices=val_indices,
                state_obs_extractor=None,
            )
            validate_fn = build_open_loop_validator(dataset=val_dataset, device=device)

        denorm_mins, denorm_maxs = load_action_stats_from_h5(
            args.action_norm_path or args.demo_path
        )
        policy = mam_mod.Agent(env, args).to(device)
        ema_agent = mam_mod.Agent(env, args).to(device)
        policy.set_action_denormalizer(denorm_mins, denorm_maxs, device)
        ema_agent.set_action_denormalizer(denorm_mins, denorm_maxs, device)
        if dataset.state_min is not None and dataset.state_max is not None:
            policy.set_state_normalizer(dataset.state_min, dataset.state_max, device)
            ema_agent.set_state_normalizer(dataset.state_min, dataset.state_max, device)
        checkpoint_contract = None
        if rank == 0:
            checkpoint_contract = build_mam_training_contract(
                args,
                policy,
                denorm_mins,
                denorm_maxs,
            )
        if distributed:
            dist.barrier()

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
            checkpoint_contract=checkpoint_contract,
        )
        if rank == 0:
            export_run_normalization_jsons(
                run_name=run_name,
                data_path=args.demo_path,
                action_data_path=args.action_norm_path or args.demo_path,
                action_min=denorm_mins,
                action_max=denorm_maxs,
                state_min=dataset.state_min,
                state_max=dataset.state_max,
                final_step=args.total_iters,
            )
        env.close()
    finally:
        _cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
