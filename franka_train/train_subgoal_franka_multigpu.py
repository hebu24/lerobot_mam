from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import tyro
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data.sampler import BatchSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from common import (
    IterationBasedBatchSampler,
    build_open_loop_validator,
    build_policy_env_stub,
    infer_action_dim,
    load_action_stats_from_h5,
    make_obs_process_fn,
    make_run_name,
    save_checkpoint,
    save_latest_checkpoint,
    seed_everything,
    should_save_periodic,
    split_train_validation_traj_indices,
    worker_init_fn,
)
from train_subgoal_franka import Args, FrankaSubgoalDataset, subgoal_mod


class SubgoalLossModule(nn.Module):
    """Expose compute_loss as forward so DDP owns the training forward pass."""

    def __init__(self, policy: nn.Module):
        super().__init__()
        self.policy = policy

    def forward(self, observations, actions):
        return self.policy.compute_loss(
            obs_seq=observations,
            action_seq=actions,
        )


def _dist_info() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return world_size > 1, rank, local_rank, world_size


def _setup_distributed(args: Args) -> tuple[bool, int, int, int]:
    distributed, rank, local_rank, world_size = _dist_info()
    if distributed:
        backend = "nccl" if torch.cuda.is_available() and args.cuda else "gloo"
        if backend == "nccl":
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend)
    return distributed, rank, local_rank, world_size


def _cleanup_distributed(distributed: bool) -> None:
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def _is_main(rank: int) -> bool:
    return int(rank) == 0


def _move_batch_to_device(batch, device: torch.device):
    out = {}
    for key, value in batch.items():
        if isinstance(value, dict):
            out[key] = _move_batch_to_device(value, device)
        elif torch.is_tensor(value):
            out[key] = value.to(device, non_blocking=True)
        else:
            out[key] = value
    return out


def _mean_across_ranks(
    value: torch.Tensor,
    *,
    distributed: bool,
    world_size: int,
) -> float:
    reduced = value.detach().to(dtype=torch.float64).clone()
    if distributed:
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        reduced /= int(world_size)
    return float(reduced.item())


def _build_writer(run_name: str, args: Args, rank: int, world_size: int):
    if not _is_main(rank):
        return None
    writer = SummaryWriter(str(Path("runs") / run_name))
    values = dict(vars(args))
    values.update(
        {
            "world_size": int(world_size),
            "per_gpu_batch_size": int(args.batch_size),
            "global_batch_size": int(args.batch_size) * int(world_size),
        }
    )
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s"
        % ("\n".join([f"|{key}|{value}|" for key, value in values.items()])),
    )
    return writer


def _train_ddp(
    *,
    run_name: str,
    args: Args,
    dataset,
    policy,
    ema_agent,
    device: torch.device,
    validate_fn,
    rank: int,
    local_rank: int,
    world_size: int,
    distributed: bool,
) -> None:
    writer = _build_writer(run_name, args, rank, world_size)
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=int(args.seed),
        drop_last=False,
    )
    batch_sampler = BatchSampler(
        sampler,
        batch_size=int(args.batch_size),
        drop_last=False,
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

    loss_module = SubgoalLossModule(policy).to(device)
    if distributed:
        train_model = DDP(
            loss_module,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            find_unused_parameters=False,
        )
    else:
        train_model = loss_module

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
    pbar = tqdm(total=int(args.total_iters), disable=not _is_main(rank))
    last_loss_tensor = None
    last_logged_loss = None
    last_saved_step = None

    for zero_based_iter, data_batch in enumerate(train_dataloader):
        step = zero_based_iter + 1
        data_batch = _move_batch_to_device(data_batch, device)

        optimizer.zero_grad(set_to_none=True)
        total_loss = train_model(data_batch["observations"], data_batch["actions"])
        total_loss.backward()
        optimizer.step()
        lr_scheduler.step()
        ema.step(policy.parameters())
        last_loss_tensor = total_loss.detach()

        if step % int(args.log_freq) == 0:
            mean_loss = _mean_across_ranks(
                total_loss,
                distributed=distributed,
                world_size=world_size,
            )
            last_logged_loss = mean_loss
            if _is_main(rank) and writer is not None:
                writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], step)
                writer.add_scalar("losses/total_loss", mean_loss, step)

        valid_freq = int(getattr(args, "valid_freq", 0) or 0)
        if validate_fn is not None and valid_freq > 0 and step % valid_freq == 0:
            if distributed:
                dist.barrier()
            ema.copy_to(ema_agent.parameters())
            metrics = validate_fn(ema_agent)
            if _is_main(rank):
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

        if _is_main(rank) and should_save_periodic(
            step,
            args.save_start_iter,
            args.save_freq,
        ):
            save_checkpoint(run_name, str(step), policy, ema, ema_agent)
            save_latest_checkpoint(run_name, policy, ema, ema_agent)
            last_saved_step = step
            print(f"[checkpoint] saved step={step}")

        if _is_main(rank):
            pbar.update(1)
            pbar.set_postfix(
                {"loss": last_logged_loss or float(total_loss.detach().item())}
            )

    final_loss = None
    if last_loss_tensor is not None:
        final_loss = _mean_across_ranks(
            last_loss_tensor,
            distributed=distributed,
            world_size=world_size,
        )
    if _is_main(rank):
        if writer is not None and final_loss is not None:
            writer.add_scalar("losses/total_loss", final_loss, int(args.total_iters))
        if last_saved_step != int(args.total_iters):
            save_latest_checkpoint(run_name, policy, ema, ema_agent)
            print(f"[checkpoint] saved latest at final step={args.total_iters}")
        if writer is not None:
            writer.close()
        pbar.close()
    if distributed:
        dist.barrier()


def main() -> None:
    args = tyro.cli(Args)
    distributed, rank, local_rank, world_size = _setup_distributed(args)
    env = None
    try:
        args.action_dim = infer_action_dim(args.demo_path, args.action_dim)
        mas_max_length = subgoal_mod.read_mas_max_length(args.demo_path)
        args.subgoal_dim = int(mas_max_length) * int(args.action_dim)
        run_name = make_run_name(
            Path(__file__).stem,
            args.env_id,
            args.exp_name,
            args.seed,
        )
        if distributed:
            run_name_box = [run_name if _is_main(rank) else None]
            dist.broadcast_object_list(run_name_box, src=0)
            run_name = str(run_name_box[0])
        if args.obs_horizon + args.act_horizon - 1 > args.pred_horizon:
            raise ValueError("obs_horizon + act_horizon - 1 must be <= pred_horizon")

        seed_everything(int(args.seed) + rank, args.torch_deterministic)
        if torch.cuda.is_available() and args.cuda:
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        subgoal_mod.device = device

        env, raw_obs_space, include_rgb, include_depth = build_policy_env_stub(
            args.demo_path,
            action_dim=args.action_dim,
            obs_horizon=args.obs_horizon,
            obs_mode=args.obs_mode,
        )
        obs_process_fn = make_obs_process_fn(include_depth)
        train_traj_indices, val_traj_indices = split_train_validation_traj_indices(
            args.demo_path,
            args.num_demos,
            args.num_validation_set,
            args.seed,
        )

        dataset = FrankaSubgoalDataset(
            data_path=args.demo_path,
            obs_process_fn=obs_process_fn,
            obs_space=raw_obs_space,
            include_rgb=include_rgb,
            include_depth=include_depth,
            obs_horizon=args.obs_horizon,
            pred_horizon=args.pred_horizon,
            device=device,
            num_traj=args.num_demos if train_traj_indices is None else None,
            mas_max_length=mas_max_length,
            action_dim=args.action_dim,
            traj_indices=train_traj_indices,
        )
        if _is_main(rank):
            dataset.debug_print_sample(0)
            print(
                f"[ddp] world_size={world_size}, per_gpu_batch_size={args.batch_size}, "
                f"global_batch_size={int(args.batch_size) * world_size}"
            )

        val_dataset = None
        valid_freq = int(getattr(args, "valid_freq", 0) or 0)
        if val_traj_indices and valid_freq > 0:
            val_dataset = FrankaSubgoalDataset(
                data_path=args.demo_path,
                obs_process_fn=obs_process_fn,
                obs_space=raw_obs_space,
                include_rgb=include_rgb,
                include_depth=include_depth,
                obs_horizon=args.obs_horizon,
                pred_horizon=args.pred_horizon,
                device=device,
                num_traj=None,
                mas_max_length=mas_max_length,
                action_dim=args.action_dim,
                traj_indices=val_traj_indices,
            )

        denorm_mins, denorm_maxs = load_action_stats_from_h5(
            args.action_norm_path or args.demo_path
        )
        policy = subgoal_mod.Agent(env, args).to(device)
        ema_agent = subgoal_mod.Agent(env, args).to(device)
        policy.set_action_denormalizer(denorm_mins, denorm_maxs, device)
        ema_agent.set_action_denormalizer(denorm_mins, denorm_maxs, device)
        validate_fn = None
        if val_dataset is not None:
            validate_fn = build_open_loop_validator(
                dataset=val_dataset,
                device=device,
                rank=rank,
                world_size=world_size,
            )

        _train_ddp(
            run_name=run_name,
            args=args,
            dataset=dataset,
            policy=policy,
            ema_agent=ema_agent,
            device=device,
            validate_fn=validate_fn,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            distributed=distributed,
        )
    finally:
        if env is not None:
            env.close()
        _cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
