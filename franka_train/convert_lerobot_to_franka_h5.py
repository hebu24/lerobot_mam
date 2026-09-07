from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import av
import h5py
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F


CAMERA_MAPPING = {
    "base_view": "base_camera",
    "ego_view": "hand_camera",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a LeRobot v2.1 real-Franka dataset to the raw ManiSkill HDF5 "
            "schema consumed by franka_train/preprocess_franka.py."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-h5", type=Path, required=True)
    parser.add_argument(
        "--image-size",
        type=int,
        default=256,
        help="Resize RGB frames to a square using the same bilinear settings as Franka preprocessing.",
    )
    parser.add_argument("--resize-batch-size", type=int, default=16)
    parser.add_argument(
        "--resize-device",
        type=str,
        default="cpu",
        help="Torch device used only for RGB resize, for example cpu or cuda:0.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_string_dataset(group: h5py.Group, name: str, value) -> None:
    if isinstance(value, (list, tuple)):
        dtype = h5py.string_dtype(encoding="utf-8")
        group.create_dataset(name, data=np.asarray(value, dtype=dtype), dtype=dtype)
        return
    dtype = h5py.string_dtype(encoding="utf-8")
    group.create_dataset(name, data=str(value), dtype=dtype)


def episode_index(path: Path) -> int:
    return int(path.stem.rsplit("_", maxsplit=1)[-1])


def validate_metadata(dataset_dir: Path) -> tuple[dict, dict, dict]:
    info = read_json(dataset_dir / "meta" / "info.json")
    modality = read_json(dataset_dir / "meta" / "modality.json")
    report_path = dataset_dir / "conversion_report.json"
    report = read_json(report_path) if report_path.is_file() else {}

    if info.get("codebase_version") != "v2.1":
        raise ValueError(f"expected LeRobot v2.1, got {info.get('codebase_version')!r}")
    if int(info.get("fps", -1)) != 15:
        raise ValueError(f"expected 15 Hz data, got fps={info.get('fps')!r}")
    if info["features"]["observation.state"]["shape"] != [25]:
        raise ValueError("observation.state must have shape [25]")
    if info["features"]["action"]["shape"] != [7]:
        raise ValueError("action must have shape [7]")

    expected_state = {
        "qpos": (0, 9),
        "qvel": (9, 18),
        "eef_position": (18, 21),
        "eef_rotation": (21, 25),
    }
    for key, (start, end) in expected_state.items():
        entry = modality["state"][key]
        if (int(entry["start"]), int(entry["end"])) != (start, end):
            raise ValueError(f"unexpected state slice for {key}: {entry}")
        if not bool(entry.get("absolute", False)):
            raise ValueError(f"state field {key} must be absolute")

    expected_action = {
        "eef_position": (0, 3),
        "eef_rotation": (3, 6),
        "gripper_close": (6, 7),
    }
    for key, (start, end) in expected_action.items():
        entry = modality["action"][key]
        if (int(entry["start"]), int(entry["end"])) != (start, end):
            raise ValueError(f"unexpected action slice for {key}: {entry}")
        if not bool(entry.get("absolute", False)):
            raise ValueError(
                f"raw LeRobot action field {key} is not absolute; refusing pd_ee_pose conversion"
            )
    return info, modality, report


def decode_rgb_video(path: Path, expected_frames: int) -> np.ndarray:
    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    if len(frames) != expected_frames:
        raise ValueError(
            f"video frame count mismatch for {path}: {len(frames)} != {expected_frames}"
        )
    return np.stack(frames, axis=0).astype(np.uint8, copy=False)


def resize_rgb(
    frames: np.ndarray,
    image_size: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    if image_size <= 0 or frames.shape[1:3] == (image_size, image_size):
        return frames
    output = np.empty(
        (frames.shape[0], image_size, image_size, 3),
        dtype=np.uint8,
    )
    for start in range(0, frames.shape[0], batch_size):
        end = min(start + batch_size, frames.shape[0])
        tensor = (
            torch.from_numpy(np.ascontiguousarray(frames[start:end]))
            .permute(0, 3, 1, 2)
            .to(device=device, dtype=torch.float32)
        )
        resized = F.interpolate(
            tensor,
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        )
        resized = (
            resized.permute(0, 2, 3, 1)
            .round()
            .clamp_(0, 255)
            .to(dtype=torch.uint8)
            .cpu()
            .numpy()
        )
        output[start:end] = resized
    return output


def append_terminal_observation(array: np.ndarray) -> np.ndarray:
    return np.concatenate([array, array[-1:]], axis=0)


def write_meta(
    output: h5py.File,
    dataset_dir: Path,
    info: dict,
    modality: dict,
    report: dict,
    image_size: int,
) -> None:
    meta = output.create_group("meta")
    meta.create_dataset("action_dim", data=np.int32(7))
    meta.create_dataset("state_dim", data=np.int32(25))
    meta.create_dataset("num_episodes", data=np.int32(info["total_episodes"]))
    meta.create_dataset("num_frames", data=np.int32(info["total_frames"]))
    meta.create_dataset("control_frequency_hz", data=np.float32(info["fps"]))
    meta.create_dataset("actions_normalized", data=np.bool_(False))
    meta.create_dataset("states_normalized", data=np.bool_(False))
    meta.create_dataset("visual_obs_resized", data=np.bool_(image_size > 0))
    meta.create_dataset("image_size", data=np.int32(image_size))
    write_string_dataset(meta, "env_id", "FrankaReal-v1")
    write_string_dataset(meta, "control_mode", "pd_ee_pose")
    write_string_dataset(meta, "source_format", "lerobot_v2.1")
    write_string_dataset(meta, "source_lerobot", str(dataset_dir))
    write_string_dataset(meta, "source_sha256", report.get("source_sha256", ""))
    write_string_dataset(meta, "terminal_observation_mode", "repeat_last")
    write_string_dataset(
        meta,
        "state_paths",
        ["obs/agent/qpos", "obs/agent/qvel", "obs/extra/tcp_pose"],
    )
    write_string_dataset(meta, "camera_names", json.dumps(list(CAMERA_MAPPING.values())))
    write_string_dataset(meta, "source_modality_json", json.dumps(modality, sort_keys=True))


def write_episode(
    output: h5py.File,
    dataset_dir: Path,
    parquet_path: Path,
    image_size: int,
    resize_batch_size: int,
    resize_device: torch.device,
) -> int:
    ep_idx = episode_index(parquet_path)
    table = pq.read_table(parquet_path)
    required_columns = {
        "observation.state",
        "action",
        "timestamp",
        "frame_index",
        "episode_index",
        "source_observation_timestamp",
    }
    missing = sorted(required_columns - set(table.column_names))
    if missing:
        raise ValueError(f"{parquet_path} missing columns: {missing}")

    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    timestamps = np.asarray(table["source_observation_timestamp"], dtype=np.float64)
    frame_indices = np.asarray(table["frame_index"], dtype=np.int64)
    episode_indices = np.asarray(table["episode_index"], dtype=np.int64)
    length = actions.shape[0]
    if states.shape != (length, 25) or actions.shape[1:] != (7,):
        raise ValueError(
            f"unexpected episode arrays for {parquet_path}: state={states.shape}, action={actions.shape}"
        )
    if not np.array_equal(frame_indices, np.arange(length, dtype=np.int64)):
        raise ValueError(f"non-contiguous frame_index in {parquet_path}")
    if not np.all(episode_indices == ep_idx):
        raise ValueError(f"episode_index mismatch in {parquet_path}")
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError(f"non-finite state/action in {parquet_path}")
    quat_norm = np.linalg.norm(states[:, 21:25], axis=1)
    if np.max(np.abs(quat_norm - 1.0)) > 1e-5:
        raise ValueError(f"invalid TCP quaternion in {parquet_path}")

    trajectory = output.create_group(f"traj_{ep_idx}")
    trajectory.create_dataset("actions", data=actions)
    success = np.zeros(length, dtype=np.bool_)
    success[-1] = True
    trajectory.create_dataset("success", data=success)
    trajectory.create_dataset("action_timestamps", data=timestamps)
    trajectory.create_dataset("obs_timestamps", data=append_terminal_observation(timestamps))

    obs = trajectory.create_group("obs")
    agent = obs.create_group("agent")
    agent.create_dataset("qpos", data=append_terminal_observation(states[:, 0:9]))
    agent.create_dataset("qvel", data=append_terminal_observation(states[:, 9:18]))
    extra = obs.create_group("extra")
    extra.create_dataset("tcp_pose", data=append_terminal_observation(states[:, 18:25]))
    sensors = obs.create_group("sensor_data")

    for source_camera, target_camera in CAMERA_MAPPING.items():
        video_path = (
            dataset_dir
            / "videos"
            / "chunk-000"
            / f"observation.images.{source_camera}"
            / f"episode_{ep_idx:06d}.mp4"
        )
        frames = decode_rgb_video(video_path, expected_frames=length)
        frames = resize_rgb(
            frames,
            image_size=image_size,
            batch_size=resize_batch_size,
            device=resize_device,
        )
        frames = append_terminal_observation(frames)
        camera = sensors.create_group(target_camera)
        camera.create_dataset("rgb", data=frames)
        trajectory.create_dataset(
            f"{target_camera}_timestamps",
            data=append_terminal_observation(timestamps),
        )
    return length


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    output_h5 = args.output_h5.resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(dataset_dir)
    if output_h5.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_h5}")
    if args.image_size == 0 or args.image_size < -1:
        raise ValueError("--image-size must be positive or -1 to keep source resolution")
    if args.resize_batch_size <= 0:
        raise ValueError("--resize-batch-size must be positive")
    resize_device = torch.device(args.resize_device)
    if resize_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA resize requested but CUDA is unavailable: {resize_device}")

    info, modality, report = validate_metadata(dataset_dir)
    parquet_files = sorted(
        (dataset_dir / "data").rglob("episode_*.parquet"),
        key=episode_index,
    )
    if len(parquet_files) != int(info["total_episodes"]):
        raise ValueError(
            f"parquet episode count mismatch: {len(parquet_files)} != {info['total_episodes']}"
        )

    output_h5.parent.mkdir(parents=True, exist_ok=True)
    temporary_h5 = output_h5.with_suffix(output_h5.suffix + ".tmp")
    if temporary_h5.exists():
        raise FileExistsError(f"stale temporary output exists: {temporary_h5}")

    total_frames = 0
    try:
        with h5py.File(temporary_h5, "w") as output:
            write_meta(
                output,
                dataset_dir=dataset_dir,
                info=info,
                modality=modality,
                report=report,
                image_size=args.image_size,
            )
            for current, parquet_path in enumerate(parquet_files, start=1):
                length = write_episode(
                    output,
                    dataset_dir=dataset_dir,
                    parquet_path=parquet_path,
                    image_size=args.image_size,
                    resize_batch_size=args.resize_batch_size,
                    resize_device=resize_device,
                )
                total_frames += length
                print(
                    f"[convert] episode={episode_index(parquet_path):03d} "
                    f"frames={length} progress={current}/{len(parquet_files)}",
                    flush=True,
                )
        if total_frames != int(info["total_frames"]):
            raise ValueError(
                f"total frame count mismatch: {total_frames} != {info['total_frames']}"
            )
        os.replace(temporary_h5, output_h5)
    except Exception:
        temporary_h5.unlink(missing_ok=True)
        raise
    print(
        f"[convert] wrote {output_h5} episodes={len(parquet_files)} "
        f"frames={total_frames} image_size={args.image_size} "
        f"resize_device={resize_device}"
    )


if __name__ == "__main__":
    main()
