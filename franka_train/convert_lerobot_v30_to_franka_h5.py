from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import av
import h5py
import numpy as np
import pyarrow.parquet as pq


CAMERA_MAPPING = {
    "base_view": "base_camera",
    "ego_view": "hand_camera",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a consolidated LeRobot v3.0 real-Franka dataset to the raw "
            "HDF5 schema consumed by franka_train/preprocess_franka.py."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-h5", type=Path, required=True)
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=None,
        help="Convert the first N episodes; intended only for smoke tests.",
    )
    return parser.parse_args()


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _write_string(group: h5py.Group, name: str, value) -> None:
    dtype = h5py.string_dtype(encoding="utf-8")
    if isinstance(value, (list, tuple)):
        group.create_dataset(name, data=np.asarray(value, dtype=dtype), dtype=dtype)
    else:
        group.create_dataset(name, data=str(value), dtype=dtype)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_digest(dataset_dir: Path, paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative = path.relative_to(dataset_dir).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _append_terminal(array: np.ndarray) -> np.ndarray:
    return np.concatenate((array, array[-1:]), axis=0)


def _validate_info(dataset_dir: Path) -> tuple[dict, dict, list[Path]]:
    info_path = dataset_dir / "meta" / "info.json"
    stats_path = dataset_dir / "meta" / "stats.json"
    episodes_path = dataset_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    data_path = dataset_dir / "data" / "chunk-000" / "file-000.parquet"
    task_path = dataset_dir / "meta" / "tasks.parquet"
    manifest_path = dataset_dir / "preparation_manifest.json"
    required = [info_path, stats_path, episodes_path, data_path, task_path, manifest_path]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    info = _read_json(info_path)
    manifest = _read_json(manifest_path)
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"expected LeRobot v3.0, got {info.get('codebase_version')!r}")
    if int(info.get("fps", -1)) != 15:
        raise ValueError(f"expected 15 Hz data, got fps={info.get('fps')!r}")
    if info["features"]["observation.state"]["shape"] != [25]:
        raise ValueError("observation.state must have shape [25]")
    if info["features"]["action"]["shape"] != [7]:
        raise ValueError("action must have shape [7]")
    for camera in CAMERA_MAPPING:
        feature = info["features"][f"observation.images.{camera}"]
        if feature["shape"] != [224, 224, 3]:
            raise ValueError(f"camera {camera} must have shape [224,224,3]")
        if int(feature["info"]["video.fps"]) != 15:
            raise ValueError(f"camera {camera} must be 15 Hz")
    if int(manifest.get("episodes", -1)) != int(info["total_episodes"]):
        raise ValueError("preparation manifest episode count does not match info.json")
    if list(manifest.get("size", [])) != [224, 224]:
        raise ValueError("preparation manifest does not describe 224x224 images")

    video_paths = [
        dataset_dir
        / "videos"
        / f"observation.images.{camera}"
        / "chunk-000"
        / "file-000.mp4"
        for camera in CAMERA_MAPPING
    ]
    for path in video_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return info, manifest, required + video_paths


def _load_and_validate_tables(
    dataset_dir: Path,
    info: dict,
    num_episodes: int | None,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    data = pq.read_table(dataset_dir / "data" / "chunk-000" / "file-000.parquet")
    episodes = pq.read_table(
        dataset_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    ).to_pylist()
    total_episodes = int(info["total_episodes"])
    total_frames = int(info["total_frames"])
    if len(episodes) != total_episodes:
        raise ValueError(f"episode metadata count {len(episodes)} != {total_episodes}")
    if data.num_rows != total_frames:
        raise ValueError(f"data rows {data.num_rows} != {total_frames}")
    if num_episodes is not None:
        if num_episodes <= 0 or num_episodes > total_episodes:
            raise ValueError(f"invalid --num-episodes={num_episodes}")
        episodes = episodes[:num_episodes]

    arrays = {
        "states": np.asarray(data["observation.state"].to_pylist(), dtype=np.float32),
        "actions": np.asarray(data["action"].to_pylist(), dtype=np.float32),
        "timestamps": np.asarray(data["timestamp"], dtype=np.float64),
        "source_timestamps": np.asarray(
            data["source_observation_timestamp"], dtype=np.float64
        ),
        "frame_indices": np.asarray(data["frame_index"], dtype=np.int64),
        "episode_indices": np.asarray(data["episode_index"], dtype=np.int64),
        "indices": np.asarray(data["index"], dtype=np.int64),
    }
    if arrays["states"].shape != (total_frames, 25):
        raise ValueError(f"unexpected state shape {arrays['states'].shape}")
    if arrays["actions"].shape != (total_frames, 7):
        raise ValueError(f"unexpected action shape {arrays['actions'].shape}")
    if not np.array_equal(arrays["indices"], np.arange(total_frames, dtype=np.int64)):
        raise ValueError("global index is not contiguous")
    if not np.isfinite(arrays["states"]).all() or not np.isfinite(arrays["actions"]).all():
        raise ValueError("state/action contains NaN or Inf")
    if not np.isfinite(arrays["source_timestamps"]).all():
        raise ValueError("source_observation_timestamp contains NaN or Inf")
    quat_error = np.max(np.abs(np.linalg.norm(arrays["states"][:, 21:25], axis=1) - 1.0))
    if quat_error > 1e-5:
        raise ValueError(f"invalid TCP quaternion; max norm error={quat_error}")
    if np.min(arrays["actions"][:, 6]) < -1.0 or np.max(arrays["actions"][:, 6]) > 1.0:
        raise ValueError("gripper action is outside [-1,1]")

    previous_to = 0
    fps = int(info["fps"])
    for expected_episode, episode in enumerate(episodes):
        episode_index = int(episode["episode_index"])
        start = int(episode["dataset_from_index"])
        end = int(episode["dataset_to_index"])
        length = int(episode["length"])
        if episode_index != expected_episode:
            raise ValueError(f"non-contiguous episode index {episode_index}")
        if start != previous_to or end - start != length:
            raise ValueError(f"invalid bounds for episode {episode_index}: {start}:{end}/{length}")
        if not np.all(arrays["episode_indices"][start:end] == episode_index):
            raise ValueError(f"episode_index column mismatch in episode {episode_index}")
        if not np.array_equal(
            arrays["frame_indices"][start:end], np.arange(length, dtype=np.int64)
        ):
            raise ValueError(f"frame_index mismatch in episode {episode_index}")
        expected_time = np.arange(length, dtype=np.float64) / fps
        if not np.allclose(arrays["timestamps"][start:end], expected_time, atol=1e-5):
            raise ValueError(f"relative timestamps mismatch in episode {episode_index}")
        for camera in CAMERA_MAPPING:
            prefix = f"videos/observation.images.{camera}"
            if int(episode[f"{prefix}/chunk_index"]) != 0:
                raise ValueError(f"unsupported video chunk for episode {episode_index}")
            if int(episode[f"{prefix}/file_index"]) != 0:
                raise ValueError(f"unsupported video file for episode {episode_index}")
            from_time = float(episode[f"{prefix}/from_timestamp"])
            to_time = float(episode[f"{prefix}/to_timestamp"])
            if not np.isclose(from_time, start / fps, atol=1e-6):
                raise ValueError(f"video start mismatch in episode {episode_index}")
            if not np.isclose(to_time, end / fps, atol=1e-6):
                raise ValueError(f"video end mismatch in episode {episode_index}")
        previous_to = end
    return arrays, episodes


def _write_meta(
    output: h5py.File,
    *,
    dataset_dir: Path,
    info: dict,
    manifest: dict,
    source_digest: str,
    episode_count: int,
    frame_count: int,
) -> None:
    meta = output.create_group("meta")
    meta.create_dataset("action_dim", data=np.int32(7))
    meta.create_dataset("state_dim", data=np.int32(25))
    meta.create_dataset("num_episodes", data=np.int32(episode_count))
    meta.create_dataset("num_frames", data=np.int32(frame_count))
    meta.create_dataset("control_frequency_hz", data=np.float32(info["fps"]))
    meta.create_dataset("actions_normalized", data=np.bool_(False))
    meta.create_dataset("states_normalized", data=np.bool_(False))
    meta.create_dataset("visual_obs_resized", data=np.bool_(True))
    meta.create_dataset("image_size", data=np.int32(224))
    _write_string(meta, "env_id", "FrankaReal-v1")
    _write_string(meta, "control_mode", "pd_ee_pose")
    _write_string(meta, "source_format", "lerobot_v3.0_consolidated")
    _write_string(meta, "source_lerobot", str(dataset_dir))
    _write_string(meta, "source_sha256", source_digest)
    _write_string(meta, "source_sha256_algorithm", "sha256-file-manifest-v1")
    _write_string(meta, "source_preparation_manifest", json.dumps(manifest, sort_keys=True))
    _write_string(meta, "terminal_observation_mode", "repeat_last")
    _write_string(
        meta,
        "state_paths",
        ["obs/agent/qpos", "obs/agent/qvel", "obs/extra/tcp_pose"],
    )
    _write_string(meta, "camera_names", json.dumps(list(CAMERA_MAPPING.values())))


def _write_nonvisual_episodes(
    output: h5py.File,
    arrays: dict[str, np.ndarray],
    episodes: list[dict],
) -> None:
    for episode in episodes:
        episode_index = int(episode["episode_index"])
        start = int(episode["dataset_from_index"])
        end = int(episode["dataset_to_index"])
        states = arrays["states"][start:end]
        actions = arrays["actions"][start:end]
        source_timestamps = arrays["source_timestamps"][start:end]
        trajectory = output.create_group(f"traj_{episode_index}")
        trajectory.create_dataset("actions", data=actions)
        success = np.zeros(end - start, dtype=np.bool_)
        success[-1] = True
        trajectory.create_dataset("success", data=success)
        trajectory.create_dataset("action_timestamps", data=source_timestamps)
        trajectory.create_dataset(
            "obs_timestamps", data=_append_terminal(source_timestamps)
        )
        obs = trajectory.create_group("obs")
        agent = obs.create_group("agent")
        agent.create_dataset("qpos", data=_append_terminal(states[:, 0:9]))
        agent.create_dataset("qvel", data=_append_terminal(states[:, 9:18]))
        extra = obs.create_group("extra")
        extra.create_dataset("tcp_pose", data=_append_terminal(states[:, 18:25]))
        obs.create_group("sensor_data")


def _write_camera(
    output: h5py.File,
    *,
    video_path: Path,
    episodes: list[dict],
    source_camera: str,
    target_camera: str,
    require_eof: bool,
) -> None:
    episode_position = 0
    frame_buffer: list[np.ndarray] = []
    global_index = 0
    expected_end = int(episodes[-1]["dataset_to_index"])
    with av.open(str(video_path)) as container:
        for frame in container.decode(video=0):
            if global_index >= expected_end:
                if require_eof:
                    raise ValueError(f"video {video_path} contains extra frames")
                break
            episode = episodes[episode_position]
            expected_episode_end = int(episode["dataset_to_index"])
            rgb = frame.to_ndarray(format="rgb24")
            if rgb.shape != (224, 224, 3):
                raise ValueError(f"unexpected frame shape {rgb.shape} in {video_path}")
            frame_buffer.append(rgb)
            global_index += 1
            if global_index == expected_episode_end:
                episode_index = int(episode["episode_index"])
                expected_length = int(episode["length"])
                frames = np.stack(frame_buffer, axis=0).astype(np.uint8, copy=False)
                if frames.shape != (expected_length, 224, 224, 3):
                    raise ValueError(
                        f"camera frame mismatch in episode {episode_index}: {frames.shape}"
                    )
                frames = _append_terminal(frames)
                camera = output[f"traj_{episode_index}/obs/sensor_data"].create_group(
                    target_camera
                )
                camera.create_dataset("rgb", data=frames)
                source_timestamps = np.asarray(
                    output[f"traj_{episode_index}/action_timestamps"], dtype=np.float64
                )
                output[f"traj_{episode_index}"].create_dataset(
                    f"{target_camera}_timestamps",
                    data=_append_terminal(source_timestamps),
                )
                print(
                    f"[video] camera={source_camera} episode={episode_index:03d} "
                    f"frames={expected_length}",
                    flush=True,
                )
                frame_buffer = []
                episode_position += 1
    if global_index != expected_end or episode_position != len(episodes) or frame_buffer:
        raise ValueError(
            f"video {video_path} ended early: frames={global_index}/{expected_end}, "
            f"episodes={episode_position}/{len(episodes)}"
        )


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    output_h5 = args.output_h5.resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(dataset_dir)
    if output_h5.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_h5}")

    info, manifest, source_files = _validate_info(dataset_dir)
    arrays, episodes = _load_and_validate_tables(dataset_dir, info, args.num_episodes)
    selected_frame_count = int(episodes[-1]["dataset_to_index"])
    digest = _source_digest(dataset_dir, source_files)

    output_h5.parent.mkdir(parents=True, exist_ok=True)
    temporary_h5 = output_h5.with_suffix(output_h5.suffix + ".tmp")
    if temporary_h5.exists():
        raise FileExistsError(f"stale temporary output exists: {temporary_h5}")
    try:
        with h5py.File(temporary_h5, "w") as output:
            _write_meta(
                output,
                dataset_dir=dataset_dir,
                info=info,
                manifest=manifest,
                source_digest=digest,
                episode_count=len(episodes),
                frame_count=selected_frame_count,
            )
            _write_nonvisual_episodes(output, arrays, episodes)
            for source_camera, target_camera in CAMERA_MAPPING.items():
                video_path = (
                    dataset_dir
                    / "videos"
                    / f"observation.images.{source_camera}"
                    / "chunk-000"
                    / "file-000.mp4"
                )
                _write_camera(
                    output,
                    video_path=video_path,
                    episodes=episodes,
                    source_camera=source_camera,
                    target_camera=target_camera,
                    require_eof=(args.num_episodes is None),
                )
        os.replace(temporary_h5, output_h5)
    except Exception:
        temporary_h5.unlink(missing_ok=True)
        raise
    print(
        f"[convert] wrote {output_h5} episodes={len(episodes)} "
        f"frames={selected_frame_count} image_size=224 source_sha256={digest}",
        flush=True,
    )


if __name__ == "__main__":
    main()
