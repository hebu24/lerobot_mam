#!/usr/bin/env python3
"""Time-reverse FACTR raw trajectories while preserving their file contract.

The source directory is never modified.  Each video is decoded in forward order,
spooled to a temporary memory-mapped array, and encoded in reverse order.  Joint
samples are reversed and their timestamps are reflected about the original time
interval so timestamps remain strictly increasing.  Camera timestamps use the
same rule, preserving each recording's original wall-clock interval.

This utility intentionally rejects non-empty gripper event streams.  Correctly
time-reversing discrete open/close events also requires specifying the initial
gripper command, whereas the cable dataset processed here has no such events.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np


CAMERAS = ("third_rs", "wrist_zed")
JOINT_FILES = ("follower_joints.npz", "leader_joints.npz")


def trajectory_key(path: Path) -> int:
    try:
        return int(path.name.split("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"invalid trajectory directory: {path}") from exc


def reflected_timestamps(timestamps: np.ndarray, path: Path) -> np.ndarray:
    timestamps = np.asarray(timestamps)
    if timestamps.ndim != 1 or timestamps.size == 0:
        raise ValueError(f"{path}: timestamps must be a non-empty 1-D array")
    if not np.issubdtype(timestamps.dtype, np.floating):
        raise ValueError(f"{path}: expected floating timestamps, got {timestamps.dtype}")
    if not np.all(np.isfinite(timestamps)):
        raise ValueError(f"{path}: timestamps contain NaN or infinity")
    if timestamps.size > 1 and not np.all(np.diff(timestamps) > 0):
        raise ValueError(f"{path}: source timestamps are not strictly increasing")

    # This form is more stable than (first + last - timestamps[::-1]) for Unix
    # epoch camera timestamps, whose absolute values are much larger than dt.
    result = timestamps[0] + (timestamps[-1] - timestamps[::-1])
    result = result.astype(timestamps.dtype, copy=False)
    if result.size > 1 and not np.all(np.diff(result) > 0):
        raise ValueError(f"{path}: reflected timestamps are not strictly increasing")
    return result


def reverse_npz_rows(src: Path, dst: Path, timestamp_key: str) -> None:
    with np.load(src, allow_pickle=True) as archive:
        if timestamp_key not in archive.files:
            raise ValueError(f"{src}: missing {timestamp_key!r}")
        timestamps = np.asarray(archive[timestamp_key])
        count = len(timestamps)
        output: dict[str, np.ndarray] = {}
        for key in archive.files:
            value = np.asarray(archive[key])
            if key == timestamp_key:
                output[key] = reflected_timestamps(value, src)
            elif value.ndim >= 1 and value.shape[0] == count:
                output[key] = value[::-1].copy()
            else:
                output[key] = value.copy()
    np.savez_compressed(dst, **output)


def copy_empty_gripper_events(src: Path, dst: Path) -> None:
    with np.load(src, allow_pickle=True) as archive:
        if "relative_times" not in archive.files or "actions" not in archive.files:
            raise ValueError(f"{src}: missing gripper event fields")
        times = np.asarray(archive["relative_times"])
        actions = np.asarray(archive["actions"])
        if times.size or actions.size:
            raise ValueError(
                f"{src}: non-empty gripper events require explicit time-reversal semantics"
            )
        output = {key: np.asarray(archive[key]).copy() for key in archive.files}
    np.savez_compressed(dst, **output)


def fourcc_string(value: int) -> str:
    result = "".join(chr((value >> (8 * index)) & 0xFF) for index in range(4))
    return result if len(result) == 4 and all(32 <= ord(c) < 127 for c in result) else "FMP4"


def video_metadata(path: Path) -> tuple[int, float, int, int, str]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"failed to open video: {path}")
    metadata = (
        int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        float(capture.get(cv2.CAP_PROP_FPS)),
        int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fourcc_string(int(capture.get(cv2.CAP_PROP_FOURCC))),
    )
    capture.release()
    count, fps, width, height, _ = metadata
    if count <= 0 or fps <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"{path}: invalid video metadata {metadata}")
    return metadata


def decoded_video_endpoints(path: Path) -> tuple[int, np.ndarray, np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"failed to validate video: {path}")
    count = 0
    first = None
    last = None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if first is None:
            first = frame.copy()
        last = frame.copy()
        count += 1
    capture.release()
    if first is None or last is None:
        raise RuntimeError(f"decoded no frames from {path}")
    return count, first, last


def reverse_video(src: Path, dst: Path, spool_dir: Path, expected_frames: int) -> dict:
    frame_count, fps, width, height, codec = video_metadata(src)
    if frame_count != expected_frames:
        raise ValueError(
            f"{src}: video has {frame_count} frames but timestamps have {expected_frames}"
        )

    spool_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f"{src.stem}.", suffix=".bgr", dir=spool_dir, delete=False
    ) as temporary:
        spool_path = Path(temporary.name)

    frames = None
    capture = None
    writer = None
    try:
        frames = np.memmap(
            spool_path, mode="w+", dtype=np.uint8, shape=(frame_count, height, width, 3)
        )
        capture = cv2.VideoCapture(str(src))
        if not capture.isOpened():
            raise RuntimeError(f"failed to decode video: {src}")
        decoded = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if decoded >= frame_count:
                raise RuntimeError(f"{src}: decoded more than the advertised frame count")
            if frame.shape != (height, width, 3):
                raise RuntimeError(f"{src}: unexpected frame shape {frame.shape}")
            frames[decoded] = frame
            decoded += 1
        capture.release()
        capture = None
        if decoded != frame_count:
            raise RuntimeError(f"{src}: decoded {decoded} frames, expected {frame_count}")
        frames.flush()

        writer = cv2.VideoWriter(
            str(dst), cv2.VideoWriter_fourcc(*codec), fps, (width, height)
        )
        if not writer.isOpened():
            # FMP4 is the codec used by this dataset and is a safe fallback if
            # OpenCV cannot reuse a platform-specific source fourcc.
            writer.release()
            writer = cv2.VideoWriter(
                str(dst), cv2.VideoWriter_fourcc(*"FMP4"), fps, (width, height)
            )
            codec = "FMP4"
        if not writer.isOpened():
            raise RuntimeError(f"failed to create video writer: {dst}")
        for index in range(frame_count - 1, -1, -1):
            writer.write(frames[index])
        writer.release()
        writer = None

        output_metadata = video_metadata(dst)
        output_count, output_first, output_last = decoded_video_endpoints(dst)
        if output_count != frame_count or output_metadata[:4] != (frame_count, fps, width, height):
            raise RuntimeError(
                f"{dst}: output metadata mismatch: {output_metadata}, decoded={output_count}"
            )
        first_mae = float(
            np.abs(output_first.astype(np.int16) - frames[-1].astype(np.int16)).mean()
        )
        last_mae = float(
            np.abs(output_last.astype(np.int16) - frames[0].astype(np.int16)).mean()
        )
        if max(first_mae, last_mae) > 10.0:
            raise RuntimeError(
                f"{dst}: reversed endpoint validation failed, MAE={first_mae:.3f}/{last_mae:.3f}"
            )
        return {
            "frames": frame_count,
            "fps": fps,
            "width": width,
            "height": height,
            "codec": codec,
            "endpoint_mae": max(first_mae, last_mae),
        }
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        if frames is not None:
            del frames
        spool_path.unlink(missing_ok=True)


def validate_joint_pair(traj_dir: Path) -> None:
    with np.load(traj_dir / JOINT_FILES[0]) as follower, np.load(
        traj_dir / JOINT_FILES[1]
    ) as leader:
        follower_ts = np.asarray(follower["timestamps"])
        leader_ts = np.asarray(leader["timestamps"])
    if not np.array_equal(follower_ts, leader_ts):
        raise ValueError(f"{traj_dir}: follower/leader timestamps differ")


def transform_trajectory(src: Path, dst: Path, spool_dir: Path) -> dict:
    required = [
        *JOINT_FILES,
        "gripper_events.npz",
        "replay_t0.npy",
        *(f"{camera}.avi" for camera in CAMERAS),
        *(f"{camera}_frame_ts.npz" for camera in CAMERAS),
    ]
    missing = [name for name in required if not (src / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{src}: missing {missing}")
    validate_joint_pair(src)
    dst.mkdir(parents=True)

    for name in JOINT_FILES:
        reverse_npz_rows(src / name, dst / name, "timestamps")
    copy_empty_gripper_events(src / "gripper_events.npz", dst / "gripper_events.npz")
    shutil.copy2(src / "replay_t0.npy", dst / "replay_t0.npy")

    result = {}
    for camera in CAMERAS:
        timestamp_name = f"{camera}_frame_ts.npz"
        with np.load(src / timestamp_name) as archive:
            timestamp_count = len(archive["timestamps"])
        reverse_npz_rows(src / timestamp_name, dst / timestamp_name, "timestamps")
        result[camera] = reverse_video(
            src / f"{camera}.avi",
            dst / f"{camera}.avi",
            spool_dir,
            timestamp_count,
        )
    validate_joint_pair(dst)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--spool-dir",
        type=Path,
        default=Path("/tmp/factr_reverse_spool"),
        help="local directory for decoded temporary frames",
    )
    args = parser.parse_args()

    source = args.source_dir.resolve()
    output = args.output_dir.resolve()
    if not source.is_dir():
        raise SystemExit(f"source directory does not exist: {source}")
    if output.exists():
        raise SystemExit(f"output path already exists: {output}")
    if source == output or source in output.parents:
        raise SystemExit("output directory must be separate from and outside source")

    trajectories = sorted(
        (path for path in source.glob("traj_*" ) if path.is_dir()), key=trajectory_key
    )
    if not trajectories:
        raise SystemExit(f"no traj_* directories found under {source}")

    output.mkdir(parents=True)
    for path in source.iterdir():
        if path.is_file():
            shutil.copy2(path, output / path.name)

    total_frames = 0
    try:
        for index, trajectory in enumerate(trajectories, start=1):
            result = transform_trajectory(
                trajectory, output / trajectory.name, args.spool_dir.resolve()
            )
            frames = sum(item["frames"] for item in result.values())
            total_frames += frames
            details = " ".join(
                f"{camera}={info['frames']}f@{info['fps']:g}fps"
                f"(endpoint_mae={info['endpoint_mae']:.2f})"
                for camera, info in result.items()
            )
            print(f"[{index:02d}/{len(trajectories)}] {trajectory.name}: {details}", flush=True)
    except Exception:
        print(f"conversion stopped; partial output retained for inspection: {output}")
        raise

    print(
        f"complete: trajectories={len(trajectories)} video_frames={total_frames} output={output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
