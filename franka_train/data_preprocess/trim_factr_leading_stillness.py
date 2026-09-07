#!/usr/bin/env python3
"""Detect and synchronously trim leading stillness from flat FACTR datasets.

Expected trajectory layout::

    traj_NNN/{follower_joints,leader_joints,gripper_events}.npz
    traj_NNN/{third_rs,wrist_zed}.avi
    traj_NNN/{third_rs,wrist_zed}_frame_ts.npz

Motion onset is the first leader sample whose 7-D joint displacement from the
first valid pose reaches ``--motion-threshold``.  The output starts
``--pre-motion-context`` seconds before that onset.  Joint timestamps are
rebased to zero, while camera frames are selected against one shared camera
epoch and retain their Unix timestamps.  This keeps state, action, and both
videos synchronized.

The source directory is read-only; output must be a new directory.
"""

from __future__ import annotations

import argparse
import csv
import shutil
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


def load_joint_data(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as archive:
        required = {"timestamps", "joint_positions", "gripper_pos"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"{path}: missing keys {sorted(missing)}")
        result = {key: np.asarray(archive[key]).copy() for key in archive.files}
    timestamps = result["timestamps"]
    joints = result["joint_positions"]
    if timestamps.ndim != 1 or timestamps.size < 2:
        raise ValueError(f"{path}: timestamps must be a 1-D array with >=2 samples")
    if joints.shape != (timestamps.size, 7):
        raise ValueError(f"{path}: joint_positions has shape {joints.shape}, expected ({timestamps.size}, 7)")
    if not np.all(np.isfinite(timestamps)) or not np.all(np.diff(timestamps) > 0):
        raise ValueError(f"{path}: timestamps must be finite and strictly increasing")
    return result


def detect_trim(
    leader: dict[str, np.ndarray],
    follower: dict[str, np.ndarray],
    motion_threshold: float,
    pre_motion_context: float,
) -> dict[str, int | float]:
    timestamps = np.asarray(leader["timestamps"], dtype=np.float64)
    leader_joints = np.asarray(leader["joint_positions"], dtype=np.float64)
    follower_joints = np.asarray(follower["joint_positions"], dtype=np.float64)
    if not np.array_equal(leader["timestamps"], follower["timestamps"]):
        raise ValueError("leader and follower timestamps differ")
    if leader_joints.shape != follower_joints.shape:
        raise ValueError("leader and follower joint shapes differ")

    # A fully zero joint row is a known recorder placeholder, not a valid FR3
    # configuration.  Always discard leading placeholders even when the
    # pre-motion context would otherwise retain them.
    valid = (np.max(np.abs(leader_joints), axis=1) > 1e-6) & (
        np.max(np.abs(follower_joints), axis=1) > 1e-6
    )
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size == 0:
        raise ValueError("trajectory has no valid joint samples")
    first_valid = int(valid_indices[0])

    displacement = np.linalg.norm(leader_joints - leader_joints[first_valid], axis=1)
    onset_candidates = np.flatnonzero(
        (np.arange(timestamps.size) >= first_valid) & (displacement >= motion_threshold)
    )
    if onset_candidates.size == 0:
        raise ValueError(
            f"leader never moves {motion_threshold:g} rad from its initial pose"
        )
    onset_index = int(onset_candidates[0])
    target_time = max(
        float(timestamps[first_valid]),
        float(timestamps[onset_index]) - pre_motion_context,
    )
    trim_index = max(first_valid, int(np.searchsorted(timestamps, target_time, side="left")))
    return {
        "first_valid_index": first_valid,
        "onset_index": onset_index,
        "onset_seconds": float(timestamps[onset_index] - timestamps[0]),
        "trim_index": trim_index,
        "trim_seconds": float(timestamps[trim_index] - timestamps[0]),
    }


def save_trimmed_joint(data: dict[str, np.ndarray], dst: Path, trim_index: int) -> None:
    count = len(data["timestamps"])
    origin = data["timestamps"][trim_index]
    output: dict[str, np.ndarray] = {}
    for key, value in data.items():
        if key == "timestamps":
            output[key] = (value[trim_index:] - origin).astype(value.dtype, copy=False)
        elif value.ndim >= 1 and value.shape[0] == count:
            output[key] = value[trim_index:].copy()
        else:
            output[key] = value.copy()
    if len(output["timestamps"]) < 2 or not np.all(np.diff(output["timestamps"]) > 0):
        raise ValueError(f"{dst}: invalid timestamps after trim")
    np.savez_compressed(dst, **output)


def save_trimmed_gripper_events(src: Path, dst: Path, origin: float) -> None:
    with np.load(src, allow_pickle=True) as archive:
        if "relative_times" not in archive.files or "actions" not in archive.files:
            raise ValueError(f"{src}: missing gripper event fields")
        times = np.asarray(archive["relative_times"])
        actions = np.asarray(archive["actions"])
        if times.ndim != 1 or actions.ndim != 1 or len(times) != len(actions):
            raise ValueError(f"{src}: malformed gripper events")
        if len(times) > 1 and not np.all(np.diff(times) >= 0):
            raise ValueError(f"{src}: event times are not monotonic")

        keep = times >= origin
        output_times = (times[keep] - origin).astype(times.dtype, copy=False)
        output_actions = actions[keep].copy()

        # Preserve the command already in effect at the new beginning.  This
        # matters when (for example) a close event happened at original t=0.
        preceding = np.flatnonzero(times < origin)
        if preceding.size:
            last_action = actions[int(preceding[-1])]
            output_times = np.concatenate(
                (np.asarray([0.0], dtype=times.dtype), output_times)
            )
            output_actions = np.concatenate(
                (np.asarray([last_action], dtype=actions.dtype), output_actions)
            )

        output = {key: np.asarray(archive[key]).copy() for key in archive.files}
    output["relative_times"] = output_times
    output["actions"] = output_actions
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


def trim_video(src: Path, dst: Path, first_kept: int, expected_frames: int) -> dict:
    old_count, fps, width, height, codec = video_metadata(src)
    if first_kept < 0 or first_kept >= old_count:
        raise ValueError(f"{src}: invalid first kept frame {first_kept}/{old_count}")
    new_count = old_count - first_kept
    if new_count != expected_frames:
        raise ValueError(
            f"{src}: timestamp selection expects {expected_frames} frames, video gives {new_count}"
        )

    if first_kept == 0:
        shutil.copy2(src, dst)
        return {
            "old_frames": old_count,
            "new_frames": new_count,
            "fps": fps,
            "endpoint_mae": 0.0,
            "copied": True,
        }

    capture = cv2.VideoCapture(str(src))
    writer = cv2.VideoWriter(
        str(dst), cv2.VideoWriter_fourcc(*codec), fps, (width, height)
    )
    if not writer.isOpened():
        writer.release()
        writer = cv2.VideoWriter(
            str(dst), cv2.VideoWriter_fourcc(*"FMP4"), fps, (width, height)
        )
    if not capture.isOpened() or not writer.isOpened():
        capture.release()
        writer.release()
        raise RuntimeError(f"failed to open reader/writer for {src}")

    decoded = 0
    written = 0
    expected_first = None
    expected_last = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if decoded >= first_kept:
                if expected_first is None:
                    expected_first = frame.copy()
                expected_last = frame.copy()
                writer.write(frame)
                written += 1
            decoded += 1
    finally:
        capture.release()
        writer.release()
    if decoded != old_count or written != new_count:
        raise RuntimeError(
            f"{src}: decoded/wrote {decoded}/{written}, expected {old_count}/{new_count}"
        )

    output_metadata = video_metadata(dst)
    output_count, output_first, output_last = decoded_video_endpoints(dst)
    if output_count != new_count or output_metadata[:4] != (new_count, fps, width, height):
        raise RuntimeError(
            f"{dst}: output metadata mismatch: {output_metadata}, decoded={output_count}"
        )
    first_mae = float(
        np.abs(output_first.astype(np.int16) - expected_first.astype(np.int16)).mean()
    )
    last_mae = float(
        np.abs(output_last.astype(np.int16) - expected_last.astype(np.int16)).mean()
    )
    if max(first_mae, last_mae) > 10.0:
        raise RuntimeError(
            f"{dst}: endpoint validation failed, MAE={first_mae:.3f}/{last_mae:.3f}"
        )
    return {
        "old_frames": old_count,
        "new_frames": new_count,
        "fps": fps,
        "endpoint_mae": max(first_mae, last_mae),
        "copied": False,
    }


def load_camera_archive(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as archive:
        if "timestamps" not in archive.files:
            raise ValueError(f"{path}: missing timestamps")
        output = {key: np.asarray(archive[key]).copy() for key in archive.files}
    timestamps = output["timestamps"]
    if timestamps.ndim != 1 or timestamps.size == 0:
        raise ValueError(f"{path}: timestamps must be non-empty and 1-D")
    if not np.all(np.isfinite(timestamps)) or not np.all(np.diff(timestamps) > 0):
        raise ValueError(f"{path}: timestamps must be finite and strictly increasing")
    return output


def save_trimmed_camera_archive(
    data: dict[str, np.ndarray], dst: Path, first_kept: int
) -> None:
    count = len(data["timestamps"])
    output = {}
    for key, value in data.items():
        if value.ndim >= 1 and value.shape[0] == count:
            output[key] = value[first_kept:].copy()
        else:
            output[key] = value.copy()
    if not np.all(np.diff(output["timestamps"]) > 0):
        raise ValueError(f"{dst}: timestamps not strictly increasing after trim")
    np.savez_compressed(dst, **output)


def transform_trajectory(
    src: Path,
    dst: Path,
    motion_threshold: float,
    pre_motion_context: float,
) -> dict[str, int | float | dict]:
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

    follower = load_joint_data(src / "follower_joints.npz")
    leader = load_joint_data(src / "leader_joints.npz")
    detection = detect_trim(leader, follower, motion_threshold, pre_motion_context)
    trim_index = int(detection["trim_index"])
    trim_seconds = float(detection["trim_seconds"])

    camera_data = {
        camera: load_camera_archive(src / f"{camera}_frame_ts.npz")
        for camera in CAMERAS
    }
    camera_epoch = min(float(data["timestamps"][0]) for data in camera_data.values())
    cutoff_epoch = camera_epoch + trim_seconds

    dst.mkdir(parents=True)
    save_trimmed_joint(follower, dst / "follower_joints.npz", trim_index)
    save_trimmed_joint(leader, dst / "leader_joints.npz", trim_index)
    save_trimmed_gripper_events(
        src / "gripper_events.npz", dst / "gripper_events.npz", trim_seconds
    )
    shutil.copy2(src / "replay_t0.npy", dst / "replay_t0.npy")

    videos = {}
    for camera, data in camera_data.items():
        timestamps = data["timestamps"]
        first_kept = int(np.searchsorted(timestamps, cutoff_epoch, side="left"))
        if first_kept >= len(timestamps):
            raise ValueError(f"{src}/{camera}: trim would remove every camera frame")
        timestamp_path = dst / f"{camera}_frame_ts.npz"
        save_trimmed_camera_archive(data, timestamp_path, first_kept)
        videos[camera] = trim_video(
            src / f"{camera}.avi",
            dst / f"{camera}.avi",
            first_kept,
            len(timestamps) - first_kept,
        )
        videos[camera]["trimmed_frames"] = first_kept

    with np.load(dst / "follower_joints.npz") as out_follower, np.load(
        dst / "leader_joints.npz"
    ) as out_leader:
        if not np.array_equal(out_follower["timestamps"], out_leader["timestamps"]):
            raise RuntimeError(f"{dst}: output joint timestamps differ")
        new_joint_count = len(out_follower["timestamps"])

    return {
        **detection,
        "old_joint_samples": len(follower["timestamps"]),
        "new_joint_samples": new_joint_count,
        "videos": videos,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--motion-threshold", type=float, default=0.02)
    parser.add_argument("--pre-motion-context", type=float, default=0.25)
    args = parser.parse_args()

    source = args.source_dir.resolve()
    output = args.output_dir.resolve()
    if not source.is_dir():
        raise SystemExit(f"source directory does not exist: {source}")
    if output.exists():
        raise SystemExit(f"output path already exists: {output}")
    if source == output or source in output.parents:
        raise SystemExit("output directory must be separate from and outside source")
    if args.motion_threshold <= 0 or args.pre_motion_context < 0:
        raise SystemExit("motion threshold must be >0 and context must be >=0")

    trajectories = sorted(
        (path for path in source.glob("traj_*") if path.is_dir()), key=trajectory_key
    )
    if not trajectories:
        raise SystemExit(f"no traj_* directories found under {source}")

    output.mkdir(parents=True)
    for path in source.iterdir():
        if path.is_file() and path.name != "trim_report.csv":
            shutil.copy2(path, output / path.name)

    report_rows = []
    try:
        for index, trajectory in enumerate(trajectories, start=1):
            result = transform_trajectory(
                trajectory,
                output / trajectory.name,
                args.motion_threshold,
                args.pre_motion_context,
            )
            third = result["videos"]["third_rs"]
            wrist = result["videos"]["wrist_zed"]
            report_rows.append(
                {
                    "trajectory": trajectory.name,
                    "trim_seconds": f"{result['trim_seconds']:.9f}",
                    "motion_onset_seconds": f"{result['onset_seconds']:.9f}",
                    "joint_samples_before": result["old_joint_samples"],
                    "joint_samples_after": result["new_joint_samples"],
                    "third_frames_before": third["old_frames"],
                    "third_frames_after": third["new_frames"],
                    "wrist_frames_before": wrist["old_frames"],
                    "wrist_frames_after": wrist["new_frames"],
                    "motion_threshold_rad": args.motion_threshold,
                    "pre_motion_context_s": args.pre_motion_context,
                }
            )
            print(
                f"[{index:02d}/{len(trajectories)}] {trajectory.name}: "
                f"trim={result['trim_seconds']:.3f}s joints="
                f"{result['old_joint_samples']}->{result['new_joint_samples']} "
                f"third={third['old_frames']}->{third['new_frames']} "
                f"wrist={wrist['old_frames']}->{wrist['new_frames']}",
                flush=True,
            )
    except Exception:
        print(f"conversion stopped; partial output retained for inspection: {output}")
        raise

    report_path = output / "trim_report.csv"
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(report_rows[0]))
        writer.writeheader()
        writer.writerows(report_rows)

    print(
        f"complete: trajectories={len(trajectories)} "
        f"trimmed_seconds={sum(float(row['trim_seconds']) for row in report_rows):.3f} "
        f"output={output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
