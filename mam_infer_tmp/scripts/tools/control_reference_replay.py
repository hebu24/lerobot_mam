#!/usr/bin/env python3
"""Safety-gated Teach trajectory Replay helpers.

This module contains no implicit hardware initialization.  Callers must first
obtain the literal ``REPLAY`` confirmation, then explicitly provide a robot
controller and any cameras.  The taught joint path is used in reverse to
return to its start; the forward pass uses the 7-D master action converted by
the same FR3 IK convention as deployment.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np

try:
    from reference_signal import read_recorded_trajectory, resample_trajectory
except ImportError:  # pragma: no cover - package import path
    from .reference_signal import read_recorded_trajectory, resample_trajectory


JOINT_COLUMNS = tuple(f"q{index}_rad" for index in range(1, 8))
GRIPPER_COLUMN = "gripper_closedness_0_open_1_closed"
TEACH_ACTIVE_COLUMN = "teach_active_0_or_1"
# Physical FR3 limits from assets/fr3_urdf/fr3_noee.urdf.  The IK solver uses
# a narrower task-workspace range, but the taught reverse path still needs an
# explicit physical-limit check before it can reach the controller.
FR3_JOINT_LOWER_RAD = np.asarray(
    (-2.9007, -1.8361, -2.9007, -3.0770, -2.8763, 0.4398, -3.0508),
    dtype=np.float64,
)
FR3_JOINT_UPPER_RAD = np.asarray(
    (2.9007, 1.8361, 2.9007, -0.1169, 2.8763, 4.6216, 3.0508),
    dtype=np.float64,
)


class ReplayError(RuntimeError):
    """Replay planning, safety validation, or execution failed."""


class ReplayController(Protocol):
    """Small hardware interface deliberately implemented by the recorder backend."""

    def prepare_replay(self, controller_hz: float, max_startup_drift_rad: float) -> np.ndarray:
        """Latch the measured pose and start a freshly seeded trajectory controller."""

    def queue_replay_waypoints(
        self,
        time_offsets_s: Sequence[float],
        joint_positions_rad: Sequence[Sequence[float]],
        max_speed_rad_s: float,
    ) -> None:
        """Queue one finite, time-ordered joint waypoint batch."""

    def set_replay_gripper_closedness(self, value: float) -> None:
        """Set DROID gripper closedness, where 0 is open and 1 is closed."""

    def read_sample(self) -> Any:
        """Return one recorder RobotSample-compatible object."""

    def stop_replay(self) -> None:
        """Stop only the replay trajectory controller."""


class ReplayCamera(Protocol):
    name: str

    def wait_until_ready(self, timeout_s: float = 8.0) -> None: ...

    def start_recording(self, output_path: Path) -> None: ...

    def stop_recording(self) -> Path | None: ...

    def check_health(self) -> None: ...


@dataclass(frozen=True)
class ReplayPlan:
    elapsed_s: np.ndarray
    action: np.ndarray
    recorded_joints: np.ndarray
    forward_joints: np.ndarray
    gripper_closedness: np.ndarray
    source_csv: Path
    policy_hz: float
    max_ik_recorded_delta_rad: float
    max_forward_joint_step_rad: float
    source_sha256: str = ""

    @property
    def duration_s(self) -> float:
        return float(self.elapsed_s[-1])


@dataclass(frozen=True)
class ReplayResult:
    state_path: Path
    samples: int
    replay_started_wall_s: float
    replay_finished_wall_s: float
    return_to_start_drift_rad: float


def update_replay_metadata(
    session_dir: str | Path,
    status: str,
    *,
    error: str | None = None,
    details: dict[str, Any] | None = None,
) -> Path:
    """Atomically update Replay status without changing reference validity."""

    if status not in {"declined", "incomplete", "complete"}:
        raise ValueError(f"invalid replay_status {status!r}")
    session = Path(session_dir).expanduser().resolve()
    metadata_path = session / "metadata.json"
    if not metadata_path.is_file():
        raise ReplayError(f"reference metadata does not exist: {metadata_path}")
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReplayError(f"cannot read reference metadata {metadata_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ReplayError(f"reference metadata is not a JSON object: {metadata_path}")
    if payload.get("reference_status") != "complete":
        raise ReplayError(
            "Replay cannot start before reference_status is complete; "
            f"got {payload.get('reference_status')!r}"
        )
    payload.update(
        {
            "updated_at": datetime.now(tz=timezone.utc).isoformat(),
            "replay_status": status,
            "replay_error": error,
        }
    )
    if details:
        payload["replay"] = dict(details)
    temporary = metadata_path.with_name(f".{metadata_path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(metadata_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return metadata_path


def replay_confirmation(
    *,
    input_stream: Any,
    output_stream: Any,
) -> bool:
    """Only the exact token ``REPLAY`` authorizes motion.

    Empty input, ``y``, case variants, whitespace-only input, EOF, and a
    non-interactive stream all decline.  There is intentionally no CLI flag
    that bypasses this gate.
    """

    try:
        interactive = bool(input_stream.isatty())
    except (AttributeError, OSError, ValueError):
        interactive = False
    if not interactive:
        output_stream.write("非交互终端不能确认 Replay；已拒绝回放。\n")
        output_stream.flush()
        return False
    output_stream.write(
        "Teach 已完成，reference 格式与导出校验已通过。\n"
        "是否 Replay 刚刚录制的轨迹并采集视频？\n"
        "输入后仍会先执行 IK、joint-limit 与速度预检；任一失败都不会回放。\n"
        "请确认工作区已清空、急停有人值守；输入 REPLAY 才继续："
    )
    output_stream.flush()
    line = input_stream.readline()
    return line != "" and line.rstrip("\r\n") == "REPLAY"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_sha256(value: str, field: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ReplayError(f"{field} must be a SHA-256 digest")
    return digest


def _validate_joint_limits(joints: np.ndarray, phase: str) -> None:
    values = np.asarray(joints, dtype=np.float64)
    if values.ndim < 1 or values.shape[-1] != 7 or not np.all(np.isfinite(values)):
        raise ReplayError(f"{phase} joints must be finite with final dimension 7")
    below = values < FR3_JOINT_LOWER_RAD
    above = values > FR3_JOINT_UPPER_RAD
    if np.any(below | above):
        index = tuple(int(value) for value in np.argwhere(below | above)[0])
        joint_index = index[-1]
        actual = float(values[index])
        raise ReplayError(
            f"{phase} joint {joint_index + 1}={actual:.6f}rad is outside FR3 "
            f"limits [{FR3_JOINT_LOWER_RAD[joint_index]:.6f},"
            f"{FR3_JOINT_UPPER_RAD[joint_index]:.6f}]"
        )


def _read_joint_history(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    elapsed: list[float] = []
    joints: list[list[float]] = []
    gripper: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        missing = [
            name
            for name in (
                "elapsed_s",
                GRIPPER_COLUMN,
                TEACH_ACTIVE_COLUMN,
                *JOINT_COLUMNS,
            )
            if name not in fields
        ]
        if missing:
            raise ReplayError(f"Teach CSV is missing Replay fields: {missing}")
        for row_number, row in enumerate(reader, start=2):
            try:
                elapsed_value = float(row["elapsed_s"])
                joint_value = [float(row[name]) for name in JOINT_COLUMNS]
                gripper_value = float(row[GRIPPER_COLUMN])
                teach_active = int(row[TEACH_ACTIVE_COLUMN])
            except (TypeError, ValueError) as exc:
                raise ReplayError(f"invalid Replay value at {path}:{row_number}") from exc
            if not (
                np.isfinite(elapsed_value)
                and np.all(np.isfinite(joint_value))
                and np.isfinite(gripper_value)
            ):
                raise ReplayError(f"non-finite Replay value at {path}:{row_number}")
            if teach_active != 1:
                raise ReplayError(
                    f"Replay source contains a non-Teach row at {path}:{row_number}"
                )
            elapsed.append(elapsed_value)
            joints.append(joint_value)
            gripper.append(gripper_value)
    if len(elapsed) < 2:
        raise ReplayError("Teach CSV needs at least two samples for Replay")
    elapsed_array = np.asarray(elapsed, dtype=np.float64)
    joints_array = np.asarray(joints, dtype=np.float64)
    gripper_array = np.asarray(gripper, dtype=np.float64)
    order = np.argsort(elapsed_array, kind="stable")
    elapsed_array = elapsed_array[order]
    joints_array = joints_array[order]
    gripper_array = gripper_array[order]
    keep = np.concatenate(([True], np.diff(elapsed_array) > 1e-9))
    elapsed_array = elapsed_array[keep]
    joints_array = joints_array[keep]
    gripper_array = gripper_array[keep]
    if elapsed_array.size < 2 or elapsed_array[-1] <= elapsed_array[0]:
        raise ReplayError("Teach joint trajectory has no positive time span")
    elapsed_array -= elapsed_array[0]
    if np.any((gripper_array < -0.02) | (gripper_array > 1.02)):
        raise ReplayError("Teach gripper closedness is outside [0,1]")
    _validate_joint_limits(joints_array, "recorded Teach")
    return elapsed_array, joints_array, np.clip(gripper_array, 0.0, 1.0)


def build_replay_plan(
    recording_csv: str | Path,
    ik_solver: Any,
    *,
    policy_hz: float = 15.0,
    max_ik_recorded_delta_rad: float = 0.40,
    max_forward_joint_step_rad: float = 0.25,
    expected_source_sha256: str | None = None,
) -> ReplayPlan:
    """Create and fully validate a Replay plan without moving hardware."""

    for value, name in (
        (max_ik_recorded_delta_rad, "max_ik_recorded_delta_rad"),
        (max_forward_joint_step_rad, "max_forward_joint_step_rad"),
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ReplayError(f"{name} must be positive and finite")
    path = Path(recording_csv).expanduser().resolve()
    digest_before = _file_sha256(path)
    if expected_source_sha256 is not None:
        expected_digest = _validate_sha256(
            expected_source_sha256, "expected_source_sha256"
        )
        if digest_before != expected_digest:
            raise ReplayError(
                "Teach CSV no longer matches the reference that passed validation: "
                f"expected {expected_digest}, got {digest_before}"
            )
    recorded_action = read_recorded_trajectory(path, require_teach_active=True)
    master = resample_trajectory(recorded_action, policy_hz=policy_hz)
    joint_time, joint_history, gripper_history = _read_joint_history(path)
    digest_after = _file_sha256(path)
    if digest_after != digest_before:
        raise ReplayError(
            "Teach CSV changed while the Replay plan was being built; no motion is allowed"
        )
    if master.elapsed_s[-1] > joint_time[-1] + 1e-9:
        raise ReplayError("master reference extends past the recorded joint trajectory")
    recorded_joints = np.stack(
        [np.interp(master.elapsed_s, joint_time, joint_history[:, dim]) for dim in range(7)],
        axis=1,
    )
    gripper = np.interp(master.elapsed_s, joint_time, gripper_history)
    if not np.all(np.isfinite(recorded_joints)):
        raise ReplayError("resampled Teach joints contain NaN or Inf")
    _validate_joint_limits(recorded_joints, "resampled Teach")

    forward: list[np.ndarray] = []
    previous = recorded_joints[0]
    for index, action in enumerate(master.action):
        # The recorded q is the strongest branch prior for this redundant 7-DoF arm.
        seed = recorded_joints[index] if index == 0 else 0.5 * (
            recorded_joints[index] + previous
        )
        solved = np.asarray(
            ik_solver.solve(
                target_pos=action[:3],
                target_euler_xyz=action[3:6],
                seed_joints=seed,
            ),
            dtype=np.float64,
        ).reshape(-1)
        if solved.shape != (7,) or not np.all(np.isfinite(solved)):
            raise ReplayError(f"FR3 IK failed at master index {index}")
        forward.append(solved)
        previous = solved
    forward_joints = np.stack(forward)
    _validate_joint_limits(forward_joints, "forward IK")
    ik_delta = np.abs(forward_joints - recorded_joints)
    max_ik_delta = float(np.max(ik_delta))
    if max_ik_delta > max_ik_recorded_delta_rad:
        where = np.unravel_index(int(np.argmax(ik_delta)), ik_delta.shape)
        raise ReplayError(
            "FR3 IK selected a branch too far from the taught joints: "
            f"max delta={max_ik_delta:.4f}rad at sample/joint={where}, "
            f"limit={max_ik_recorded_delta_rad:.4f}rad"
        )
    forward_steps = np.abs(np.diff(forward_joints, axis=0))
    max_step = float(np.max(forward_steps)) if forward_steps.size else 0.0
    if max_step > max_forward_joint_step_rad:
        where = np.unravel_index(int(np.argmax(forward_steps)), forward_steps.shape)
        raise ReplayError(
            "FR3 IK Replay trajectory has a joint jump: "
            f"max step={max_step:.4f}rad after sample/joint={where}, "
            f"limit={max_forward_joint_step_rad:.4f}rad"
        )
    if float(np.max(np.abs(forward_joints[0] - recorded_joints[0]))) > 0.10:
        raise ReplayError("first FR3 IK waypoint is not close enough to the taught start pose")
    return ReplayPlan(
        elapsed_s=master.elapsed_s.copy(),
        action=master.action.astype(np.float32, copy=True),
        recorded_joints=recorded_joints,
        forward_joints=forward_joints,
        gripper_closedness=gripper.astype(np.float32),
        source_csv=path,
        policy_hz=float(policy_hz),
        max_ik_recorded_delta_rad=max_ik_delta,
        max_forward_joint_step_rad=max_step,
        source_sha256=digest_after,
    )


def _validate_replay_speed(
    joints: np.ndarray,
    elapsed_s: np.ndarray,
    replay_speed: float,
    max_speed_rad_s: float,
) -> float:
    if not np.isfinite(replay_speed) or replay_speed <= 0.0 or replay_speed > 1.0:
        raise ReplayError("replay_speed must be in (0,1]")
    if not np.isfinite(max_speed_rad_s) or max_speed_rad_s <= 0.0:
        raise ReplayError("max_speed_rad_s must be positive")
    dt = np.diff(elapsed_s)
    if np.any(dt <= 0.0):
        raise ReplayError("Replay timestamps must be strictly increasing")
    velocity = np.abs(np.diff(joints, axis=0)) / (dt[:, None] / replay_speed)
    maximum = float(np.max(velocity)) if velocity.size else 0.0
    if maximum > max_speed_rad_s + 1e-9:
        where = np.unravel_index(int(np.argmax(velocity)), velocity.shape)
        raise ReplayError(
            "Replay exceeds the configured joint speed before execution: "
            f"{maximum:.4f}rad/s after sample/joint={where}, "
            f"limit={max_speed_rad_s:.4f}rad/s"
        )
    return maximum


def _validate_transition_speed(
    start: np.ndarray,
    target: np.ndarray,
    duration_s: float,
    max_speed_rad_s: float,
    phase: str,
) -> None:
    if not np.isfinite(duration_s) or duration_s <= 0.0:
        raise ReplayError(f"{phase} transition duration must be positive")
    required = np.abs(np.asarray(target) - np.asarray(start)) / duration_s
    maximum = float(np.max(required))
    if maximum > max_speed_rad_s + 1e-9:
        joint = int(np.argmax(required))
        raise ReplayError(
            f"{phase} entry transition requires {maximum:.4f}rad/s on joint "
            f"{joint + 1}, above max_speed_rad_s={max_speed_rad_s:.4f}"
        )


def _phase_offsets(elapsed_s: np.ndarray, replay_speed: float, hold_s: float) -> np.ndarray:
    return hold_s + elapsed_s / replay_speed


def _sleep_until(deadline: float, stop_requested: Callable[[], bool]) -> None:
    while True:
        if stop_requested():
            raise ReplayError("Replay interrupted before completion")
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return
        time.sleep(min(remaining, 0.02))


def _sample_arrays(samples: list[Any]) -> dict[str, np.ndarray]:
    return {
        "wall_time_s": np.asarray([sample.host_time_s for sample in samples], dtype=np.float64),
        "robot_time_s": np.asarray(
            [np.nan if sample.robot_time_s is None else sample.robot_time_s for sample in samples],
            dtype=np.float64,
        ),
        "qpos": np.asarray([sample.joint_positions_rad for sample in samples], dtype=np.float32),
        "qvel": np.asarray([sample.joint_velocities_rad_s for sample in samples], dtype=np.float32),
        "eef_pose": np.asarray(
            [(*sample.eef_xyz_m, *sample.eef_rpy_rad) for sample in samples],
            dtype=np.float32,
        ),
        "gripper_closedness": np.asarray(
            [sample.gripper_closedness for sample in samples], dtype=np.float32
        ),
    }


def _validate_robot_sample(sample: Any, phase: str) -> None:
    host_time = float(sample.host_time_s)
    qpos = np.asarray(sample.joint_positions_rad, dtype=np.float64)
    qvel = np.asarray(sample.joint_velocities_rad_s, dtype=np.float64)
    eef = np.asarray((*sample.eef_xyz_m, *sample.eef_rpy_rad), dtype=np.float64)
    gripper = float(sample.gripper_closedness)
    if (
        not np.isfinite(host_time)
        or qpos.shape != (7,)
        or qvel.shape != (7,)
        or eef.shape != (6,)
        or not np.all(np.isfinite(qpos))
        or not np.all(np.isfinite(qvel))
        or not np.all(np.isfinite(eef))
        or not np.isfinite(gripper)
        or gripper < 0.0
        or gripper > 1.0
    ):
        raise ReplayError(f"invalid robot sample during {phase}")
    _validate_joint_limits(qpos, f"measured {phase}")
    robot_time = sample.robot_time_s
    if robot_time is not None and not np.isfinite(float(robot_time)):
        raise ReplayError(f"invalid robot timestamp during {phase}")


def _validate_plan(plan: ReplayPlan) -> None:
    elapsed = np.asarray(plan.elapsed_s)
    action = np.asarray(plan.action)
    recorded = np.asarray(plan.recorded_joints)
    forward = np.asarray(plan.forward_joints)
    gripper = np.asarray(plan.gripper_closedness)
    if elapsed.ndim != 1 or elapsed.size < 2:
        raise ReplayError("Replay plan elapsed_s must have shape [T] with T >= 2")
    count = elapsed.size
    if (
        action.shape != (count, 7)
        or recorded.shape != (count, 7)
        or forward.shape != (count, 7)
        or gripper.shape != (count,)
    ):
        raise ReplayError("Replay plan arrays have inconsistent shapes")
    if not all(
        np.all(np.isfinite(value))
        for value in (elapsed, action, recorded, forward, gripper)
    ):
        raise ReplayError("Replay plan contains NaN or Inf")
    if elapsed[0] != 0.0 or np.any(np.diff(elapsed) <= 0.0):
        raise ReplayError("Replay plan timestamps must start at zero and increase")
    if np.any((gripper < 0.0) | (gripper > 1.0)):
        raise ReplayError("Replay plan gripper closedness is outside [0,1]")
    if not np.isfinite(plan.policy_hz) or plan.policy_hz <= 0.0:
        raise ReplayError("Replay plan policy_hz must be positive and finite")
    _validate_joint_limits(recorded, "Replay plan recorded")
    _validate_joint_limits(forward, "Replay plan forward")


def _preflight_session_directory(session: Path) -> None:
    if not session.is_dir():
        raise ReplayError(f"Replay session directory does not exist: {session}")
    probe = session / f".replay_write_probe.{os.getpid()}.{time.time_ns()}"
    try:
        with probe.open("x", encoding="utf-8") as stream:
            stream.write("preflight\n")
    except OSError as exc:
        raise ReplayError(f"Replay session directory is not writable: {session}") from exc
    finally:
        if probe.exists():
            probe.unlink()


def _write_replay_state(
    path: Path,
    samples: list[Any],
    reference_elapsed_s: list[float],
    replay_started_wall_s: float,
) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    arrays = _sample_arrays(samples) if samples else {
        "wall_time_s": np.empty((0,), dtype=np.float64),
        "robot_time_s": np.empty((0,), dtype=np.float64),
        "qpos": np.empty((0, 7), dtype=np.float32),
        "qvel": np.empty((0, 7), dtype=np.float32),
        "eef_pose": np.empty((0, 6), dtype=np.float32),
        "gripper_closedness": np.empty((0,), dtype=np.float32),
    }
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                **arrays,
                reference_elapsed_s=np.asarray(reference_elapsed_s, dtype=np.float64),
                replay_started_wall_s=np.asarray(replay_started_wall_s, dtype=np.float64),
            )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def execute_replay(
    plan: ReplayPlan,
    controller: ReplayController,
    cameras: Sequence[ReplayCamera],
    session_dir: str | Path,
    *,
    replay_speed: float = 0.25,
    controller_hz: float = 200.0,
    max_speed_rad_s: float = 0.50,
    max_final_pose_drift_rad: float = 0.15,
    max_return_drift_rad: float = 0.08,
    max_startup_drift_rad: float = 0.05,
    waypoint_hold_s: float = 0.25,
    stop_requested: Callable[[], bool] = lambda: False,
) -> ReplayResult:
    """Return to the taught start, then Replay forward while recording.

    Cameras are started only after the reverse return has completed and the
    measured start drift has passed.  A partial ``replay_state.npz`` is kept
    on any failure after the forward Replay starts.
    """

    _validate_plan(plan)
    for value, name in (
        (controller_hz, "controller_hz"),
        (max_final_pose_drift_rad, "max_final_pose_drift_rad"),
        (max_return_drift_rad, "max_return_drift_rad"),
        (max_startup_drift_rad, "max_startup_drift_rad"),
        (waypoint_hold_s, "waypoint_hold_s"),
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ReplayError(f"{name} must be positive and finite")
    _validate_replay_speed(
        plan.recorded_joints, plan.elapsed_s, replay_speed, max_speed_rad_s
    )
    _validate_replay_speed(
        plan.forward_joints, plan.elapsed_s, replay_speed, max_speed_rad_s
    )
    session = Path(session_dir).expanduser().resolve()
    _preflight_session_directory(session)
    if stop_requested():
        raise ReplayError("Replay was already interrupted before controller startup")
    state_path = session / "replay_state.npz"
    started_cameras: list[ReplayCamera] = []
    replay_samples: list[Any] = []
    replay_reference_times: list[float] = []
    replay_started_wall = np.nan
    replay_finished_wall = np.nan
    return_drift = np.nan
    controller_started = False
    primary_failure: BaseException | None = None
    try:
        current = np.asarray(
            controller.prepare_replay(controller_hz, max_startup_drift_rad),
            dtype=np.float64,
        ).reshape(-1)
        controller_started = True
        if current.shape != (7,) or not np.all(np.isfinite(current)):
            raise ReplayError("Replay controller returned an invalid startup joint pose")
        final_drift = float(np.max(np.abs(current - plan.recorded_joints[-1])))
        if final_drift > max_final_pose_drift_rad:
            raise ReplayError(
                "robot is no longer at the end of the taught trajectory: "
                f"drift={final_drift:.4f}rad > {max_final_pose_drift_rad:.4f}rad"
            )
        _validate_transition_speed(
            current,
            plan.recorded_joints[-1],
            waypoint_hold_s,
            max_speed_rad_s,
            "return-to-start",
        )

        if stop_requested():
            raise ReplayError("Replay interrupted before return-to-start waypoints")

        reverse_elapsed = plan.elapsed_s[-1] - plan.elapsed_s[::-1]
        reverse_offsets = _phase_offsets(reverse_elapsed, replay_speed, waypoint_hold_s)
        controller.queue_replay_waypoints(
            reverse_offsets.tolist(),
            plan.recorded_joints[::-1].tolist(),
            max_speed_rad_s,
        )
        reverse_motion_start = time.monotonic() + waypoint_hold_s
        last_gripper: float | None = None
        while True:
            now = time.monotonic()
            wall_elapsed = max(0.0, now - reverse_motion_start)
            reference_time = max(0.0, plan.duration_s - wall_elapsed * replay_speed)
            index = int(np.argmin(np.abs(plan.elapsed_s - reference_time)))
            command = float(plan.gripper_closedness[index])
            if last_gripper is None or abs(command - last_gripper) >= 0.05:
                controller.set_replay_gripper_closedness(command)
                last_gripper = command
            sample = controller.read_sample()
            _validate_robot_sample(sample, "return-to-start")
            if wall_elapsed >= plan.duration_s / replay_speed:
                break
            _sleep_until(now + 0.02, stop_requested)

        start_sample = controller.read_sample()
        _validate_robot_sample(start_sample, "return-to-start verification")
        start_q = np.asarray(start_sample.joint_positions_rad, dtype=np.float64)
        return_drift = float(np.max(np.abs(start_q - plan.recorded_joints[0])))
        if return_drift > max_return_drift_rad:
            raise ReplayError(
                "return-to-start verification failed: "
                f"drift={return_drift:.4f}rad > {max_return_drift_rad:.4f}rad"
            )
        _validate_transition_speed(
            start_q,
            plan.forward_joints[0],
            waypoint_hold_s,
            max_speed_rad_s,
            "forward Replay",
        )

        for camera in cameras:
            camera.wait_until_ready()
        try:
            for camera in cameras:
                camera.start_recording(session / f"{camera.name}.avi")
                started_cameras.append(camera)
        except BaseException:
            for camera in reversed(started_cameras):
                try:
                    camera.stop_recording()
                except Exception:
                    pass
            started_cameras.clear()
            raise

        controller.set_replay_gripper_closedness(float(plan.gripper_closedness[0]))
        forward_offsets = _phase_offsets(plan.elapsed_s, replay_speed, waypoint_hold_s)
        controller.queue_replay_waypoints(
            forward_offsets.tolist(),
            plan.forward_joints.tolist(),
            max_speed_rad_s,
        )
        replay_started_wall = time.time() + waypoint_hold_s
        forward_motion_start = time.monotonic() + waypoint_hold_s
        sample_interval = 1.0 / plan.policy_hz
        next_sample = time.monotonic()
        last_gripper = float(plan.gripper_closedness[0])
        while True:
            now = time.monotonic()
            wall_elapsed = max(0.0, now - forward_motion_start)
            reference_time = min(plan.duration_s, wall_elapsed * replay_speed)
            index = int(np.argmin(np.abs(plan.elapsed_s - reference_time)))
            command = float(plan.gripper_closedness[index])
            if abs(command - last_gripper) >= 0.05:
                controller.set_replay_gripper_closedness(command)
                last_gripper = command
            for camera in cameras:
                camera.check_health()
            if now >= next_sample:
                sample = controller.read_sample()
                _validate_robot_sample(sample, "forward Replay")
                replay_samples.append(sample)
                replay_reference_times.append(reference_time)
                next_sample = now + sample_interval
            if wall_elapsed >= plan.duration_s / replay_speed:
                break
            _sleep_until(min(next_sample, now + 0.02), stop_requested)
        replay_finished_wall = time.time()
        # Stop queued robot motion before any camera barrier, video flush, or
        # disk write.  DroidBackend.stop_replay() already performs bounded
        # retries and fails loudly if the NUC cannot acknowledge the stop.
        controller_started = False
        try:
            controller.stop_replay()
        except Exception as exc:
            print(
                "CRITICAL: Replay controller stop failed; use the hardware "
                f"emergency stop immediately: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            raise ReplayError(
                "Replay motion ended but the controller could not be stopped; "
                "use the hardware emergency stop"
            ) from exc
        _write_replay_state(
            state_path,
            replay_samples,
            replay_reference_times,
            replay_started_wall,
        )
        camera_errors: list[str] = []
        failed_to_stop: list[ReplayCamera] = []
        for camera in reversed(started_cameras):
            try:
                camera.stop_recording()
            except Exception as exc:
                failed_to_stop.append(camera)
                camera_errors.append(f"{camera.name}: {type(exc).__name__}: {exc}")
        started_cameras = failed_to_stop
        if camera_errors:
            raise ReplayError("Replay video finalization failed: " + "; ".join(camera_errors))
        for camera in cameras:
            frame_count = getattr(camera, "last_record_frame_count", None)
            if frame_count is not None and int(frame_count) <= 0:
                raise ReplayError(f"Replay camera {camera.name} wrote no frames")
            video_path = session / f"{camera.name}.avi"
            timestamp_path = session / f"{camera.name}_frame_ts.npz"
            if not video_path.is_file() or not timestamp_path.is_file():
                raise ReplayError(
                    f"Replay camera {camera.name} output is incomplete: "
                    f"{video_path.name}/{timestamp_path.name}"
                )
        return ReplayResult(
            state_path=state_path,
            samples=len(replay_samples),
            replay_started_wall_s=float(replay_started_wall),
            replay_finished_wall_s=float(replay_finished_wall),
            return_to_start_drift_rad=float(return_drift),
        )
    except BaseException as exc:
        primary_failure = exc
        raise
    finally:
        stop_failure: Exception | None = None
        if controller_started:
            controller_started = False
            try:
                controller.stop_replay()
            except Exception as exc:
                stop_failure = exc
                print(
                    "CRITICAL: Replay controller stop failed; use the hardware "
                    f"emergency stop immediately: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
        for camera in reversed(started_cameras):
            try:
                camera.stop_recording()
            except Exception:
                pass
        if replay_samples and not state_path.exists():
            try:
                _write_replay_state(
                    state_path,
                    replay_samples,
                    replay_reference_times,
                    replay_started_wall,
                )
            except Exception:
                pass
        if stop_failure is not None:
            original = (
                "unknown primary failure"
                if primary_failure is None
                else f"{type(primary_failure).__name__}: {primary_failure}"
            )
            raise ReplayError(
                "Replay failed and the controller could not be stopped; manual "
                f"emergency stop may be required. Original={original}; stop "
                f"failure={type(stop_failure).__name__}: {stop_failure}"
            ) from stop_failure
