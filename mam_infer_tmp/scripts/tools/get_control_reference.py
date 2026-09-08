#!/usr/bin/env python3
"""Record, validate, and export a Franka control-reference session.

The default ``droid`` backend matches this workspace's NUC gateway.  The
recommended workflow enables hand-guiding with ``--teach --confirm-teach``.
Use ``t``/``r``/``s``/``q`` in that order: enter Teach, start recording, stop
recording, then leave Teach.  Teach samples default to 100 Hz and are resampled
to ``--policy-hz`` (15 Hz by default) only after recording.

Before opening robot or camera resources, the program resolves the A--F signal
type, any required uniform point count, and the training q99 action statistics.
It exports ``master_7d.csv``, compact/control NPZ files, model-ready
``mas_reference.npz``, and ``metadata.json``.  Cameras do not run during the
raw reference-recording phase.  After the reference is complete, only the
exact interactive token ``REPLAY`` authorizes a low-speed replay and
video/state capture; there is no non-interactive bypass.

Example::

    ACTION_NORM=/path/to/action_norm.json python get_control_reference.py \
        --teach --confirm-teach --signal-type 3d_point --num-points 4

The D455 UVC nodes are exclusive: stop ``realsense_depth_zmq_pub.py`` and any
inference process before confirming Replay (see CAMERA_VIEWER_GUIDE.md).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import re
import select
import signal
import subprocess
import sys
import termios
import threading
import time
import tty
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

try:
    from control_reference_replay import (
        FR3_JOINT_LOWER_RAD,
        FR3_JOINT_UPPER_RAD,
        build_replay_plan,
        execute_replay,
        replay_confirmation,
        update_replay_metadata,
    )
    from reference_signal import (
        POINT_SIGNALS,
        ActionNormalization,
        ReferenceArtifacts,
        ReferenceSignalError,
        canonical_signal_type,
        generate_reference_artifacts,
        load_action_normalization,
    )
except ImportError:  # pragma: no cover - package-style import fallback
    from .control_reference_replay import (
        FR3_JOINT_LOWER_RAD,
        FR3_JOINT_UPPER_RAD,
        build_replay_plan,
        execute_replay,
        replay_confirmation,
        update_replay_metadata,
    )
    from .reference_signal import (
        POINT_SIGNALS,
        ActionNormalization,
        ReferenceArtifacts,
        ReferenceSignalError,
        canonical_signal_type,
        generate_reference_artifacts,
        load_action_normalization,
    )


DEFAULT_HOST = "101.6.90.111"
DEFAULT_DROID_PORT = 4242
DEFAULT_POLYMETIS_PORT = 50051
DEFAULT_GRIPPER_PORT = 50052
DEFAULT_MAX_GRIPPER_WIDTH_M = 0.085
DEFAULT_TRAINING_URDF = (
    Path(__file__).resolve().parents[2] / "assets" / "fr3_urdf" / "fr3_noee.urdf"
)
TRAINING_FINGER_OPEN_POSITION_M = 0.04
MAX_CONSECUTIVE_READ_ERRORS = 3
# Camera defaults match the training trajectories (pick_up_72320_front) and
# remote_collect.cameras in the original FACTR collection stack.
DEFAULT_RS_WIDTH = 640
DEFAULT_RS_HEIGHT = 480
DEFAULT_RS_FPS = 30
DEFAULT_ZED_DEVICE = "auto"
DEFAULT_ZED_SIDE = "left"
DEFAULT_ZED_WIDTH = 1344
DEFAULT_ZED_HEIGHT = 376
DEFAULT_ZED_FPS = 60
CAMERA_WARMUP_TIMEOUT_S = 8.0
REPLAY_STARTUP_SEED_SETTLE_S = 0.25
REPLAY_STARTUP_HOLD_SETTLE_S = 0.50
REPLAY_STARTUP_HOLD_OFFSET_S = 0.25


class RecorderError(RuntimeError):
    """A connection, state-validation, or recording error."""


@dataclass
class InteractiveControlState:
    """Independent one-shot recording and repeatable Teach controls."""

    teach_available: bool
    recording_active: bool = False
    recording_completed: bool = False
    dragging_active: bool = False

    def start_recording(self) -> str | None:
        if self.recording_active or self.recording_completed:
            return None
        self.recording_active = True
        return "start_recording"

    def stop_recording(self) -> str | None:
        if not self.recording_active:
            return None
        self.recording_active = False
        self.recording_completed = True
        return "stop_recording"

    def feed(self, key: str) -> str | None:
        key = key.lower()
        if key == "r":
            return self.start_recording()
        if key == "s":
            return self.stop_recording()
        if key == "t":
            if not self.teach_available:
                return "teach_unavailable"
            if self.dragging_active:
                return None
            self.dragging_active = True
            return "start_dragging"
        if key == "q":
            if not self.dragging_active:
                return None
            self.dragging_active = False
            return "stop_dragging"
        return None


class TerminalKeyController:
    """Read single keys from a TTY and restore its settings on every exit path."""

    def __init__(self, teach_available: bool, requested: bool, stream: Any = None) -> None:
        self.state = InteractiveControlState(teach_available=teach_available)
        self.requested = requested
        self.stream = sys.stdin if stream is None else stream
        self._fd: int | None = None
        self._previous_settings: list[Any] | None = None

    @property
    def active(self) -> bool:
        return self.requested

    def __enter__(self) -> "TerminalKeyController":
        if not self.requested:
            return self
        try:
            is_tty = bool(self.stream.isatty())
            fd = int(self.stream.fileno())
        except (AttributeError, OSError, TypeError, ValueError) as exc:
            raise RecorderError(
                "keyboard control requires an interactive TTY; "
                "run this command in a terminal or pass --no-key-control"
            ) from exc
        if not is_tty:
            raise RecorderError(
                "keyboard control requires an interactive TTY; "
                "run this command in a terminal or pass --no-key-control"
            )
        self._fd = fd
        self._previous_settings = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        if self._fd is not None and self._previous_settings is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._previous_settings)

    def _read_key(self, timeout_s: float = 0.0) -> str | None:
        if not self.requested or self._fd is None:
            return None
        readable, _, _ = select.select([self._fd], [], [], timeout_s)
        if not readable:
            return None
        data = os.read(self._fd, 1)
        return data.decode("utf-8", errors="ignore").lower() if data else None

    def announce_controls(self) -> None:
        if not self.requested:
            return
        if self.state.teach_available:
            print(
                "INTERACTIVE ARMED: 't' start dragging, 'q' stop dragging, "
                "'r' start recording, 's' stop recording."
            )
        else:
            print("RECORDER ARMED: press 'r' to start recording; press 's' to stop.")
            print("Teach keys require --teach --confirm-teach.")
        print("Press Ctrl-C to exit.", flush=True)

    def poll_events(self, timeout_s: float = 0.0) -> list[str]:
        if not self.requested:
            return []
        events: list[str] = []
        key = self._read_key(timeout_s=timeout_s)
        while True:
            if key is None:
                return events
            event = self.state.feed(key)
            if event is not None:
                events.append(event)
            key = self._read_key()


@dataclass(frozen=True)
class RobotSample:
    """One normalized sample from either supported backend."""

    host_time_s: float
    robot_time_s: float | None
    eef_xyz_m: tuple[float, float, float]
    eef_rpy_rad: tuple[float, float, float]
    gripper_closedness: float
    gripper_width_m: float
    joint_positions_rad: tuple[float, ...]
    joint_velocities_rad_s: tuple[float, ...]


@dataclass(frozen=True)
class TrainingCompatibleSample:
    """Training encodings derived from the exact joint state in a sample.

    ``action_*`` has the raw dataset's numeric representation, but remains the
    current measured pose.  It is not automatically a leader/future action
    target; metadata records that distinction explicitly.
    """

    tcp_xyz_m: tuple[float, float, float]
    tcp_quaternion_wxyz: tuple[float, float, float, float]
    action_euler_xyz_rad: tuple[float, float, float]
    action_gripper: float
    finger_joint_position_m: float


@dataclass(frozen=True)
class _UrdfJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    axis: np.ndarray


class RobotBackend(Protocol):
    name: str
    eef_frame: str
    gripper_width_source: str

    def read_sample(self) -> RobotSample:
        """Return the latest state, raising on missing or malformed data."""

    def enable_teach(self) -> None:
        """Prepare the existing controller for hand-guiding."""

    def teach_tick(self, sample: RobotSample) -> None:
        """Update the compliance target from the newest measurement."""

    def disable_teach(self, sample: RobotSample | None = None) -> None:
        """Hold the final measured pose and stop recorder-side Teach following."""

    def close(self) -> None:
        """Close client-side resources without changing robot state."""


def _finite_vector(value: Any, length: int, label: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size < length:
        raise RecorderError(f"{label} must contain at least {length} values, got {array.size}")
    array = array[:length]
    if not np.all(np.isfinite(array)):
        raise RecorderError(f"{label} contains non-finite values: {array!r}")
    return array


def _optional_robot_timestamp(timestamp: Any) -> float | None:
    if timestamp is None:
        return None
    if isinstance(timestamp, dict):
        seconds = timestamp.get("robot_timestamp_seconds", timestamp.get("seconds"))
        nanos = timestamp.get("robot_timestamp_nanos", timestamp.get("nanos", 0))
    else:
        seconds = getattr(timestamp, "seconds", None)
        nanos = getattr(timestamp, "nanos", 0)
    if seconds is None:
        return None
    result = float(seconds) + float(nanos) * 1e-9
    return result if math.isfinite(result) else None


def _rotation_matrix_from_rpy(rpy: Sequence[float]) -> np.ndarray:
    """Return the URDF fixed-axis RPY rotation ``Rz(yaw) Ry(pitch) Rx(roll)``."""
    roll, pitch, yaw = (float(value) for value in rpy)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.asarray(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _rotation_matrix_from_axis_angle(axis: Sequence[float], angle: float) -> np.ndarray:
    axis_array = _finite_vector(axis, 3, "URDF joint axis")
    norm = float(np.linalg.norm(axis_array))
    if norm < 1e-12:
        raise RecorderError("URDF movable joint has a zero-length axis")
    x, y, z = axis_array / norm
    cosine = math.cos(float(angle))
    sine = math.sin(float(angle))
    one_minus_cosine = 1.0 - cosine
    return np.asarray(
        [
            [
                cosine + x * x * one_minus_cosine,
                x * y * one_minus_cosine - z * sine,
                x * z * one_minus_cosine + y * sine,
            ],
            [
                y * x * one_minus_cosine + z * sine,
                cosine + y * y * one_minus_cosine,
                y * z * one_minus_cosine - x * sine,
            ],
            [
                z * x * one_minus_cosine - y * sine,
                z * y * one_minus_cosine + x * sine,
                cosine + z * z * one_minus_cosine,
            ],
        ],
        dtype=np.float64,
    )


class FR3TrainingProjector:
    """Compute the training FR3 link8 pose without requiring PyBullet.

    The chain is read from the same ``fr3_noee.urdf`` used by the DPR data
    preparation and inference code.  Only kinematic joint origins and axes are
    consumed; inertial, visual, collision, and limit differences are irrelevant
    to forward kinematics.
    """

    base_link = "fr3_link0"
    end_link = "fr3_link8"
    joint_names = tuple(f"fr3_joint{index}" for index in range(1, 8))

    def __init__(self, urdf_path: Path | str) -> None:
        self.urdf_path = Path(urdf_path).expanduser().resolve()
        if not self.urdf_path.is_file():
            raise RecorderError(
                f"training URDF does not exist: {self.urdf_path}; "
                "pass --training-urdf or --no-training-fields"
            )
        try:
            from scipy.spatial.transform import Rotation
        except ImportError as exc:
            raise RecorderError(
                "scipy is required for training-compatible quaternion/Euler fields"
            ) from exc
        self._rotation_type = Rotation
        try:
            root = ET.parse(self.urdf_path).getroot()
        except (ET.ParseError, OSError) as exc:
            raise RecorderError(f"failed to parse training URDF {self.urdf_path}: {exc}") from exc

        joints_by_child: dict[str, _UrdfJoint] = {}
        for element in root.findall("joint"):
            parent_element = element.find("parent")
            child_element = element.find("child")
            if parent_element is None or child_element is None:
                continue
            parent = parent_element.get("link")
            child = child_element.get("link")
            if not parent or not child:
                continue
            origin_element = element.find("origin")
            xyz_text = "0 0 0" if origin_element is None else origin_element.get("xyz", "0 0 0")
            rpy_text = "0 0 0" if origin_element is None else origin_element.get("rpy", "0 0 0")
            axis_element = element.find("axis")
            axis_text = "0 0 1" if axis_element is None else axis_element.get("xyz", "0 0 1")
            joint = _UrdfJoint(
                name=element.get("name", ""),
                joint_type=element.get("type", "fixed"),
                parent=parent,
                child=child,
                origin_xyz=_finite_vector(xyz_text.split(), 3, f"{child} origin xyz"),
                origin_rpy=_finite_vector(rpy_text.split(), 3, f"{child} origin rpy"),
                axis=_finite_vector(axis_text.split(), 3, f"{child} axis"),
            )
            if child in joints_by_child:
                raise RecorderError(f"training URDF has multiple parent joints for {child}")
            joints_by_child[child] = joint

        reverse_chain: list[_UrdfJoint] = []
        current_link = self.end_link
        visited: set[str] = set()
        while current_link != self.base_link:
            if current_link in visited:
                raise RecorderError(f"cycle detected in training URDF at {current_link}")
            visited.add(current_link)
            joint = joints_by_child.get(current_link)
            if joint is None:
                raise RecorderError(
                    f"training URDF has no chain from {self.base_link} to {self.end_link}"
                )
            reverse_chain.append(joint)
            current_link = joint.parent
        self._chain = tuple(reversed(reverse_chain))

        movable_names = tuple(
            joint.name
            for joint in self._chain
            if joint.joint_type in ("revolute", "continuous")
        )
        if movable_names != self.joint_names:
            raise RecorderError(
                "unexpected training URDF movable chain: "
                f"{movable_names!r}, expected {self.joint_names!r}"
            )
        unsupported = [
            joint.name
            for joint in self._chain
            if joint.joint_type not in ("fixed", "revolute", "continuous")
        ]
        if unsupported:
            raise RecorderError(f"unsupported training URDF joint types in {unsupported}")

    def forward_kinematics(
        self, joint_positions_rad: Sequence[float]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return link8 position, scalar-first quaternion, and intrinsic XYZ Euler."""
        joints = _finite_vector(joint_positions_rad, 7, "training FK joint positions")
        joint_values = dict(zip(self.joint_names, joints))
        transform = np.eye(4, dtype=np.float64)
        for joint in self._chain:
            origin = np.eye(4, dtype=np.float64)
            origin[:3, :3] = _rotation_matrix_from_rpy(joint.origin_rpy)
            origin[:3, 3] = joint.origin_xyz
            transform = transform @ origin
            if joint.joint_type in ("revolute", "continuous"):
                motion = np.eye(4, dtype=np.float64)
                motion[:3, :3] = _rotation_matrix_from_axis_angle(
                    joint.axis, joint_values[joint.name]
                )
                transform = transform @ motion

        rotation = self._rotation_type.from_matrix(transform[:3, :3])
        quaternion_xyzw = rotation.as_quat()
        quaternion_wxyz = quaternion_xyzw[[3, 0, 1, 2]]
        # Match the continuous branch used by the current front-desk DPR
        # inference path before checkpoint state normalization.
        if quaternion_wxyz[1] < 0.0:
            quaternion_wxyz = -quaternion_wxyz
        euler_xyz = rotation.as_euler("XYZ")
        return transform[:3, 3].copy(), quaternion_wxyz, euler_xyz

    def project(self, sample: RobotSample) -> TrainingCompatibleSample:
        position, quaternion_wxyz, euler_xyz = self.forward_kinematics(
            sample.joint_positions_rad
        )
        gripper_closedness = float(np.clip(sample.gripper_closedness, 0.0, 1.0))
        return TrainingCompatibleSample(
            tcp_xyz_m=tuple(float(value) for value in position),
            tcp_quaternion_wxyz=tuple(float(value) for value in quaternion_wxyz),
            action_euler_xyz_rad=tuple(float(value) for value in euler_xyz),
            action_gripper=1.0 - 2.0 * gripper_closedness,
            finger_joint_position_m=(1.0 - gripper_closedness)
            * TRAINING_FINGER_OPEN_POSITION_M,
        )


def _patch_zerorpc_msgpack() -> None:
    """Allow integer-keyed status maps used by the customized NUC server."""
    import msgpack
    import zerorpc.events

    @staticmethod
    def patched_unpack(blob):
        unpacker = msgpack.Unpacker(raw=False, strict_map_key=False)
        unpacker.feed(blob)
        message = unpacker.unpack()
        try:
            header, name, arguments = message
        except Exception as exc:
            raise RecorderError(f"invalid zerorpc message: {message!r}") from exc
        if not isinstance(header, dict):
            header = {}
        return zerorpc.events.Event(name, arguments, None, header)

    zerorpc.events.Event.unpack = patched_unpack


class DroidBackend:
    """Client for the customized DROID/ZeroRPC gateway on the NUC."""

    name = "droid"
    eef_frame = "DROID get_ee_pose/cartesian_position configured EEF frame"

    def __init__(
        self,
        host: str,
        port: int,
        timeout_s: float,
        max_gripper_width_m: float,
        client: Any | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.max_gripper_width_m = max_gripper_width_m
        self.gripper_width_source = (
            f"estimated from normalized DROID closedness and "
            f"max_width={max_gripper_width_m:.6f} m"
        )
        self._teach_enabled = False
        if client is None:
            try:
                import zerorpc
            except ImportError as exc:
                raise RecorderError(
                    "zerorpc is required for --backend droid; activate the robot client environment"
                ) from exc
            _patch_zerorpc_msgpack()
            client = zerorpc.Client(heartbeat=20, timeout=float(timeout_s))
            client.connect(f"tcp://{host}:{port}")
        self._client = client

    def _read_combined_state(self) -> RobotSample:
        reply = self._client.get_robot_state()
        timestamp = None
        if isinstance(reply, (list, tuple)) and len(reply) == 2:
            state, timestamp = reply
        else:
            state = reply
        if not isinstance(state, dict):
            raise RecorderError(f"DROID get_robot_state returned {type(state).__name__}, not a dict")

        pose = _finite_vector(state.get("cartesian_position"), 6, "cartesian_position")
        joints = _finite_vector(state.get("joint_positions"), 7, "joint_positions")
        velocities_raw = state.get("joint_velocities")
        velocities = (
            _finite_vector(velocities_raw, 7, "joint_velocities")
            if velocities_raw is not None
            else np.full(7, np.nan)
        )
        gripper = float(state["gripper_position"])
        if not math.isfinite(gripper):
            raise RecorderError(f"invalid gripper_position: {gripper!r}")
        if gripper < -0.02 or gripper > 1.02:
            raise RecorderError(
                f"DROID gripper_position should be normalized closedness 0..1, got {gripper}"
            )
        gripper = float(np.clip(gripper, 0.0, 1.0))
        return self._make_sample(pose, joints, velocities, gripper, timestamp)

    def _read_separate_state(self) -> RobotSample:
        pose = _finite_vector(self._client.get_ee_pose(), 6, "get_ee_pose")
        joints = _finite_vector(self._client.get_joint_positions(), 7, "get_joint_positions")
        try:
            velocities = _finite_vector(
                self._client.get_joint_velocities(), 7, "get_joint_velocities"
            )
        except Exception:
            velocities = np.full(7, np.nan)
        gripper = float(self._client.get_gripper_position())
        if not math.isfinite(gripper) or gripper < -0.02 or gripper > 1.02:
            raise RecorderError(f"invalid normalized gripper position: {gripper!r}")
        return self._make_sample(
            pose,
            joints,
            velocities,
            float(np.clip(gripper, 0.0, 1.0)),
            None,
        )

    def _make_sample(
        self,
        pose: np.ndarray,
        joints: np.ndarray,
        velocities: np.ndarray,
        gripper_closedness: float,
        robot_timestamp: Any,
    ) -> RobotSample:
        return RobotSample(
            host_time_s=time.time(),
            robot_time_s=_optional_robot_timestamp(robot_timestamp),
            eef_xyz_m=tuple(float(value) for value in pose[:3]),
            eef_rpy_rad=tuple(float(value) for value in pose[3:6]),
            gripper_closedness=gripper_closedness,
            gripper_width_m=(1.0 - gripper_closedness) * self.max_gripper_width_m,
            joint_positions_rad=tuple(float(value) for value in joints),
            joint_velocities_rad_s=tuple(float(value) for value in velocities),
        )

    def read_sample(self) -> RobotSample:
        try:
            return self._read_combined_state()
        except Exception as combined_error:
            try:
                return self._read_separate_state()
            except Exception as separate_error:
                raise RecorderError(
                    "failed to read DROID state with both get_robot_state and separate getters: "
                    f"combined={combined_error}; separate={separate_error}"
                ) from separate_error

    def enable_teach(self) -> None:
        status = self._client.get_controller_status()
        if not isinstance(status, dict) or status.get("status") != "ready":
            raise RecorderError(
                "DROID controller must already be ready; this recorder will not launch/kill it. "
                f"Current status: {status!r}"
            )
        preflight = self._client.preflight_check()
        if preflight is False:
            raise RecorderError("DROID preflight_check returned false")
        initial = self.read_sample()
        self._client.update_joints(list(initial.joint_positions_rad), False, False)
        self._teach_enabled = True

    def _stop_trajectory_controller_verified(self, attempts: int = 3) -> None:
        errors: list[str] = []
        for attempt in range(attempts):
            try:
                self._client.stop_trajectory_controller()
                return
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                if attempt + 1 < attempts:
                    time.sleep(0.05)
        raise RecorderError(
            f"NUC stop_trajectory_controller failed {attempts} times: "
            + "; ".join(errors)
        )

    @staticmethod
    def _validated_replay_joints(sample: RobotSample, phase: str) -> np.ndarray:
        joints = np.asarray(sample.joint_positions_rad, dtype=np.float64).reshape(-1)
        if (
            joints.shape != (7,)
            or not np.all(np.isfinite(joints))
            or np.any(joints < FR3_JOINT_LOWER_RAD)
            or np.any(joints > FR3_JOINT_UPPER_RAD)
        ):
            raise RecorderError(
                f"invalid or out-of-limit measured FR3 joints during {phase}: "
                f"{joints.tolist()}"
            )
        return joints

    def teach_tick(self, sample: RobotSample) -> None:
        if not self._teach_enabled:
            raise RecorderError("teach_tick called before enable_teach")
        self._client.update_joints(list(sample.joint_positions_rad), False, False)

    def disable_teach(self, sample: RobotSample | None = None) -> None:
        if not self._teach_enabled:
            return
        final_sample = self.read_sample() if sample is None else sample
        self._client.update_joints(list(final_sample.joint_positions_rad), False, False)
        self._teach_enabled = False

    def prepare_replay(
        self, controller_hz: float, max_startup_drift_rad: float
    ) -> np.ndarray:
        """Seed a fresh NUC trajectory controller at the measured pose."""

        if self._teach_enabled:
            raise RecorderError("cannot start Replay while Teach following is active")
        if not math.isfinite(controller_hz) or controller_hz <= 0.0:
            raise RecorderError("Replay controller frequency must be positive")
        if not math.isfinite(max_startup_drift_rad) or max_startup_drift_rad <= 0.0:
            raise RecorderError("Replay startup drift limit must be positive")
        status = self._client.get_controller_status()
        if not isinstance(status, dict) or status.get("status") != "ready":
            raise RecorderError(f"DROID controller is not ready for Replay: {status!r}")
        if self._client.preflight_check() is False:
            raise RecorderError("DROID preflight_check returned false before Replay")
        try:
            # The NUC stop RPC is treated as an idempotent safety barrier.  If
            # it cannot acknowledge the stop, do not seed or start a new
            # controller on top of an unknown queued trajectory.
            self._stop_trajectory_controller_verified()
        except Exception as exc:
            raise RecorderError(
                "cannot verify that the previous trajectory controller stopped; "
                "Replay is forbidden until the NUC stop RPC succeeds"
            ) from exc
        seed_sample = self.read_sample()
        seed = self._validated_replay_joints(seed_sample, "Replay seed")
        self._client.update_joints(seed.tolist(), False, False)
        time.sleep(REPLAY_STARTUP_SEED_SETTLE_S)
        after_seed = self._validated_replay_joints(
            self.read_sample(), "Replay seed verification"
        )
        seed_drift = float(np.max(np.abs(after_seed - seed)))
        if seed_drift > max_startup_drift_rad:
            raise RecorderError(
                "robot moved while seeding Replay: "
                f"{seed_drift:.4f}rad > {max_startup_drift_rad:.4f}rad"
            )
        try:
            self._client.start_trajectory_controller(float(controller_hz))
            self._client.add_waypoints(
                [REPLAY_STARTUP_HOLD_OFFSET_S],
                [seed.tolist()],
                0.5,
            )
            time.sleep(REPLAY_STARTUP_HOLD_SETTLE_S)
            after_start = self._validated_replay_joints(
                self.read_sample(), "Replay controller startup verification"
            )
            startup_drift = float(np.max(np.abs(after_start - seed)))
            if startup_drift > max_startup_drift_rad:
                raise RecorderError(
                    "fresh Replay controller moved away from its seed: "
                    f"{startup_drift:.4f}rad > {max_startup_drift_rad:.4f}rad"
                )
            return after_start
        except Exception as startup_error:
            try:
                self._stop_trajectory_controller_verified()
            except Exception as stop_error:
                raise RecorderError(
                    "Replay controller startup failed and cleanup could not stop "
                    "the controller; use the hardware emergency stop and inspect "
                    f"the NUC. startup={type(startup_error).__name__}: "
                    f"{startup_error}; stop={type(stop_error).__name__}: {stop_error}"
                ) from stop_error
            raise

    def queue_replay_waypoints(
        self,
        time_offsets_s: Sequence[float],
        joint_positions_rad: Sequence[Sequence[float]],
        max_speed_rad_s: float,
    ) -> None:
        offsets = np.asarray(time_offsets_s, dtype=np.float64).reshape(-1)
        joints = np.asarray(joint_positions_rad, dtype=np.float64)
        if (
            offsets.size == 0
            or joints.shape != (offsets.size, 7)
            or not np.all(np.isfinite(offsets))
            or not np.all(np.isfinite(joints))
            or np.any(joints < FR3_JOINT_LOWER_RAD)
            or np.any(joints > FR3_JOINT_UPPER_RAD)
            or offsets[0] <= 0.0
            or np.any(np.diff(offsets) <= 0.0)
        ):
            raise RecorderError("invalid Replay waypoint batch")
        if not math.isfinite(max_speed_rad_s) or max_speed_rad_s <= 0.0:
            raise RecorderError("Replay max speed must be positive")
        self._client.add_waypoints(
            offsets.tolist(), joints.tolist(), float(max_speed_rad_s)
        )

    def set_replay_gripper_closedness(self, value: float) -> None:
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise RecorderError(f"invalid Replay gripper closedness: {value!r}")
        self._client.update_gripper(float(value), False, False)

    def stop_replay(self) -> None:
        try:
            self._stop_trajectory_controller_verified()
        except Exception as exc:
            raise RecorderError(f"failed to stop Replay trajectory controller: {exc}") from exc

    def close(self) -> None:
        # Deliberately do not kill/terminate the NUC controller.  On exit the
        # latest measured position remains the impedance target, so the arm
        # holds its final hand-guided pose instead of unexpectedly going limp.
        try:
            self._client.close()
        except Exception:
            pass


class PolymetisBackend:
    """Direct, read-only Polymetis RobotInterface + GripperInterface client."""

    name = "polymetis"
    eef_frame = "Polymetis metadata.ee_link_name"
    gripper_width_source = "measured GripperInterface.get_state().width"

    def __init__(
        self,
        host: str,
        robot_port: int,
        gripper_port: int,
        enforce_version: bool = True,
        robot: Any | None = None,
        gripper: Any | None = None,
    ) -> None:
        if robot is None or gripper is None:
            try:
                from polymetis import GripperInterface, RobotInterface
            except ImportError as exc:
                raise RecorderError(
                    "polymetis is not installed in this Python environment; activate the "
                    "matching polymetis-local environment or use --backend droid"
                ) from exc
            robot = RobotInterface(
                ip_address=host,
                port=robot_port,
                enforce_version=enforce_version,
            )
            gripper = GripperInterface(ip_address=host, port=gripper_port)
        self._robot = robot
        self._gripper = gripper
        max_width = getattr(getattr(gripper, "metadata", None), "max_width", math.nan)
        self._max_gripper_width_m = float(max_width)
        ee_link_name = getattr(getattr(robot, "metadata", None), "ee_link_name", None)
        if ee_link_name:
            self.eef_frame = f"Polymetis metadata.ee_link_name={ee_link_name}"

    @staticmethod
    def _quaternion_to_rpy(quaternion_xyzw: Sequence[float]) -> np.ndarray:
        try:
            from scipy.spatial.transform import Rotation
        except ImportError as exc:
            raise RecorderError("scipy is required to convert Polymetis quaternion to RPY") from exc
        quaternion = _finite_vector(quaternion_xyzw, 4, "EEF quaternion XYZW")
        return Rotation.from_quat(quaternion).as_euler("xyz")

    def read_sample(self) -> RobotSample:
        state = self._robot.get_robot_state()
        joints = _finite_vector(state.joint_positions, 7, "joint_positions")
        velocities = _finite_vector(state.joint_velocities, 7, "joint_velocities")

        # Compute EEF from this exact joint-state sample instead of issuing a
        # second state RPC through RobotInterface.get_ee_pose().
        try:
            import torch

            position, quaternion = self._robot.robot_model.forward_kinematics(
                torch.as_tensor(joints, dtype=torch.float32)
            )
            position = _finite_vector(position.detach().cpu().numpy(), 3, "EEF position")
            quaternion = _finite_vector(
                quaternion.detach().cpu().numpy(), 4, "EEF quaternion XYZW"
            )
        except Exception as exc:
            raise RecorderError(f"failed to compute Polymetis EEF FK: {exc}") from exc
        rpy = self._quaternion_to_rpy(quaternion)

        gripper_state = self._gripper.get_state()
        width = float(gripper_state.width)
        if not math.isfinite(width) or width < -1e-4:
            raise RecorderError(f"invalid Polymetis gripper width: {width!r}")
        max_width = self._max_gripper_width_m
        if not math.isfinite(max_width) or max_width <= 0:
            raise RecorderError("Polymetis gripper metadata.max_width is unavailable or invalid")
        closedness = float(np.clip(1.0 - width / max_width, 0.0, 1.0))
        robot_timestamp = getattr(state, "timestamp", None)
        return RobotSample(
            host_time_s=time.time(),
            robot_time_s=_optional_robot_timestamp(robot_timestamp),
            eef_xyz_m=tuple(float(value) for value in position),
            eef_rpy_rad=tuple(float(value) for value in rpy),
            gripper_closedness=closedness,
            gripper_width_m=width,
            joint_positions_rad=tuple(float(value) for value in joints),
            joint_velocities_rad_s=tuple(float(value) for value in velocities),
        )

    def enable_teach(self) -> None:
        raise RecorderError(
            "direct Polymetis teach mode is intentionally disabled: low-stiffness gains "
            "must be validated on this specific FR3. Use the tested DROID gateway backend."
        )

    def teach_tick(self, sample: RobotSample) -> None:
        del sample
        raise RecorderError("direct Polymetis teach mode is disabled")

    def disable_teach(self, sample: RobotSample | None = None) -> None:
        del sample
        raise RecorderError("direct Polymetis teach mode is disabled")

    def close(self) -> None:
        for interface in (self._robot, self._gripper):
            channel = getattr(interface, "channel", None)
            if channel is not None:
                try:
                    channel.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------


def find_zed_device() -> str:
    """Return the first V4L2 node that v4l2-ctl reports for a ZED camera."""
    try:
        result = subprocess.run(
            ["v4l2-ctl", "--list-devices"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        raise RecorderError(
            "cannot auto-detect the ZED device; install v4l-utils or pass "
            "--zed-device /dev/videoN"
        ) from exc
    in_zed_group = False
    for line in result.stdout.splitlines():
        if line and not line[0].isspace():
            in_zed_group = "zed" in line.lower()
            continue
        if in_zed_group:
            match = re.search(r"(/dev/video\d+)", line)
            if match:
                return match.group(1)
    raise RecorderError(
        "no ZED device was found by v4l2-ctl; check the USB3 connection"
    )


class ThreadedVideoCamera:
    """Threaded latest-frame camera with bounded asynchronous XVID encoding.

    Capture and video encoding run on daemon threads so a slow ``VideoWriter``
    never blocks device reads.  Recorded frame timestamps use this computer's
    Unix wall clock, i.e. the same clock as the csv ``host_time_s`` column.
    Ported from the proven ``remote_collect.cameras.LocalCamera`` used to
    record the training trajectories.
    """

    _QUEUE_MAXSIZE = 120
    _STOP = object()

    def __init__(self, name: str, frame_size: tuple[int, int], native_fps: float) -> None:
        import cv2

        self.name = name
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        self.native_fps = float(native_fps)
        self.source_description = "generic"
        self.last_record_frame_count = 0
        self._cv2 = cv2

        self._latest_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_ts: float | None = None
        self._latest_monotonic: float | None = None
        self._capture_error: BaseException | None = None

        self._record_lock = threading.Lock()
        self._recording = False
        self._record_generation = 0
        self._writer: Any | None = None
        self._record_path: Path | None = None
        self._record_fps = float(native_fps)
        self._frame_timestamps: list[float] = []
        self._encode_last_ts: float | None = None
        self._encode_last_frame: np.ndarray | None = None
        self._encode_error: BaseException | None = None

        self._encode_queue: queue.Queue[Any] = queue.Queue(self._QUEUE_MAXSIZE)
        self._running = True
        self._capture_thread: threading.Thread | None = None
        self._encode_thread = threading.Thread(
            target=self._encode_loop,
            name=f"{name}-encode",
            daemon=True,
        )
        self._encode_thread.start()

    def _start_capture_thread(self) -> None:
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name=f"{self.name}-capture",
            daemon=True,
        )
        self._capture_thread.start()

    def _grab(self) -> tuple[np.ndarray, float] | None:
        """Return ``(frame, unix_timestamp)``, or ``None`` to retry."""
        raise NotImplementedError

    def _interrupt_capture(self) -> None:
        """Let a subclass unblock a pending device read during shutdown."""

    def _capture_loop(self) -> None:
        try:
            while self._running:
                item = self._grab()
                if item is None:
                    time.sleep(0.005)
                    continue
                frame, timestamp = item
                with self._latest_lock:
                    self._latest_frame = frame
                    self._latest_ts = timestamp
                    self._latest_monotonic = time.monotonic()
                with self._record_lock:
                    recording = self._recording
                    generation = self._record_generation
                if recording:
                    try:
                        self._encode_queue.put_nowait(
                            ("frame", generation, frame, timestamp)
                        )
                    except queue.Full:
                        # Timestamp gap filling in the encoder preserves playback
                        # duration if an occasional frame must be dropped.
                        pass
        except BaseException as exc:  # surfaced through check_health()
            if self._running:
                self._capture_error = exc

    def _encode_loop(self) -> None:
        while True:
            item = self._encode_queue.get()
            try:
                if item is self._STOP:
                    return
                kind = item[0]
                if kind == "barrier":
                    item[2].set()
                    continue
                _, generation, frame, timestamp = item
                with self._record_lock:
                    if self._writer is None or generation != self._record_generation:
                        continue
                    self._write_frame_locked(frame, timestamp)
            except BaseException as exc:
                self._encode_error = exc
            finally:
                self._encode_queue.task_done()

    def _write_frame_locked(self, frame: np.ndarray, timestamp: float) -> None:
        assert self._writer is not None
        previous_ts = self._encode_last_ts
        previous_frame = self._encode_last_frame
        if previous_ts is not None and timestamp <= previous_ts:
            timestamp = float(np.nextafter(previous_ts, np.inf))
        if previous_ts is not None and previous_frame is not None:
            nominal_dt = 1.0 / self._record_fps
            duplicates = int(round((timestamp - previous_ts) / nominal_dt)) - 1
            duplicates = max(0, min(duplicates, 12))
            if duplicates:
                step = (timestamp - previous_ts) / (duplicates + 1)
                for index in range(1, duplicates + 1):
                    self._writer.write(previous_frame)
                    self._frame_timestamps.append(previous_ts + index * step)
        self._writer.write(frame)
        self._frame_timestamps.append(timestamp)
        self._encode_last_ts = timestamp
        self._encode_last_frame = frame

    def get_latest(self) -> tuple[np.ndarray | None, float | None]:
        with self._latest_lock:
            return self._latest_frame, self._latest_ts

    def wait_until_ready(self, timeout_s: float = CAMERA_WARMUP_TIMEOUT_S) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self.check_health()
            frame, _ = self.get_latest()
            if frame is not None:
                return
            time.sleep(0.05)
        raise RecorderError(f"{self.name} produced no frames within {timeout_s:.1f}s")

    def check_health(self) -> None:
        if self._capture_error is not None:
            raise RecorderError(f"{self.name} capture thread failed") from self._capture_error
        if self._encode_error is not None:
            raise RecorderError(f"{self.name} encode thread failed") from self._encode_error
        with self._record_lock:
            recording = self._recording
        with self._latest_lock:
            latest_monotonic = self._latest_monotonic
        if recording and (
            latest_monotonic is None
            or time.monotonic() - latest_monotonic > 2.0
        ):
            raise RecorderError(f"{self.name} received no new frame for over 2s while recording")

    def start_recording(self, path: str | Path) -> None:
        self.check_health()
        record_path = Path(path)
        record_path.parent.mkdir(parents=True, exist_ok=True)
        latest_frame, _ = self.get_latest()
        if latest_frame is None:
            raise RecorderError(f"{self.name} has no frame yet; cannot start recording")
        latest_size = (int(latest_frame.shape[1]), int(latest_frame.shape[0]))
        if latest_size != self.frame_size:
            self.frame_size = latest_size
        fourcc = self._cv2.VideoWriter_fourcc(*"XVID")
        writer = self._cv2.VideoWriter(
            str(record_path), fourcc, self.native_fps, self.frame_size
        )
        if not writer.isOpened():
            writer.release()
            raise RecorderError(f"{self.name} could not create video file: {record_path}")
        with self._record_lock:
            if self._recording or self._writer is not None:
                writer.release()
                raise RecorderError(f"{self.name} is already recording")
            self._record_generation += 1
            self._record_path = record_path
            self._record_fps = self.native_fps
            self._frame_timestamps = []
            self._encode_last_ts = None
            self._encode_last_frame = None
            self._writer = writer
            self._recording = True

    def stop_recording(self) -> Path | None:
        with self._record_lock:
            if self._writer is None:
                self._recording = False
                return None
            self._recording = False
            generation = self._record_generation

        # Once recording=False the capture thread cannot enqueue more frames.
        # A FIFO barrier therefore means all frames belonging to this clip have
        # reached the encoder before the writer is released.
        barrier = threading.Event()
        self._encode_queue.put(("barrier", generation, barrier), timeout=5.0)
        if not barrier.wait(timeout=10.0):
            raise RecorderError(f"{self.name} encode queue did not drain in time")

        with self._record_lock:
            writer = self._writer
            record_path = self._record_path
            timestamps = np.asarray(self._frame_timestamps, dtype=np.float64)
            self._writer = None
            self._record_path = None
            self._frame_timestamps = []
            self._encode_last_ts = None
            self._encode_last_frame = None
        if writer is not None:
            writer.release()
        self.last_record_frame_count = int(timestamps.size)
        if record_path is not None:
            ts_path = record_path.with_name(f"{record_path.stem}_frame_ts.npz")
            np.savez_compressed(ts_path, timestamps=timestamps)
        if timestamps.size == 0:
            raise RecorderError(f"{self.name} wrote no frames this recording")
        if timestamps.size > 1 and np.any(np.diff(timestamps) <= 0.0):
            raise RecorderError(f"{self.name} frame timestamps are not strictly increasing")
        self.check_health()
        return record_path

    def close(self) -> None:
        stop_error: BaseException | None = None
        try:
            self.stop_recording()
        except BaseException as exc:
            stop_error = exc
        self._running = False
        self._interrupt_capture()
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=3.0)
        try:
            self._encode_queue.put(self._STOP, timeout=3.0)
            self._encode_thread.join(timeout=5.0)
        finally:
            if stop_error is not None:
                raise stop_error


class ZedWristCamera(ThreadedVideoCamera):
    """ZED-M monocular (left/right half of the side-by-side UVC frame)."""

    def __init__(
        self,
        device: str = DEFAULT_ZED_DEVICE,
        width: int = DEFAULT_ZED_WIDTH,
        height: int = DEFAULT_ZED_HEIGHT,
        fps: int = DEFAULT_ZED_FPS,
        side: str = DEFAULT_ZED_SIDE,
    ) -> None:
        import cv2

        if side not in ("left", "right"):
            raise RecorderError(f"ZED side must be 'left' or 'right', got {side!r}")
        if device == "auto":
            device = find_zed_device()
        if isinstance(device, str) and device.startswith("/dev/video"):
            device_index = int(device.removeprefix("/dev/video"))
        else:
            device_index = int(device)

        self._side = side
        self._cap = cv2.VideoCapture(device_index, cv2.CAP_V4L2)
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self._cap.isOpened():
            self._cap.release()
            raise RecorderError(f"could not open ZED-M at {device}")

        actual_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
        actual_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
        actual_fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or float(fps)
        super().__init__("wrist_zed", (actual_width // 2, actual_height), actual_fps)
        self.source_description = (
            f"ZED-M {side}-half of {actual_width}x{actual_height} YUYV via {device}"
        )
        self._start_capture_thread()

    def _grab(self) -> tuple[np.ndarray, float] | None:
        ok, frame = self._cap.read()
        if not ok:
            return None
        split = frame.shape[1] // 2
        mono = frame[:, :split] if self._side == "left" else frame[:, split:]
        return mono.copy(), time.time()

    def _interrupt_capture(self) -> None:
        self._cap.release()


class RealSenseCamera(ThreadedVideoCamera):
    """RealSense color stream via ``pyrealsense2`` (the third-person D455)."""

    def __init__(
        self,
        serial: str | None = None,
        width: int = DEFAULT_RS_WIDTH,
        height: int = DEFAULT_RS_HEIGHT,
        fps: int = DEFAULT_RS_FPS,
    ) -> None:
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RecorderError(
                "pyrealsense2 is required for the third_rs camera; activate the "
                "robot client environment or use --cameras wrist/none"
            ) from exc

        self._rs = rs
        self._pipeline = rs.pipeline()
        stream_config = rs.config()
        if serial:
            stream_config.enable_device(serial)
        stream_config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        try:
            pipeline_profile = self._pipeline.start(stream_config)
        except BaseException as exc:
            try:
                self._pipeline.stop()
            except BaseException:
                pass
            raise RecorderError(
                f"failed to open the RealSense color stream: {exc}. The D455 UVC "
                "nodes are exclusive: stop realsense_depth_zmq_pub.py and any "
                "inference process holding the camera (fuser -v /dev/video*, see "
                "CAMERA_VIEWER_GUIDE.md), then retry."
            ) from exc
        actual_width, actual_height, actual_fps = width, height, float(fps)
        try:
            video_profile = pipeline_profile.get_stream(rs.stream.color).as_video_stream_profile()
            actual_width = int(video_profile.width())
            actual_height = int(video_profile.height())
            actual_fps = float(video_profile.fps())
        except BaseException:
            pass
        if serial:
            self.serial = serial
        else:
            try:
                self.serial = pipeline_profile.get_device().get_info(
                    rs.camera_info.serial_number
                )
            except BaseException:
                self.serial = None
        super().__init__("third_rs", (actual_width, actual_height), actual_fps)
        self.source_description = (
            f"RealSense color bgr8 {actual_width}x{actual_height}@{actual_fps:g}"
            + (f" serial={self.serial}" if self.serial else "")
        )
        self._start_capture_thread()

    def _grab(self) -> tuple[np.ndarray, float] | None:
        try:
            frames = self._pipeline.wait_for_frames(1000)
        except RuntimeError:
            if self._running:
                raise
            return None
        color = frames.get_color_frame()
        if not color:
            return None
        return np.asanyarray(color.get_data()).copy(), time.time()

    def _interrupt_capture(self) -> None:
        try:
            self._pipeline.stop()
        except BaseException:
            pass


def make_cameras(args: argparse.Namespace) -> list[ThreadedVideoCamera]:
    """Build the cameras selected by ``--cameras``; missing attrs mean none."""
    selection = getattr(args, "cameras", "none")
    cameras: list[ThreadedVideoCamera] = []
    try:
        if selection in ("both", "third"):
            cameras.append(
                RealSenseCamera(
                    serial=getattr(args, "rs_serial", None),
                    width=getattr(args, "rs_width", DEFAULT_RS_WIDTH),
                    height=getattr(args, "rs_height", DEFAULT_RS_HEIGHT),
                    fps=getattr(args, "rs_fps", DEFAULT_RS_FPS),
                )
            )
        if selection in ("both", "wrist"):
            cameras.append(
                ZedWristCamera(
                    device=getattr(args, "zed_device", DEFAULT_ZED_DEVICE),
                    width=getattr(args, "zed_width", DEFAULT_ZED_WIDTH),
                    height=getattr(args, "zed_height", DEFAULT_ZED_HEIGHT),
                    fps=getattr(args, "zed_fps", DEFAULT_ZED_FPS),
                    side=getattr(args, "zed_side", DEFAULT_ZED_SIDE),
                )
            )
    except BaseException:
        for camera in cameras:
            try:
                camera.close()
            except Exception:
                pass
        raise
    return cameras


RAW_CSV_HEADER = (
    "sample_index",
    "host_time_iso8601",
    "host_time_s",
    "elapsed_s",
    "robot_time_s",
    "teach_active_0_or_1",
    "eef_x_m",
    "eef_y_m",
    "eef_z_m",
    "eef_roll_rad",
    "eef_pitch_rad",
    "eef_yaw_rad",
    "gripper_closedness_0_open_1_closed",
    "gripper_width_m",
    *(f"q{i}_rad" for i in range(1, 8)),
    *(f"dq{i}_rad_s" for i in range(1, 8)),
)

TRAINING_CSV_HEADER = (
    "training_tcp_x_m",
    "training_tcp_y_m",
    "training_tcp_z_m",
    "training_tcp_qw",
    "training_tcp_qx",
    "training_tcp_qy",
    "training_tcp_qz",
    "training_action_x_m",
    "training_action_y_m",
    "training_action_z_m",
    "training_action_rx_rad_intrinsic_XYZ",
    "training_action_ry_rad_intrinsic_XYZ",
    "training_action_rz_rad_intrinsic_XYZ",
    "training_action_gripper_minus1_closed_plus1_open",
    "training_finger_joint1_m",
    "training_finger_joint2_m",
)

CSV_HEADER = RAW_CSV_HEADER + TRAINING_CSV_HEADER


def sample_to_row(
    sample: RobotSample,
    index: int,
    elapsed_s: float,
    training: TrainingCompatibleSample | None = None,
    teach_active: bool = False,
) -> list[Any]:
    host_iso = datetime.fromtimestamp(sample.host_time_s, tz=timezone.utc).isoformat()
    row = [
        index,
        host_iso,
        f"{sample.host_time_s:.9f}",
        f"{elapsed_s:.9f}",
        "" if sample.robot_time_s is None else f"{sample.robot_time_s:.9f}",
        int(teach_active),
        *(f"{value:.9f}" for value in sample.eef_xyz_m),
        *(f"{value:.9f}" for value in sample.eef_rpy_rad),
        f"{sample.gripper_closedness:.9f}",
        f"{sample.gripper_width_m:.9f}",
        *(f"{value:.9f}" for value in sample.joint_positions_rad),
        *("" if not math.isfinite(value) else f"{value:.9f}" for value in sample.joint_velocities_rad_s),
    ]
    if training is not None:
        row.extend(
            [
                *(f"{value:.9f}" for value in training.tcp_xyz_m),
                *(f"{value:.9f}" for value in training.tcp_quaternion_wxyz),
                *(f"{value:.9f}" for value in training.tcp_xyz_m),
                *(f"{value:.9f}" for value in training.action_euler_xyz_rad),
                f"{training.action_gripper:.9f}",
                f"{training.finger_joint_position_m:.9f}",
                f"{training.finger_joint_position_m:.9f}",
            ]
        )
    return row


def default_session_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("eef_gripper_records") / f"eef_gripper_{stamp}"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--backend", choices=("droid", "polymetis"), default="droid")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="DROID or Polymetis robot port (defaults: 4242 or 50051)",
    )
    parser.add_argument("--gripper-port", type=int, default=DEFAULT_GRIPPER_PORT)
    parser.add_argument("--rpc-timeout-s", type=float, default=5.0)
    parser.add_argument(
        "--hz",
        type=float,
        default=None,
        help="sampling rate (default: 30 read-only, 100 in teach mode)",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=0.0,
        help=(
            "0 records until the stop key/Ctrl-C; a positive value stops "
            "automatically after recording starts"
        ),
    )
    parser.add_argument(
        "--no-key-control",
        action="store_false",
        dest="key_control",
        help=(
            "start immediately and stop by --duration-s/Ctrl-C; required for "
            "non-interactive stdin"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="session directory for the csv, metadata, and camera videos",
    )
    parser.add_argument(
        "--signal-type",
        default=None,
        metavar="{A..F,3d_point,pose,3d_flow,7d_flow,2d_point,2d_flow}",
        help=(
            "reference signal; omitted values are prompted on an interactive TTY "
            "before any robot connection"
        ),
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=None,
        help="number of time-uniform points K (required for 3d_point/pose/2d_point)",
    )
    parser.add_argument(
        "--policy-hz",
        type=float,
        default=15.0,
        help="post-Teach reference resampling frequency (default: 15 Hz)",
    )
    parser.add_argument(
        "--replay-speed",
        type=float,
        default=0.25,
        help="wall-clock Replay speed multiplier in (0,0.5] (default: 0.25)",
    )
    parser.add_argument(
        "--replay-max-speed",
        type=float,
        default=0.50,
        help="hard Replay joint speed cap in rad/s, at most 1.0 (default: 0.50)",
    )
    parser.add_argument(
        "--replay-controller-hz",
        type=float,
        default=200.0,
        help="NUC Replay trajectory-controller frequency (default: 200 Hz)",
    )
    parser.add_argument(
        "--action-norm-path",
        type=Path,
        default=None,
        help=(
            "training q99 action stats JSON/H5; defaults to ACTION_NORM. "
            "The first six action dimensions are normalized and gripper is unchanged"
        ),
    )
    parser.add_argument(
        "--cameras",
        choices=("both", "third", "wrist", "none"),
        default="both",
        help=(
            "Replay cameras in --teach mode (default: both = third_rs RealSense "
            "D455 + wrist_zed ZED-M); they never run during Teach recording"
        ),
    )
    parser.add_argument(
        "--rs-serial",
        default=None,
        help="RealSense serial number when several D455 cameras are attached",
    )
    parser.add_argument("--rs-width", type=int, default=DEFAULT_RS_WIDTH)
    parser.add_argument("--rs-height", type=int, default=DEFAULT_RS_HEIGHT)
    parser.add_argument("--rs-fps", type=int, default=DEFAULT_RS_FPS)
    parser.add_argument(
        "--zed-device",
        default=DEFAULT_ZED_DEVICE,
        help="'auto' (v4l2-ctl detection) or an explicit /dev/videoN",
    )
    parser.add_argument("--zed-side", choices=("left", "right"), default=DEFAULT_ZED_SIDE)
    parser.add_argument("--zed-width", type=int, default=DEFAULT_ZED_WIDTH)
    parser.add_argument("--zed-height", type=int, default=DEFAULT_ZED_HEIGHT)
    parser.add_argument("--zed-fps", type=int, default=DEFAULT_ZED_FPS)
    parser.add_argument("--print-hz", type=float, default=2.0)
    parser.add_argument(
        "--max-gripper-width-m",
        type=float,
        default=DEFAULT_MAX_GRIPPER_WIDTH_M,
        help="DROID only: converts normalized closedness to estimated physical width",
    )
    parser.add_argument(
        "--training-urdf",
        type=Path,
        default=DEFAULT_TRAINING_URDF,
        help=(
            "FR3 no-end-effector URDF used to derive training link8 fields "
            f"(default: {DEFAULT_TRAINING_URDF})"
        ),
    )
    parser.add_argument(
        "--no-training-fields",
        action="store_false",
        dest="training_fields",
        help="omit FR3 training tcp_pose/action-format/finger fields from the CSV",
    )
    parser.set_defaults(training_fields=True, key_control=True)
    parser.add_argument(
        "--teach",
        action="store_true",
        help="DROID only: enable independent t/q hand-guiding controls",
    )
    parser.add_argument(
        "--confirm-teach",
        action="store_true",
        help="required with --teach after clearing the workspace and attending e-stop",
    )
    parser.add_argument(
        "--no-version-check",
        action="store_true",
        help="Polymetis only; prefer installing the matching client instead",
    )
    args = parser.parse_args(argv)
    if args.hz is None:
        args.hz = 100.0 if args.teach else 30.0
    if not math.isfinite(args.hz) or args.hz <= 0 or args.hz > 200:
        parser.error("--hz must be in (0, 200]")
    if args.teach and not math.isclose(args.hz, 100.0, rel_tol=0.0, abs_tol=1e-9):
        parser.error(
            "--teach requires --hz 100; use --policy-hz (default 15) for "
            "post-Teach reference resampling"
        )
    if not math.isfinite(args.print_hz) or args.print_hz < 0:
        parser.error("--print-hz must be >= 0")
    if not math.isfinite(args.policy_hz) or args.policy_hz <= 0:
        parser.error("--policy-hz must be positive")
    if not math.isfinite(args.replay_speed) or not 0.0 < args.replay_speed <= 0.5:
        parser.error("--replay-speed must be in (0, 0.5]")
    if not math.isfinite(args.replay_max_speed) or not 0.0 < args.replay_max_speed <= 1.0:
        parser.error("--replay-max-speed must be in (0, 1.0]")
    if (
        not math.isfinite(args.replay_controller_hz)
        or args.replay_controller_hz <= 0.0
        or args.replay_controller_hz > 500.0
    ):
        parser.error("--replay-controller-hz must be in (0, 500]")
    if args.num_points is not None and args.num_points < 1:
        parser.error("--num-points must be positive")
    if not math.isfinite(args.duration_s) or args.duration_s < 0:
        parser.error("--duration-s must be >= 0")
    if not math.isfinite(args.rpc_timeout_s) or args.rpc_timeout_s <= 0:
        parser.error("--rpc-timeout-s must be positive")
    if not math.isfinite(args.max_gripper_width_m) or args.max_gripper_width_m <= 0:
        parser.error("--max-gripper-width-m must be positive")
    if args.teach and not args.confirm_teach:
        parser.error("--teach requires --confirm-teach")
    if args.teach and args.backend != "droid":
        parser.error("--teach is supported only by the site-tested DROID backend")
    if args.confirm_teach and not args.teach:
        parser.error("--confirm-teach has no effect without --teach")
    if args.port is None:
        args.port = DEFAULT_DROID_PORT if args.backend == "droid" else DEFAULT_POLYMETIS_PORT
    if not 1 <= args.port <= 65535 or not 1 <= args.gripper_port <= 65535:
        parser.error("ports must be in [1, 65535]")
    if args.rs_width <= 0 or args.rs_height <= 0 or args.rs_fps <= 0:
        parser.error("RealSense width/height/fps must be positive")
    if args.zed_width <= 0 or args.zed_height <= 0 or args.zed_fps <= 0:
        parser.error("ZED width/height/fps must be positive")
    if args.output is not None and args.output.suffix in (".csv", ".avi", ".json", ".npz"):
        parser.error(
            "--output is a session directory; pass a directory path without a file suffix"
        )
    if args.signal_type is not None:
        try:
            args.signal_type = canonical_signal_type(args.signal_type)
        except ReferenceSignalError as exc:
            parser.error(str(exc))
        if args.signal_type in POINT_SIGNALS and args.num_points is None:
            # Interactive resolution happens before connecting to the robot.
            pass
        elif args.signal_type not in POINT_SIGNALS and args.num_points is not None:
            parser.error(f"--num-points is not valid for flow signal {args.signal_type}")
    return args


def _interactive_line(prompt: str, stream: Any, output_stream: Any) -> str:
    output_stream.write(prompt)
    output_stream.flush()
    line = stream.readline()
    if line == "":
        raise RecorderError("interactive reference selection ended before a choice was entered")
    return str(line).strip()


def resolve_reference_options(
    args: argparse.Namespace,
    *,
    input_stream: Any = None,
    output_stream: Any = None,
) -> ActionNormalization:
    """Resolve signal/K/q99 settings before opening a robot or camera resource."""

    input_stream = sys.stdin if input_stream is None else input_stream
    output_stream = sys.stdout if output_stream is None else output_stream
    try:
        interactive = bool(input_stream.isatty())
    except (AttributeError, OSError, ValueError):
        interactive = False

    signal_type = getattr(args, "signal_type", None)
    if signal_type is None:
        if not interactive:
            raise RecorderError(
                "non-interactive reference recording requires --signal-type"
            )
        output_stream.write(
            "请选择 signal 类型：\n"
            "  A. 3D point\n"
            "  B. Pose\n"
            "  C. 3D flow\n"
            "  D. 7D flow\n"
            "  E. 2D point\n"
            "  F. 2D flow\n"
        )
        while signal_type is None:
            choice = _interactive_line("选择：", input_stream, output_stream)
            try:
                signal_type = canonical_signal_type(choice)
            except ReferenceSignalError as exc:
                output_stream.write(f"无效选择：{exc}\n")
    else:
        try:
            signal_type = canonical_signal_type(signal_type)
        except ReferenceSignalError as exc:
            raise RecorderError(str(exc)) from exc

    num_points = getattr(args, "num_points", None)
    if signal_type in POINT_SIGNALS and num_points is None:
        if not interactive:
            raise RecorderError(
                f"non-interactive {signal_type} reference requires --num-points"
            )
        while num_points is None:
            text = _interactive_line("请选择点数 K：", input_stream, output_stream)
            try:
                candidate = int(text)
            except ValueError:
                output_stream.write("K 必须是正整数。\n")
                continue
            if candidate < 1:
                output_stream.write("K 必须是正整数。\n")
                continue
            num_points = candidate
    elif signal_type not in POINT_SIGNALS and num_points is not None:
        raise RecorderError(f"{signal_type} is a flow and does not accept --num-points")

    norm_path = getattr(args, "action_norm_path", None) or os.environ.get("ACTION_NORM")
    if norm_path is None:
        raise RecorderError(
            "reference export requires --action-norm-path or ACTION_NORM with the "
            "training q01/q99 statistics"
        )
    if not bool(getattr(args, "training_fields", True)):
        raise RecorderError(
            "reference export requires training-aligned action fields; remove --no-training-fields"
        )
    try:
        normalizer = load_action_normalization(norm_path)
    except ReferenceSignalError as exc:
        raise RecorderError(f"invalid action normalization: {exc}") from exc

    args.signal_type = signal_type
    args.num_points = num_points
    args.action_norm_path = Path(norm_path).expanduser().resolve()
    args._action_normalization = normalizer
    args._reference_options_resolved = True
    return normalizer


def finalize_reference_session(
    recording_csv: str | Path,
    args: argparse.Namespace,
) -> ReferenceArtifacts:
    """Run the offline post-Teach adapter exactly once for a recorded CSV."""

    if not bool(getattr(args, "_reference_options_resolved", False)):
        resolve_reference_options(args)
    try:
        return generate_reference_artifacts(
            recording_csv,
            signal_type=args.signal_type,
            num_points=args.num_points,
            policy_hz=args.policy_hz,
            action_normalization=args._action_normalization,
            require_teach_active=bool(getattr(args, "teach", False)),
        )
    except ReferenceSignalError as exc:
        csv_path = Path(recording_csv).expanduser().resolve()
        metadata_path = csv_path.parent / "metadata.json"
        payload: dict[str, Any] = {}
        if metadata_path.is_file():
            try:
                existing = json.loads(metadata_path.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    payload.update(existing)
            except (OSError, json.JSONDecodeError):
                pass
        payload.update(
            {
                "updated_at": datetime.now(tz=timezone.utc).isoformat(),
                "reference_status": "incomplete",
                "reference_error": f"{type(exc).__name__}: {exc}",
                "replay_status": "declined",
                "replay_error": None,
                "replay": None,
                "source_recording_csv": str(csv_path),
                "signal_type": args.signal_type,
                "num_points": args.num_points,
            }
        )
        temporary = metadata_path.with_name(f".{metadata_path.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            temporary.replace(metadata_path)
        finally:
            if temporary.exists():
                temporary.unlink()
        raise RecorderError(
            f"raw Teach CSV is safe at {csv_path}, but reference export failed: {exc}"
        ) from exc


def write_reference_session_marker(
    output_path: Path, args: argparse.Namespace
) -> Path:
    """Persist the new-session identity before the first raw CSV row is written.

    This prevents an interrupted reference workflow from being mistaken for a
    metadata-free legacy full-7D trajectory by the inference server.
    """

    metadata_path = output_path.parent / "metadata.json"
    normalizer = getattr(args, "_action_normalization", None)
    if normalizer is None:
        raise RecorderError(
            "reference workflow has no resolved action-normalization contract"
        )
    payload = {
        "schema_version": 1,
        "updated_at": datetime.now(tz=timezone.utc).isoformat(),
        "reference_status": "recording",
        "reference_error": None,
        "replay_status": "declined",
        "replay_error": None,
        "replay": None,
        "source_recording_csv": str(output_path),
        "signal_type": args.signal_type,
        "num_points": args.num_points,
        "policy_hz": float(args.policy_hz),
        "action_normalization": normalizer.metadata(),
    }
    temporary = metadata_path.with_name(
        f".{metadata_path.name}.{os.getpid()}.tmp"
    )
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


def make_backend(args: argparse.Namespace) -> RobotBackend:
    if args.backend == "droid":
        return DroidBackend(
            host=args.host,
            port=args.port,
            timeout_s=args.rpc_timeout_s,
            max_gripper_width_m=args.max_gripper_width_m,
        )
    return PolymetisBackend(
        host=args.host,
        robot_port=args.port,
        gripper_port=args.gripper_port,
        enforce_version=not args.no_version_check,
    )


def write_metadata(
    output_path: Path,
    args: argparse.Namespace,
    backend: RobotBackend,
    started_at_s: float,
    csv_header: Sequence[str] = CSV_HEADER,
    training_projector: FR3TrainingProjector | None = None,
    keyboard_control_active: bool = False,
    cameras: Sequence[ThreadedVideoCamera] = (),
) -> Path:
    metadata_path = output_path.with_suffix(".metadata.json")
    payload = {
        "created_at": datetime.fromtimestamp(started_at_s, tz=timezone.utc).isoformat(),
        "backend": backend.name,
        "host": args.host,
        "port": args.port,
        "gripper_port": args.gripper_port if args.backend == "polymetis" else None,
        "record_hz_requested": args.hz,
        "duration_s_requested": args.duration_s,
        "teach_mode": args.teach,
        "teach_controls_enabled": bool(args.teach),
        "keyboard_control_active": keyboard_control_active,
        "record_start_key": "r" if keyboard_control_active else None,
        "record_stop_key": "s" if keyboard_control_active else None,
        "teach_start_key": "t" if keyboard_control_active and args.teach else None,
        "teach_stop_key": "q" if keyboard_control_active and args.teach else None,
        "teach_and_recording_are_independent": bool(keyboard_control_active and args.teach),
        "eef_frame": backend.eef_frame,
        "eef_representation": "base-frame xyz meters + extrinsic xyz roll/pitch/yaw radians",
        "gripper_closedness": "0=open, 1=closed",
        "gripper_width_source": backend.gripper_width_source,
        "cameras": {
            camera.name: {
                "source": camera.source_description,
                "video_file": f"{camera.name}.avi",
                "frame_timestamps_file": f"{camera.name}_frame_ts.npz",
                "codec": "XVID (mpeg-4) in AVI",
                "native_fps": camera.native_fps,
                "frame_size_wxh": [int(camera.frame_size[0]), int(camera.frame_size[1])],
                "frame_timestamps": (
                    "unix seconds on the same clock as csv host_time_s; one entry "
                    "per written frame, gap-filled duplicates included"
                ),
            }
            for camera in cameras
        },
        "training_fields_enabled": training_projector is not None,
        "training_urdf": (
            str(training_projector.urdf_path) if training_projector is not None else None
        ),
        "training_contract": (
            {
                "tcp_pose": "fr3_link0 -> fr3_link8 [x,y,z,qw,qx,qy,qz]",
                "action_format": (
                    "absolute [x,y,z,rx,ry,rz,gripper], intrinsic XYZ radians, "
                    "gripper -1=closed/+1=open"
                ),
                "finger_state": "two identical physical finger positions; 0 m closed, 0.04 m open",
                "action_semantics": (
                    "numeric-format-compatible current measured pose only; not automatically "
                    "a leader/future control target"
                ),
            }
            if training_projector is not None
            else None
        ),
        "csv_columns": list(csv_header),
        "note": (
            "Raw eef_* columns preserve the backend representation. training_* columns are "
            "recomputed from the same q1..q7 sample with the training FR3 URDF. Videos share "
            "the csv's Unix wall clock via their *_frame_ts.npz files. Resample and "
            "time-align the video, state, and gripper measurements before constructing "
            "dataset action targets."
        ),
    }
    metadata_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return metadata_path


def record(
    args: argparse.Namespace,
    backend: RobotBackend,
    stop_requested: Any,
) -> tuple[Path, int, float]:
    session_dir = args.output or default_session_dir()
    session_dir = session_dir.expanduser().resolve()
    output_path = session_dir / f"{session_dir.name}.csv"
    if session_dir.exists() and any(session_dir.iterdir()):
        raise RecorderError(
            f"refusing to record into non-empty session directory: {session_dir}"
        )
    session_dir.mkdir(parents=True, exist_ok=True)
    training_enabled = bool(getattr(args, "training_fields", True))
    training_projector = (
        FR3TrainingProjector(getattr(args, "training_urdf", DEFAULT_TRAINING_URDF))
        if training_enabled
        else None
    )
    csv_header = CSV_HEADER if training_projector is not None else RAW_CSV_HEADER
    if args.teach:
        print("TEACH CONTROLS ENABLED: 't' starts following measured joints; 'q' stops it.")
        print("Workspace must be clear; move gently and keep the emergency stop attended.")

    cameras = make_cameras(args)
    try:
        for camera in cameras:
            camera.wait_until_ready()
            print(
                f"[camera] {camera.name} ready: {camera.source_description} "
                f"-> {camera.name}.avi @ {camera.native_fps:g} fps"
            )
        if not cameras:
            print("[camera] none selected; recording robot state only.")

        def start_camera_recordings() -> None:
            started: list[ThreadedVideoCamera] = []
            try:
                for camera in cameras:
                    camera.start_recording(session_dir / f"{camera.name}.avi")
                    started.append(camera)
            except BaseException:
                for camera in started:
                    try:
                        camera.stop_recording()
                    except Exception:
                        pass
                raise

        def stop_camera_recordings() -> None:
            for camera in cameras:
                try:
                    camera.stop_recording()
                except Exception as exc:
                    print(
                        f"WARNING: {camera.name} stop_recording failed: {exc}",
                        file=sys.stderr,
                    )

        key_controller = TerminalKeyController(
            teach_available=bool(args.teach),
            requested=bool(getattr(args, "key_control", False)),
        )
        state = key_controller.state
        sample_count = 0
        recording_started_mono: float | None = None
        recording_elapsed = 0.0
        handle: Any | None = None
        writer: Any | None = None
        latest_sample: RobotSample | None = None
        latest_training: TrainingCompatibleSample | None = None
        consecutive_errors = 0
        interval = 1.0 / args.hz
        next_tick = time.monotonic()
        next_print = next_tick
        print_interval = math.inf if args.print_hz == 0 else 1.0 / args.print_hz
        pending_events: list[str] = []

        with key_controller:
            key_controller.announce_controls()
            if not key_controller.active:
                if args.teach:
                    event = state.feed("t")
                    if event is not None:
                        pending_events.append(event)
                event = state.feed("r")
                if event is not None:
                    pending_events.append(event)

            try:
                while True:
                    if pending_events:
                        events = pending_events
                        pending_events = []
                    else:
                        idle = not state.recording_active and not state.dragging_active
                        events = key_controller.poll_events(timeout_s=0.1 if idle else 0.0)

                    for event in events:
                        if event == "teach_unavailable":
                            print("Teach is disabled; restart with --teach --confirm-teach.", flush=True)
                        elif event == "start_dragging":
                            backend.enable_teach()
                            next_tick = time.monotonic()
                            print("Dragging started ('t'); recording state is unchanged.", flush=True)
                        elif event == "stop_dragging":
                            if (
                                bool(getattr(args, "reference_workflow", False))
                                and state.recording_active
                            ):
                                # state.feed("q") already toggled the flag;
                                # restore it so no non-Teach row can enter the
                                # master reference.
                                state.dragging_active = True
                                print(
                                    "Reference recording is still active; press 's' "
                                    "before stopping Teach with 'q'.",
                                    flush=True,
                                )
                                continue
                            try:
                                # Read once more inside the backend so the hold target is
                                # the pose at the explicit q event, not the previous tick.
                                backend.disable_teach()
                            except Exception:
                                state.dragging_active = True
                                raise
                            print(
                                "Dragging stopped ('q'); the controller is holding the final pose. "
                                "Recording state is unchanged.",
                                flush=True,
                            )
                        elif event == "start_recording":
                            if (
                                bool(getattr(args, "reference_workflow", False))
                                and args.teach
                                and not state.dragging_active
                            ):
                                # state.feed("r") already toggled the flag.
                                state.recording_active = False
                                print(
                                    "Start Teach with 't' before recording the "
                                    "reference with 'r'.",
                                    flush=True,
                                )
                                continue
                            started_wall = time.time()
                            recording_started_mono = time.monotonic()
                            if bool(getattr(args, "reference_workflow", False)):
                                write_reference_session_marker(output_path, args)
                            write_metadata(
                                output_path,
                                args,
                                backend,
                                started_wall,
                                csv_header=csv_header,
                                training_projector=training_projector,
                                keyboard_control_active=key_controller.active,
                                cameras=cameras,
                            )
                            handle = output_path.open("x", newline="", buffering=1)
                            writer = csv.writer(handle)
                            writer.writerow(csv_header)
                            start_camera_recordings()
                            next_tick = time.monotonic()
                            print(
                                "Recording started ('r'); dragging state is unchanged. "
                                + (
                                    f"Videos: {', '.join(c.name for c in cameras)}."
                                    if cameras
                                    else "No cameras selected."
                                ),
                                flush=True,
                            )
                        elif event == "stop_recording":
                            if recording_started_mono is not None:
                                recording_elapsed = time.monotonic() - recording_started_mono
                            stop_camera_recordings()
                            if handle is not None:
                                handle.close()
                                handle = None
                                writer = None
                            print("Recording stopped ('s'); dragging state is unchanged.", flush=True)

                    if stop_requested():
                        break
                    if state.recording_completed and not state.dragging_active:
                        break
                    if not state.recording_active and not state.dragging_active:
                        continue

                    now = time.monotonic()
                    if (
                        state.recording_active
                        and args.duration_s > 0
                        and recording_started_mono is not None
                        and now - recording_started_mono >= args.duration_s
                    ):
                        state.stop_recording()
                        recording_elapsed = now - recording_started_mono
                        stop_camera_recordings()
                        if handle is not None:
                            handle.close()
                            handle = None
                            writer = None
                        print("Recording duration reached; recording stopped.", flush=True)
                        if not key_controller.active and state.dragging_active:
                            backend.disable_teach(latest_sample)
                            state.dragging_active = False
                            print("Non-interactive Teach following stopped.", flush=True)
                        if not state.dragging_active:
                            break
                        continue

                    now = time.monotonic()
                    if now < next_tick:
                        time.sleep(next_tick - now)
                    cycle_started = time.monotonic()
                    try:
                        sample = backend.read_sample()
                        if state.dragging_active:
                            backend.teach_tick(sample)
                        training = (
                            training_projector.project(sample)
                            if training_projector is not None
                            else None
                        )
                        latest_sample = sample
                        latest_training = training
                        for camera in cameras:
                            camera.check_health()
                        if state.recording_active:
                            if writer is None or recording_started_mono is None:
                                raise RecorderError("recording active without an open CSV writer")
                            elapsed = cycle_started - recording_started_mono
                            writer.writerow(
                                sample_to_row(
                                    sample,
                                    sample_count,
                                    elapsed,
                                    training,
                                    teach_active=state.dragging_active,
                                )
                            )
                            sample_count += 1
                        consecutive_errors = 0
                    except Exception as exc:
                        consecutive_errors += 1
                        print(
                            f"WARNING: state read {consecutive_errors}/{MAX_CONSECUTIVE_READ_ERRORS} "
                            f"failed: {type(exc).__name__}: {exc}",
                            file=sys.stderr,
                        )
                        if consecutive_errors >= MAX_CONSECUTIVE_READ_ERRORS:
                            raise RecorderError(
                                "three consecutive robot-state reads failed; recording stopped"
                            ) from exc

                    now = time.monotonic()
                    if latest_sample is not None and now >= next_print:
                        pose = (*latest_sample.eef_xyz_m, *latest_sample.eef_rpy_rad)
                        pose_text = " ".join(f"{value:+.5f}" for value in pose)
                        print(
                            f"n={sample_count:6d}  rec={'ON' if state.recording_active else 'off'}  "
                            f"drag={'ON' if state.dragging_active else 'off'}  eef=[{pose_text}]  "
                            f"grip_closed={latest_sample.gripper_closedness:.4f}  "
                            f"width={latest_sample.gripper_width_m * 1000:.2f} mm"
                        )
                        if latest_training is not None:
                            training_pose = (
                                *latest_training.tcp_xyz_m,
                                *latest_training.action_euler_xyz_rad,
                            )
                            training_text = " ".join(f"{value:+.5f}" for value in training_pose)
                            print(
                                f"             training_fr3_link8=[{training_text}]  "
                                f"training_gripper={latest_training.action_gripper:+.1f}"
                            )
                        next_print = now + print_interval

                    next_tick += interval
                    # Do not burst stale samples after a slow RPC; restart cadence from now.
                    if next_tick < time.monotonic() - interval:
                        next_tick = time.monotonic()
            finally:
                if state.dragging_active:
                    try:
                        backend.disable_teach(latest_sample)
                        state.dragging_active = False
                        print("Teach following stopped; controller holding final pose.", flush=True)
                    except Exception as exc:
                        print(
                            f"WARNING: failed to stop Teach following cleanly: {exc}",
                            file=sys.stderr,
                        )
                if state.recording_active:
                    state.recording_active = False
                # No-op for cameras that already stopped; aborts cleanly otherwise.
                stop_camera_recordings()
                if handle is not None:
                    if recording_started_mono is not None:
                        recording_elapsed = time.monotonic() - recording_started_mono
                    handle.close()
                    handle = None

        if cameras:
            summary = ", ".join(
                f"{camera.name}={camera.last_record_frame_count} frames"
                for camera in cameras
            )
            print(f"Videos written in {session_dir}: {summary}")
    finally:
        for camera in cameras:
            try:
                camera.close()
            except Exception as exc:
                print(f"WARNING: {camera.name} close failed: {exc}", file=sys.stderr)

    if recording_started_mono is None:
        raise RecorderError("session ended before recording started; no output was created")
    if sample_count == 0:
        raise RecorderError(
            f"no valid robot samples were recorded; empty CSV kept at {output_path}"
        )
    return output_path, sample_count, recording_elapsed


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    resolve_reference_options(args)
    # CLI reference sessions never record video alongside the raw trajectory:
    # cameras belong exclusively to a confirmed Replay.  Keep record()'s
    # legacy API unchanged for callers/tests that invoke it directly.
    args.replay_cameras = args.cameras
    args.reference_workflow = True
    args.cameras = "none"
    stop = False

    def request_stop(_signum, _frame) -> None:
        nonlocal stop
        stop = True

    previous_sigint = signal.signal(signal.SIGINT, request_stop)
    previous_sigterm = signal.signal(signal.SIGTERM, request_stop)
    backend: RobotBackend | None = None
    try:
        backend = make_backend(args)
        output_path, count, elapsed = record(args, backend, lambda: stop)
        effective_hz = count / elapsed if elapsed > 0 else 0.0
        print(f"Saved {count} samples to {output_path} ({elapsed:.2f}s, {effective_hz:.2f} Hz)")
        print(f"Metadata: {output_path.with_suffix('.metadata.json')}")
        artifacts = finalize_reference_session(output_path, args)
        print(
            f"Reference complete: {artifacts.samples} samples @ {args.policy_hz:g} Hz, "
            f"signal={args.signal_type}"
        )
        print(f"Master reference: {artifacts.master_csv}")
        print(f"Compact signal: {artifacts.compact_npz}")
        print(f"Control reference: {artifacts.control_npz}")
        print(f"MAS reference: {artifacts.mas_npz}")
        print(f"Reference metadata: {artifacts.metadata_json}")
        if args.teach:
            print("Teach controls ended; the NUC impedance controller is holding the final pose.")
            replay_details = {
                "speed_multiplier": float(args.replay_speed),
                "controller_hz": float(args.replay_controller_hz),
                "max_joint_speed_rad_s": float(args.replay_max_speed),
                "policy_hz": float(args.policy_hz),
                "requested_cameras": args.replay_cameras,
                "source_recording_csv": str(output_path),
                "source_recording_sha256": artifacts.source_recording_sha256,
                "replay_state_file": "replay_state.npz",
            }
            if stop:
                update_replay_metadata(
                    artifacts.session_dir,
                    "declined",
                    details=replay_details,
                )
                print(
                    "Teach/recording was interrupted: reference 已保存，"
                    "本次不会询问或执行 Replay。"
                )
                return 0
            confirmed = replay_confirmation(
                input_stream=sys.stdin,
                output_stream=sys.stdout,
            )
            if not confirmed:
                update_replay_metadata(
                    artifacts.session_dir,
                    "declined",
                    details=replay_details,
                )
                print("Replay 未确认：reference 已保存，机器人不会回放，相机不会启动。")
                return 0

            update_replay_metadata(
                artifacts.session_dir,
                "incomplete",
                details=replay_details,
            )
            replay_cameras: list[ThreadedVideoCamera] = []
            ik_solver: Any | None = None
            try:
                # Import only after literal REPLAY confirmation.  This keeps
                # pybullet/camera initialization out of every decline path.
                from deployment.model_server.dp_models.fr3_ik_solver import FR3IKSolver

                ik_solver = FR3IKSolver()
                plan = build_replay_plan(
                    output_path,
                    ik_solver,
                    policy_hz=args.policy_hz,
                    expected_source_sha256=artifacts.source_recording_sha256,
                )
                args.cameras = args.replay_cameras
                replay_cameras = make_cameras(args)
                result = execute_replay(
                    plan,
                    backend,
                    replay_cameras,
                    artifacts.session_dir,
                    replay_speed=args.replay_speed,
                    controller_hz=args.replay_controller_hz,
                    max_speed_rad_s=args.replay_max_speed,
                    stop_requested=lambda: stop,
                )
                replay_details.update(
                    {
                        "samples": int(result.samples),
                        "replay_started_wall_s": result.replay_started_wall_s,
                        "replay_finished_wall_s": result.replay_finished_wall_s,
                        "return_to_start_drift_rad": result.return_to_start_drift_rad,
                        "max_ik_recorded_delta_rad": plan.max_ik_recorded_delta_rad,
                        "max_forward_joint_step_rad": plan.max_forward_joint_step_rad,
                        "camera_files": [
                            {
                                "name": camera.name,
                                "video": f"{camera.name}.avi",
                                "timestamps": f"{camera.name}_frame_ts.npz",
                                "frames": int(camera.last_record_frame_count),
                            }
                            for camera in replay_cameras
                        ],
                    }
                )
                update_replay_metadata(
                    artifacts.session_dir,
                    "complete",
                    details=replay_details,
                )
                print(
                    f"Replay complete: {result.samples} observed states; "
                    f"state={result.state_path}"
                )
            except Exception as exc:
                replay_details["failed_at_wall_s"] = time.time()
                try:
                    update_replay_metadata(
                        artifacts.session_dir,
                        "incomplete",
                        error=f"{type(exc).__name__}: {exc}",
                        details=replay_details,
                    )
                except Exception as metadata_error:
                    print(
                        f"WARNING: failed to persist Replay error metadata: {metadata_error}",
                        file=sys.stderr,
                    )
                raise RecorderError(
                    "Replay failed; reference_status remains complete, but "
                    f"replay_status is incomplete: {exc}"
                ) from exc
            finally:
                for camera in replay_cameras:
                    try:
                        camera.close()
                    except Exception as exc:
                        print(
                            f"WARNING: {camera.name} close failed: {exc}",
                            file=sys.stderr,
                        )
                if ik_solver is not None:
                    try:
                        ik_solver.close()
                    except Exception as exc:
                        print(f"WARNING: IK solver close failed: {exc}", file=sys.stderr)
        return 0
    finally:
        if backend is not None:
            backend.close()
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RecorderError as exc:
        print(f"RECORDER ABORTED: {exc}", file=sys.stderr)
        raise SystemExit(2)
    except Exception as exc:
        print(
            f"RECORDER ABORTED: unexpected {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(2)
