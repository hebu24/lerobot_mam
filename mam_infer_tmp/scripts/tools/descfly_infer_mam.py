#!/usr/bin/env python3
"""
diffusion_policy real-robot inference for Masked-Action-Model Franka checkpoints.

Architecture mirrors descfly_infer_hf.py but uses the remote STPM+MAM server:
  - STPM progress and reference-MAS conditioning are evaluated on the server
  - Robot state: 25-dim ManiSkill format (qpos+qvel+tcp_pose)
  - Action: 7-dim absolute EE pose (6 pose + 1 gripper), denormalized by server
  - Action execution: training-compatible FR3 IK + joint waypoints + gripper

Cameras (ZED-M wrist + RealSense D455) + MAM policy server run on descfly.
Robot control via NUC DROID server (zerorpc, :4242).

Usage:
  cd ~/chenyu/starVLA
  STARVLA_ROOT=. python3 scripts/tools/descfly_infer_mam.py \
    --nuc_host 101.6.90.111 --max_steps 500
"""

import argparse
import json
import os
import sys
import time
import threading
import queue
import datetime
from collections import deque
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
from scipy.spatial.transform import Rotation as SciPyRotation

_STARVLA_ROOT = os.environ.get("STARVLA_ROOT", str(Path(__file__).resolve().parents[2]))
if _STARVLA_ROOT not in sys.path:
    sys.path.insert(0, _STARVLA_ROOT)
from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy
from deployment.model_server.dp_models.fr3_ik_solver import FR3IKSolver

# ═══ MAM constants ════════════════════════════════════════════════════════════
MODEL_IMAGE_SIZE = (256, 256)   # matches training h5 image size; DINOv2 resizes to 252 internally
OBS_HORIZON = 2
ACT_HORIZON = 15       # expose every future action in pred[1:16]
PRED_HORIZON = 16
ACTION_DIM = 7
OBS_STATE_DIM = 25

# ═══ Execution config ════════════════════════════════════════════════════════
INFERENCE_CADENCE_HZ = 15.0
EXECUTION_STEPS = 8     # execute at most 8 fresh actions from the 15-step prediction
CONTROLLER_FREQUENCY = 200.0
ROBOT_ACTION_LATENCY = 0.20
ACTION_EXEC_LATENCY = 0.01
WRIST_CAMERA_LATENCY = 0.084
THIRD_CAMERA_LATENCY = 0.08
PROPRIOCEPTIVE_LATENCY = 0.0003
GRIPPER_OBS_LATENCY = 0.00003
MAX_CAMERA_SYNC_ERROR = 0.020
STATE_HISTORY_SAMPLES = 100
DT_STEP = 1.0 / INFERENCE_CADENCE_HZ

# Joint-space execution — limits from training data + 0.3 rad margin for IK search
JOINT_LIMITS_LOW  = np.array([-0.50, -0.55, -0.85, -3.10, -0.45, 1.50, -1.05])
JOINT_LIMITS_HIGH = np.array([ 0.80, 1.25,  0.35, -0.95,  0.95, 3.30,  0.50])
MAX_JOINT_WAYPOINT_STEP = 0.05  # rad; maximum per-joint adjacent waypoint step
MAX_WAYPOINT_SPEED = 2.0       # rad/s; matches the current QwenFast rollout path
# These values are diagnostic thresholds only.  Policy-space checks must not
# stop or reject a rollout; executable joint targets are bounded by the fixed
# +/-0.05 rad consecutive-waypoint limiter below.
MAX_IK_WAYPOINT_JUMP = 0.40    # rad diagnostic threshold
MAX_TARGET_ROTATION_ERROR = 1.0  # rad diagnostic threshold
MAX_CHUNK_START_TRANSLATION = 0.060  # m diagnostic threshold
ACTION_SATURATION_THRESHOLD = 0.98
ACTION_SATURATION_RUN_LENGTH = 3
NORMALIZED_POSE_DIMS = 6       # x, y, z, rx, ry, rz; exclude gripper
STARTUP_SEED_SETTLE_S = 0.15
STARTUP_HOLD_SETTLE_S = 0.25
STARTUP_HOLD_OFFSET_S = 0.05
STARTUP_MAX_DRIFT_RAD = 0.03


# ═══ Camera auto-detection ═══════════════════════════════════════════════════
def detect_zed_device():
    import subprocess, re
    try:
        out = subprocess.run(["v4l2-ctl", "--list-devices"], capture_output=True, text=True, timeout=10).stdout
    except Exception as e:
        print(f"[cam] v4l2-ctl failed: {e}"); return None
    lines = out.splitlines()
    in_zed = False
    for ln in lines:
        if ln.strip() and not ln.startswith("\t") and not ln.startswith(" "):
            in_zed = "ZED" in ln.upper()
        elif in_zed and ln.strip():
            m = re.match(r"(/dev/video\d+)", ln.strip())
            if m:
                print(f"[cam] detected ZED-M left eye at {m.group(1)}")
                return int(m.group(1).replace("/dev/video", ""))
    return None


def detect_rs_serial():
    try:
        import pyrealsense2 as rs
        ctx = rs.context()
        devs = list(ctx.query_devices())
        if not devs:
            print("[cam] no RealSense detected"); return None
        d = devs[0]
        sn = d.get_info(rs.camera_info.serial_number)
        name = d.get_info(rs.camera_info.name)
        print(f"[cam] detected RealSense: {name} serial={sn}")
        return sn
    except Exception as e:
        print(f"[cam] RealSense detect failed: {e}"); return None


def gripper_closedness_to_policy_finger(closedness, encoding):
    """Map DROID closedness to the finger feature expected by a checkpoint.

    ``legacy_closedness`` reproduces the state encoding used to train the
    existing liyanbang 50k/100k checkpoints. The source FACTR value was
    closedness (0=open, 1=closed), but preprocessing multiplied it directly by
    0.04 as if it were physical finger width.

    ``physical_width`` is the corrected Franka representation for future
    retrained checkpoints: each finger is 0 m closed and 0.04 m open.
    """
    gripper = float(np.clip(closedness, 0.0, 1.0))
    if encoding == "legacy_closedness":
        return gripper * 0.04
    if encoding == "physical_width":
        return (1.0 - gripper) * 0.04
    raise ValueError(f"unsupported gripper state encoding: {encoding!r}")


# ═══ Cameras ══════════════════════════════════════════════════════════════════
class ZedWristCamera:
    def __init__(self, device=6, width=1344, height=376, fps=60, open_retries=5):
        self._cap = None
        last_err = None
        for attempt in range(open_retries):
            self._cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self._cap.set(cv2.CAP_PROP_FPS, fps)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if self._cap.isOpened():
                break
            last_err = f"attempt {attempt+1}/{open_retries}"
            print(f"[cam] ZED-M /dev/video{device} not ready ({last_err}), retrying in 1s...")
            self._cap.release()
            self._cap = None
            time.sleep(1.0)
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError(f"Failed to open ZED-M at /dev/video{device} after {open_retries} retries")
        self._lock = threading.Lock()
        self._latest = None
        self._latest_ts = None
        # Keep enough 60 Hz frames to match the wrist image to the RealSense
        # exposure time instead of blindly combining two independently-latest
        # frames.
        self._frames = deque(maxlen=32)
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self):
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.005); continue
            h, w = frame.shape[:2]
            mono = frame[:, :w // 2].copy()
            with self._lock:
                self._latest = mono
                self._latest_ts = time.time()
                self._frames.append((self._latest_ts, mono))
            time.sleep(0.001)

    def get_frame(self):
        with self._lock:
            return self._latest, self._latest_ts

    def get_frame_nearest(self, target_arrival_ts):
        """Return the buffered frame whose local arrival time is nearest target."""
        with self._lock:
            if not self._frames:
                return None, None
            ts, frame = min(
                self._frames, key=lambda item: abs(item[0] - target_arrival_ts)
            )
            return frame, ts

    def release(self):
        self._running = False
        self._thread.join(timeout=2)
        self._cap.release()


class RealSenseCamera:
    def __init__(self, serial="241122302552", width=640, height=480, fps=30):
        import pyrealsense2 as rs
        self._rs = rs
        self._pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self._pipeline.start(config)
        self._lock = threading.Lock()
        self._latest = None
        self._latest_ts = None
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self):
        while self._running:
            try:
                frames = self._pipeline.wait_for_frames(2000)
                color = frames.get_color_frame()
                if color:
                    img = np.asanyarray(color.get_data())
                    img = cv2.resize(img, (672, 376))
                    with self._lock:
                        self._latest = img
                        self._latest_ts = time.time()
            except Exception:
                time.sleep(0.005)

    def get_frame(self):
        with self._lock:
            return self._latest, self._latest_ts

    def release(self):
        self._running = False
        self._thread.join(timeout=2)
        try:
            self._pipeline.stop()
        except Exception:
            pass


class ReplayCamera:
    """Replay frames from a recorded video, paced to real-time.

    Maps recorded epoch timestamps to host wall-clock so the existing main
    loop — which keys off time.time() and camera arrival timestamps — works
    unchanged.  Mirrors the RealSenseCamera / ZedWristCamera interface.
    """

    def __init__(self, video_path, ts_path, replay_epoch, recorded_t0,
                 target_size=None, name="replay"):
        self._cap = cv2.VideoCapture(str(video_path))
        if not self._cap.isOpened():
            raise RuntimeError(f"ReplayCamera: cannot open {video_path}")
        ts_data = np.load(str(ts_path))
        self._frame_ts = np.asarray(ts_data["timestamps"], dtype=np.float64)
        self._offset = replay_epoch - recorded_t0
        self._mapped_ts = self._frame_ts + self._offset
        self._target_size = target_size  # (width, height) or None
        self._name = name
        self._lock = threading.Lock()
        self._latest = None
        self._latest_ts = None
        self._frames = deque(maxlen=32)
        self._running = True
        self._exhausted = False
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self):
        frame_idx = 0
        total = len(self._mapped_ts)
        while self._running and frame_idx < total:
            target_ts = float(self._mapped_ts[frame_idx])
            now = time.time()
            if target_ts > now:
                time.sleep(min(target_ts - now, 0.05))
                continue
            ret, frame = self._cap.read()
            if not ret:
                break
            if self._target_size is not None:
                frame = cv2.resize(frame, self._target_size)
            with self._lock:
                self._latest = frame
                self._latest_ts = target_ts
                self._frames.append((target_ts, frame))
            frame_idx += 1
        if frame_idx >= total:
            self._exhausted = True

    def get_frame(self):
        with self._lock:
            return self._latest, self._latest_ts

    def get_frame_nearest(self, target_arrival_ts):
        with self._lock:
            if not self._frames:
                return None, None
            ts, frame = min(
                self._frames, key=lambda item: abs(item[0] - target_arrival_ts)
            )
            return frame, ts

    def release(self):
        self._running = False
        self._thread.join(timeout=2)
        self._cap.release()

    @property
    def exhausted(self):
        return self._exhausted


# ═══ Robot control (NUC DROID server) ════════════════════════════════════════
class RobotController:
    def __init__(self, host="101.6.90.111", port=4242):
        import zerorpc, msgpack, zerorpc.events
        @staticmethod
        def _patched_unpack(blob):
            unpacker = msgpack.Unpacker(raw=False, strict_map_key=False)
            unpacker.feed(blob)
            unpacked_msg = unpacker.unpack()
            try:
                header, name, args = unpacked_msg
            except Exception as e:
                raise Exception('invalid msg format "{0}": {1}'.format(unpacked_msg, e))
            if not isinstance(header, dict):
                header = {}
            return zerorpc.events.Event(name, args, None, header)
        zerorpc.events.Event.unpack = _patched_unpack
        try:
            self._client = zerorpc.Client(heartbeat=20, timeout=90)
            self._client.connect(f"tcp://{host}:{port}")
            st = self._client.get_controller_status()
            print(f"[robot] controller: {st['status']} | {st['status_reason']}")
            if st["status"] != "ready":
                print("[robot] launching controller...")
                try: self._client.kill_controller()
                except Exception: pass
                time.sleep(3)
                self._client.launch_controller()
                self._client.launch_robot()
                st = self._client.get_controller_status()
            if st["status"] != "ready":
                raise RuntimeError(
                    f"Controller not ready: {st.get('status')} | "
                    f"{st.get('status_reason', '')}"
                )
            try:
                self._client.get_gripper_position()
            except Exception as e:
                raise RuntimeError(f"gripper is not available: {e}") from e
            self._has_gripper = True
            self._connected = True
            self._history_clock_offset = None
            print("[robot] connected.")
        except Exception as e:
            failed_client = getattr(self, "_client", None)
            if failed_client is not None:
                try:
                    failed_client.close()
                except Exception:
                    pass
            self._client = None
            self._connected = False
            self._has_gripper = False
            raise RuntimeError(
                "live robot initialization failed; refusing to continue with "
                f"zero/fallback state: {e}"
            ) from e

    def get_joint_positions(self):
        if self._client is None: return None
        try:
            return np.array(self._client.get_joint_positions())[:7]
        except Exception as e:
            print(f"[robot] get_joint_positions error: {e}"); return None

    def get_joint_velocities(self):
        if self._client is None: return None
        try:
            return np.array(self._client.get_joint_velocities())[:7]
        except Exception as e:
            print(f"[robot] get_joint_velocities error: {e}"); return None

    def get_ee_pose(self):
        if self._client is None: return None
        try:
            return np.array(self._client.get_ee_pose())
        except Exception as e:
            print(f"[robot] get_ee_pose error: {e}"); return None

    def get_gripper_state(self):
        """Return DROID gripper position: 0=open, 1=closed."""
        if self._client is None or not self._has_gripper:
            raise RuntimeError("gripper client is not connected")
        try:
            return float(self._client.get_gripper_position())
        except Exception as e:
            raise RuntimeError(f"failed to read gripper position: {e}") from e

    def get_state_history(self, n=STATE_HISTORY_SAMPLES):
        """Return NUC 200 Hz state history with timestamps mapped to this host.

        The NUC records wall-clock timestamps.  Its clock may have a small
        offset from the inference host, so the first valid sample estimates
        that offset from the newest entry.  Later calls retain the smallest
        observed receive-minus-sample offset, which removes most RPC/sample
        age while avoiding per-frame timestamp jitter.
        """
        if self._client is None:
            raise RuntimeError("robot client is not connected")
        try:
            raw = self._client.get_state_history(int(n))
        except Exception as e:
            raise RuntimeError(f"failed to read NUC state history: {e}") from e
        received_at = time.time()
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            raise ValueError("NUC state history must be (timestamps, joints, gripper)")
        times, joints, gripper = raw
        times = np.asarray(times, dtype=np.float64)
        joints = np.asarray(joints, dtype=np.float64)
        gripper = np.asarray(gripper, dtype=np.float64)
        if times.ndim != 1 or joints.shape != (len(times), 7) or gripper.shape != (len(times),):
            raise ValueError(
                "invalid NUC state history shapes: "
                f"times={times.shape}, joints={joints.shape}, gripper={gripper.shape}"
            )
        if len(times) < 3:
            raise ValueError(f"NUC state history is still filling ({len(times)} samples)")
        if not (np.all(np.isfinite(times)) and np.all(np.isfinite(joints))
                and np.all(np.isfinite(gripper))):
            raise ValueError("NUC state history contains non-finite values")
        if np.any(np.diff(times) <= 0.0):
            raise ValueError("NUC state history timestamps are not strictly increasing")

        offset_candidate = received_at - float(times[-1])
        if self._history_clock_offset is None:
            self._history_clock_offset = offset_candidate
        else:
            self._history_clock_offset = min(
                self._history_clock_offset, offset_candidate
            )
        times = times + self._history_clock_offset
        newest_age = received_at - float(times[-1])
        if newest_age < -0.010 or newest_age > 0.100:
            raise ValueError(
                f"NUC state history is not current (newest age={newest_age:.3f}s)"
            )
        return times, joints, gripper, {
            "n": int(len(times)),
            "clock_offset_s": float(self._history_clock_offset),
            "newest_age_s": float(newest_age),
            "span_s": float(times[-1] - times[0]),
        }

    def add_waypoints(self, time_offsets, positions, max_speed=MAX_WAYPOINT_SPEED):
        """Send waypoint batch to NUC trajectory controller (joint space, 200Hz interpolation)."""
        if self._client is None:
            raise RuntimeError("robot client is not connected")
        try:
            self._client.add_waypoints(time_offsets, positions, float(max_speed))
        except Exception as e:
            raise RuntimeError(f"failed to add robot waypoint: {e}") from e

    def seed_current_pose_and_start_trajectory_controller(
        self,
        freq=CONTROLLER_FREQUENCY,
        max_startup_drift=STARTUP_MAX_DRIFT_RAD,
    ):
        """Start streaming while holding the measured pose from before startup.

        A previous rollout may leave a high-frequency interpolator or desired
        joint target behind on the NUC.  Starting a new controller without
        first seeding the current measured joints can therefore reactivate an
        old target before the first policy query.  Explicitly stop the old
        stream, latch the measured pose, seed DROID's impedance target with it,
        then start a fresh stream whose first waypoint is the same pose.
        """
        if self._client is None:
            raise RuntimeError("robot client is not connected")

        # Best-effort stop is needed because a clean first run may have no
        # trajectory controller yet, while a previous interrupted run may.
        try:
            self._client.stop_trajectory_controller()
        except Exception as exc:
            print(f"[robot] startup cleanup warning: {exc}")

        seed_joints = self.get_joint_positions()
        if seed_joints is None or seed_joints.shape != (7,) or not np.all(np.isfinite(seed_joints)):
            raise RuntimeError("cannot latch a valid measured joint pose before startup")
        print(
            "[robot] startup pose latched: "
            f"{np.array2string(seed_joints, precision=4, suppress_small=True)}"
        )

        try:
            # Same safe initialization used by the established Qwen path:
            # make the active impedance target equal to measured q before the
            # high-frequency trajectory thread is allowed to send anything.
            self._client.update_joints(seed_joints.tolist(), False, False)
        except Exception as exc:
            raise RuntimeError(f"failed to seed current joint target: {exc}") from exc
        time.sleep(STARTUP_SEED_SETTLE_S)

        after_seed = self.get_joint_positions()
        if after_seed is None:
            raise RuntimeError("lost joint state while verifying startup seed")
        seed_drift = float(np.max(np.abs(after_seed - seed_joints)))
        if seed_drift > max_startup_drift:
            raise RuntimeError(
                "robot moved while seeding startup pose: "
                f"max drift={seed_drift:.4f}rad > {max_startup_drift:.4f}rad"
            )

        try:
            self._client.start_trajectory_controller(float(freq))
            # Seed the new interpolator immediately.  With an empty/new
            # interpolator this is a stationary hold; with any stale state it
            # overwrites that state before policy actions are accepted.
            self._client.add_waypoints(
                [STARTUP_HOLD_OFFSET_S],
                [seed_joints.tolist()],
                float(MAX_WAYPOINT_SPEED),
            )
        except Exception as exc:
            try:
                self._client.stop_trajectory_controller()
            except Exception:
                pass
            raise RuntimeError(f"failed to start seeded trajectory controller: {exc}") from exc

        time.sleep(STARTUP_HOLD_SETTLE_S)
        after_start = self.get_joint_positions()
        if after_start is None:
            self.stop_trajectory_controller()
            raise RuntimeError("lost joint state while verifying trajectory startup")
        startup_drift = float(np.max(np.abs(after_start - seed_joints)))
        if startup_drift > max_startup_drift:
            self.stop_trajectory_controller()
            raise RuntimeError(
                "trajectory controller reactivated a stale target: "
                f"max drift={startup_drift:.4f}rad > {max_startup_drift:.4f}rad"
            )

        print(
            f"[robot] seeded trajectory controller @ {freq}Hz started; "
            f"startup drift={startup_drift:.4f}rad"
        )
        return seed_joints.copy(), startup_drift

    def update_gripper(self, pos):
        """Send gripper command in DROID space: 0.0=open, 1.0=close."""
        if self._client is None or not self._has_gripper:
            raise RuntimeError("gripper client is not connected")
        try:
            self._client.update_gripper(float(np.clip(pos, 0.0, 1.0)), False, False)
        except Exception as e:
            raise RuntimeError(f"failed to update gripper: {e}") from e

    def start_trajectory_controller(self, freq=CONTROLLER_FREQUENCY):
        if self._client is None:
            raise RuntimeError("robot client is not connected")
        try:
            self._client.start_trajectory_controller(float(freq))
            print(f"[robot] trajectory controller @ {freq}Hz started")
        except Exception as e:
            try:
                self._client.stop_trajectory_controller()
            except Exception:
                pass
            raise RuntimeError(f"failed to start trajectory controller: {e}") from e

    def stop_trajectory_controller(self):
        if self._client is None: return
        try:
            self._client.stop_trajectory_controller()
        except Exception:
            pass


class ReplayRobot:
    """Replay recorded follower state for offline pipeline testing.

    Serves joint positions, gripper state, and state history interpolated
    from follower_joints.npz at the current wall-clock position in the
    replay timeline.  Waypoints and gripper commands are logged only — no
    NUC connection, no robot motion.
    """

    def __init__(self, traj_dir, replay_epoch, recorded_t0):
        traj_dir = Path(traj_dir)
        fj = np.load(traj_dir / "follower_joints.npz")
        self._ts = np.asarray(fj["timestamps"], dtype=np.float64)
        self._joints = np.asarray(fj["joint_positions"], dtype=np.float64)
        self._gripper = np.asarray(fj["gripper_pos"], dtype=np.float64)
        # follower timestamps may be relative (start at 0); align to epoch
        if self._ts[0] < 1e6:
            self._ts = self._ts + recorded_t0
        self._offset = replay_epoch - recorded_t0
        self._mapped_ts = self._ts + self._offset
        self._exhausted = False

    def _interp_at_now(self, values):
        now = time.time()
        if now > self._mapped_ts[-1]:
            self._exhausted = True
            now = self._mapped_ts[-1]
        if now < self._mapped_ts[0]:
            now = self._mapped_ts[0]
        if values.ndim == 1:
            return float(np.interp(now, self._mapped_ts, values))
        return np.array([np.interp(now, self._mapped_ts, values[:, i])
                         for i in range(values.shape[1])], dtype=values.dtype)

    def get_joint_positions(self):
        return self._interp_at_now(self._joints)

    def get_gripper_state(self):
        return float(np.clip(self._interp_at_now(self._gripper), 0.0, 1.0))

    def get_state_history(self, n=STATE_HISTORY_SAMPLES):
        now = time.time()
        end_idx = int(np.searchsorted(self._mapped_ts, now, side="right"))
        start_idx = max(0, end_idx - n)
        if end_idx - start_idx < 3:
            start_idx = max(0, end_idx - 3)
        times = self._mapped_ts[start_idx:end_idx].copy()
        joints = self._joints[start_idx:end_idx].copy()
        gripper = self._gripper[start_idx:end_idx].copy()
        if len(times) < 3:
            raise ValueError("replay state history has too few samples")
        return times, joints, gripper, {
            "n": int(len(times)),
            "clock_offset_s": 0.0,
            "newest_age_s": float(now - times[-1]),
            "span_s": float(times[-1] - times[0]),
        }

    def add_waypoints(self, time_offsets, positions, max_speed=MAX_WAYPOINT_SPEED):
        positions = np.asarray(positions)
        print(f"[replay] add_waypoints: {len(time_offsets)} waypoints, "
              f"offsets={time_offsets[0]:.3f}..{time_offsets[-1]:.3f}s, "
              f"max_speed={max_speed}")
        for i, (off, wp) in enumerate(zip(time_offsets, positions)):
            print(f"  [{i}] t+{off:.3f}s  joints={np.array2string(wp, precision=3)}")

    def update_gripper(self, pos, *args, **kwargs):
        print(f"[replay] update_gripper: {pos:.3f}")

    def seed_current_pose_and_start_trajectory_controller(
        self, freq=CONTROLLER_FREQUENCY, max_startup_drift=STARTUP_MAX_DRIFT_RAD
    ):
        seed = self._joints[0].copy()
        print(f"[replay] seed_current_pose: joints={np.array2string(seed, precision=3)}")
        return seed, 0.0

    def stop_trajectory_controller(self):
        pass

    @property
    def exhausted(self):
        return self._exhausted


class ReplayRobotWithNuc:
    """Replay recorded observations for the policy, but execute on the real robot.

    State history (for policy input) comes from the recording, so the model
    sees the same observations it would in deployment.  Joint positions,
    waypoints, and gripper commands go to the real RobotController via NUC.
    """

    def __init__(self, traj_dir, replay_epoch, recorded_t0, nuc_host, nuc_port):
        self._replay = ReplayRobot(traj_dir, replay_epoch, recorded_t0)
        self._nuc = RobotController(host=nuc_host, port=nuc_port)

    def get_state_history(self, n=STATE_HISTORY_SAMPLES):
        return self._replay.get_state_history(n)

    def get_joint_positions(self):
        return self._nuc.get_joint_positions()

    def get_gripper_state(self):
        return self._nuc.get_gripper_state()

    def add_waypoints(self, time_offsets, positions, max_speed=MAX_WAYPOINT_SPEED):
        return self._nuc.add_waypoints(time_offsets, positions, max_speed)

    def update_gripper(self, *a, **kw):
        return self._nuc.update_gripper(*a, **kw)

    def seed_current_pose_and_start_trajectory_controller(
        self, freq=CONTROLLER_FREQUENCY, max_startup_drift=STARTUP_MAX_DRIFT_RAD
    ):
        return self._nuc.seed_current_pose_and_start_trajectory_controller(
            freq, max_startup_drift
        )

    def stop_trajectory_controller(self):
        return self._nuc.stop_trajectory_controller()

    @property
    def exhausted(self):
        return self._replay.exhausted


# ═══ Helpers ═════════════════════════════════════════════════════════════════
def resize_to_model(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return np.asarray(Image.fromarray(img_rgb).resize(MODEL_IMAGE_SIZE))


def _interp_history(times, values, query_times):
    """Column-wise linear interpolation with strict history coverage."""
    times = np.asarray(times, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    query_times = np.asarray(query_times, dtype=np.float64)
    if query_times.min() < times[0] or query_times.max() > times[-1]:
        raise ValueError(
            "state history does not cover requested camera-aligned interval: "
            f"history=[{times[0]:.6f},{times[-1]:.6f}], "
            f"requested=[{query_times.min():.6f},{query_times.max():.6f}]"
        )
    if values.ndim == 1:
        return np.interp(query_times, times, values)
    return np.stack(
        [np.interp(query_times, times, values[:, col])
         for col in range(values.shape[1])],
        axis=1,
    )


def build_training_aligned_state(
    times,
    joints,
    gripper,
    t_obs,
    dt,
    state_norm,
    fk_solver,
    gripper_state_encoding="legacy_closedness",
    gripper_state_override=None,
    proprioceptive_latency=PROPRIOCEPTIVE_LATENCY,
    gripper_obs_latency=GRIPPER_OBS_LATENCY,
):
    """Recreate the training 25-D state at a camera exposure timestamp.

    Training first synchronized qpos to the camera timeline, then computed
    qvel from adjacent 15 Hz qpos samples.  Live inference must therefore not
    mix an old camera frame with the newest joint snapshot or use the
    controller's instantaneous velocity estimate.
    """
    sample_offsets = np.array([-dt, 0.0, dt], dtype=np.float64)
    joint_query_times = float(t_obs) + sample_offsets + proprioceptive_latency
    joints_3 = _interp_history(times, joints, joint_query_times)

    if gripper_state_override is None:
        gripper = np.asarray(gripper, dtype=np.float64)
        if np.any(gripper < -0.1):
            raise ValueError("NUC gripper history contains unavailable (-1) sentinel")
        gripper_query_times = float(t_obs) + sample_offsets + gripper_obs_latency
        gripper_3 = _interp_history(times, gripper, gripper_query_times)
    else:
        gripper_3 = np.full(3, float(gripper_state_override), dtype=np.float64)

    fingers_3 = np.asarray(
        [gripper_closedness_to_policy_finger(v, gripper_state_encoding)
         for v in gripper_3],
        dtype=np.float64,
    )
    qpos_3 = np.concatenate(
        [joints_3, np.repeat(fingers_3[:, None], 2, axis=1)], axis=1
    )
    qpos = qpos_3[1]
    # Same central finite difference as the training preprocessing, including
    # the two finger dimensions.  The denominator is the real 2*dt interval.
    qvel = (qpos_3[2] - qpos_3[0]) / (2.0 * dt)

    if fk_solver is None:
        raise ValueError("fk_solver is required for training-compatible TCP state")
    tcp_pos, tcp_quat = fk_solver.fk(qpos[:7])
    tcp_quat = np.asarray(tcp_quat, dtype=np.float64)

    if state_norm is not None:
        smin = np.asarray(state_norm["min"], dtype=np.float64)
        smax = np.asarray(state_norm["max"], dtype=np.float64)
        quat_reference = 0.5 * (smin[21:25] + smax[21:25])
        if float(np.dot(tcp_quat, quat_reference)) < 0.0:
            tcp_quat = -tcp_quat
    tcp = np.concatenate([tcp_pos, tcp_quat])
    raw_state = np.concatenate([qpos, qvel, tcp]).astype(np.float32)

    state = raw_state
    if state_norm is not None:
        smin = np.asarray(state_norm["min"], dtype=np.float32)
        smax = np.asarray(state_norm["max"], dtype=np.float32)
        state = np.clip(state, smin, smax)
        state = 2.0 * (state - smin) / np.clip(smax - smin, 1e-8, None) - 1.0

    diagnostics = {
        "t_obs": float(t_obs),
        "history_start": float(times[0]),
        "history_end": float(times[-1]),
        "history_before_s": float(t_obs - times[0]),
        "history_after_s": float(times[-1] - t_obs),
        "qvel_norm": float(np.linalg.norm(qvel)),
        "gripper_closedness": float(gripper_3[1]),
        "finger_feature": float(fingers_3[1]),
    }
    return state.astype(np.float32), raw_state, diagnostics


def ee_pose_to_joints(ik_solver, ee_pose_6, seed_joints):
    """Convert absolute EE pose [x,y,z,rx,ry,rz] (euler XYZ) to 7-DOF joint angles via IK.

    Args:
        ik_solver: FR3IKSolver instance
        ee_pose_6: [x,y,z,rx,ry,rz] absolute target (meters, radians)
        seed_joints: current 7-DOF joint angles for IK warm start

    Returns:
        np.ndarray [7] joint angles clamped to safety limits
    """
    joints = ik_solver.solve(
        target_pos=ee_pose_6[:3],
        target_euler_xyz=ee_pose_6[3:6],
        seed_joints=seed_joints,
    )
    return np.clip(joints, JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH)


def ee_target_rotation_error(ik_solver, ee_pose_6, current_joints):
    """Geodesic target/current rotation error using the training XYZ convention."""
    _, current_quat_wxyz = ik_solver.fk(current_joints)
    target_quat_xyzw = SciPyRotation.from_euler("XYZ", ee_pose_6[3:6]).as_quat()
    target_quat_wxyz = np.array(
        [target_quat_xyzw[3], *target_quat_xyzw[:3]], dtype=np.float64
    )
    # Keep both quaternions in wxyz.  Mixing current wxyz with target xyzw
    # turns harmless Euler +/-pi branch changes into false ~3 rad failures.
    dot = abs(float(np.dot(current_quat_wxyz, target_quat_wxyz)))
    return 2.0 * np.arccos(np.clip(dot, 0.0, 1.0))


def analyze_normalized_action_saturation(
    normalized_action_chunk,
    threshold=ACTION_SATURATION_THRESHOLD,
    run_length=ACTION_SATURATION_RUN_LENGTH,
    pose_dims=NORMALIZED_POSE_DIMS,
):
    """Find checkpoint-boundary touches and consecutive runs in pose output.

    Saturation is defined strictly as ``abs(value) > threshold``.  Only pose
    dimensions are inspected; the gripper dimension is intentionally ignored.
    """
    chunk = np.asarray(normalized_action_chunk, dtype=np.float64)
    if chunk.ndim != 2 or chunk.shape[1] < pose_dims:
        raise ValueError(
            f"invalid normalized action chunk shape {chunk.shape}; "
            f"expected [time, >= {pose_dims}]"
        )
    if not np.all(np.isfinite(chunk[:, :pose_dims])):
        raise ValueError("normalized pose action contains NaN or Inf")
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("saturation threshold must be finite and non-negative")
    if run_length < 1:
        raise ValueError("saturation run length must be positive")

    dim_names = ("x", "y", "z", "rx", "ry", "rz")
    saturated = np.abs(chunk[:, :pose_dims]) > float(threshold)
    touches = []
    runs = []
    for dim in range(pose_dims):
        indices = np.flatnonzero(saturated[:, dim])
        if indices.size == 0:
            continue
        touches.append({
            "dimension": int(dim),
            "name": dim_names[dim] if dim < len(dim_names) else f"pose_{dim}",
            "indices": [int(index) for index in indices],
            "values": [float(chunk[index, dim]) for index in indices],
        })

        run_start = 0
        for split in range(1, indices.size + 1):
            at_end = split == indices.size
            if not at_end and indices[split] == indices[split - 1] + 1:
                continue
            run_indices = indices[run_start:split]
            if run_indices.size >= run_length:
                start_index = int(run_indices[0])
                end_index = int(run_indices[-1])
                runs.append({
                    "dimension": int(dim),
                    "name": dim_names[dim] if dim < len(dim_names) else f"pose_{dim}",
                    "start_index": start_index,
                    "end_index": end_index,
                    "length": int(run_indices.size),
                    "values": [
                        float(chunk[index, dim]) for index in run_indices
                    ],
                })
            run_start = split

    return {
        "threshold": float(threshold),
        "run_length": int(run_length),
        "pose_dims": int(pose_dims),
        "touches": touches,
        "runs": runs,
    }


def _format_saturation_runs(runs):
    return "; ".join(
        f"{run['name']}[{run['start_index']}:{run['end_index'] + 1}] "
        f"({run['length']} consecutive)"
        for run in runs
    )


def _format_saturation_touches(touches):
    return "; ".join(
        f"{touch['name']} indices={touch['indices']}"
        for touch in touches
    )


def _policy_gripper_command(gripper_value, current_command):
    """Resolve one policy gripper value to the DROID command convention."""
    if float(gripper_value) < -0.1:
        return 1.0  # open
    if float(gripper_value) > 0.1:
        return 0.0  # close
    return float(current_command)


def skipped_gripper_transition_indices(
    action_chunk,
    start_index,
    current_gripper_command,
):
    """Return gripper transitions that would be discarded before start_index."""
    state = float(current_gripper_command)
    skipped = []
    for index, action in enumerate(np.asarray(action_chunk)):
        new_state = _policy_gripper_command(action[6], state)
        if new_state != state:
            if index < int(start_index):
                skipped.append(index)
            state = new_state
    return skipped


def select_temporally_fresh_action_suffix(
    action_chunk,
    current_tcp_position,
    t_obs,
    activation_time,
    dt,
    current_gripper_command,
    max_execution_steps=EXECUTION_STEPS,
    max_start_translation=MAX_CHUNK_START_TRANSLATION,
    stale_threshold=ACTION_EXEC_LATENCY,
):
    """Select a time-fresh suffix and use space only as a safety check.

    A policy action at index k belongs to t_obs + k*dt.  Inference and pending
    latency may make a prefix stale, but spatial nearest-neighbour search must
    not decide task phase: a later pose can be spatially close while lying
    across a grasp/release event.  Time chooses the first usable index; the
    live TCP distance is reported for diagnostics only.  Executable safety is
    provided by the consecutive joint-waypoint limiter, not by rejecting an
    EE chunk before IK.
    """
    action_chunk = np.asarray(action_chunk, dtype=np.float64)
    current_tcp_position = np.asarray(current_tcp_position, dtype=np.float64)
    if action_chunk.ndim != 2 or action_chunk.shape[1] != ACTION_DIM:
        raise ValueError(f"invalid action chunk shape {action_chunk.shape}")
    if current_tcp_position.shape != (3,) or not np.all(np.isfinite(current_tcp_position)):
        raise ValueError("current_tcp_position must be a finite 3-D vector")
    if max_execution_steps < 1:
        raise ValueError("max_execution_steps must be positive")
    if not np.isfinite(t_obs) or not np.isfinite(activation_time):
        raise ValueError("t_obs and activation_time must be finite")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be positive and finite")
    if stale_threshold < 0.0:
        raise ValueError("stale_threshold must be non-negative")

    action_times = float(t_obs) + np.arange(
        action_chunk.shape[0], dtype=np.float64
    ) * float(dt)
    start_index = int(
        np.searchsorted(
            action_times,
            float(activation_time) + float(stale_threshold),
            side="right",
        )
    )
    if start_index >= action_chunk.shape[0]:
        raise ValueError(
            f"all {action_chunk.shape[0]} policy actions expired by time; "
            f"age={activation_time - t_obs:.3f}s"
        )

    skipped_transitions = skipped_gripper_transition_indices(
        action_chunk,
        start_index,
        current_gripper_command,
    )
    if skipped_transitions:
        print(
            "[schedule] WARNING: time-expired prefix crosses gripper "
            f"transition(s) at indices {skipped_transitions}; continuing "
            "with the time-selected suffix"
        )

    start_translation = float(
        np.linalg.norm(
            action_chunk[start_index, :3] - current_tcp_position
        )
    )
    if start_translation > max_start_translation:
        print(
            "[schedule] WARNING: "
            f"first time-fresh policy target index={start_index} is "
            f"{start_translation:.3f}m from live TCP, "
            f"above {max_start_translation:.3f}m diagnostic threshold; "
            "continuing with joint clipping"
        )
    end_index = min(
        start_index + int(max_execution_steps), action_chunk.shape[0]
    )
    indices = np.arange(start_index, end_index, dtype=np.int64)
    return indices, start_translation


def action_chunk_to_joint_waypoints(
    ik_solver,
    action_chunk,
    current_joints,
    max_waypoint_jump=MAX_IK_WAYPOINT_JUMP,
    max_waypoint_step=MAX_JOINT_WAYPOINT_STEP,
    return_diagnostics=False,
):
    """Solve and rate-limit one absolute-EE chunk into joint waypoints.

    QwenFast sends a whole chunk to the NUC interpolator at once.  MAM must do
    the same after converting absolute EE poses through IK.  Seeding each IK
    solve from the preceding executable waypoint preserves the branch.

    The limit is applied between consecutive executable waypoints, starting
    from the live joint state measured at chunk activation.  Applying every
    target around the same activation state incorrectly limits an entire
    chunk to one 0.05-rad move, so the next observation still looks like the
    beginning of the task and the policy repeats its startup action.

    A single scale factor is applied to all seven joints when a step exceeds
    the limit.  This preserves the IK joint-space direction while guaranteeing
    that no joint moves more than ``max_waypoint_step`` in one waypoint.
    """
    action_chunk = np.asarray(action_chunk, dtype=np.float64)
    current_joints = np.asarray(current_joints, dtype=np.float64)
    if action_chunk.ndim != 2 or action_chunk.shape[1] != ACTION_DIM:
        raise ValueError(f"invalid action chunk shape {action_chunk.shape}")
    if current_joints.shape != (7,) or not np.all(np.isfinite(current_joints)):
        raise ValueError("current_joints must be a finite 7-D vector")
    if not np.isfinite(max_waypoint_step) or max_waypoint_step <= 0.0:
        raise ValueError("max_waypoint_step must be positive and finite")

    previous_executable = current_joints.copy()
    waypoints = []
    raw_waypoints = []
    clipped_masks = []
    scale_factors = []
    requested_step_deltas = []
    for ee in action_chunk:
        raw_target = ee_pose_to_joints(
            ik_solver, ee[:6], previous_executable
        )
        requested_delta = raw_target - previous_executable
        requested_max = float(np.max(np.abs(requested_delta)))
        scale = min(
            1.0,
            float(max_waypoint_step) / max(requested_max, 1e-12),
        )
        target = previous_executable + scale * requested_delta
        clipped_mask = (
            (scale < 1.0)
            & (np.abs(requested_delta) > 1e-12)
        )
        raw_waypoints.append(raw_target)
        waypoints.append(target)
        clipped_masks.append(clipped_mask)
        scale_factors.append(scale)
        requested_step_deltas.append(requested_delta)
        # Follow the branch that the robot will actually execute, rather than
        # seeding the next solve from an unreachable unclipped target.
        previous_executable = target

    waypoints = np.stack(waypoints).astype(np.float64)
    raw_waypoints = np.stack(raw_waypoints).astype(np.float64)
    clipped_mask = np.stack(clipped_masks).astype(bool)
    scale_factors = np.asarray(scale_factors, dtype=np.float64)
    requested_step_deltas = np.stack(requested_step_deltas).astype(np.float64)
    executed_step_deltas = np.diff(
        np.vstack([current_joints[None, :], waypoints]), axis=0
    )
    if not return_diagnostics:
        return waypoints
    return waypoints, {
        "raw_joint_waypoints": raw_waypoints,
        "clipped_mask": clipped_mask,
        "scale_factors": scale_factors,
        "clip_limit_rad": float(max_waypoint_step),
        "clipped_joint_elements": int(np.count_nonzero(clipped_mask)),
        "clipped_waypoints": int(np.count_nonzero(scale_factors < 1.0)),
        "total_joint_elements": int(clipped_mask.size),
        "max_raw_delta_from_current_rad": float(
            np.max(np.abs(raw_waypoints - current_joints[None, :]))
        ),
        "max_executed_delta_from_current_rad": float(
            np.max(np.abs(waypoints - current_joints[None, :]))
        ),
        "max_requested_waypoint_step_rad": float(
            np.max(np.abs(requested_step_deltas))
        ),
        "max_executed_waypoint_step_rad": float(
            np.max(np.abs(executed_step_deltas))
        ),
        "min_waypoint_scale_factor": float(np.min(scale_factors)),
        "max_raw_ik_waypoint_jump_rad": float(
            max(
                np.max(np.abs(raw_waypoints[0] - current_joints)),
                np.max(np.abs(np.diff(raw_waypoints, axis=0)))
                if len(raw_waypoints) > 1 else 0.0,
            )
        ),
        "raw_ik_jump_diagnostic_threshold_rad": float(max_waypoint_jump),
    }


# ═══ Logger ══════════════════════════════════════════════════════════════════
class RolloutLogger:
    def __init__(self, outdir, dry_run, run_config=None):
        self.outdir = Path(outdir)
        for sub in ("wrist_raw", "third_raw", "wrist_model", "third_model", "actions", "queries"):
            (self.outdir / sub).mkdir(parents=True, exist_ok=True)
        self.dry_run = dry_run
        self.run_config = run_config or {}
        self.step_log = []
        self._obs_counter = 0
        self._query_count = 0
        self._query_lock = threading.Lock()
        self.video_w, self.video_h = 672 + 672, 376
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        self.video_path = self.outdir / "video.avi"
        self.writer = cv2.VideoWriter(str(self.video_path), fourcc, INFERENCE_CADENCE_HZ,
                                      (self.video_w, self.video_h))
        self.input_w, self.input_h = MODEL_IMAGE_SIZE[0] * 2, MODEL_IMAGE_SIZE[1]
        self.input_path = self.outdir / "input.avi"
        self.input_writer = cv2.VideoWriter(str(self.input_path), fourcc, INFERENCE_CADENCE_HZ,
                                            (self.input_w, self.input_h))
        self.zedm_path = self.outdir / "zedm.avi"
        self.realsense_path = self.outdir / "realsense.avi"
        self.zedm_writer = None
        self.realsense_writer = None
        print(f"[logger] output: {self.outdir}")

    def log_step(self, step, wrist_raw, third_raw, wrist_model, third_model,
                 action=None, gt_state=None, is_query=False, t_obs=None,
                 source_query_id=None, source_action_index=None):
        idx = self._obs_counter
        if wrist_raw is not None:
            cv2.imwrite(str(self.outdir / "wrist_raw" / f"{idx:06d}.jpg"), wrist_raw)
            cv2.imwrite(str(self.outdir / "third_raw" / f"{idx:06d}.jpg"), third_raw)
        if wrist_model is not None and third_model is not None:
            if is_query:
                cv2.imwrite(str(self.outdir / "wrist_model" / f"{idx:06d}.jpg"),
                            cv2.cvtColor(wrist_model, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(self.outdir / "third_model" / f"{idx:06d}.jpg"),
                            cv2.cvtColor(third_model, cv2.COLOR_RGB2BGR))
            inp = np.zeros((self.input_h, self.input_w, 3), dtype=np.uint8)
            inp[:, :MODEL_IMAGE_SIZE[0]] = cv2.cvtColor(wrist_model, cv2.COLOR_RGB2BGR)
            inp[:, MODEL_IMAGE_SIZE[0]:] = cv2.cvtColor(third_model, cv2.COLOR_RGB2BGR)
            self.input_writer.write(inp)
        if action is not None:
            np.save(self.outdir / "actions" / f"step_{step:06d}_action.npy", action)
        if gt_state is not None:
            np.save(self.outdir / "actions" / f"step_{step:06d}_state.npy", gt_state)
        if wrist_raw is not None:
            if self.zedm_writer is None:
                h, w = wrist_raw.shape[:2]
                self.zedm_writer = cv2.VideoWriter(str(self.zedm_path), cv2.VideoWriter_fourcc(*"MJPG"), INFERENCE_CADENCE_HZ, (w, h))
            self.zedm_writer.write(wrist_raw)
        if third_raw is not None:
            if self.realsense_writer is None:
                h, w = third_raw.shape[:2]
                self.realsense_writer = cv2.VideoWriter(str(self.realsense_path), cv2.VideoWriter_fourcc(*"MJPG"), INFERENCE_CADENCE_HZ, (w, h))
            self.realsense_writer.write(third_raw)
        if wrist_raw is not None and third_raw is not None:
            canvas = np.zeros((self.video_h, self.video_w, 3), dtype=np.uint8)
            wh, ww = wrist_raw.shape[:2]
            th, tw = third_raw.shape[:2]
            canvas[:min(wh, self.video_h), :min(ww, self.video_w)] = wrist_raw[:self.video_h, :self.video_w]
            canvas[:min(th, self.video_h), ww:ww+min(tw, self.video_w-ww)] = third_raw[:self.video_h, :min(tw, self.video_w-ww)]
            self.writer.write(canvas)
        self._obs_counter += 1
        entry = {"step": step, "ts": time.time(), "is_query": is_query}
        if t_obs is not None: entry["t_obs"] = float(t_obs)
        if source_query_id is not None: entry["source_query_id"] = int(source_query_id)
        if source_action_index is not None:
            entry["source_action_index"] = int(source_action_index)
        self.step_log.append(entry)

    def log_query_input(self, query_id, step, t_obs, wrist_model, third_model, state,
                        raw_state=None, alignment=None):
        prefix = self.outdir / "queries" / f"query_{query_id:06d}"
        np.save(Path(f"{prefix}_wrist.npy"), np.asarray(wrist_model).copy())
        np.save(Path(f"{prefix}_third.npy"), np.asarray(third_model).copy())
        np.save(Path(f"{prefix}_state.npy"), np.asarray(state).copy())
        if raw_state is not None:
            np.save(Path(f"{prefix}_state_raw.npy"), np.asarray(raw_state).copy())
        meta = {
            "query_id": int(query_id), "step": int(step), "t_obs": float(t_obs),
            "image_order": ["third_person", "wrist"], "color_space": "RGB",
            "state_shape": list(np.asarray(state).shape),
        }
        if raw_state is not None:
            meta["raw_state_shape"] = list(np.asarray(raw_state).shape)
        if alignment is not None:
            meta["alignment"] = alignment
        Path(f"{prefix}_request.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        with self._query_lock:
            self._query_count += 1

    def log_query_response(self, query_id, action_chunk, request_started_at,
                           response_received_at, normalized_action_chunk=None,
                           error=None):
        prefix = self.outdir / "queries" / f"query_{query_id:06d}"
        meta = {
            "query_id": int(query_id),
            "latency_s": float(response_received_at - request_started_at),
        }
        if action_chunk is not None:
            chunk = np.asarray(action_chunk).copy()
            np.save(Path(f"{prefix}_action_chunk.npy"), chunk)
            meta.update({"output_shape": list(chunk.shape), "output_min": float(chunk.min()), "output_max": float(chunk.max())})
        if normalized_action_chunk is not None:
            normalized_chunk = np.asarray(normalized_action_chunk).copy()
            np.save(
                Path(f"{prefix}_normalized_action_chunk.npy"),
                normalized_chunk,
            )
            saturation = analyze_normalized_action_saturation(normalized_chunk)
            meta.update({
                "normalized_output_shape": list(normalized_chunk.shape),
                "normalized_output_min": float(normalized_chunk.min()),
                "normalized_output_max": float(normalized_chunk.max()),
                "normalized_pose_output_min": float(
                    normalized_chunk[:, :NORMALIZED_POSE_DIMS].min()
                ),
                "normalized_pose_output_max": float(
                    normalized_chunk[:, :NORMALIZED_POSE_DIMS].max()
                ),
                "normalized_action_saturation": saturation,
            })
        if error is not None:
            meta["error"] = str(error)
        Path(f"{prefix}_response.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def log_chunk_schedule(
        self,
        query_id,
        source_indices,
        current_joints,
        joint_waypoints,
        joint_clip,
    ):
        """Persist raw IK targets and the joint targets actually submitted."""
        prefix = self.outdir / "queries" / f"query_{query_id:06d}"
        raw_waypoints = np.asarray(joint_clip["raw_joint_waypoints"]).copy()
        executed_waypoints = np.asarray(joint_waypoints).copy()
        clipped_mask = np.asarray(joint_clip["clipped_mask"], dtype=bool).copy()
        scale_factors = np.asarray(joint_clip["scale_factors"]).copy()
        np.save(Path(f"{prefix}_raw_ik_joint_waypoints.npy"), raw_waypoints)
        np.save(
            Path(f"{prefix}_executed_joint_waypoints.npy"),
            executed_waypoints,
        )
        np.save(Path(f"{prefix}_joint_clip_mask.npy"), clipped_mask)
        np.save(Path(f"{prefix}_joint_step_scale_factors.npy"), scale_factors)
        meta = {
            "query_id": int(query_id),
            "source_action_indices": [int(index) for index in source_indices],
            "clip_reference": (
                "previous_executed_waypoint_starting_at_live_activation"
            ),
            "clip_limit_rad": float(joint_clip["clip_limit_rad"]),
            "activation_joints": [float(v) for v in current_joints],
            "raw_joint_waypoints_shape": list(raw_waypoints.shape),
            "executed_joint_waypoints_shape": list(executed_waypoints.shape),
            "clipped_joint_elements": int(joint_clip["clipped_joint_elements"]),
            "clipped_waypoints": int(joint_clip["clipped_waypoints"]),
            "total_joint_elements": int(joint_clip["total_joint_elements"]),
            "max_raw_delta_from_current_rad": float(
                joint_clip["max_raw_delta_from_current_rad"]
            ),
            "max_executed_delta_from_current_rad": float(
                joint_clip["max_executed_delta_from_current_rad"]
            ),
            "max_requested_waypoint_step_rad": float(
                joint_clip["max_requested_waypoint_step_rad"]
            ),
            "max_executed_waypoint_step_rad": float(
                joint_clip["max_executed_waypoint_step_rad"]
            ),
            "min_waypoint_scale_factor": float(
                joint_clip["min_waypoint_scale_factor"]
            ),
        }
        Path(f"{prefix}_schedule.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

    def save_meta(self, max_steps):
        meta = {
            "mode": "mam_franka", "framework": "stpm_mam_diffusion_policy",
            "inference_cadence_hz": INFERENCE_CADENCE_HZ,
            "obs_horizon": OBS_HORIZON, "act_horizon": ACT_HORIZON, "pred_horizon": PRED_HORIZON,
            "action_dim": ACTION_DIM, "obs_state_dim": OBS_STATE_DIM,
            "image_size": list(MODEL_IMAGE_SIZE),
            "max_steps": max_steps, "dry_run": self.dry_run,
            "completed_steps": len(self.step_log),
        }
        meta.update(self.run_config)
        (self.outdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        np.save(self.outdir / "step_log.npy", np.array(self.step_log, dtype=object))

    def close(self):
        self.writer.release()
        self.input_writer.release()
        if self.zedm_writer: self.zedm_writer.release()
        if self.realsense_writer: self.realsense_writer.release()
        print(f"[logger] video: {self.video_path}, observations: {self._obs_counter}")


# ═══ Main ════════════════════════════════════════════════════════════════════
def main():
    global INFERENCE_CADENCE_HZ, EXECUTION_STEPS, CONTROLLER_FREQUENCY
    global ROBOT_ACTION_LATENCY, MAX_WAYPOINT_SPEED
    global WRIST_CAMERA_LATENCY, THIRD_CAMERA_LATENCY, DT_STEP

    ap = argparse.ArgumentParser()
    ap.add_argument("--nuc_host", default="101.6.90.111")
    ap.add_argument("--nuc_port", type=int, default=4242)
    ap.add_argument("--policy_host", default="127.0.0.1")
    ap.add_argument("--policy_port", type=int, default=10095)
    ap.add_argument("--zed_device", type=int, default=None)
    ap.add_argument("--rs_serial", default=None)
    ap.add_argument("--max_steps", type=int, default=500)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--replay_dir", default=None,
                    help="offline replay: path to factr traj dir (e.g. data/pick_up_72320/traj_004)")
    ap.add_argument("--replay_send_to_nuc", action="store_true",
                    help="replay mode: send model waypoints to real robot via NUC (default: log only)")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--checkpoint_path", default=None)
    ap.add_argument("--state_norm_path", default=None,
                    help="path to state_norm_stats.json with state_min/state_max for normalization")
    ap.add_argument("--cadence_hz", type=float, default=15.0)
    ap.add_argument("--execution_steps", type=int, default=EXECUTION_STEPS)
    ap.add_argument("--controller_frequency", type=float, default=200.0)
    ap.add_argument("--robot_action_latency", type=float, default=0.20)
    ap.add_argument("--max_waypoint_speed", type=float, default=2.0)
    ap.add_argument(
        "--latency_aware_ts",
        action="store_true",
        help=(
            "drop a returned/buffered MAM chunk prefix by observation-time "
            "index, validate the first fresh action against live TCP, and "
            "rebase the remaining suffix"
        ),
    )
    ap.add_argument(
        "--action_stale_threshold",
        type=float,
        default=ACTION_EXEC_LATENCY,
        help=(
            "discard actions whose observation-anchored target time is not "
            "this many seconds in the future"
        ),
    )
    ap.add_argument("--wrist_camera_latency", type=float, default=0.084)
    ap.add_argument("--third_camera_latency", type=float, default=0.08)
    ap.add_argument("--proprioceptive_latency", type=float, default=PROPRIOCEPTIVE_LATENCY)
    ap.add_argument("--gripper_obs_latency", type=float, default=GRIPPER_OBS_LATENCY)
    ap.add_argument("--max_camera_sync_error", type=float, default=MAX_CAMERA_SYNC_ERROR)
    ap.add_argument(
        "--gripper_feedback_mode",
        choices=("frozen", "live"),
        default="live",
        help=(
            "gripper state exposed to the MAM policy: frozen keeps the startup "
            "position to break the observed open/close feedback oscillation; "
            "live uses measured-position feedback (default: live)"
        ),
    )
    ap.add_argument(
        "--gripper_state_encoding",
        choices=("legacy_closedness", "physical_width"),
        default="legacy_closedness",
        help=(
            "finger state representation expected by the checkpoint: "
            "legacy_closedness matches existing liyanbang 50k/100k training; "
            "physical_width is for future checkpoints retrained with corrected "
            "Franka finger widths (default: legacy_closedness)"
        ),
    )
    args = ap.parse_args()
    if not 1 <= args.execution_steps <= ACT_HORIZON:
        ap.error(f"--execution_steps must be in [1, {ACT_HORIZON}]")
    if args.cadence_hz <= 0.0:
        ap.error("--cadence_hz must be positive")
    if args.max_camera_sync_error <= 0.0:
        ap.error("--max_camera_sync_error must be positive")
    if args.max_waypoint_speed <= 0.0:
        ap.error("--max_waypoint_speed must be positive")

    INFERENCE_CADENCE_HZ = args.cadence_hz
    EXECUTION_STEPS = args.execution_steps
    CONTROLLER_FREQUENCY = args.controller_frequency
    ROBOT_ACTION_LATENCY = args.robot_action_latency
    MAX_WAYPOINT_SPEED = args.max_waypoint_speed
    WRIST_CAMERA_LATENCY = args.wrist_camera_latency
    THIRD_CAMERA_LATENCY = args.third_camera_latency
    DT_STEP = 1.0 / INFERENCE_CADENCE_HZ

    print(f"[main] MAM inference: cadence={INFERENCE_CADENCE_HZ}Hz exec_steps={EXECUTION_STEPS}")

    # ── Load state normalization stats ──
    state_norm = None
    if args.state_norm_path:
        with open(args.state_norm_path) as sf:
            sd = json.load(sf)
        state_norm = {"min": sd["state_min"], "max": sd["state_max"]}
        if len(state_norm["min"]) != OBS_STATE_DIM or len(state_norm["max"]) != OBS_STATE_DIM:
            ap.error(f"state normalization stats must have {OBS_STATE_DIM} dimensions")
        print(f"[main] loaded state norm stats from {args.state_norm_path}")
    else:
        print("[main] state normalization will be read from MAM server metadata")

    # ── Initialize IK solver (EE pose → joint angles) ──
    ik_solver = None
    if not args.dry_run:
        print("[main] initializing FR3 IK solver...")
        ik_solver = FR3IKSolver()
        print("[main] IK solver ready")
    print("[main] connecting MAM policy server...")
    client = WebsocketClientPolicy(host=args.policy_host, port=args.policy_port)
    server_metadata = client.get_server_metadata()
    print(f"[main] policy server: {server_metadata}")
    expected_metadata = {
        "env": "franka_real_mam",
        "state_input": "raw_physical",
        "obs_horizon": OBS_HORIZON,
        "act_horizon": ACT_HORIZON,
        "pred_horizon": PRED_HORIZON,
        "action_dim": ACTION_DIM,
        "obs_state_dim": OBS_STATE_DIM,
        "action_space": "absolute_ee_pose",
    }
    for key, expected in expected_metadata.items():
        if key in server_metadata and server_metadata[key] != expected:
            raise RuntimeError(
                f"policy server metadata mismatch: {key}="
                f"{server_metadata[key]!r}, expected {expected!r}"
            )
    if int(server_metadata.get("client_state_dim", OBS_STATE_DIM)) != OBS_STATE_DIM:
        raise RuntimeError(
            "policy server client_state_dim mismatch: "
            f"{server_metadata.get('client_state_dim')!r}, expected {OBS_STATE_DIM}"
        )
    if int(server_metadata.get("stpm_state_dim", OBS_STATE_DIM)) != OBS_STATE_DIM:
        raise RuntimeError(
            "policy server stpm_state_dim mismatch: "
            f"{server_metadata.get('stpm_state_dim')!r}, expected {OBS_STATE_DIM}"
        )
    mam_state_dim = int(server_metadata.get("mam_state_dim", OBS_STATE_DIM))
    if mam_state_dim not in (OBS_STATE_DIM, OBS_STATE_DIM + 1):
        raise RuntimeError(
            f"policy server mam_state_dim={mam_state_dim}; expected 25 or 26"
        )
    if mam_state_dim == OBS_STATE_DIM + 1 and not bool(
        server_metadata.get("requires_observation_timestamps")
    ):
        raise RuntimeError(
            "26D MAM server must require timestamp-aligned causal STPM progress"
        )
    if server_metadata.get("returns_raw_normalized_actions") is not True:
        raise RuntimeError(
            "policy server does not expose raw normalized actions; restart it "
            "with server_mam_policy.py before live inference"
        )
    if int(server_metadata.get("normalized_pose_dims", -1)) != NORMALIZED_POSE_DIMS:
        raise RuntimeError(
            "policy server normalized_pose_dims mismatch: "
            f"{server_metadata.get('normalized_pose_dims')!r}, expected "
            f"{NORMALIZED_POSE_DIMS}"
        )
    policy_act_horizon = int(server_metadata.get("act_horizon", ACT_HORIZON))
    if policy_act_horizon < EXECUTION_STEPS:
        raise RuntimeError(
            f"policy server returns only {policy_act_horizon} actions, but "
            f"--execution_steps={EXECUTION_STEPS}; restart the server with "
            f"--act_horizon {EXECUTION_STEPS}"
        )

    stpm_history_frames = int(server_metadata.get("stpm_history_frames", 0))
    if stpm_history_frames < 1:
        raise RuntimeError("MAM server metadata has no valid stpm_history_frames")
    if state_norm is None:
        state_min = np.asarray(server_metadata.get("state_norm_min"), dtype=np.float32)
        state_max = np.asarray(server_metadata.get("state_norm_max"), dtype=np.float32)
        if state_min.shape != (OBS_STATE_DIM,) or state_max.shape != (OBS_STATE_DIM,):
            raise RuntimeError(
                "MAM server did not expose the checkpoint's 25-D state normalization range"
            )
        if not np.all(np.isfinite(state_min)) or not np.all(np.isfinite(state_max)):
            raise RuntimeError("MAM server state normalization metadata is non-finite")
        state_norm = {"min": state_min, "max": state_max}
        print("[main] using checkpoint state normalization range from MAM server")
    print(
        f"[main] STPM history: {stpm_history_frames} raw 15-Hz frames "
        f"(n_obs_steps={server_metadata.get('stpm_n_obs_steps')}, "
        f"frame_gap={server_metadata.get('stpm_frame_gap')})"
    )

    # ── 2. Cameras ──
    print("[main] starting cameras...")
    if args.dry_run:
        print("[main] DRY RUN — skipping camera/robot init")
        zed_dev = rs_ser = None
        wrist_cam = third_cam = robot = None
    elif args.replay_dir:
        replay_dir = Path(os.path.expanduser(args.replay_dir))
        if not replay_dir.is_dir():
            raise FileNotFoundError(f"replay_dir not found: {replay_dir}")
        print(f"[main] REPLAY MODE — {replay_dir}")

        wrist_video = replay_dir / "wrist_zed.avi"
        wrist_ts = replay_dir / "wrist_zed_frame_ts.npz"
        third_video = replay_dir / "third_rs.avi"
        third_ts = replay_dir / "third_rs_frame_ts.npz"
        follower_npz = replay_dir / "follower_joints.npz"
        for p in [wrist_video, wrist_ts, third_video, third_ts, follower_npz]:
            if not p.exists():
                raise FileNotFoundError(f"replay: missing {p}")

        w_ts_raw = np.load(wrist_ts)["timestamps"]
        t_ts_raw = np.load(third_ts)["timestamps"]
        f_ts_raw = np.load(follower_npz)["timestamps"]
        # follower timestamps may be relative (start at 0); align to camera epoch
        if f_ts_raw[0] < 1e6:
            cam_epoch = float(min(w_ts_raw[0], t_ts_raw[0]))
            f_ts_raw = f_ts_raw + cam_epoch
        recorded_t0 = float(min(w_ts_raw[0], t_ts_raw[0], f_ts_raw[0]))
        replay_epoch = time.time()

        wrist_cam = ReplayCamera(
            wrist_video, wrist_ts, replay_epoch, recorded_t0, name="wrist")
        third_cam = ReplayCamera(
            third_video, third_ts, replay_epoch, recorded_t0,
            target_size=(672, 376), name="third")
        time.sleep(1.0)
        w_frame, _ = wrist_cam.get_frame()
        t_frame, _ = third_cam.get_frame()
        if w_frame is None or t_frame is None:
            print("[ERROR] replay cameras not producing frames"); return
        print(f"[main] replay wrist {w_frame.shape}, third {t_frame.shape}")

        if args.replay_send_to_nuc:
            print("[main] REPLAY+NUC: observations from recording, execution on REAL robot")
            robot = ReplayRobotWithNuc(
                follower_npz.parent, replay_epoch, recorded_t0,
                args.nuc_host, args.nuc_port)
        else:
            print("[main] REPLAY log-only: waypoints logged, no robot motion")
            robot = ReplayRobot(follower_npz.parent, replay_epoch, recorded_t0)
        startup_joints, startup_drift = (
            robot.seed_current_pose_and_start_trajectory_controller(
                CONTROLLER_FREQUENCY
            )
        )

        replay_duration = float(f_ts_raw[-1] - recorded_t0)
        replay_max_steps = int(replay_duration * INFERENCE_CADENCE_HZ) + EXECUTION_STEPS
        args.max_steps = min(args.max_steps, replay_max_steps)
        print(f"[main] replay duration {replay_duration:.1f}s, capped max_steps={args.max_steps}")
    else:
        zed_dev = args.zed_device
        if zed_dev is None:
            for _attempt in range(6):
                zed_dev = detect_zed_device()
                if zed_dev is not None: break
                print(f"[cam] ZED-M not found (attempt {_attempt+1}/6)...")
                time.sleep(2)
            if zed_dev is None:
                raise RuntimeError("ZED-M not detected after 6 retries.")
        rs_ser = args.rs_serial if args.rs_serial else detect_rs_serial()
        if rs_ser is None:
            raise RuntimeError("RealSense not detected.")
        wrist_cam = ZedWristCamera(device=zed_dev)
        third_cam = RealSenseCamera(serial=rs_ser)
        time.sleep(1.0)
        w_frame, _ = wrist_cam.get_frame()
        t_frame, _ = third_cam.get_frame()
        if w_frame is None or t_frame is None:
            print("[ERROR] camera not producing frames"); return
        print(f"[main] wrist {w_frame.shape}, third {t_frame.shape}")

        # ── 3. Robot ──
        robot = RobotController(args.nuc_host, args.nuc_port)
        startup_joints, startup_drift = (
            robot.seed_current_pose_and_start_trajectory_controller(
                CONTROLLER_FREQUENCY
            )
        )

    if robot is None:
        startup_joints = None
        startup_drift = None

    initial_gripper_state = None
    if robot is not None:
        initial_gripper_state = float(np.clip(robot.get_gripper_state(), 0.0, 1.0))
        if args.gripper_feedback_mode == "frozen":
            print(
                "[main] gripper feedback to MAM policy: FROZEN at startup "
                f"closedness={initial_gripper_state:.3f} "
                "(actual gripper is still monitored and controlled)"
            )
        else:
            print("[main] gripper feedback to MAM policy: LIVE")
        if args.gripper_state_encoding == "legacy_closedness":
            print(
                "[main] policy gripper state encoding: LEGACY_CLOSEDNESS "
                "(open->0.00m, closed->0.04m; existing checkpoint compatible)"
            )
        else:
            print(
                "[main] policy gripper state encoding: PHYSICAL_WIDTH "
                "(open->0.04m, closed->0.00m; corrected retrained checkpoint)"
            )

    # ── 4. Logger ──
    if args.outdir:
        outdir = args.outdir
    else:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        mode = "dryrun" if args.dry_run else "live"
        outdir = os.path.expanduser(f"~/chenyu/infer/logs/run_mam_{ts}_{mode}")

    run_config = {
        "checkpoint": args.checkpoint_path,
        "act_horizon": policy_act_horizon,
        "policy_host": args.policy_host, "policy_port": args.policy_port,
        "nuc_host": args.nuc_host, "nuc_port": args.nuc_port,
        "action_space": "absolute_ee_pose",
        "tcp_state_source": "fr3_link8_fk",
        "camera_order": ["base/third_person", "hand/wrist"],
        "camera_time_master": "base/third_person_realsense",
        "camera_timestamp_source": "local_frame_arrival_minus_calibrated_latency",
        "wrist_camera_latency_s": WRIST_CAMERA_LATENCY,
        "third_camera_latency_s": THIRD_CAMERA_LATENCY,
        "max_camera_sync_error_s": args.max_camera_sync_error,
        "state_time_alignment": "nuc_200hz_interpolated_to_camera_exposure",
        "state_history_samples": STATE_HISTORY_SAMPLES,
        "qvel_source": "central_difference_of_aligned_qpos",
        "qvel_dt_s": DT_STEP,
        "proprioceptive_latency_s": args.proprioceptive_latency,
        "gripper_obs_latency_s": args.gripper_obs_latency,
        "waypoint_timing": (
            "mam_time_indexed_suffix_spatially_diagnosed_batch"
            if args.latency_aware_ts
            else "observation_anchored_drop_stale_batch"
        ),
        "action_stale_threshold_s": args.action_stale_threshold,
        "max_waypoint_speed_rad_s": MAX_WAYPOINT_SPEED,
        "waypoint_batch_size": EXECUTION_STEPS,
        "joint_target_clip_rad": MAX_JOINT_WAYPOINT_STEP,
        "joint_target_clip_reference": (
            "previous_executed_waypoint_starting_at_live_activation"
        ),
        "joint_target_clip_scaling": "uniform_preserve_joint_direction",
        "chunk_selection": "time_index_then_live_tcp_diagnostics",
        "max_chunk_start_translation_m": MAX_CHUNK_START_TRANSLATION,
        "action_saturation_threshold": ACTION_SATURATION_THRESHOLD,
        "action_saturation_run_length": ACTION_SATURATION_RUN_LENGTH,
        "normalized_pose_dims": NORMALIZED_POSE_DIMS,
        "action_saturation_policy": "diagnostic_only_never_reject",
        "trajectory_startup": "measured_pose_seed_and_hold",
        "startup_joints": (
            startup_joints.tolist() if startup_joints is not None else None
        ),
        "startup_max_drift_rad": STARTUP_MAX_DRIFT_RAD,
        "startup_measured_drift_rad": startup_drift,
        "policy_space_safety": "diagnostic_only",
        "execution_safety": "consecutive_joint_waypoints_limited_from_live_start",
        "robot_failure_policy": "hardware_and_structural_errors_only",
        "max_target_rotation_error": MAX_TARGET_ROTATION_ERROR,
        "gripper_feedback_mode": args.gripper_feedback_mode,
        "gripper_state_encoding": args.gripper_state_encoding,
        "gripper_feedback_frozen_value": (
            initial_gripper_state
            if args.gripper_feedback_mode == "frozen"
            else None
        ),
    }
    logger = RolloutLogger(outdir, args.dry_run, run_config=run_config)

    # ── 5. Async inference ──
    inference_queue: queue.Queue = queue.Queue()
    inference_in_progress = threading.Event()
    # Every valid 15-Hz frame is retained because STPM samples a gapped history.
    obs_history = []

    def _run_inference(query_id, query_step, wrist_model, third_model, state,
                       raw_state, alignment, stpm_wrist_model,
                       stpm_third_model, stpm_raw_state, stpm_timestamps, t_obs):
        logger.log_query_input(
            query_id, query_step, t_obs, wrist_model, third_model, state,
            raw_state=raw_state, alignment=alignment,
        )
        request_started_at = time.time()
        try:
            query = {
                "examples": [{
                    "image": [third_model, wrist_model],
                    # Server performs the checkpoint-exact clipping/normalization.
                    "state": raw_state,
                    "stpm_image": [stpm_third_model, stpm_wrist_model],
                    "stpm_state": stpm_raw_state,
                    "mam_observation_timestamps": np.asarray(
                        [item["t_obs"] for item in alignment], dtype=np.float64
                    ),
                    "stpm_timestamps": np.asarray(stpm_timestamps, dtype=np.float64),
                    "rollout_id": str(outdir),
                    "query_id": int(query_id),
                }]
            }
            resp = client.predict_action(query)
            response_received_at = time.time()
            if isinstance(resp, dict) and resp.get("status") == "error":
                err_msg = resp.get("error", {}).get("message", str(resp))
                raise RuntimeError(f"server error: {err_msg}")
            data = resp.get("data", resp) if isinstance(resp, dict) else resp
            if isinstance(data, dict) and "error" in data:
                raise RuntimeError(f"server error: {data['error']}")
            if not isinstance(data, dict):
                raise RuntimeError(
                    "policy response has no named raw normalized action field"
                )
            if "raw_normalized_actions" not in data:
                raise RuntimeError(
                    "policy response is missing raw_normalized_actions; "
                    "restart the updated MAM policy server"
                )
            na = data["normalized_actions"]
            action_chunk = np.asarray(na)
            if action_chunk.ndim == 3:
                action_chunk = action_chunk[0]
            normalized_action_chunk = np.asarray(data["raw_normalized_actions"])
            if normalized_action_chunk.ndim == 3:
                normalized_action_chunk = normalized_action_chunk[0]
            progress = np.asarray(data.get("stpm_progress", []), dtype=np.float32).reshape(-1)
            if progress.size:
                print(
                    f"[infer] query={query_id} STPM progress={float(progress[0]):.4f}"
                )
            logger.log_query_response(
                query_id,
                action_chunk,
                request_started_at,
                response_received_at,
                normalized_action_chunk=normalized_action_chunk,
            )
            inference_queue.put((
                query_id,
                action_chunk,
                normalized_action_chunk,
                t_obs,
                response_received_at,
            ))
        except Exception as exc:
            response_received_at = time.time()
            logger.log_query_response(query_id, None, request_started_at, response_received_at,
                                      error=f"{type(exc).__name__}: {exc}")
            print(f"[infer] background inference failed for query {query_id}: {exc}")
        finally:
            inference_in_progress.clear()

    # ── 6. Main loop ──
    active_chunk = None
    pending_chunk = None
    chunk_step = 0
    valid_observation_count = 0
    last_third_arrival_ts = None
    alignment_wait_count = 0
    alignment_reported = False
    if robot is not None:
        last_gripper_cmd = 1.0 if initial_gripper_state >= 0.5 else 0.0
    else:
        last_gripper_cmd = 1.0

    def _schedule_chunk(chunk, activation_time=None):
        """Live-align, validate, convert, and submit a DP waypoint suffix."""
        if robot is None:
            return None
        (
            query_id,
            action_chunk,
            normalized_action_chunk,
            t_obs_chunk,
            recv_time,
        ) = chunk
        saturation = analyze_normalized_action_saturation(
            normalized_action_chunk
        )
        if saturation["runs"]:
            print(
                f"[saturation] WARNING query={query_id}: normalized pose "
                "action is at the checkpoint boundary "
                f"(|norm|>{ACTION_SATURATION_THRESHOLD:.2f}): "
                f"{_format_saturation_runs(saturation['runs'])}; "
                "continuing with joint clipping"
            )
        if saturation["touches"]:
            print(
                f"[saturation] WARNING query={query_id}: isolated normalized "
                f"pose boundary touch(es), accepting chunk: "
                f"{_format_saturation_touches(saturation['touches'])}"
            )
        activation_time = time.time() if activation_time is None else activation_time
        candidate_indices = np.arange(action_chunk.shape[0], dtype=np.int64)
        current_joints = robot.get_joint_positions()
        if current_joints is None:
            raise RuntimeError("lost live joint state before chunk scheduling")
        current_tcp_position, _ = ik_solver.fk(current_joints)
        start_translation = None

        if args.latency_aware_ts:
            # Time decides which indices expired.  Space is only a continuity
            # check; global XYZ argmin can jump across task/gripper phases.
            selected_indices, start_translation = (
                select_temporally_fresh_action_suffix(
                    action_chunk,
                    current_tcp_position,
                    t_obs=t_obs_chunk,
                    activation_time=activation_time,
                    dt=DT_STEP,
                    current_gripper_command=last_gripper_cmd,
                    max_execution_steps=EXECUTION_STEPS,
                    stale_threshold=args.action_stale_threshold,
                )
            )
            offsets = (
                ACTION_EXEC_LATENCY
                + np.arange(len(selected_indices), dtype=np.float64) * DT_STEP
            )
            stale_count = int(selected_indices[0])
            rebased_age = float(activation_time - t_obs_chunk)
        else:
            # Strict observation-time semantics: actions are nominally tied to
            # t_obs+k*dt.  Drop the prefix that is already in the past, exactly
            # like QwenFast's is_new filter.
            desired_action_times = (
                t_obs_chunk + candidate_indices.astype(np.float64) * DT_STEP
            )
            waypoint_times = desired_action_times - ROBOT_ACTION_LATENCY
            keep = waypoint_times > (
                activation_time + args.action_stale_threshold
            )
            selected_indices = candidate_indices[keep][:EXECUTION_STEPS]
            stale_count = int(np.count_nonzero(~keep))
            rebased_age = 0.0
            if len(selected_indices) == 0:
                print(
                    f"[schedule] dropped query={query_id}: all {len(candidate_indices)} "
                    "actions expired"
                )
                return None
            skipped_transitions = skipped_gripper_transition_indices(
                action_chunk,
                int(selected_indices[0]),
                last_gripper_cmd,
            )
            if skipped_transitions:
                print(
                    f"[schedule] WARNING query={query_id}: time-expired prefix "
                    "crosses gripper transition(s) at "
                    f"indices {skipped_transitions}; continuing"
                )
            offsets = waypoint_times[selected_indices] - activation_time
            start_translation = float(
                np.linalg.norm(
                    action_chunk[selected_indices[0], :3] - current_tcp_position
                )
            )
            if start_translation > MAX_CHUNK_START_TRANSLATION:
                print(
                    f"[schedule] WARNING query={query_id}: "
                    f"first fresh policy target is {start_translation:.3f}m "
                    f"from live TCP, above "
                    f"{MAX_CHUNK_START_TRANSLATION:.3f}m diagnostic threshold; "
                    "continuing with joint clipping"
                )

        selected_actions = action_chunk[selected_indices]
        rotation_error = max(
            ee_target_rotation_error(ik_solver, ee[:6], current_joints)
            for ee in selected_actions
        )
        if rotation_error > MAX_TARGET_ROTATION_ERROR:
            print(
                f"[schedule] WARNING query={query_id}: selected target "
                f"rotation jump {rotation_error:.3f}rad is above "
                f"{MAX_TARGET_ROTATION_ERROR:.3f}rad diagnostic threshold; "
                "continuing with joint clipping"
            )
        joint_waypoints, joint_clip = action_chunk_to_joint_waypoints(
            ik_solver,
            selected_actions,
            current_joints,
            max_waypoint_step=MAX_JOINT_WAYPOINT_STEP,
            return_diagnostics=True,
        )
        robot.add_waypoints(
            offsets.tolist(),
            joint_waypoints.tolist(),
            max_speed=MAX_WAYPOINT_SPEED,
        )
        logger.log_chunk_schedule(
            query_id,
            selected_indices,
            current_joints,
            joint_waypoints,
            joint_clip,
        )
        execution_times = activation_time + offsets
        print(
            f"[schedule] query={query_id} batch={len(selected_indices)} "
            f"indices={int(selected_indices[0])}..{int(selected_indices[-1])} "
            f"offsets={offsets[0]:.3f}..{offsets[-1]:.3f}s "
            f"prefix_dropped={stale_count} start_gap={start_translation:.3f}m "
            f"rotation_error={rotation_error:.3f}rad "
            f"joint_clip={joint_clip['clipped_joint_elements']}/"
            f"{joint_clip['total_joint_elements']} "
            f"raw_delta={joint_clip['max_raw_delta_from_current_rad']:.3f}rad "
            f"exec_total_delta={joint_clip['max_executed_delta_from_current_rad']:.3f}rad "
            f"exec_step={joint_clip['max_executed_waypoint_step_rad']:.3f}rad "
            f"min_scale={joint_clip['min_waypoint_scale_factor']:.3f} "
            f"raw_ik_jump={joint_clip['max_raw_ik_waypoint_jump_rad']:.3f}rad "
            f"rebase_age={rebased_age:.3f}s"
        )
        return {
            "query_id": int(query_id),
            "actions": selected_actions,
            "source_indices": selected_indices,
            "execution_times": execution_times,
            "joint_waypoints": joint_waypoints,
            "raw_joint_waypoints": joint_clip["raw_joint_waypoints"],
            "joint_clip_mask": joint_clip["clipped_mask"],
            "joint_clip": {
                key: value
                for key, value in joint_clip.items()
                if key not in (
                    "raw_joint_waypoints", "clipped_mask", "scale_factors"
                )
            },
            "t_obs": float(t_obs_chunk),
            "recv_time": float(recv_time),
            "start_translation": float(start_translation),
            "rotation_error": float(rotation_error),
        }

    print(f"\n[main] === Starting MAM rollout ===\n[main] {outdir}\n")
    print("[main] press q to end rollout early\n")

    import tty as _tty, termios as _termios
    _quit_flag = {"q": False}
    _stdin_fd = sys.stdin.fileno()
    _old_term = None
    try:
        _old_term = _termios.tcgetattr(_stdin_fd)
        _tty.setcbreak(_stdin_fd)
    except Exception:
        _old_term = None
    def _q_thread():
        while not _quit_flag["q"]:
            try:
                ch = sys.stdin.read(1)
                if ch and ch.lower() == "q":
                    _quit_flag["q"] = True; return
            except Exception:
                return
    threading.Thread(target=_q_thread, daemon=True).start()

    try:
        for step in range(args.max_steps):
            if _quit_flag["q"]:
                print(f"[main] q pressed — ending at step {step}"); break
            if hasattr(robot, "exhausted") and robot.exhausted:
                print(f"[main] replay data exhausted — ending at step {step}"); break
            t_loop_start = time.time()

            # ── Capture ──
            if args.dry_run:
                wrist_raw = np.random.randint(0, 255, (376, 672, 3), dtype=np.uint8)
                third_raw = np.random.randint(0, 255, (376, 672, 3), dtype=np.uint8)
                t_obs = t_loop_start
            else:
                third_raw, t_ts = third_cam.get_frame()
                if third_raw is None or t_ts is None:
                    time.sleep(DT_STEP); continue
                if t_ts == last_third_arrival_ts:
                    remaining = DT_STEP - (time.time() - t_loop_start)
                    if remaining > 0.0:
                        time.sleep(remaining)
                    continue

                # Match training: third-person is the master timeline.  Convert
                # local frame-arrival time back to estimated exposure time, then
                # select the ZED frame with the nearest estimated exposure.
                t_obs = t_ts - THIRD_CAMERA_LATENCY
                wrist_target_arrival = t_obs + WRIST_CAMERA_LATENCY
                wrist_raw, w_ts = wrist_cam.get_frame_nearest(wrist_target_arrival)
                if wrist_raw is None or w_ts is None:
                    time.sleep(DT_STEP); continue
                wrist_t_obs = w_ts - WRIST_CAMERA_LATENCY
                camera_sync_error = abs(wrist_t_obs - t_obs)
                if camera_sync_error > args.max_camera_sync_error:
                    alignment_wait_count += 1
                    if alignment_wait_count <= 3 or alignment_wait_count % 30 == 0:
                        print(
                            "[align] waiting for synchronized cameras: "
                            f"wrist/third exposure delta={camera_sync_error*1000:.1f}ms "
                            f"> {args.max_camera_sync_error*1000:.1f}ms"
                        )
                    remaining = DT_STEP - (time.time() - t_loop_start)
                    if remaining > 0.0:
                        time.sleep(remaining)
                    continue
                last_third_arrival_ts = t_ts

            # ── Model input ──
            wrist_model = resize_to_model(wrist_raw)
            third_model = resize_to_model(third_raw)
            if robot is None:
                obs_state = np.zeros(OBS_STATE_DIM, dtype=np.float32)
                raw_obs_state = obs_state.copy()
                state_alignment = {"dry_run": True, "t_obs": float(t_obs)}
            else:
                try:
                    times_h, joints_h, gripper_h, history_diag = robot.get_state_history(
                        STATE_HISTORY_SAMPLES
                    )
                    obs_state, raw_obs_state, state_alignment = build_training_aligned_state(
                        times_h,
                        joints_h,
                        gripper_h,
                        t_obs=t_obs,
                        dt=DT_STEP,
                        state_norm=state_norm,
                        fk_solver=ik_solver,
                        gripper_state_override=(
                            initial_gripper_state
                            if args.gripper_feedback_mode == "frozen"
                            else None
                        ),
                        gripper_state_encoding=args.gripper_state_encoding,
                        proprioceptive_latency=args.proprioceptive_latency,
                        gripper_obs_latency=args.gripper_obs_latency,
                    )
                    state_alignment.update({
                        "camera_sync_error_s": float(camera_sync_error),
                        "wrist_t_obs": float(wrist_t_obs),
                        "third_t_obs": float(t_obs),
                        "history_n": history_diag["n"],
                        "history_span_s": history_diag["span_s"],
                        "history_newest_age_s": history_diag["newest_age_s"],
                        "history_clock_offset_s": history_diag["clock_offset_s"],
                    })
                except ValueError as exc:
                    alignment_wait_count += 1
                    if alignment_wait_count <= 3 or alignment_wait_count % 30 == 0:
                        print(f"[align] waiting for camera-aligned state: {exc}")
                    remaining = DT_STEP - (time.time() - t_loop_start)
                    if remaining > 0.0:
                        time.sleep(remaining)
                    continue
                if not alignment_reported:
                    print(
                        "[align] ready: third-person master, "
                        f"camera_sync={camera_sync_error*1000:.1f}ms, "
                        f"state_history={history_diag['n']} samples/"
                        f"{history_diag['span_s']*1000:.0f}ms, "
                        f"history_after_image={state_alignment['history_after_s']*1000:.1f}ms, "
                        f"clock_offset={history_diag['clock_offset_s']*1000:.1f}ms"
                    )
                    print(
                        "[align] qvel: central difference of camera-aligned qpos "
                        f"at t_obs±{DT_STEP*1000:.1f}ms (training definition)"
                    )
                    alignment_reported = True
            obs_history.append((
                wrist_model.copy(), third_model.copy(), obs_state.copy(),
                raw_obs_state.copy(), dict(state_alignment),
            ))
            if len(obs_history) > stpm_history_frames:
                obs_history.pop(0)

            # ── Drain inference queue ──
            latest = None
            while not inference_queue.empty():
                try:
                    latest = inference_queue.get_nowait()
                except queue.Empty:
                    break
            if latest is not None:
                (
                    query_id,
                    action_chunk,
                    normalized_action_chunk,
                    t_obs_chunk,
                    recv_time,
                ) = latest
                if (
                    action_chunk.ndim == 2
                    and action_chunk.shape[0] == ACT_HORIZON
                    and action_chunk.shape[1] == ACTION_DIM
                    and np.all(np.isfinite(action_chunk))
                    and not np.allclose(action_chunk, 0)
                    and normalized_action_chunk.ndim == 2
                    and normalized_action_chunk.shape == action_chunk.shape
                    and np.all(np.isfinite(normalized_action_chunk))
                ):
                    # Validation is intentionally deferred until activation.
                    # A buffered chunk may become stale while the current one
                    # finishes, so both translation and rotation must be
                    # checked against the live robot state used for scheduling.
                    new_chunk = (
                        query_id,
                        action_chunk,
                        normalized_action_chunk,
                        t_obs_chunk,
                        recv_time,
                    )
                    current_limit = (
                        len(active_chunk["actions"])
                        if active_chunk is not None else 0
                    )
                    if active_chunk is not None and chunk_step < current_limit:
                        pending_chunk = new_chunk
                        disposition = "buffered"
                    else:
                        try:
                            active_chunk = _schedule_chunk(new_chunk)
                        except ValueError as exc:
                            # A chunk can still be unusable for non-safety
                            # reasons (for example every action is already
                            # expired or IK cannot produce finite output).  Do
                            # not terminate the robot session; hold and query
                            # the policy again on the next cadence.
                            print(
                                f"[schedule] dropped query={query_id}: {exc}"
                            )
                            active_chunk = None
                        pending_chunk = None
                        chunk_step = 0
                        disposition = "active" if active_chunk is not None else "dropped"
                    print(
                        f"[step {step}] recv query={query_id} {disposition} "
                        f"latency={recv_time - t_obs_chunk:.3f}s "
                        "validation=at_activation "
                        f"range [{action_chunk.min():.3f},{action_chunk.max():.3f}] "
                        "norm_pose_range "
                        f"[{normalized_action_chunk[:, :NORMALIZED_POSE_DIMS].min():.3f},"
                        f"{normalized_action_chunk[:, :NORMALIZED_POSE_DIMS].max():.3f}]"
                    )
                else:
                    raise RuntimeError(
                        "fail-closed: invalid policy action chunk "
                        f"shape={action_chunk.shape}; expected "
                        f"({ACT_HORIZON}, {ACTION_DIM}) with finite nonzero values"
                    )

            # ── Trigger inference every EXECUTION_STEPS ──
            query_due = (valid_observation_count % EXECUTION_STEPS == 0)
            query_launched = False
            if query_due and not inference_in_progress.is_set():
                stpm_padded = (
                    [obs_history[0]] * (stpm_history_frames - len(obs_history))
                ) + obs_history
                mam_padded = (
                    [stpm_padded[0]] * (OBS_HORIZON - min(len(stpm_padded), OBS_HORIZON))
                ) + stpm_padded[-OBS_HORIZON:]
                wrist_history = [item[0].copy() for item in mam_padded]
                third_history = [item[1].copy() for item in mam_padded]
                state_history = np.stack([item[2] for item in mam_padded], axis=0)
                raw_state_history = np.stack([item[3] for item in mam_padded], axis=0)
                alignment_history = [dict(item[4]) for item in mam_padded]
                stpm_wrist_history = [item[0].copy() for item in stpm_padded]
                stpm_third_history = [item[1].copy() for item in stpm_padded]
                stpm_raw_state_history = np.stack(
                    [item[3] for item in stpm_padded], axis=0
                )
                stpm_timestamp_history = [
                    float(item[4]["t_obs"]) for item in stpm_padded
                ]
                query_id = step
                inference_in_progress.set()
                threading.Thread(target=_run_inference,
                                 args=(query_id, step, wrist_history, third_history,
                                       state_history, raw_state_history,
                                       alignment_history, stpm_wrist_history,
                                       stpm_third_history, stpm_raw_state_history,
                                       stpm_timestamp_history,
                                       t_obs),
                                 daemon=True).start()
                query_launched = True
            valid_observation_count += 1

            # ── Execute/log the already-scheduled batch at its 15 Hz timestamps ──
            action = gt_state = None
            source_query_id = None
            source_action_index = None
            if active_chunk is not None and robot is not None:
                source_query_id = active_chunk["query_id"]
                execution_limit = len(active_chunk["actions"])
                now = time.time()
                # Normally one action becomes due per loop.  Catch up all due
                # gripper states if one camera/control iteration was delayed.
                while (
                    chunk_step < execution_limit
                    and active_chunk["execution_times"][chunk_step] <= now
                ):
                    ee = active_chunk["actions"][chunk_step]
                    gripper_val = float(ee[6])
                    new_gripper_cmd = last_gripper_cmd
                    if gripper_val < -0.1:
                        new_gripper_cmd = 1.0
                    elif gripper_val > 0.1:
                        new_gripper_cmd = 0.0
                    if new_gripper_cmd != last_gripper_cmd:
                        last_gripper_cmd = new_gripper_cmd
                        robot.update_gripper(last_gripper_cmd)
                    action = ee
                    gt_state = obs_state.copy()
                    source_action_index = int(
                        active_chunk["source_indices"][chunk_step]
                    )
                    chunk_step += 1

                if chunk_step >= execution_limit:
                    active_chunk = None
                    chunk_step = 0
                    if pending_chunk is not None:
                        buffered = pending_chunk
                        pending_chunk = None
                        try:
                            active_chunk = _schedule_chunk(buffered)
                        except ValueError as exc:
                            print(
                                "[schedule] dropped buffered policy chunk "
                                f"query={buffered[0]}: {exc}"
                            )
                            active_chunk = None

            # ── Dry run mock inference ──
            if args.dry_run and query_due:
                mock_chunk = np.random.randn(ACT_HORIZON, ACTION_DIM).astype(np.float32) * 0.01
                action = mock_chunk[0]
                print(f"[step {step}] DRY mock action: {action[:3]}")

            # ── Log ──
            logger.log_step(step, wrist_raw, third_raw, wrist_model, third_model,
                            action=action, gt_state=gt_state, is_query=query_launched,
                            t_obs=t_obs, source_query_id=source_query_id,
                            source_action_index=source_action_index)

            if step % 15 == 0:
                status = "DRY" if args.dry_run else "LIVE"
                print(f"[step {step}/{args.max_steps}] {status}")

            # ── Pace ──
            elapsed = time.time() - t_loop_start
            if DT_STEP - elapsed > 0:
                time.sleep(DT_STEP - elapsed)

    except KeyboardInterrupt:
        print("\n[main] interrupted.")

    finally:
        if _old_term is not None:
            try: _termios.tcsetattr(_stdin_fd, _termios.TCSADRAIN, _old_term)
            except Exception: pass
        logger.save_meta(args.max_steps)
        logger.close()
        if robot is not None:
            robot.stop_trajectory_controller()
        if wrist_cam is not None: wrist_cam.release()
        if third_cam is not None: third_cam.release()
        client.close()
        if ik_solver is not None:
            ik_solver.close()
        print("[main] done.")


if __name__ == "__main__":
    main()
