import csv
import hashlib
import io
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


TOOLS_ROOT = Path(__file__).resolve().parents[1] / "scripts" / "tools"
sys.path.insert(0, str(TOOLS_ROOT))

import control_reference_replay as replay_module  # noqa: E402
import get_control_reference as recorder  # noqa: E402
from control_reference_replay import (  # noqa: E402
    GRIPPER_COLUMN,
    JOINT_COLUMNS,
    ReplayError,
    ReplayPlan,
    build_replay_plan,
    execute_replay,
    replay_confirmation,
)
from reference_signal import ACTION_COLUMNS  # noqa: E402


_SAFE_JOINTS = np.asarray([0.0, -0.3, 0.0, -2.0, 0.0, 1.5, 0.0])


class _TTYInput(io.StringIO):
    def isatty(self):
        return True


class _FakeIK:
    def __init__(self):
        self.calls = []

    def solve(self, target_pos, target_euler_xyz, seed_joints):
        self.calls.append(
            {
                "target_pos": np.asarray(target_pos, dtype=np.float64).copy(),
                "target_euler_xyz": np.asarray(
                    target_euler_xyz, dtype=np.float64
                ).copy(),
                "seed_joints": np.asarray(seed_joints, dtype=np.float64).copy(),
            }
        )
        return _SAFE_JOINTS + float(target_pos[0])


class _FakeController:
    def __init__(self, startup_joints):
        self.current = np.asarray(startup_joints, dtype=np.float64).copy()
        self.prepare_calls = []
        self.queued = []
        self.gripper_commands = []
        self.read_calls = 0
        self.stop_calls = 0

    def prepare_replay(self, controller_hz, max_startup_drift_rad):
        self.prepare_calls.append((controller_hz, max_startup_drift_rad))
        return self.current.copy()

    def queue_replay_waypoints(
        self, time_offsets_s, joint_positions_rad, max_speed_rad_s
    ):
        offsets = np.asarray(time_offsets_s, dtype=np.float64)
        joints = np.asarray(joint_positions_rad, dtype=np.float64)
        self.queued.append((offsets, joints, float(max_speed_rad_s)))
        # Offline stand-in for a controller that has reached the queued phase.
        self.current = joints[-1].copy()

    def set_replay_gripper_closedness(self, value):
        self.gripper_commands.append(float(value))

    def read_sample(self):
        self.read_calls += 1
        return SimpleNamespace(
            host_time_s=time.time(),
            robot_time_s=None,
            joint_positions_rad=self.current.copy(),
            joint_velocities_rad_s=np.zeros(7, dtype=np.float64),
            eef_xyz_m=np.zeros(3, dtype=np.float64),
            eef_rpy_rad=np.zeros(3, dtype=np.float64),
            gripper_closedness=(
                self.gripper_commands[-1] if self.gripper_commands else 0.0
            ),
        )

    def stop_replay(self):
        self.stop_calls += 1


class _InvalidReadController(_FakeController):
    def __init__(self, startup_joints, invalid_read_call):
        super().__init__(startup_joints)
        self.invalid_read_call = invalid_read_call

    def read_sample(self):
        sample = super().read_sample()
        if self.read_calls == self.invalid_read_call:
            sample.joint_positions_rad = np.full(7, np.nan, dtype=np.float64)
        return sample


class _FailingStopController(_FakeController):
    def stop_replay(self):
        self.stop_calls += 1
        raise RuntimeError("synthetic stop failure")


class _InvalidReadFailingStopController(_InvalidReadController):
    def stop_replay(self):
        self.stop_calls += 1
        raise RuntimeError("synthetic stop failure")


class _FakeCamera:
    def __init__(self, name="fake_camera"):
        self.name = name
        self.wait_calls = 0
        self.start_paths = []
        self.health_calls = 0
        self.stop_calls = 0
        self.last_record_frame_count = 0
        self._video_path = None

    def wait_until_ready(self, timeout_s=8.0):
        self.wait_calls += 1

    def start_recording(self, output_path):
        self._video_path = Path(output_path)
        self.start_paths.append(self._video_path)

    def check_health(self):
        self.health_calls += 1

    def stop_recording(self):
        self.stop_calls += 1
        if self._video_path is None:
            return None
        self._video_path.write_bytes(b"offline fake video")
        timestamp_path = self._video_path.with_name(
            f"{self._video_path.stem}_frame_ts.npz"
        )
        np.savez_compressed(timestamp_path, timestamps=np.asarray([time.time()]))
        self.last_record_frame_count = 1
        return self._video_path


class _FakeDroidReplayClient:
    def __init__(self):
        self.stop_calls = 0
        self.start_frequencies = []
        self.joint_updates = []
        self.waypoint_batches = []
        self.gripper_updates = []

    def get_controller_status(self):
        return {"status": "ready"}

    def preflight_check(self):
        return True

    def stop_trajectory_controller(self):
        self.stop_calls += 1

    def start_trajectory_controller(self, frequency):
        self.start_frequencies.append(float(frequency))

    def add_waypoints(self, offsets, joints, max_speed):
        self.waypoint_batches.append(
            (
                np.asarray(offsets, dtype=np.float64),
                np.asarray(joints, dtype=np.float64),
                float(max_speed),
            )
        )

    def update_joints(self, joints, velocity, blocking):
        self.joint_updates.append((list(joints), velocity, blocking))

    def update_gripper(self, value, velocity, blocking):
        self.gripper_updates.append((float(value), velocity, blocking))

    def get_robot_state(self):
        return {
            "cartesian_position": [0.4, 0.0, 0.3, 0.0, 0.0, 0.0],
            "joint_positions": _SAFE_JOINTS.tolist(),
            "joint_velocities": [0.0] * 7,
            "gripper_position": 0.25,
        }


def _install_fast_replay_clock(monkeypatch):
    clock = {"now": 0.0}

    def monotonic():
        return clock["now"]

    def sleep_until(deadline, stop_requested):
        if stop_requested():
            raise ReplayError("Replay interrupted before completion")
        clock["now"] = max(clock["now"], float(deadline))

    monkeypatch.setattr(replay_module.time, "monotonic", monotonic)
    monkeypatch.setattr(replay_module, "_sleep_until", sleep_until)
    return clock


def _write_teach_csv(path):
    fields = (
        "sample_index",
        "elapsed_s",
        replay_module.TEACH_ACTIVE_COLUMN,
        *ACTION_COLUMNS,
        GRIPPER_COLUMN,
        *JOINT_COLUMNS,
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, (elapsed, x, closedness) in enumerate(
            ((0.0, 0.0, 0.0), (0.002, 0.001, 1.0))
        ):
            action = [x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 - 2.0 * closedness]
            joints = (_SAFE_JOINTS + x).tolist()
            writer.writerow(
                {
                    "sample_index": index,
                    "elapsed_s": elapsed,
                    replay_module.TEACH_ACTIVE_COLUMN: 1,
                    **dict(zip(ACTION_COLUMNS, action, strict=True)),
                    GRIPPER_COLUMN: closedness,
                    **dict(zip(JOINT_COLUMNS, joints, strict=True)),
                }
            )
    return path


def _plan(*, moving=True):
    elapsed = np.asarray([0.0, 0.002], dtype=np.float64)
    end = 0.001 if moving else 0.0
    joints = np.stack((_SAFE_JOINTS, _SAFE_JOINTS + end))
    return ReplayPlan(
        elapsed_s=elapsed,
        action=np.zeros((2, 7), dtype=np.float32),
        recorded_joints=joints.copy(),
        forward_joints=joints.copy(),
        gripper_closedness=np.asarray([0.0, 1.0], dtype=np.float32),
        source_csv=Path("offline.csv"),
        policy_hz=1000.0,
        max_ik_recorded_delta_rad=0.0,
        max_forward_joint_step_rad=end,
    )


@pytest.mark.parametrize(
    ("text", "accepted"),
    [
        ("REPLAY\n", True),
        ("REPLAY\r\n", True),
        ("replay\n", False),
        ("Replay\n", False),
        ("REPLAY \n", False),
        (" REPLAY\n", False),
        ("y\n", False),
        ("\n", False),
        ("", False),
    ],
)
def test_replay_confirmation_requires_literal_token(text, accepted):
    output = io.StringIO()
    assert replay_confirmation(
        input_stream=_TTYInput(text), output_stream=output
    ) is accepted
    assert "输入 REPLAY 才继续" in output.getvalue()


def test_replay_confirmation_rejects_noninteractive_stream_even_with_token():
    output = io.StringIO()
    assert replay_confirmation(
        input_stream=io.StringIO("REPLAY\n"), output_stream=output
    ) is False
    assert "非交互终端" in output.getvalue()


def test_main_declined_replay_never_initializes_ik_camera_or_executor(
    tmp_path, monkeypatch
):
    events = []
    session = tmp_path / "session"
    session.mkdir()
    source_csv = session / "session.csv"
    source_csv.write_text("offline fixture\n", encoding="utf-8")
    artifacts = recorder.ReferenceArtifacts(
        session_dir=session,
        master_csv=session / "master_7d.csv",
        compact_npz=session / "compact_signal.npz",
        control_npz=session / "control_reference.npz",
        mas_npz=session / "mas_reference.npz",
        metadata_json=session / "metadata.json",
        samples=2,
        action_norm_fingerprint="0" * 64,
    )
    args = SimpleNamespace(
        cameras="both",
        teach=True,
        replay_speed=0.25,
        replay_controller_hz=200.0,
        replay_max_speed=0.5,
        policy_hz=15.0,
        signal_type="7d_flow",
    )

    class Backend:
        def close(self):
            events.append("backend_close")

    def resolve(options):
        assert options is args
        events.append("resolve")

    def make_backend(options):
        assert events == ["resolve"]
        events.append("backend")
        return Backend()

    def record(options, _backend, _stop_requested):
        assert options.cameras == "none"
        events.append("record")
        return source_csv, 2, 1.0

    def finalize(path, options):
        assert path == source_csv
        assert options is args
        events.append("finalize")
        return artifacts

    def confirm(**_kwargs):
        events.append("confirm")
        return False

    def update(_session, status, **_kwargs):
        events.append(f"metadata:{status}")

    monkeypatch.setattr(recorder, "parse_args", lambda _argv: args)
    monkeypatch.setattr(recorder, "resolve_reference_options", resolve)
    monkeypatch.setattr(recorder, "make_backend", make_backend)
    monkeypatch.setattr(recorder, "record", record)
    monkeypatch.setattr(recorder, "finalize_reference_session", finalize)
    monkeypatch.setattr(recorder, "replay_confirmation", confirm)
    monkeypatch.setattr(recorder, "update_replay_metadata", update)
    monkeypatch.setattr(
        recorder,
        "make_cameras",
        lambda _args: pytest.fail("camera initialized before Replay confirmation"),
    )
    monkeypatch.setattr(
        recorder,
        "build_replay_plan",
        lambda *_args, **_kwargs: pytest.fail(
            "Replay plan/IK path entered after confirmation was declined"
        ),
    )
    monkeypatch.setattr(
        recorder,
        "execute_replay",
        lambda *_args, **_kwargs: pytest.fail(
            "Replay executor entered after confirmation was declined"
        ),
    )

    assert recorder.main([]) == 0
    assert events == [
        "resolve",
        "backend",
        "record",
        "finalize",
        "confirm",
        "metadata:declined",
        "backend_close",
    ]


def test_build_replay_plan_uses_recorded_joint_branch_as_fake_ik_seed(tmp_path):
    recording = _write_teach_csv(tmp_path / "teach.csv")
    ik = _FakeIK()

    plan = build_replay_plan(recording, ik, policy_hz=15.0)

    assert plan.source_csv == recording.resolve()
    np.testing.assert_allclose(plan.elapsed_s, [0.0, 0.002])
    np.testing.assert_allclose(plan.recorded_joints[:, 0], [0.0, 0.001])
    np.testing.assert_allclose(plan.forward_joints, plan.recorded_joints)
    np.testing.assert_allclose(plan.gripper_closedness, [0.0, 1.0])
    assert len(ik.calls) == 2
    np.testing.assert_allclose(ik.calls[0]["seed_joints"], _SAFE_JOINTS)
    # The second seed blends the taught branch with the prior IK solution.
    np.testing.assert_allclose(
        ik.calls[1]["seed_joints"], _SAFE_JOINTS + 0.0005
    )
    assert plan.max_ik_recorded_delta_rad == pytest.approx(0.0, abs=1e-9)
    assert plan.max_forward_joint_step_rad == pytest.approx(0.001)


def test_replay_plan_rejects_teach_csv_changed_after_reference_export(tmp_path):
    recording = _write_teach_csv(tmp_path / "teach.csv")
    expected = hashlib.sha256(recording.read_bytes()).hexdigest()
    recording.write_text(recording.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    ik = _FakeIK()

    with pytest.raises(ReplayError, match="no longer matches the reference"):
        build_replay_plan(
            recording,
            ik,
            policy_hz=15.0,
            expected_source_sha256=expected,
        )

    assert ik.calls == []


def test_replay_plan_rejects_recorded_joint_outside_fr3_limits(tmp_path):
    recording = _write_teach_csv(tmp_path / "bad_joint.csv")
    with recording.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
        fields = list(rows[0])
    rows[0]["q4_rad"] = "0.0"
    with recording.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ReplayError, match="recorded Teach joint 4.*outside FR3 limits"):
        build_replay_plan(recording, _FakeIK(), policy_hz=15.0)


def test_speed_preflight_failure_causes_no_controller_or_camera_activity(tmp_path):
    plan = _plan(moving=True)
    controller = _FakeController(plan.recorded_joints[-1])
    camera = _FakeCamera()

    with pytest.raises(ReplayError, match="exceeds.*joint speed"):
        execute_replay(
            plan,
            controller,
            [camera],
            tmp_path,
            replay_speed=1.0,
            max_speed_rad_s=0.1,
            waypoint_hold_s=0.001,
        )

    assert controller.prepare_calls == []
    assert controller.queued == []
    assert controller.gripper_commands == []
    assert controller.stop_calls == 0
    assert camera.wait_calls == 0
    assert camera.start_paths == []
    assert camera.stop_calls == 0
    assert not (tmp_path / "replay_state.npz").exists()


def test_final_drift_failure_queues_no_motion_and_starts_no_camera(tmp_path):
    plan = _plan(moving=False)
    controller = _FakeController(np.ones(7, dtype=np.float64))
    camera = _FakeCamera()

    with pytest.raises(ReplayError, match="no longer at the end"):
        execute_replay(
            plan,
            controller,
            [camera],
            tmp_path,
            replay_speed=1.0,
            max_speed_rad_s=1.0,
            max_final_pose_drift_rad=0.01,
            waypoint_hold_s=0.001,
        )

    assert len(controller.prepare_calls) == 1
    assert controller.queued == []
    assert controller.gripper_commands == []
    assert controller.stop_calls == 1
    assert camera.wait_calls == 0
    assert camera.start_paths == []
    assert camera.stop_calls == 0
    assert not (tmp_path / "replay_state.npz").exists()


def test_return_entry_speed_checks_current_to_first_reverse_waypoint(tmp_path):
    plan = _plan(moving=False)
    startup = plan.recorded_joints[-1].copy()
    startup[0] += 0.1
    controller = _FakeController(startup)
    camera = _FakeCamera()

    with pytest.raises(ReplayError, match="return-to-start entry transition"):
        execute_replay(
            plan,
            controller,
            [camera],
            replay_speed=1.0,
            max_speed_rad_s=0.5,
            max_final_pose_drift_rad=0.15,
            waypoint_hold_s=0.1,
            session_dir=tmp_path,
        )

    assert controller.queued == []
    assert controller.stop_calls == 1
    assert camera.start_paths == []


def test_successful_short_fake_replay_records_state_and_finalizes_video(tmp_path):
    plan = _plan(moving=True)
    controller = _FakeController(plan.recorded_joints[-1])
    camera = _FakeCamera()

    result = execute_replay(
        plan,
        controller,
        [camera],
        tmp_path,
        replay_speed=1.0,
        controller_hz=200.0,
        max_speed_rad_s=1.0,
        max_final_pose_drift_rad=0.01,
        max_return_drift_rad=0.01,
        max_startup_drift_rad=0.01,
        waypoint_hold_s=0.001,
    )

    assert result.state_path == tmp_path / "replay_state.npz"
    assert result.state_path.is_file()
    assert result.samples >= 1
    assert result.return_to_start_drift_rad == pytest.approx(0.0)
    assert len(controller.queued) == 2
    reverse_offsets, reverse_joints, _ = controller.queued[0]
    forward_offsets, forward_joints, _ = controller.queued[1]
    assert np.all(np.diff(reverse_offsets) > 0.0)
    assert np.all(np.diff(forward_offsets) > 0.0)
    np.testing.assert_allclose(reverse_joints, plan.recorded_joints[::-1])
    np.testing.assert_allclose(forward_joints, plan.forward_joints)
    assert controller.stop_calls == 1
    assert camera.wait_calls == 1
    assert len(camera.start_paths) == 1
    assert camera.health_calls >= 1
    assert camera.stop_calls == 1
    assert (tmp_path / "fake_camera.avi").is_file()
    assert (tmp_path / "fake_camera_frame_ts.npz").is_file()

    with np.load(result.state_path, allow_pickle=False) as replay_state:
        assert replay_state["qpos"].shape[0] == result.samples
        assert replay_state["qpos"].shape[1:] == (7,)
        assert replay_state["reference_elapsed_s"].shape == (result.samples,)
        assert np.all(np.isfinite(replay_state["qpos"]))
        assert np.all(np.diff(replay_state["reference_elapsed_s"]) >= 0.0)


@pytest.mark.parametrize(
    ("keyword", "message"),
    [
        ("replay_speed", "replay_speed"),
        ("controller_hz", "controller_hz"),
        ("max_speed_rad_s", "max_speed_rad_s"),
        ("max_final_pose_drift_rad", "max_final_pose_drift_rad"),
        ("max_return_drift_rad", "max_return_drift_rad"),
        ("max_startup_drift_rad", "max_startup_drift_rad"),
        ("waypoint_hold_s", "waypoint_hold_s"),
    ],
)
def test_nan_execution_threshold_fails_before_controller_start(
    tmp_path, keyword, message
):
    plan = _plan(moving=False)
    controller = _FakeController(plan.recorded_joints[-1])
    camera = _FakeCamera()

    with pytest.raises(ReplayError, match=message):
        execute_replay(
            plan,
            controller,
            [camera],
            tmp_path,
            **{keyword: np.nan},
        )

    assert controller.prepare_calls == []
    assert controller.queued == []
    assert camera.wait_calls == 0
    assert camera.start_paths == []


@pytest.mark.parametrize(
    "field",
    [
        "elapsed_s",
        "action",
        "recorded_joints",
        "forward_joints",
        "gripper_closedness",
        "policy_hz",
    ],
)
def test_nan_replay_plan_fails_before_controller_start(tmp_path, field):
    plan = _plan(moving=False)
    if field == "policy_hz":
        corrupted = replace(plan, policy_hz=np.nan)
    else:
        value = np.asarray(getattr(plan, field)).copy()
        value.reshape(-1)[0] = np.nan
        corrupted = replace(plan, **{field: value})
    controller = _FakeController(plan.recorded_joints[-1])

    with pytest.raises(ReplayError, match="NaN|policy_hz"):
        execute_replay(corrupted, controller, [], tmp_path)

    assert controller.prepare_calls == []
    assert controller.queued == []


@pytest.mark.parametrize(
    "threshold",
    ["max_ik_recorded_delta_rad", "max_forward_joint_step_rad"],
)
def test_nan_planning_threshold_fails_before_csv_or_ik_access(threshold):
    ik = _FakeIK()
    with pytest.raises(ReplayError, match=f"{threshold}.*positive and finite"):
        build_replay_plan(
            "does-not-need-to-exist.csv",
            ik,
            **{threshold: np.nan},
        )
    assert ik.calls == []


@pytest.mark.parametrize(
    ("invalid_read_call", "phase", "expected_queued", "camera_started"),
    [
        (1, "return-to-start", 1, False),
        (3, "return-to-start verification", 1, False),
        (4, "forward Replay", 2, True),
    ],
)
def test_invalid_robot_sample_fails_closed_in_each_replay_phase(
    tmp_path,
    monkeypatch,
    invalid_read_call,
    phase,
    expected_queued,
    camera_started,
):
    _install_fast_replay_clock(monkeypatch)
    plan = _plan(moving=True)
    controller = _InvalidReadController(
        plan.recorded_joints[-1], invalid_read_call=invalid_read_call
    )
    camera = _FakeCamera()

    with pytest.raises(ReplayError, match=f"invalid robot sample during {phase}"):
        execute_replay(
            plan,
            controller,
            [camera],
            tmp_path,
            replay_speed=1.0,
            max_speed_rad_s=1.0,
            waypoint_hold_s=0.001,
        )

    assert len(controller.queued) == expected_queued
    assert controller.stop_calls == 1
    assert bool(camera.start_paths) is camera_started
    assert camera.stop_calls == (1 if camera_started else 0)


def test_forward_failure_stops_controller_before_camera_flush(tmp_path, monkeypatch):
    _install_fast_replay_clock(monkeypatch)
    plan = _plan(moving=True)
    controller = _InvalidReadController(
        plan.recorded_joints[-1], invalid_read_call=4
    )
    camera = _FakeCamera()
    events = []
    original_controller_stop = controller.stop_replay
    original_camera_stop = camera.stop_recording

    def controller_stop():
        events.append("controller_stop")
        return original_controller_stop()

    def camera_stop():
        events.append("camera_stop")
        return original_camera_stop()

    controller.stop_replay = controller_stop
    camera.stop_recording = camera_stop

    with pytest.raises(ReplayError, match="invalid robot sample during forward Replay"):
        execute_replay(
            plan,
            controller,
            [camera],
            tmp_path,
            replay_speed=1.0,
            max_speed_rad_s=1.0,
            waypoint_hold_s=0.001,
        )

    assert events[:2] == ["controller_stop", "camera_stop"]


def test_already_stopped_preflight_causes_zero_controller_and_camera_calls(tmp_path):
    plan = _plan(moving=False)
    controller = _FakeController(plan.recorded_joints[-1])
    camera = _FakeCamera()

    with pytest.raises(ReplayError, match="already interrupted"):
        execute_replay(
            plan,
            controller,
            [camera],
            tmp_path,
            stop_requested=lambda: True,
        )

    assert controller.prepare_calls == []
    assert controller.queued == []
    assert controller.stop_calls == 0
    assert camera.wait_calls == 0
    assert camera.start_paths == []


def test_missing_session_directory_fails_before_controller_start(tmp_path):
    plan = _plan(moving=False)
    controller = _FakeController(plan.recorded_joints[-1])
    missing = tmp_path / "missing-session"

    with pytest.raises(ReplayError, match="session directory does not exist"):
        execute_replay(plan, controller, [], missing)

    assert controller.prepare_calls == []
    assert controller.queued == []


def test_unwritable_session_directory_fails_before_controller_start(
    tmp_path, monkeypatch
):
    plan = _plan(moving=False)
    controller = _FakeController(plan.recorded_joints[-1])
    original_open = Path.open

    def deny_probe(path, *args, **kwargs):
        if path.name.startswith(".replay_write_probe"):
            raise PermissionError("synthetic read-only filesystem")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_probe)
    with pytest.raises(ReplayError, match="session directory is not writable"):
        execute_replay(plan, controller, [], tmp_path)

    assert controller.prepare_calls == []
    assert controller.queued == []


def test_controller_stop_failure_prevents_success_result(tmp_path, monkeypatch):
    _install_fast_replay_clock(monkeypatch)
    plan = _plan(moving=True)
    controller = _FailingStopController(plan.recorded_joints[-1])

    with pytest.raises(ReplayError, match="controller could not be stopped"):
        execute_replay(
            plan,
            controller,
            [],
            tmp_path,
            replay_speed=1.0,
            max_speed_rad_s=1.0,
            waypoint_hold_s=0.001,
        )

    assert controller.stop_calls == 1
    assert len(controller.queued) == 2
    assert (tmp_path / "replay_state.npz").is_file()


def test_primary_replay_failure_and_stop_failure_are_both_reported(
    tmp_path, monkeypatch
):
    _install_fast_replay_clock(monkeypatch)
    plan = _plan(moving=True)
    controller = _InvalidReadFailingStopController(
        plan.recorded_joints[-1], invalid_read_call=1
    )

    with pytest.raises(
        ReplayError,
        match="controller could not be stopped.*Original=ReplayError: invalid robot sample",
    ):
        execute_replay(
            plan,
            controller,
            [],
            tmp_path,
            replay_speed=1.0,
            max_speed_rad_s=1.0,
            waypoint_hold_s=0.001,
        )

    assert controller.stop_calls == 1


def test_droid_backend_replay_prepare_queue_and_stop_with_fake_rpc(monkeypatch):
    client = _FakeDroidReplayClient()
    backend = recorder.DroidBackend(
        "fake", 4242, 1.0, 0.085, client=client
    )
    monkeypatch.setattr(recorder.time, "sleep", lambda _duration: None)

    with pytest.raises(recorder.RecorderError, match="frequency must be positive"):
        backend.prepare_replay(np.nan, 0.05)
    assert client.stop_calls == 0

    prepared = backend.prepare_replay(200.0, 0.05)
    np.testing.assert_allclose(prepared, _SAFE_JOINTS)
    assert client.stop_calls == 1
    assert client.start_frequencies == [200.0]
    assert client.joint_updates == [(_SAFE_JOINTS.tolist(), False, False)]
    assert len(client.waypoint_batches) == 1
    startup_offsets, startup_joints, startup_speed = client.waypoint_batches[0]
    np.testing.assert_allclose(
        startup_offsets, [recorder.REPLAY_STARTUP_HOLD_OFFSET_S]
    )
    np.testing.assert_allclose(startup_joints, [_SAFE_JOINTS])
    assert startup_speed == pytest.approx(0.5)

    with pytest.raises(recorder.RecorderError, match="invalid Replay waypoint batch"):
        backend.queue_replay_waypoints(
            [0.2, 0.1], [_SAFE_JOINTS, _SAFE_JOINTS + 0.01], 0.5
        )
    outside_limits = _SAFE_JOINTS.copy()
    outside_limits[3] = 0.0
    with pytest.raises(recorder.RecorderError, match="invalid Replay waypoint batch"):
        backend.queue_replay_waypoints([0.1], [outside_limits], 0.5)
    assert len(client.waypoint_batches) == 1

    backend.queue_replay_waypoints(
        [0.1, 0.2], [_SAFE_JOINTS, _SAFE_JOINTS + 0.01], 0.5
    )
    assert len(client.waypoint_batches) == 2
    offsets, joints, speed = client.waypoint_batches[-1]
    np.testing.assert_allclose(offsets, [0.1, 0.2])
    np.testing.assert_allclose(joints, [_SAFE_JOINTS, _SAFE_JOINTS + 0.01])
    assert speed == pytest.approx(0.5)

    backend.set_replay_gripper_closedness(0.75)
    assert client.gripper_updates == [(0.75, False, False)]
    backend.stop_replay()
    assert client.stop_calls == 2


def test_droid_backend_refuses_replay_when_old_controller_stop_is_unverified(
    monkeypatch,
):
    client = _FakeDroidReplayClient()

    def fail_stop():
        client.stop_calls += 1
        raise RuntimeError("synthetic NUC stop failure")

    client.stop_trajectory_controller = fail_stop
    backend = recorder.DroidBackend("fake", 4242, 1.0, 0.085, client=client)
    monkeypatch.setattr(recorder.time, "sleep", lambda _duration: None)

    with pytest.raises(recorder.RecorderError, match="previous trajectory controller stopped"):
        backend.prepare_replay(200.0, 0.05)

    assert client.stop_calls == 3
    assert client.joint_updates == []
    assert client.start_frequencies == []
