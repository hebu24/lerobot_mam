import csv
import json
import os
import pty
import tempfile
import termios
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import get_control_reference as recorder

try:
    import cv2  # noqa: F401

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class FakeDroidClient:
    def __init__(self):
        self.commands = []
        self.closed = False

    def get_robot_state(self):
        return (
            {
                "cartesian_position": [0.4, -0.1, 0.3, 0.1, 0.2, -0.3],
                "gripper_position": 0.25,
                "joint_positions": [0.1] * 7,
                "joint_velocities": [0.2] * 7,
            },
            {"robot_timestamp_seconds": 12, "robot_timestamp_nanos": 500_000_000},
        )

    def get_controller_status(self):
        return {"status": "ready", "status_reason": "ok"}

    def preflight_check(self):
        return True

    def update_joints(self, joints, velocity, blocking):
        self.commands.append((joints, velocity, blocking))

    def close(self):
        self.closed = True


class FakeGrabCamera(recorder.ThreadedVideoCamera):
    """Synthetic threaded camera producing distinct frames at native fps."""

    def __init__(self, name="third_rs", size=(320, 240), fps=1000.0):
        super().__init__(name, size, fps)
        self._frame_index = 0
        self._start_capture_thread()

    def _grab(self):
        frame = np.full(
            (self.frame_size[1], self.frame_size[0], 3),
            self._frame_index % 256,
            dtype=np.uint8,
        )
        self._frame_index += 1
        time.sleep(1.0 / self.native_fps)
        return frame, time.time()


class ManualCamera(recorder.ThreadedVideoCamera):
    """Camera without a capture thread; frames are fed by the test directly."""

    def _grab(self):
        return None


class GetControlReferenceTest(unittest.TestCase):
    def test_droid_combined_state_semantics(self):
        backend = recorder.DroidBackend(
            host="fake",
            port=4242,
            timeout_s=1,
            max_gripper_width_m=0.08,
            client=FakeDroidClient(),
        )
        sample = backend.read_sample()
        self.assertEqual(sample.eef_xyz_m, (0.4, -0.1, 0.3))
        self.assertEqual(sample.eef_rpy_rad, (0.1, 0.2, -0.3))
        self.assertAlmostEqual(sample.gripper_closedness, 0.25)
        self.assertAlmostEqual(sample.gripper_width_m, 0.06)
        self.assertAlmostEqual(sample.robot_time_s, 12.5)
        self.assertEqual(len(sample.joint_positions_rad), 7)

    def test_teach_requires_ready_and_tracks_measurement(self):
        client = FakeDroidClient()
        backend = recorder.DroidBackend("fake", 4242, 1, 0.085, client=client)
        backend.enable_teach()
        sample = backend.read_sample()
        backend.teach_tick(sample)
        self.assertEqual(len(client.commands), 2)
        self.assertEqual(client.commands[-1][0], [0.1] * 7)
        self.assertEqual(client.commands[-1][1:], (False, False))
        backend.disable_teach(sample)
        self.assertEqual(len(client.commands), 3)
        with self.assertRaises(recorder.RecorderError):
            backend.teach_tick(sample)

    def test_csv_and_metadata(self):
        client = FakeDroidClient()
        backend = recorder.DroidBackend("fake", 4242, 1, 0.085, client=client)
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "session"
            args = SimpleNamespace(
                output=session,
                teach=False,
                hz=100.0,
                duration_s=0.0,
                print_hz=0.0,
                backend="droid",
                host="fake",
                port=4242,
                gripper_port=50052,
            )
            calls = 0

            def stop():
                nonlocal calls
                calls += 1
                return calls > 3

            path, count, _elapsed = recorder.record(args, backend, stop)
            self.assertEqual(path, session / "session.csv")
            self.assertEqual(count, 3)
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertNotIn(None, rows[0])
            self.assertEqual(float(rows[0]["eef_x_m"]), 0.4)
            self.assertAlmostEqual(
                float(rows[0]["gripper_closedness_0_open_1_closed"]), 0.25
            )
            self.assertAlmostEqual(
                float(rows[0]["training_action_gripper_minus1_closed_plus1_open"]),
                0.5,
            )
            self.assertAlmostEqual(float(rows[0]["training_finger_joint1_m"]), 0.03)
            self.assertAlmostEqual(float(rows[0]["training_finger_joint2_m"]), 0.03)
            self.assertAlmostEqual(
                float(rows[0]["training_action_x_m"]),
                float(rows[0]["training_tcp_x_m"]),
            )
            self.assertEqual(int(rows[0]["teach_active_0_or_1"]), 0)
            metadata = json.loads(path.with_suffix(".metadata.json").read_text())
            self.assertEqual(metadata["backend"], "droid")
            self.assertFalse(metadata["teach_mode"])
            self.assertTrue(metadata["training_fields_enabled"])
            self.assertEqual(metadata["cameras"], {})
            self.assertEqual(
                metadata["training_contract"]["tcp_pose"],
                "fr3_link0 -> fr3_link8 [x,y,z,qw,qx,qy,qz]",
            )

    def test_reference_marker_is_persisted_before_artifact_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = root / "reference"
            session.mkdir()
            norm_path = root / "norm.json"
            norm_path.write_text(
                json.dumps(
                    {
                        "q01": [-1.0] * 7,
                        "q99": [1.0] * 7,
                        "normalized_action_dims": list(range(6)),
                    }
                ),
                encoding="utf-8",
            )
            args = SimpleNamespace(
                _action_normalization=recorder.load_action_normalization(norm_path),
                signal_type="3d_point",
                num_points=3,
                policy_hz=15.0,
            )
            output_path = session / "reference.csv"

            marker = recorder.write_reference_session_marker(output_path, args)
            metadata = json.loads(marker.read_text(encoding="utf-8"))

            self.assertEqual(marker, session / "metadata.json")
            self.assertEqual(metadata["reference_status"], "recording")
            self.assertEqual(metadata["signal_type"], "3d_point")
            self.assertEqual(metadata["num_points"], 3)
            self.assertEqual(metadata["policy_hz"], 15.0)
            self.assertEqual(
                metadata["action_normalization"]["normalized_action_dims"],
                list(range(6)),
            )

    def test_training_fk_matches_reference_values(self):
        projector = recorder.FR3TrainingProjector(recorder.DEFAULT_TRAINING_URDF)
        position, quaternion_wxyz, euler_xyz = projector.forward_kinematics([0.1] * 7)
        np.testing.assert_allclose(
            position,
            [0.125269043845100, 0.029308964998619, 0.925637166074340],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            quaternion_wxyz,
            [-0.014894116701085, 0.993760669165504, 0.099210522932031, 0.048735714286103],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            euler_xyz,
            [-3.102135529574731, 0.094046540958513, -0.200864443691354],
            atol=1e-12,
        )

    def test_argument_safety_gates(self):
        with self.assertRaises(SystemExit):
            recorder.parse_args(["--teach"])
        with self.assertRaises(SystemExit):
            recorder.parse_args(
                ["--backend", "polymetis", "--teach", "--confirm-teach"]
            )
        self.assertEqual(recorder.parse_args([]).hz, 30.0)
        self.assertEqual(
            recorder.parse_args(["--teach", "--confirm-teach"]).hz,
            100.0,
        )
        with self.assertRaises(SystemExit):
            recorder.parse_args(
                ["--teach", "--confirm-teach", "--hz", "15"]
            )
        self.assertTrue(recorder.parse_args([]).training_fields)
        self.assertFalse(recorder.parse_args(["--no-training-fields"]).training_fields)
        self.assertTrue(recorder.parse_args([]).key_control)
        self.assertFalse(recorder.parse_args(["--no-key-control"]).key_control)

    def test_read_only_keyboard_state_uses_r_then_s(self):
        state = recorder.InteractiveControlState(teach_available=False)
        self.assertEqual(state.feed("t"), "teach_unavailable")
        self.assertEqual(state.feed("R"), "start_recording")
        self.assertTrue(state.recording_active)
        self.assertFalse(state.dragging_active)
        self.assertEqual(state.feed("s"), "stop_recording")
        self.assertTrue(state.recording_completed)

    def test_teach_and_recording_controls_are_independent(self):
        state = recorder.InteractiveControlState(teach_available=True)
        self.assertEqual(state.feed("t"), "start_dragging")
        self.assertTrue(state.dragging_active)
        self.assertFalse(state.recording_active)
        self.assertEqual(state.feed("r"), "start_recording")
        self.assertTrue(state.dragging_active)
        self.assertTrue(state.recording_active)
        self.assertEqual(state.feed("s"), "stop_recording")
        self.assertTrue(state.dragging_active)
        self.assertFalse(state.recording_active)
        self.assertEqual(state.feed("q"), "stop_dragging")
        self.assertFalse(state.dragging_active)
        self.assertTrue(state.recording_completed)

    def test_dragging_can_stop_while_recording_continues(self):
        state = recorder.InteractiveControlState(teach_available=True)
        self.assertEqual(state.feed("r"), "start_recording")
        self.assertEqual(state.feed("t"), "start_dragging")
        self.assertEqual(state.feed("q"), "stop_dragging")
        self.assertTrue(state.recording_active)
        self.assertFalse(state.dragging_active)
        self.assertEqual(state.feed("s"), "stop_recording")

    def test_terminal_key_controller_reads_keys_and_restores_tty(self):
        master_fd, slave_fd = pty.openpty()
        stream = os.fdopen(os.dup(slave_fd), "r", encoding="utf-8")
        original_settings = termios.tcgetattr(slave_fd)
        try:
            controller = recorder.TerminalKeyController(
                teach_available=False,
                requested=True,
                stream=stream,
            )
            with controller:
                os.write(master_fd, b"r")
                self.assertEqual(controller.poll_events(timeout_s=0.1), ["start_recording"])
                os.write(master_fd, b"s")
                self.assertEqual(controller.poll_events(timeout_s=0.1), ["stop_recording"])
            self.assertEqual(termios.tcgetattr(slave_fd), original_settings)
        finally:
            stream.close()
            os.close(master_fd)
            os.close(slave_fd)

    def test_record_loop_keeps_recording_when_dragging_stops(self):
        class ScriptedController:
            def __init__(self, teach_available, requested):
                self.state = recorder.InteractiveControlState(
                    teach_available=teach_available
                )
                self.requested = requested
                self._key_batches = [("t", "r"), ("q",), ("s",)]

            @property
            def active(self):
                return self.requested

            def __enter__(self):
                return self

            def __exit__(self, _exc_type, _exc, _traceback):
                return None

            def announce_controls(self):
                return None

            def poll_events(self, timeout_s=0.0):
                del timeout_s
                keys = self._key_batches.pop(0)
                return [event for key in keys if (event := self.state.feed(key))]

        client = FakeDroidClient()
        backend = recorder.DroidBackend("fake", 4242, 1, 0.085, client=client)
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "independent"
            args = SimpleNamespace(
                output=session,
                teach=True,
                key_control=True,
                hz=200.0,
                duration_s=0.0,
                print_hz=0.0,
                backend="droid",
                host="fake",
                port=4242,
                gripper_port=50052,
                training_fields=False,
                training_urdf=Path(directory) / "unused.urdf",
            )
            with mock.patch.object(
                recorder, "TerminalKeyController", ScriptedController
            ):
                path, count, _elapsed = recorder.record(args, backend, lambda: False)

            self.assertEqual(count, 2)
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(
                [int(row["teach_active_0_or_1"]) for row in rows],
                [1, 0],
            )
            metadata = json.loads(path.with_suffix(".metadata.json").read_text())
            self.assertEqual(metadata["record_start_key"], "r")
            self.assertEqual(metadata["record_stop_key"], "s")
            self.assertEqual(metadata["teach_start_key"], "t")
            self.assertEqual(metadata["teach_stop_key"], "q")

    def test_existing_output_is_not_overwritten(self):
        client = FakeDroidClient()
        backend = recorder.DroidBackend("fake", 4242, 1, 0.085, client=client)
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "session"
            session.mkdir()
            (session / "keep me").write_text("data\n")
            args = SimpleNamespace(
                output=session,
                teach=False,
                hz=30.0,
                duration_s=0.0,
                print_hz=0.0,
                backend="droid",
                host="fake",
                port=4242,
                gripper_port=50052,
            )
            with self.assertRaises(recorder.RecorderError):
                recorder.record(args, backend, lambda: True)
            self.assertEqual((session / "keep me").read_text(), "data\n")

    def test_training_fields_can_be_disabled_without_loading_urdf(self):
        client = FakeDroidClient()
        backend = recorder.DroidBackend("fake", 4242, 1, 0.085, client=client)
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "raw_only"
            args = SimpleNamespace(
                output=session,
                teach=False,
                hz=30.0,
                duration_s=0.0,
                print_hz=0.0,
                backend="droid",
                host="fake",
                port=4242,
                gripper_port=50052,
                training_fields=False,
                training_urdf=Path(directory) / "missing.urdf",
            )
            calls = 0

            def stop():
                nonlocal calls
                calls += 1
                return calls > 1

            path, count, _elapsed = recorder.record(args, backend, stop)
            self.assertEqual(count, 1)
            with path.open(newline="") as handle:
                row = next(csv.DictReader(handle))
            self.assertNotIn("training_tcp_x_m", row)
            metadata = json.loads(path.with_suffix(".metadata.json").read_text())
            self.assertFalse(metadata["training_fields_enabled"])

    def test_zero_samples_is_an_error(self):
        client = FakeDroidClient()
        backend = recorder.DroidBackend("fake", 4242, 1, 0.085, client=client)
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "session"
            args = SimpleNamespace(
                output=session,
                teach=False,
                hz=30.0,
                duration_s=0.0,
                print_hz=0.0,
                backend="droid",
                host="fake",
                port=4242,
                gripper_port=50052,
            )
            with self.assertRaises(recorder.RecorderError):
                recorder.record(args, backend, lambda: True)
            self.assertTrue((session / "session.csv").exists())

    def test_quaternion_to_rpy(self):
        rpy = recorder.PolymetisBackend._quaternion_to_rpy([0, 0, 0, 1])
        np.testing.assert_allclose(rpy, np.zeros(3), atol=1e-12)

    def test_camera_argument_parsing(self):
        args = recorder.parse_args([])
        self.assertEqual(args.cameras, "both")
        self.assertEqual(args.rs_fps, 30)
        self.assertEqual(args.zed_width, 1344)
        self.assertEqual(recorder.parse_args(["--cameras", "none"]).cameras, "none")
        self.assertEqual(recorder.parse_args(["--cameras", "wrist"]).cameras, "wrist")
        with self.assertRaises(SystemExit):
            recorder.parse_args(["--cameras", "bogus"])
        with self.assertRaises(SystemExit):
            recorder.parse_args(["--output", "session.csv"])
        with self.assertRaises(SystemExit):
            recorder.parse_args(["--rs-fps", "0"])

    @unittest.skipUnless(HAS_CV2, "opencv is required for video encoding")
    def test_threaded_camera_records_video_and_timestamps(self):
        camera = FakeGrabCamera(name="third_rs", fps=500.0)
        try:
            camera.wait_until_ready(timeout_s=5.0)
            with tempfile.TemporaryDirectory() as directory:
                video_path = Path(directory) / "third_rs.avi"
                camera.start_recording(video_path)
                time.sleep(0.2)
                returned = camera.stop_recording()
                self.assertEqual(returned, video_path)
                self.assertTrue(video_path.stat().st_size > 0)
                timestamps = np.load(Path(directory) / "third_rs_frame_ts.npz")["timestamps"]
                self.assertGreaterEqual(timestamps.size, 5)
                self.assertTrue(np.all(np.diff(timestamps) > 0.0))
                self.assertEqual(camera.last_record_frame_count, timestamps.size)
        finally:
            camera.close()

    @unittest.skipUnless(HAS_CV2, "opencv is required for video encoding")
    def test_camera_encoder_gap_fill_and_strictly_increasing(self):
        camera = ManualCamera("third_rs", (320, 240), 60.0)
        try:
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            with camera._latest_lock:
                camera._latest_frame = frame
                camera._latest_monotonic = time.monotonic()
            with tempfile.TemporaryDirectory() as directory:
                camera.start_recording(Path(directory) / "gap.avi")
                camera._write_frame_locked(frame, 100.0)
                camera._write_frame_locked(frame, 100.0)  # duplicate -> nextafter bump
                camera._write_frame_locked(frame, 100.016)
                camera._write_frame_locked(frame, 100.5)  # gap -> capped duplicates
                camera.stop_recording()
                timestamps = np.load(Path(directory) / "gap_frame_ts.npz")["timestamps"]
                # 4 real frames + 12 capped duplicates for the 0.484 s gap.
                self.assertEqual(timestamps.size, 16)
                self.assertTrue(np.all(np.diff(timestamps) > 0.0))
        finally:
            camera.close()

    @unittest.skipUnless(HAS_CV2, "opencv is required for video encoding")
    def test_check_health_flags_stale_frames_only_while_recording(self):
        camera = ManualCamera("third_rs", (320, 240), 60.0)
        try:
            camera._recording = True
            with camera._latest_lock:
                camera._latest_monotonic = time.monotonic() - 5.0
            with self.assertRaises(recorder.RecorderError):
                camera.check_health()
            camera._recording = False
            camera.check_health()
        finally:
            camera.close()

    @unittest.skipUnless(HAS_CV2, "opencv is required for video encoding")
    def test_session_directory_contains_videos_and_metadata(self):
        client = FakeDroidClient()
        backend = recorder.DroidBackend("fake", 4242, 1, 0.085, client=client)
        cameras = [FakeGrabCamera("third_rs"), FakeGrabCamera("wrist_zed")]
        try:
            with tempfile.TemporaryDirectory() as directory:
                session = Path(directory) / "session"
                args = SimpleNamespace(
                    output=session,
                    teach=False,
                    hz=200.0,
                    duration_s=0.0,
                    print_hz=0.0,
                    backend="droid",
                    host="fake",
                    port=4242,
                    gripper_port=50052,
                )
                calls = 0

                def stop():
                    nonlocal calls
                    calls += 1
                    return calls > 3

                with mock.patch.object(
                    recorder, "make_cameras", lambda _args: cameras
                ):
                    path, count, _elapsed = recorder.record(args, backend, stop)
                self.assertEqual(path, session / "session.csv")
                self.assertEqual(count, 3)
                for name in ("third_rs", "wrist_zed"):
                    self.assertTrue((session / f"{name}.avi").stat().st_size > 0)
                    timestamps = np.load(session / f"{name}_frame_ts.npz")["timestamps"]
                    self.assertGreaterEqual(timestamps.size, 1)
                    self.assertTrue(np.all(np.diff(timestamps) > 0.0))
                metadata = json.loads(
                    (session / "session.metadata.json").read_text()
                )
                self.assertEqual(set(metadata["cameras"]), {"third_rs", "wrist_zed"})
                self.assertEqual(
                    metadata["cameras"]["third_rs"]["video_file"], "third_rs.avi"
                )
                self.assertEqual(
                    sorted(p.name for p in session.iterdir()),
                    [
                        "session.csv",
                        "session.metadata.json",
                        "third_rs.avi",
                        "third_rs_frame_ts.npz",
                        "wrist_zed.avi",
                        "wrist_zed_frame_ts.npz",
                    ],
                )
        finally:
            for camera in cameras:
                camera.close()


if __name__ == "__main__":
    unittest.main()
