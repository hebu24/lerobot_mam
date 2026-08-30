import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import get_control_reference as recorder
import reference_signal as reference_signal_module
from deployment.model_server.mam_models.trajectory import (
    load_action_normalizer as load_server_action_normalizer,
    load_reference_trajectory as load_server_reference_trajectory,
)
from reference_signal import (
    ACTION_COLUMNS,
    FINGERPRINT_ALGORITHM,
    ReferenceSignalError,
    SOURCE_FILE_DIGEST_ALGORITHM,
    action_normalization_fingerprint,
    generate_reference_artifacts,
    load_action_normalization,
    read_recorded_trajectory,
    resample_trajectory,
    uniformly_select_indices,
)


def _write_norm(path: Path, extent: float = 1.0) -> Path:
    path.write_text(
        json.dumps(
            {
                "action": {
                    "q01": [-extent] * 7,
                    "q99": [extent] * 7,
                },
                "normalized_action_dims": list(range(6)),
            }
        ),
        encoding="utf-8",
    )
    return path


def test_recorder_and_server_prefer_nested_action_q99(tmp_path):
    path = tmp_path / "mixed-stats.json"
    path.write_text(
        json.dumps(
            {
                "q01": [-10.0] * 7,
                "q99": [10.0] * 7,
                "action": {
                    "q01": [-1.0] * 7,
                    "q99": [1.0] * 7,
                },
                "normalized_action_dims": list(range(6)),
            }
        ),
        encoding="utf-8",
    )

    recorder_normalizer = load_action_normalization(path)
    server_normalizer = load_server_action_normalizer(path)

    np.testing.assert_array_equal(recorder_normalizer.q01, [-1.0] * 7)
    np.testing.assert_array_equal(recorder_normalizer.q99, [1.0] * 7)
    np.testing.assert_array_equal(server_normalizer.minimum, [-1.0] * 7)
    np.testing.assert_array_equal(server_normalizer.maximum, [1.0] * 7)


def _write_recording(
    path: Path,
    *,
    rotations=None,
    elapsed=(0.0, 0.11, 0.23, 0.51, 0.79, 1.0),
    gripper_values=None,
    teach_active=None,
) -> Path:
    if rotations is None:
        rotations = [(0.0, 0.0, 0.0)] * len(elapsed)
    if gripper_values is None:
        gripper_values = [-1.0 + 2.0 * timestamp for timestamp in elapsed]
    fields = ["sample_index", "host_time_s", "elapsed_s", *ACTION_COLUMNS]
    if teach_active is not None:
        fields.append("teach_active_0_or_1")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, (timestamp, rotation, gripper) in enumerate(
            zip(elapsed, rotations, gripper_values, strict=True)
        ):
            action = (
                timestamp,
                0.5 * timestamp,
                -0.25 * timestamp,
                *rotation,
                gripper,
            )
            row = {
                "sample_index": index + 10,
                "host_time_s": 1000.0 + timestamp,
                "elapsed_s": timestamp,
                **dict(zip(ACTION_COLUMNS, action, strict=True)),
            }
            if teach_active is not None:
                row["teach_active_0_or_1"] = teach_active[index]
            writer.writerow(row)
    return path


@pytest.mark.parametrize(
    ("signal_type", "num_points", "compact_shape", "dimensions", "point_indices"),
    [
        ("3d_point", 3, (3, 3), (0, 1, 2), (0, 2, 4)),
        ("pose", 3, (3, 7), tuple(range(7)), (0, 2, 4)),
        ("3d_flow", None, (5, 3), (0, 1, 2), None),
        ("7d_flow", None, (5, 7), tuple(range(7)), None),
        ("2d_point", 3, (3, 2), (0, 1), (0, 2, 4)),
        ("2d_flow", None, (5, 2), (0, 1), None),
    ],
)
def test_six_signal_types_generate_model_ready_mas(
    tmp_path,
    signal_type,
    num_points,
    compact_shape,
    dimensions,
    point_indices,
):
    session = tmp_path / signal_type
    session.mkdir()
    recording = _write_recording(session / f"{signal_type}.csv")
    norm_path = _write_norm(tmp_path / f"{signal_type}_norm.json")

    artifacts = generate_reference_artifacts(
        recording,
        signal_type=signal_type,
        num_points=num_points,
        action_normalization=norm_path,
        policy_hz=4.0,
    )

    assert artifacts.samples == 5
    assert artifacts.master_csv.name == "master_7d.csv"
    compact = np.load(artifacts.compact_npz, allow_pickle=False)
    control = np.load(artifacts.control_npz, allow_pickle=False)
    mas = np.load(artifacts.mas_npz, allow_pickle=False)
    assert compact["value"].shape == compact_shape
    assert control["value"].shape == control["mask"].shape == (5, 7)
    assert mas["value"].shape == mas["mask"].shape == (5, 8)
    progress = np.linspace(0.0, 1.0, 5, dtype=np.float32)
    np.testing.assert_array_equal(mas["progress"], progress)
    np.testing.assert_array_equal(mas["value"][:, 7], progress)
    np.testing.assert_array_equal(mas["mask"][:, 7], progress)
    assert str(mas["fingerprint_algorithm"]) == FINGERPRINT_ALGORITHM

    expected_mask = np.zeros((5, 7), dtype=np.float32)
    if point_indices is None:
        expected_mask[:, dimensions] = 1.0
        assert mas["selected_index"].shape == (0,)
    else:
        expected_mask[np.ix_(point_indices, dimensions)] = 1.0
        np.testing.assert_array_equal(mas["selected_index"], point_indices)
    np.testing.assert_array_equal(control["mask"], expected_mask)
    np.testing.assert_array_equal(mas["mask"][:, :7], expected_mask)
    assert np.all(control["value"][expected_mask == 0] == 0.0)
    np.testing.assert_array_equal(mas["value"][:, :7], control["value"])

    metadata = json.loads(artifacts.metadata_json.read_text(encoding="utf-8"))
    assert metadata["reference_status"] == "complete"
    assert metadata["replay_status"] == "declined"
    assert metadata["signal_type"] == signal_type
    assert metadata["source_recording_sha256"] == hashlib.sha256(
        recording.read_bytes()
    ).hexdigest()
    assert artifacts.source_recording_sha256 == metadata["source_recording_sha256"]
    assert metadata["action_normalization"]["fingerprint"] == str(
        mas["action_norm_fingerprint"]
    )


def test_q99_normalizes_only_first_six_and_masks_after_normalization(tmp_path):
    session = tmp_path / "normalization"
    session.mkdir()
    recording = _write_recording(session / "source.csv")
    norm_path = _write_norm(tmp_path / "norm.json", extent=0.5)
    artifacts = generate_reference_artifacts(
        recording,
        signal_type="7d_flow",
        action_normalization=norm_path,
        policy_hz=4.0,
    )
    control = np.load(artifacts.control_npz, allow_pickle=False)["value"]
    # x reaches and exceeds q99=0.5, hence clipping to +1.  Gripper remains
    # the raw physical -1..+1 value rather than receiving q99 normalization.
    np.testing.assert_allclose(control[:, 0], [0.0, 0.5, 1.0, 1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(control[:, 6], [-1.0, -0.5, 0.0, 0.5, 1.0], atol=1e-6)


def test_reference_progress_matches_simulation_progress_utility(tmp_path):
    repository = Path(__file__).resolve().parents[2]
    module_path = (
        repository
        / "examples"
        / "baselines"
        / "diffusion_policy"
        / "data_preprocess"
        / "utils"
        / "progress_utils.py"
    )
    spec = importlib.util.spec_from_file_location(
        "simulation_mam_progress_utils", module_path
    )
    assert spec is not None and spec.loader is not None
    simulation_progress = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(simulation_progress)

    session = tmp_path / "simulation_progress"
    session.mkdir()
    artifacts = generate_reference_artifacts(
        _write_recording(session / "source.csv"),
        signal_type="7d_flow",
        action_normalization=_write_norm(tmp_path / "progress_norm.json"),
        policy_hz=4.0,
    )
    with np.load(artifacts.mas_npz, allow_pickle=False) as mas:
        expected = simulation_progress.build_progress_array(
            traj_len=mas["value"].shape[0]
        )[:, 0]
        np.testing.assert_array_equal(mas["value"][:, 7], expected)
        np.testing.assert_array_equal(mas["mask"][:, 7], expected)


def test_rotation_resampling_uses_short_slerp_path(tmp_path):
    session = tmp_path / "slerp"
    session.mkdir()
    angles = np.deg2rad([170.0, 174.0, 178.0, -178.0, -174.0, -170.0])
    recording = _write_recording(
        session / "source.csv",
        rotations=[(float(angle), 0.0, 0.0) for angle in angles],
    )
    master = resample_trajectory(read_recorded_trajectory(recording), policy_hz=2.0)
    assert master.action.shape == (3, 7)
    # A component-wise Euler interpolation would incorrectly pass through 0.
    assert abs(float(master.action[1, 3])) > np.deg2rad(170.0)


def test_resampling_preserves_noninteger_duration_endpoint(tmp_path):
    session = tmp_path / "endpoint"
    session.mkdir()
    elapsed = (0.0, 0.13, 0.38, 0.62, 0.9)
    recording = _write_recording(session / "source.csv", elapsed=elapsed)
    master = resample_trajectory(read_recorded_trajectory(recording), policy_hz=4.0)
    np.testing.assert_allclose(master.elapsed_s, [0.0, 0.25, 0.5, 0.75, 0.9])
    assert master.elapsed_s[-1] == elapsed[-1]
    np.testing.assert_allclose(master.action[-1, 0], elapsed[-1])


def test_raw_gripper_outside_physical_contract_is_rejected(tmp_path):
    recording = _write_recording(
        tmp_path / "bad_gripper.csv",
        gripper_values=(-1.0, -0.5, 0.0, 0.5, 1.0, 1.001),
    )
    with pytest.raises(ReferenceSignalError, match=r"raw gripper.*expected \[-1,1\]"):
        read_recorded_trajectory(recording)


def test_teach_export_requires_every_row_to_be_explicitly_active(tmp_path):
    missing_flag = _write_recording(tmp_path / "missing_teach_flag.csv")
    with pytest.raises(ReferenceSignalError, match="has no teach_active_0_or_1"):
        read_recorded_trajectory(missing_flag, require_teach_active=True)

    mixed = _write_recording(
        tmp_path / "mixed_teach.csv",
        teach_active=(1, 1, 1, 0, 1, 1),
    )
    with pytest.raises(ReferenceSignalError, match="non-Teach/hold row"):
        read_recorded_trajectory(mixed, require_teach_active=True)

    all_active = _write_recording(
        tmp_path / "all_active.csv",
        teach_active=(1, 1, 1, 1, 1, 1),
    )
    trajectory = read_recorded_trajectory(all_active, require_teach_active=True)
    assert trajectory.action.shape == (6, 7)


def test_finalize_teach_session_fails_closed_and_marks_incomplete(tmp_path):
    session = tmp_path / "finalize_mixed"
    session.mkdir()
    recording = _write_recording(
        session / "source.csv",
        teach_active=(1, 1, 0, 1, 1, 1),
    )
    normalizer = load_action_normalization(_write_norm(tmp_path / "finalize_norm.json"))
    args = SimpleNamespace(
        _reference_options_resolved=True,
        _action_normalization=normalizer,
        signal_type="3d_flow",
        num_points=None,
        policy_hz=15.0,
        teach=True,
    )
    with pytest.raises(recorder.RecorderError, match="non-Teach/hold row"):
        recorder.finalize_reference_session(recording, args)
    metadata = json.loads((session / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["reference_status"] == "incomplete"


def test_time_uniform_selection_is_unique_and_k1_uses_endpoint():
    elapsed = np.asarray([0.0, 0.05, 0.4, 0.41, 1.0])
    np.testing.assert_array_equal(uniformly_select_indices(elapsed, 1), [4])
    selected = uniformly_select_indices(elapsed, 4)
    assert selected[0] == 0 and selected[-1] == 4
    assert np.all(np.diff(selected) > 0)
    with pytest.raises(ReferenceSignalError, match="1 <= K <= T"):
        uniformly_select_indices(elapsed, 6)


def test_fingerprint_uses_canonical_float32_content(tmp_path):
    normalizer = load_action_normalization(_write_norm(tmp_path / "norm.json"))
    expected = action_normalization_fingerprint(
        np.asarray([-1.0] * 7, dtype=np.float64),
        np.asarray([1.0] * 7, dtype=np.float64),
        range(6),
    )
    assert normalizer.fingerprint == expected
    assert len(expected) == 64


def test_generated_session_loads_directly_through_server_contract(tmp_path):
    session = tmp_path / "server_ready"
    session.mkdir()
    recording = _write_recording(session / "source.csv")
    norm_path = _write_norm(tmp_path / "server_norm.json")
    artifacts = generate_reference_artifacts(
        recording,
        signal_type="3d_point",
        num_points=3,
        action_normalization=norm_path,
        policy_hz=4.0,
    )
    expected = np.load(artifacts.mas_npz, allow_pickle=False)
    value, mask, metadata = load_server_reference_trajectory(
        session,
        load_server_action_normalizer(norm_path),
        policy_hz=4.0,
    )
    np.testing.assert_array_equal(value, expected["value"])
    np.testing.assert_array_equal(mask, expected["mask"])
    assert metadata["source_type"] == "mas_reference_npz"


def test_regenerating_reference_invalidates_stale_replay_metadata(tmp_path):
    session = tmp_path / "regenerated"
    session.mkdir()
    (session / "metadata.json").write_text(
        json.dumps(
            {
                "reference_status": "complete",
                "replay_status": "complete",
                "replay": {"replay_state_file": "stale_replay_state.npz"},
            }
        ),
        encoding="utf-8",
    )
    artifacts = generate_reference_artifacts(
        _write_recording(session / "source.csv"),
        signal_type="7d_flow",
        action_normalization=_write_norm(tmp_path / "regenerated_norm.json"),
        policy_hz=4.0,
    )
    metadata = json.loads(artifacts.metadata_json.read_text(encoding="utf-8"))
    assert metadata["reference_status"] == "complete"
    assert metadata["replay_status"] == "declined"
    assert metadata["replay_error"] is None
    assert metadata["replay"] is None


def test_metadata_binds_all_generated_artifacts_by_sha256(tmp_path):
    session = tmp_path / "artifact_binding"
    session.mkdir()
    artifacts = generate_reference_artifacts(
        _write_recording(session / "source.csv"),
        signal_type="3d_point",
        num_points=3,
        action_normalization=_write_norm(tmp_path / "artifact_binding_norm.json"),
        policy_hz=4.0,
    )

    metadata = json.loads(artifacts.metadata_json.read_text(encoding="utf-8"))
    digests = metadata["artifact_digests"]
    output_paths = (
        artifacts.master_csv,
        artifacts.compact_npz,
        artifacts.control_npz,
        artifacts.mas_npz,
    )
    assert metadata["reference_status"] == "complete"
    assert set(digests) == {"algorithm", *(path.name for path in output_paths)}
    assert digests["algorithm"] == SOURCE_FILE_DIGEST_ALGORITHM
    for path in output_paths:
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digests[path.name] == expected
        assert len(digests[path.name]) == 64


def test_regeneration_clears_stale_digests_until_all_outputs_are_rewritten(
    tmp_path, monkeypatch
):
    session = tmp_path / "artifact_regeneration"
    session.mkdir()
    recording = _write_recording(session / "source.csv")
    norm_path = _write_norm(tmp_path / "artifact_regeneration_norm.json")
    first = generate_reference_artifacts(
        recording,
        signal_type="7d_flow",
        action_normalization=norm_path,
        policy_hz=4.0,
    )
    first_metadata = json.loads(first.metadata_json.read_text(encoding="utf-8"))
    first_digests = first_metadata["artifact_digests"]

    # Change the source so the eventual successful regeneration must produce
    # a new binding, then fail after the incomplete metadata has been saved.
    _write_recording(
        recording,
        elapsed=(0.0, 0.1, 0.2, 0.4, 0.6, 0.9),
    )
    original_npz_writer = reference_signal_module._write_npz_atomic

    def fail_npz_write(path, **arrays):
        del path, arrays
        raise OSError("synthetic artifact write failure")

    monkeypatch.setattr(
        reference_signal_module, "_write_npz_atomic", fail_npz_write
    )
    with pytest.raises(OSError, match="synthetic artifact write failure"):
        generate_reference_artifacts(
            recording,
            signal_type="7d_flow",
            action_normalization=norm_path,
            policy_hz=4.0,
        )

    failed_metadata = json.loads(first.metadata_json.read_text(encoding="utf-8"))
    assert failed_metadata["reference_status"] == "incomplete"
    assert failed_metadata["artifact_digests"] is None

    monkeypatch.setattr(
        reference_signal_module, "_write_npz_atomic", original_npz_writer
    )
    regenerated = generate_reference_artifacts(
        recording,
        signal_type="7d_flow",
        action_normalization=norm_path,
        policy_hz=4.0,
    )
    final_metadata = json.loads(
        regenerated.metadata_json.read_text(encoding="utf-8")
    )
    final_digests = final_metadata["artifact_digests"]
    assert final_metadata["reference_status"] == "complete"
    assert final_digests != first_digests
    assert final_digests["master_7d.csv"] != first_digests["master_7d.csv"]
    for path in (
        regenerated.master_csv,
        regenerated.compact_npz,
        regenerated.control_npz,
        regenerated.mas_npz,
    ):
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        assert final_digests[path.name] == expected


class _InteractiveInput(io.StringIO):
    def isatty(self):
        return True


def test_interactive_selection_and_noninteractive_fail_closed(tmp_path):
    norm_path = _write_norm(tmp_path / "norm.json")
    base = dict(
        signal_type=None,
        num_points=None,
        action_norm_path=norm_path,
        training_fields=True,
    )
    args = SimpleNamespace(**base)
    recorder.resolve_reference_options(
        args,
        input_stream=_InteractiveInput("A\n3\n"),
        output_stream=io.StringIO(),
    )
    assert args.signal_type == "3d_point"
    assert args.num_points == 3

    with pytest.raises(recorder.RecorderError, match="requires --signal-type"):
        recorder.resolve_reference_options(
            SimpleNamespace(**base),
            input_stream=io.StringIO(""),
            output_stream=io.StringIO(),
        )
