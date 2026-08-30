import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest


MAM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAM_ROOT))

from deployment.model_server.mam_models.trajectory import (  # noqa: E402
    ACTION_COLUMNS,
    ACTION_DIMENSION_NAMES,
    ACTION_NORM_FINGERPRINT_ALGORITHM,
    ARTIFACT_DIGEST_ALGORITHM,
    SIGNAL_ACTION_DIMENSIONS,
    action_normalizer_fingerprint,
    load_action_normalizer,
    load_reference_trajectory,
)


def _normalizer(tmp_path: Path, *, extent: float = 1.0):
    path = tmp_path / f"norm-{extent:g}.json"
    path.write_text(
        json.dumps(
            {
                "q01": [-extent] * 7,
                "q99": [extent] * 7,
                "normalized_action_dims": list(range(6)),
            }
        ),
        encoding="utf-8",
    )
    return load_action_normalizer(path)


def _write_metadata(
    session: Path,
    normalizer,
    *,
    status: str = "complete",
    signal_type: str = "3d_flow",
    num_points=None,
    policy_hz: float = 15.0,
    source_samples: int = 17,
    resampled_samples: int = 5,
) -> None:
    fingerprint = action_normalizer_fingerprint(normalizer)
    (session / "metadata.json").write_text(
        json.dumps(
            {
                "reference_status": status,
                "replay_status": "declined",
                "signal_type": signal_type,
                "num_points": num_points,
                "signal_dimensions": [
                    ACTION_DIMENSION_NAMES[index]
                    for index in SIGNAL_ACTION_DIMENSIONS[signal_type]
                ],
                "policy_hz": policy_hz,
                "source_samples": source_samples,
                "resampled_samples": resampled_samples,
                "action_normalization": {
                    "mode": "q99",
                    "source": normalizer.source,
                    "q01": normalizer.minimum.tolist(),
                    "q99": normalizer.maximum.tolist(),
                    "normalized_action_dims": list(range(normalizer.normalized_dims)),
                    "fingerprint_algorithm": ACTION_NORM_FINGERPRINT_ALGORITHM,
                    "fingerprint": fingerprint,
                },
            }
        ),
        encoding="utf-8",
    )


def _update_artifact_digest(path: Path) -> None:
    metadata_path = path.parent / "metadata.json"
    if not metadata_path.is_file():
        return
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    digests = metadata.setdefault(
        "artifact_digests", {"algorithm": ARTIFACT_DIGEST_ALGORITHM}
    )
    digests["algorithm"] = ARTIFACT_DIGEST_ALGORITHM
    digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")


def _model_ready_arrays(
    length: int = 5,
    *,
    signal_type: str = "3d_flow",
    selected_index=None,
):
    progress = np.linspace(0.0, 1.0, length, dtype=np.float32)
    value = np.zeros((length, 8), dtype=np.float32)
    mask = np.zeros((length, 8), dtype=np.float32)
    dimensions = SIGNAL_ACTION_DIMENSIONS[signal_type]
    if signal_type.endswith("_point") or signal_type == "pose":
        selected_index = (
            np.asarray([0, length - 1], dtype=np.int64)
            if selected_index is None
            else np.asarray(selected_index, dtype=np.int64)
        )
        mask[np.ix_(selected_index, dimensions)] = 1.0
    else:
        selected_index = np.asarray([], dtype=np.int64)
        mask[:, dimensions] = 1.0
    action_values = np.linspace(-0.5, 0.5, length, dtype=np.float32)
    for dimension in dimensions:
        value[:, dimension] = action_values * mask[:, dimension]
    value[:, 7] = progress
    mask[:, 7] = progress
    return value, mask, progress, selected_index


def _write_model_ready(
    session: Path,
    normalizer,
    *,
    length: int = 5,
    signal_type: str = "3d_flow",
    selected_index=None,
    include_algorithm: bool = True,
    **overrides,
) -> None:
    value, mask, progress, selected = _model_ready_arrays(
        length=length,
        signal_type=signal_type,
        selected_index=selected_index,
    )
    arrays = {
        "value": value,
        "mask": mask,
        "progress": progress,
        "elapsed_s": np.arange(value.shape[0], dtype=np.float64) / 15.0,
        "selected_index": selected,
        "signal_type": np.asarray(signal_type),
        "action_norm_fingerprint": np.asarray(
            action_normalizer_fingerprint(normalizer)
        ),
    }
    if include_algorithm:
        arrays["action_norm_fingerprint_algorithm"] = np.asarray(
            ACTION_NORM_FINGERPRINT_ALGORITHM
        )
    arrays.update(overrides)
    output = session / "mas_reference.npz"
    np.savez(output, **arrays)
    _update_artifact_digest(output)


def _write_csv(path: Path, x_values=(0.0, 0.25)) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["elapsed_s", *ACTION_COLUMNS])
        writer.writeheader()
        for index, x_value in enumerate(x_values):
            action = [x_value, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
            writer.writerow(
                {
                    "elapsed_s": float(index),
                    **dict(zip(ACTION_COLUMNS, action, strict=True)),
                }
            )
    _update_artifact_digest(path)


def test_directory_prefers_valid_model_ready_npz_without_resampling(tmp_path):
    normalizer = _normalizer(tmp_path)
    session = tmp_path / "session"
    session.mkdir()
    _write_metadata(session, normalizer)
    _write_model_ready(session, normalizer)
    # This deliberately invalid master proves the model-ready artifact wins.
    (session / "master_7d.csv").write_text("not,a,trajectory\n", encoding="utf-8")

    expected_value, expected_mask, _, _ = _model_ready_arrays()
    value, mask, metadata = load_reference_trajectory(
        session, normalizer, policy_hz=15.0
    )

    np.testing.assert_array_equal(value, expected_value)
    np.testing.assert_array_equal(mask, expected_mask)
    assert metadata["source_type"] == "mas_reference_npz"
    assert metadata["reference_status"] == "complete"
    assert metadata["source_samples"] == 17
    assert metadata["resampled_samples"] == metadata["loaded_samples"] == 5


def test_model_ready_normalization_mismatch_fails_closed_without_csv_fallback(tmp_path):
    artifact_normalizer = _normalizer(tmp_path, extent=1.0)
    runtime_normalizer = _normalizer(tmp_path, extent=2.0)
    session = tmp_path / "session"
    session.mkdir()
    _write_metadata(session, artifact_normalizer)
    _write_model_ready(session, artifact_normalizer)
    _write_csv(session / "master_7d.csv")

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_reference_trajectory(session, runtime_normalizer)


def test_incomplete_model_ready_reference_fails_closed(tmp_path):
    normalizer = _normalizer(tmp_path)
    session = tmp_path / "session"
    session.mkdir()
    _write_metadata(session, normalizer, status="incomplete")
    _write_model_ready(session, normalizer)
    _write_csv(session / "master_7d.csv")

    with pytest.raises(ValueError, match="reference_status='incomplete'"):
        load_reference_trajectory(session, normalizer)


def test_model_ready_policy_hz_must_match_runtime(tmp_path):
    normalizer = _normalizer(tmp_path)
    session = tmp_path / "policy-rate"
    session.mkdir()
    _write_metadata(session, normalizer, policy_hz=15.0)
    _write_model_ready(session, normalizer)

    with pytest.raises(ValueError, match="policy_hz mismatch"):
        load_reference_trajectory(session, normalizer, policy_hz=10.0)


def test_model_ready_artifact_digest_binds_npz_to_session(tmp_path):
    normalizer = _normalizer(tmp_path)
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _write_metadata(first, normalizer)
    _write_metadata(second, normalizer)
    _write_model_ready(first, normalizer)
    value, mask, progress, selected = _model_ready_arrays()
    value[:, 0] = 0.25
    _write_model_ready(
        second,
        normalizer,
        value=value,
        mask=mask,
        progress=progress,
        selected_index=selected,
    )
    (first / "mas_reference.npz").write_bytes(
        (second / "mas_reference.npz").read_bytes()
    )

    with pytest.raises(ValueError, match="artifact digest mismatch"):
        load_reference_trajectory(first, normalizer)


def test_model_ready_metadata_requires_exact_first_six_normalized_dims(tmp_path):
    normalizer = _normalizer(tmp_path)
    session = tmp_path / "metadata-wrong-dims"
    session.mkdir()
    _write_metadata(session, normalizer)
    _write_model_ready(session, normalizer)
    metadata_path = session / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["action_normalization"]["normalized_action_dims"] = [0, 1, 2]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match=r"exactly \[0,1,2,3,4,5\]"):
        load_reference_trajectory(session, normalizer)


def test_model_ready_requires_fingerprint_algorithm(tmp_path):
    normalizer = _normalizer(tmp_path)
    session = tmp_path / "missing-algorithm"
    session.mkdir()
    _write_metadata(session, normalizer)
    _write_model_ready(session, normalizer, include_algorithm=False)

    with pytest.raises(ValueError, match="action_norm_fingerprint_algorithm"):
        load_reference_trajectory(session, normalizer)


@pytest.mark.parametrize("failure", ["progress", "masked_value", "binary_mask"])
def test_model_ready_reference_rejects_invalid_mas_contract(tmp_path, failure):
    normalizer = _normalizer(tmp_path)
    session = tmp_path / failure
    session.mkdir()
    _write_metadata(session, normalizer)
    value, mask, progress, _ = _model_ready_arrays()
    if failure == "progress":
        progress[2] = 0.9
    elif failure == "masked_value":
        value[1, 3] = 0.25
    else:
        mask[1, 3] = 0.5
    _write_model_ready(
        session,
        normalizer,
        value=value,
        mask=mask,
        progress=progress,
    )

    message = {
        "progress": "not linspace",
        "masked_value": "zero wherever",
        "binary_mask": "must be binary",
    }[failure]
    with pytest.raises(ValueError, match=message):
        load_reference_trajectory(session, normalizer)


@pytest.mark.parametrize(
    ("signal_type", "num_points"),
    [
        ("3d_point", 2),
        ("pose", 2),
        ("3d_flow", None),
        ("7d_flow", None),
        ("2d_point", 2),
        ("2d_flow", None),
    ],
)
def test_model_ready_accepts_exact_six_signal_masks(
    tmp_path, signal_type, num_points
):
    normalizer = _normalizer(tmp_path)
    session = tmp_path / signal_type
    session.mkdir()
    _write_metadata(
        session,
        normalizer,
        signal_type=signal_type,
        num_points=num_points,
    )
    _write_model_ready(session, normalizer, signal_type=signal_type)

    value, mask, metadata = load_reference_trajectory(session, normalizer)

    assert value.shape == mask.shape == (5, 8)
    assert metadata["signal_type"] == signal_type


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("unsorted_index", "sorted, unique"),
        ("wrong_mask", "signal semantics"),
        ("out_of_range_value", r"\[-1,1\]"),
        ("point_count", "does not match num_points"),
    ],
)
def test_model_ready_rejects_signal_semantic_mismatch(tmp_path, failure, message):
    normalizer = _normalizer(tmp_path)
    session = tmp_path / failure
    session.mkdir()
    if failure in {"unsorted_index", "point_count"}:
        signal_type = "3d_point"
        selected = np.asarray([4, 0], dtype=np.int64) if failure == "unsorted_index" else None
        num_points = 2 if failure == "unsorted_index" else 3
        _write_metadata(
            session,
            normalizer,
            signal_type=signal_type,
            num_points=num_points,
        )
        _write_model_ready(
            session,
            normalizer,
            signal_type=signal_type,
            selected_index=selected,
        )
    else:
        signal_type = "3d_flow"
        _write_metadata(session, normalizer, signal_type=signal_type)
        value, mask, progress, selected = _model_ready_arrays(
            signal_type=signal_type
        )
        if failure == "wrong_mask":
            mask[:, 3] = 1.0
        else:
            value[2, 0] = 1.1
        _write_model_ready(
            session,
            normalizer,
            signal_type=signal_type,
            value=value,
            mask=mask,
            progress=progress,
            selected_index=selected,
        )

    with pytest.raises(ValueError, match=message):
        load_reference_trajectory(session, normalizer)


def test_point_signal_rejects_non_uniform_selected_indices(tmp_path):
    normalizer = _normalizer(tmp_path)
    session = tmp_path / "non-uniform"
    session.mkdir()
    _write_metadata(
        session,
        normalizer,
        signal_type="3d_point",
        num_points=3,
        resampled_samples=7,
    )
    value, mask, progress, selected = _model_ready_arrays(
        length=7,
        signal_type="3d_point",
        selected_index=np.asarray([0, 1, 6], dtype=np.int64),
    )
    _write_model_ready(
        session,
        normalizer,
        length=7,
        signal_type="3d_point",
        value=value,
        mask=mask,
        progress=progress,
        selected_index=selected,
        elapsed_s=np.arange(7, dtype=np.float64) / 15.0,
    )

    with pytest.raises(ValueError, match="elapsed_s-uniform"):
        load_reference_trajectory(session, normalizer)


def test_non_7d_flow_session_without_model_ready_npz_fails_closed(tmp_path):
    normalizer = _normalizer(tmp_path)
    session = tmp_path / "sparse-without-mas"
    session.mkdir()
    _write_metadata(session, normalizer, signal_type="3d_flow")
    _write_csv(session / "master_7d.csv")

    with pytest.raises(ValueError, match="refusing to replace"):
        load_reference_trajectory(session, normalizer)


def test_interrupted_new_session_csv_is_not_treated_as_legacy(tmp_path):
    normalizer = _normalizer(tmp_path)
    session = tmp_path / "interrupted"
    session.mkdir()
    _write_metadata(
        session,
        normalizer,
        status="recording",
        signal_type="7d_flow",
    )
    _write_csv(session / "interrupted.csv")

    with pytest.raises(ValueError, match="reference_status='recording'"):
        load_reference_trajectory(session, normalizer)


def test_metadata_csv_fallback_checks_runtime_action_fingerprint(tmp_path):
    artifact_normalizer = _normalizer(tmp_path, extent=1.0)
    runtime_normalizer = _normalizer(tmp_path, extent=2.0)
    session = tmp_path / "csv-fingerprint"
    session.mkdir()
    _write_metadata(session, artifact_normalizer, signal_type="7d_flow")
    _write_csv(session / "master_7d.csv")

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_reference_trajectory(session, runtime_normalizer)


def test_metadata_csv_fallback_checks_runtime_policy_hz(tmp_path):
    normalizer = _normalizer(tmp_path)
    session = tmp_path / "csv-policy-rate"
    session.mkdir()
    _write_metadata(
        session, normalizer, signal_type="7d_flow", policy_hz=2.0
    )
    _write_csv(session / "master_7d.csv")

    with pytest.raises(ValueError, match="policy_hz mismatch"):
        load_reference_trajectory(session, normalizer, policy_hz=1.0)


def test_metadata_csv_fallback_checks_master_artifact_digest(tmp_path):
    normalizer = _normalizer(tmp_path)
    session = tmp_path / "csv-digest"
    session.mkdir()
    _write_metadata(
        session, normalizer, signal_type="7d_flow", policy_hz=1.0
    )
    master = session / "master_7d.csv"
    _write_csv(master)
    master.write_text(master.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="artifact digest mismatch"):
        load_reference_trajectory(session, normalizer, policy_hz=1.0)


def test_master_csv_precedes_legacy_csv_and_uses_runtime_q99(tmp_path):
    normalizer = _normalizer(tmp_path)
    session = tmp_path / "session"
    session.mkdir()
    _write_metadata(session, normalizer, signal_type="7d_flow", policy_hz=1.0)
    _write_csv(session / "master_7d.csv", x_values=(0.0, 0.25))
    _write_csv(session / "session.csv", x_values=(0.0, 0.75))

    value, mask, metadata = load_reference_trajectory(
        session, normalizer, policy_hz=1.0
    )

    np.testing.assert_allclose(value[:, 0], [0.0, 0.25])
    np.testing.assert_array_equal(mask[:, :7], np.ones((2, 7), dtype=np.float32))
    np.testing.assert_allclose(value[:, 7], [0.0, 1.0])
    np.testing.assert_allclose(mask[:, 7], value[:, 7])
    assert metadata["source_type"] == "master_7d_csv"


def test_legacy_session_csv_is_selected_even_with_an_auxiliary_csv(tmp_path):
    normalizer = _normalizer(tmp_path)
    session = tmp_path / "legacy"
    session.mkdir()
    _write_csv(session / "session.csv", x_values=(0.0, 0.5))
    (session / "diagnostics.csv").write_text("not,a,trajectory\n", encoding="utf-8")

    value, mask, metadata = load_reference_trajectory(
        session, normalizer, policy_hz=1.0
    )

    np.testing.assert_allclose(value[:, 0], [0.0, 0.5])
    np.testing.assert_array_equal(mask[:, :7], np.ones((2, 7), dtype=np.float32))
    assert metadata["source_type"] == "legacy_csv"


def test_action_normalizer_requires_exactly_first_six_dimensions(tmp_path):
    path = tmp_path / "wrong-dims.json"
    path.write_text(
        json.dumps(
            {
                "q01": [-1.0] * 7,
                "q99": [1.0] * 7,
                "normalized_action_dims": [0, 1, 2],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="exactly dimensions"):
        load_action_normalizer(path)


def test_action_normalizer_rejects_zero_width_first_six_dimension(tmp_path):
    path = tmp_path / "zero-width.json"
    path.write_text(
        json.dumps(
            {
                "q01": [-1.0] * 7,
                "q99": [-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                "normalized_action_dims": list(range(6)),
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="zero-width first-six"):
        load_action_normalizer(path)
