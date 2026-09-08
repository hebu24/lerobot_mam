import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn


MAM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAM_ROOT))
try:
    import msgpack  # noqa: F401
except ImportError:
    import types

    sys.modules["msgpack"] = types.SimpleNamespace(
        Packer=lambda *args, **kwargs: None,
        packb=lambda *args, **kwargs: b"",
        Unpacker=lambda *args, **kwargs: None,
        unpackb=lambda *args, **kwargs: {},
    )

from deployment.model_server.mam_models.mam_policy import (  # noqa: E402
    MAMPolicy,
    _validate_state_progress_contract,
)
from deployment.model_server.server_mam_policy import MAMInferencePolicy  # noqa: E402


class _ActionNorm:
    normalized_dims = 6


class _CapturingMAM:
    obs_horizon = 2
    pred_horizon = 16
    act_horizon = 15
    action_dim = 7
    num_cameras = 2
    long_backward = 0
    long_forward = 2
    short_horizon = 0
    action_normalizer = _ActionNorm()

    def __init__(self, state_dim, state_progress_contract=None):
        self.state_dim = state_dim
        self.state_progress_contract = state_progress_contract
        self.received_state = None

    def predict(self, rgb, state, long_value, long_mask, short_value, short_mask):
        self.received_state = state.detach().cpu().numpy()
        result = np.ones((state.shape[0], self.act_horizon, 7), dtype=np.float32)
        return result, result * 0.5

    def metadata(self):
        minimum = np.concatenate(
            (-np.ones(25, dtype=np.float32), np.zeros(self.state_dim - 25, dtype=np.float32))
        )
        maximum = np.ones(self.state_dim, dtype=np.float32)
        metadata = {
            "obs_horizon": self.obs_horizon,
            "pred_horizon": self.pred_horizon,
            "act_horizon": self.act_horizon,
            "action_dim": self.action_dim,
            "state_dim": self.state_dim,
            "state_norm_min": minimum,
            "state_norm_max": maximum,
            "state_norm_scale": maximum - minimum,
        }
        if self.state_progress_contract is not None:
            metadata["state_progress_contract"] = self.state_progress_contract
        return metadata


class _PrefixSTPM:
    camera_names = ["base_camera", "hand_camera"]
    state_paths = ["obs/agent/qpos", "obs/agent/qvel", "obs/extra/tcp_pose"]
    state_dim = 25
    n_obs_steps = 2
    frame_gap = 2
    history_frames = 5
    def __init__(self, checkpoint_path="synthetic-stpm.pt", config_path="synthetic-config.yaml"):
        self.checkpoint_path = str(checkpoint_path)
        self.config_path = str(config_path)
        self.prefix_lengths = []

    def predict_progress(self, images, state):
        self.prefix_lengths.append(int(state.shape[0]))
        # The marker in the newest state makes it observable if the server
        # leaks a future frame or copies the newest prediction backward.
        return state[-1, 0] / 10.0


def _payload(history_length=5):
    frames = [
        np.full((8, 8, 3), index, dtype=np.uint8)
        for index in range(history_length)
    ]
    state = np.zeros((history_length, 25), dtype=np.float32)
    state[:, 0] = np.arange(1, history_length + 1, dtype=np.float32)
    return {
        "image": [frames[-2:], frames[-2:]],
        "state": state[-2:].copy(),
        "stpm_image": [frames, frames],
        "stpm_state": state,
        "mam_observation_timestamps": np.arange(
            history_length - 2, history_length, dtype=np.float64
        )
        * 0.1,
        "stpm_timestamps": np.arange(history_length, dtype=np.float64) * 0.1,
    }


_DEFAULT_CONTRACT = object()


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _contract(stpm):
    return {
        "schema_version": 1,
        "client_state_dim": 25,
        "stpm_state_dim": 25,
        "mam_state_dim": 26,
        "state_progress_index": 25,
        "progress_source": "causal_stpm_prefix",
        "timestamp_alignment": "exact_trailing_observation_timestamps",
        "progress_raw_range": [0.0, 1.0],
        "stpm_checkpoint_sha256": _sha256(stpm.checkpoint_path),
        "stpm_config_sha256": _sha256(stpm.config_path),
    }


def _policy(state_dim, tmp_path, state_progress_contract=_DEFAULT_CONTRACT):
    reference = np.zeros((6, 8), dtype=np.float32)
    reference[:, -1] = np.linspace(0.0, 1.0, 6, dtype=np.float32)
    mask = np.ones_like(reference)
    mask[:, -1] = reference[:, -1]
    checkpoint = tmp_path / "synthetic-stpm.pt"
    config = tmp_path / "synthetic-config.yaml"
    checkpoint.write_bytes(b"synthetic STPM weights\n")
    config.write_bytes(b"synthetic STPM config\n")
    stpm = _PrefixSTPM(checkpoint, config)
    if state_progress_contract is _DEFAULT_CONTRACT:
        state_progress_contract = _contract(stpm) if state_dim == 26 else None
    mam = _CapturingMAM(state_dim, state_progress_contract)
    policy = MAMInferencePolicy(
        mam,
        stpm,
        reference,
        mask,
        {"source": "synthetic"},
        torch.device("cpu"),
    )
    return policy, mam, stpm


def test_legacy_25d_checkpoint_keeps_one_latest_progress_call(tmp_path):
    policy, mam, stpm = _policy(25, tmp_path)
    payload = _payload()

    result = policy.predict_action([payload])

    assert stpm.prefix_lengths == [5]
    assert mam.received_state.shape == (1, 2, 25)
    np.testing.assert_array_equal(mam.received_state[0], payload["state"])
    np.testing.assert_allclose(result["stpm_progress"], [0.5])
    assert "mam_observation_progress" not in result
    metadata = policy.metadata()
    assert metadata["obs_state_dim"] == metadata["client_state_dim"] == 25
    assert metadata["stpm_state_dim"] == metadata["mam_state_dim"] == 25
    assert metadata["mam_state_has_progress"] is False
    assert metadata["state_norm_min"].shape == (25,)


def test_26d_checkpoint_uses_distinct_causal_prefix_for_each_observation(tmp_path):
    policy, mam, stpm = _policy(26, tmp_path)
    payload = _payload(history_length=6)

    result = policy.predict_action([payload])

    # Both observations receive a complete five-frame STPM context, ending at
    # different times; the earlier observation still cannot see frame six.
    assert stpm.prefix_lengths == [5, 6]
    assert mam.received_state.shape == (1, 2, 26)
    np.testing.assert_array_equal(mam.received_state[0, :, :25], payload["state"])
    np.testing.assert_allclose(mam.received_state[0, :, 25], [0.5, 0.6])
    np.testing.assert_allclose(result["mam_observation_progress"], [[0.5, 0.6]])
    np.testing.assert_allclose(result["stpm_progress"], [0.6])

    metadata = policy.metadata()
    assert metadata["client_state_dim"] == metadata["stpm_state_dim"] == 25
    assert metadata["mam_state_dim"] == 26
    assert metadata["mam_state_has_progress"] is True
    assert metadata["mam_state_progress_source"] == "causal_stpm_prefix"
    assert metadata["requires_observation_timestamps"] is True
    assert metadata["state_progress_contract"] == mam.state_progress_contract
    assert metadata["stpm_model_history_frames"] == 5
    assert metadata["stpm_history_frames"] == 6
    assert metadata["state_norm_min"].shape == (25,)
    assert metadata["mam_state_norm_min"].shape == (26,)
    assert metadata["mam_progress_norm_min"] == 0.0
    assert metadata["mam_progress_norm_max"] == 1.0


def test_26d_checkpoint_fails_closed_when_mam_and_stpm_observations_differ(tmp_path):
    policy, _, _ = _policy(26, tmp_path)
    payload = _payload(history_length=6)
    payload["state"][0, 1] = 123.0

    with pytest.raises(ValueError, match="exact trailing observations"):
        policy.predict_action([payload])


@pytest.mark.parametrize("state_dim", [24, 27])
def test_unsupported_mam_state_dimension_fails_closed(tmp_path, state_dim):
    with pytest.raises(ValueError, match="supports only.*25D.*26D"):
        _policy(state_dim, tmp_path)


def test_non_25d_stpm_checkpoint_fails_closed():
    reference = np.zeros((2, 8), dtype=np.float32)
    mask = np.zeros_like(reference)
    stpm = _PrefixSTPM()
    stpm.state_dim = 24
    with pytest.raises(ValueError, match="requires a 25D STPM checkpoint"):
        MAMInferencePolicy(
            _CapturingMAM(25),
            stpm,
            reference,
            mask,
            {"source": "synthetic"},
            torch.device("cpu"),
        )


def test_26d_checkpoint_missing_progress_contract_fails_closed(tmp_path):
    with pytest.raises(ValueError, match="no validated state_progress_contract"):
        _policy(26, tmp_path, state_progress_contract=None)


def test_26d_checkpoint_stpm_provenance_mismatch_fails_closed(tmp_path):
    checkpoint = tmp_path / "standalone-stpm.pt"
    config = tmp_path / "standalone-config.yaml"
    checkpoint.write_bytes(b"actual checkpoint")
    config.write_bytes(b"actual config")
    stpm = _PrefixSTPM(checkpoint, config)
    contract = _contract(stpm)
    contract["stpm_checkpoint_sha256"] = "0" * 64
    mam = _CapturingMAM(26, contract)
    reference = np.zeros((2, 8), dtype=np.float32)

    with pytest.raises(ValueError, match="different STPM checkpoint"):
        MAMInferencePolicy(
            mam,
            stpm,
            reference,
            np.zeros_like(reference),
            {"source": "synthetic"},
            torch.device("cpu"),
        )


def test_26d_contract_schema_and_digest_format_fail_closed():
    valid = {
        "schema_version": 1,
        "client_state_dim": 25,
        "stpm_state_dim": 25,
        "mam_state_dim": 26,
        "state_progress_index": 25,
        "progress_source": "causal_stpm_prefix",
        "timestamp_alignment": "exact_trailing_observation_timestamps",
        "progress_raw_range": [0.0, 1.0],
        "stpm_checkpoint_sha256": "a" * 64,
        "stpm_config_sha256": "b" * 64,
    }
    assert _validate_state_progress_contract(valid, 26) == valid

    wrong_source = dict(valid, progress_source="ground_truth")
    with pytest.raises(ValueError, match="invalid.*state_progress_contract fields"):
        _validate_state_progress_contract(wrong_source, 26)
    bad_digest = dict(valid, stpm_config_sha256="not-a-digest")
    with pytest.raises(ValueError, match="must be a SHA-256 digest"):
        _validate_state_progress_contract(bad_digest, 26)


def test_26d_payload_missing_timestamps_fails_closed(tmp_path):
    policy, _, _ = _policy(26, tmp_path)
    payload = _payload(history_length=6)
    del payload["mam_observation_timestamps"]

    with pytest.raises(ValueError, match="mam_observation_timestamps"):
        policy.predict_action([payload])


def test_26d_payload_misaligned_timestamps_fails_closed(tmp_path):
    policy, _, _ = _policy(26, tmp_path)
    payload = _payload(history_length=6)
    payload["mam_observation_timestamps"][0] += 0.01

    with pytest.raises(ValueError, match="identical timestamps"):
        policy.predict_action([payload])


def test_checkpoint_normalizer_includes_progress_dimension():
    policy = MAMPolicy.__new__(MAMPolicy)
    nn.Module.__init__(policy)
    policy.state_dim = 26
    policy.register_buffer(
        "state_norm_min", torch.cat((-torch.ones(25), torch.tensor([0.0])))
    )
    policy.register_buffer(
        "state_norm_max", torch.cat((torch.ones(25), torch.tensor([1.0])))
    )
    policy.register_buffer(
        "state_norm_scale", torch.cat((2.0 * torch.ones(25), torch.tensor([1.0])))
    )
    state = torch.zeros((1, 2, 26), dtype=torch.float32)
    state[0, :, 25] = torch.tensor([0.25, 0.75])

    normalized = policy.normalize_state(state)

    torch.testing.assert_close(normalized[0, :, 25], torch.tensor([-0.5, 0.5]))
