import sys
from pathlib import Path

import numpy as np
import torch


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

from deployment.model_server.server_mam_policy import MAMInferencePolicy  # noqa: E402


class _ActionNorm:
    normalized_dims = 6


class _MAM:
    obs_horizon = 2
    pred_horizon = 16
    act_horizon = 15
    action_dim = 7
    state_dim = 25
    num_cameras = 2
    long_backward = 0
    long_forward = 2
    short_horizon = 0
    action_normalizer = _ActionNorm()

    def predict(self, rgb, state, long_value, long_mask, short_value, short_mask):
        assert rgb.shape == (1, 2, 2, 3, 8, 8)
        assert state.shape == (1, 2, 25)
        assert long_value.shape == long_mask.shape == (1, 2, 16)
        assert short_value.shape == short_mask.shape == (1, 2, 0)
        result = np.ones((1, 15, 7), dtype=np.float32)
        return result, result * 0.5

    def metadata(self):
        return {
            "obs_horizon": 2,
            "pred_horizon": 16,
            "act_horizon": 15,
            "action_dim": 7,
            "state_dim": 25,
        }


class _STPM:
    camera_names = ["base_camera", "hand_camera"]
    state_paths = ["obs/agent/qpos", "obs/agent/qvel", "obs/extra/tcp_pose"]
    state_dim = 25
    n_obs_steps = 2
    frame_gap = 2
    history_frames = 5
    checkpoint_path = "synthetic-stpm.pt"
    config_path = "synthetic-config.yaml"

    def predict_progress(self, images, state):
        assert images.shape == (5, 2, 3, 8, 8)
        assert state.shape == (5, 25)
        return torch.tensor(0.6)


def test_websocket_payload_contract_builds_stpm_and_mam_inputs():
    reference = np.zeros((4, 8), dtype=np.float32)
    reference[:, -1] = np.linspace(0, 1, 4)
    mask = np.ones_like(reference)
    mask[:, -1] = reference[:, -1]
    policy = MAMInferencePolicy(
        _MAM(),
        _STPM(),
        reference,
        mask,
        {"csv_path": "synthetic.csv"},
        torch.device("cpu"),
    )
    frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(5)]
    result = policy.predict_action(
        examples=[
            {
                "image": [frames[-2:], frames[-2:]],
                "state": np.zeros((2, 25), dtype=np.float32),
                "stpm_image": [frames, frames],
                "stpm_state": np.zeros((5, 25), dtype=np.float32),
            }
        ]
    )
    assert result["normalized_actions"].shape == (1, 15, 7)
    assert result["raw_normalized_actions"].shape == (1, 15, 7)
    np.testing.assert_allclose(result["stpm_progress"], [0.6])
    assert result["mas_anchor_indices"].shape == (1, 2)
    metadata = policy.metadata()
    assert metadata["state_input"] == "raw_physical"
    assert metadata["stpm_history_frames"] == 5
