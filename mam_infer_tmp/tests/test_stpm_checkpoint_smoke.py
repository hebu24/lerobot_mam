import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml


MAM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAM_ROOT))

from deployment.model_server.mam_models import stpm as stpm_module  # noqa: E402


class _FakeClip(nn.Module):
    def __init__(self, _model_path, device):
        super().__init__()
        self.device_obj = device

    def encode_image(self, image):
        return torch.zeros((image.shape[0], 512), device=self.device_obj)

    def encode_text(self, text):
        return torch.zeros((len(text), 512), device=self.device_obj)


def test_stpm_saved_config_checkpoint_and_history_contract(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoints" / "best.pt"
    checkpoint.parent.mkdir()
    config_file = tmp_path / "config.yaml"
    norm_file = tmp_path / "state_norm.json"
    clip_dir = tmp_path / "clip"
    clip_dir.mkdir()
    config = {
        "general": {
            "task_name": "pick up the object",
            "camera_names": ["base_camera", "hand_camera"],
            "state_paths": [
                "obs/agent/qpos",
                "obs/agent/qvel",
                "obs/extra/tcp_pose",
            ],
            "state_norm_path": str(norm_file),
        },
        "encoders": {"vision_ckpt": str(clip_dir)},
        "model": {
            "d_model": 8,
            "n_layers": 1,
            "n_heads": 2,
            "dropout": 0.0,
            "n_obs_steps": 2,
            "frame_gap": 2,
            "state_dim": 25,
            "no_state": False,
        },
    }
    config_file.write_text(yaml.safe_dump(config), encoding="utf-8")
    norm_file.write_text(
        json.dumps(
            {
                "norm_stats": {
                    "state": {
                        "mean": [0.0] * 25,
                        "std": [1.0] * 25,
                        "q01": [-1.0] * 25,
                        "q99": [1.0] * 25,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    reward = stpm_module.RewardTransformer(
        d_model=8,
        state_dim=25,
        n_layers=1,
        n_heads=2,
        dropout=0.0,
        num_cameras=2,
    )
    torch.save({"model": reward.state_dict()}, checkpoint)
    monkeypatch.setattr(stpm_module, "FrozenClipEncoder", _FakeClip)
    model = stpm_module.STPMProgressModel(
        str(checkpoint), str(config_file), device=torch.device("cpu")
    )
    assert model.history_frames == 5
    assert model.camera_names == ["base_camera", "hand_camera"]
    images = torch.zeros((5, 2, 3, 8, 8), dtype=torch.float32)
    state = torch.zeros((5, 25), dtype=torch.float32)
    sampled_images, sampled_state = model.sample_history(images, state)
    assert sampled_images.shape[0] == sampled_state.shape[0] == 3
    progress = model.predict_progress(images, state)
    assert progress.ndim == 0
    assert 0.0 <= float(progress) <= 1.0
