import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


MAM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAM_ROOT))

from deployment.model_server.dp_models.conditional_unet1d import ConditionalUnet1D  # noqa: E402
from deployment.model_server.mam_models import mam_policy as mam_module  # noqa: E402
from deployment.model_server.mam_models.mas_encoder import MasConv2dEncoder  # noqa: E402
from deployment.model_server.mam_models.trajectory import ActionNormalizer  # noqa: E402


class _FakeCameraEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(3, 4)
        self.proj = nn.Linear(4, 256)

    def forward(self, image):
        return self.proj(self.backbone(image.mean(dim=(-2, -1))))


class _FakeDualVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleList([_FakeCameraEncoder(), _FakeCameraEncoder()])
        self.fusion = nn.Linear(512, 256)

    def forward(self, image):
        features = [
            encoder(camera)
            for encoder, camera in zip(self.encoders, image.split(3, dim=1), strict=True)
        ]
        return self.fusion(torch.cat(features, dim=-1))


class _SyntheticTrainingAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_encoder = _FakeDualVision()
        self.mas_long_window_encoder = MasConv2dEncoder(output_dim=16)
        self.noise_pred_net = ConditionalUnet1D(
            input_dim=7,
            global_cond_dim=2 * (256 + 25 + 16),
            diffusion_step_embed_dim=16,
            down_dims=[8, 16],
            kernel_size=3,
            n_groups=8,
        )
        self.register_buffer("state_norm_min", -torch.ones(25))
        self.register_buffer("state_norm_max", torch.ones(25))
        self.register_buffer("state_norm_scale", 2 * torch.ones(25))
        self.register_buffer("has_state_normalizer", torch.tensor(True))


def test_checkpoint_reconstruction_and_full_ddpm_smoke(tmp_path, monkeypatch):
    source = _SyntheticTrainingAgent()
    checkpoint = tmp_path / "mam.pt"
    torch.save({"ema_agent": source.state_dict()}, checkpoint)
    monkeypatch.setattr(
        mam_module,
        "make_vision_encoder",
        lambda *_args, **_kwargs: _FakeDualVision(),
    )
    normalizer = ActionNormalizer(
        minimum=-np.ones(7, dtype=np.float32),
        maximum=np.ones(7, dtype=np.float32),
        normalized_dims=6,
        source="synthetic",
    )
    policy = mam_module.MAMPolicy(
        checkpoint,
        "unused-dino-path",
        normalizer,
        device=torch.device("cpu"),
        obs_horizon=2,
        pred_horizon=16,
        act_horizon=15,
        long_backward=0,
        long_forward=16,
    )
    assert policy.down_dims == [8, 16]
    assert policy.short_horizon == 0
    assert policy.num_cameras == 2
    # Two reverse steps are enough for a CPU graph/contract smoke test.
    policy.noise_scheduler.set_timesteps(2)
    rgb = torch.randint(0, 256, (1, 2, 2, 3, 16, 16), dtype=torch.uint8)
    state = torch.zeros((1, 2, 25), dtype=torch.float32)
    progress = torch.linspace(0, 1, 16).repeat(2, 1)
    long_value = torch.zeros((1, 2, 16, 8), dtype=torch.float32)
    long_value[0, :, :, -1] = progress
    long_value = long_value.reshape(1, 2, -1)
    long_mask = torch.ones_like(long_value)
    short = torch.empty((1, 2, 0), dtype=torch.float32)
    physical, normalized = policy.predict(
        rgb, state, long_value, long_mask, short, short
    )
    assert physical.shape == normalized.shape == (1, 15, 7)
    assert np.all(np.isfinite(physical))
    assert np.all(np.isfinite(normalized))
