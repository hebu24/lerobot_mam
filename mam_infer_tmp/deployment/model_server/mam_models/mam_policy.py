"""MAM diffusion policy reconstructed strictly from a training checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .mas_encoder import make_mas_encoder
from .trajectory import ActionNormalizer
from .vision_encoder import make_vision_encoder


def _clean_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned = {}
    for key, value in state.items():
        while key.startswith("module.") or key.startswith("_orig_mod."):
            key = key.split(".", 1)[1]
        cleaned[key] = value
    return cleaned


def load_mam_checkpoint(
    path: str | Path, checkpoint_key: str
) -> tuple[dict[str, torch.Tensor], dict[str, Any] | None]:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"MAM checkpoint does not exist: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint_key not in saved:
        available = sorted(key for key, value in saved.items() if isinstance(value, dict))
        raise KeyError(
            f"MAM checkpoint has no {checkpoint_key!r} state dict; available={available}"
        )
    contract = saved.get("state_progress_contract")
    if contract is not None and not isinstance(contract, dict):
        raise ValueError("MAM checkpoint state_progress_contract must be a dictionary")
    return _clean_state_dict(saved[checkpoint_key]), contract


def load_mam_state(path: str | Path, checkpoint_key: str) -> dict[str, torch.Tensor]:
    """Backward-compatible state-dict-only loader."""

    return load_mam_checkpoint(path, checkpoint_key)[0]


def _validate_state_progress_contract(
    contract: dict[str, Any] | None,
    state_dim: int,
) -> dict[str, Any] | None:
    if state_dim == 25:
        return None
    if contract is None:
        raise ValueError(
            "26D MAM checkpoint is missing state_progress_contract; refusing to "
            "guess that dimension 25 contains causal STPM progress"
        )
    required = {
        "schema_version": 1,
        "client_state_dim": 25,
        "stpm_state_dim": 25,
        "mam_state_dim": 26,
        "state_progress_index": 25,
        "progress_source": "causal_stpm_prefix",
        "timestamp_alignment": "exact_trailing_observation_timestamps",
    }
    mismatched = {
        key: (contract.get(key), expected)
        for key, expected in required.items()
        if contract.get(key) != expected
    }
    if mismatched:
        raise ValueError(
            f"invalid 26D MAM state_progress_contract fields: {mismatched}"
        )
    progress_range = contract.get("progress_raw_range")
    if progress_range != [0.0, 1.0]:
        raise ValueError(
            "26D MAM state_progress_contract progress_raw_range must be [0.0, 1.0]"
        )
    for key in ("stpm_checkpoint_sha256", "stpm_config_sha256"):
        value = contract.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value.lower()
        ):
            raise ValueError(
                f"26D MAM state_progress_contract {key} must be a SHA-256 digest"
            )
    return dict(contract)


def _infer_down_dims(state: dict[str, torch.Tensor]) -> list[int]:
    dims = []
    index = 0
    while (key := f"noise_pred_net.down_modules.{index}.0.blocks.0.block.0.weight") in state:
        dims.append(int(state[key].shape[0]))
        index += 1
    if not dims:
        raise ValueError("checkpoint is not a ConditionalUnet1D MAM model")
    return dims


class MAMPolicy(nn.Module):
    def __init__(
        self,
        checkpoint_path: str,
        dino_model_path: str,
        action_normalizer: ActionNormalizer,
        *,
        device: torch.device,
        checkpoint_key: str = "ema_agent",
        vision_encoder: str = "dino2",
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        act_horizon: int = 15,
        long_backward: int = 0,
        long_forward: int = 16,
    ):
        super().__init__()
        state, state_progress_contract = load_mam_checkpoint(
            checkpoint_path, checkpoint_key
        )
        required = (
            "state_norm_min",
            "state_norm_max",
            "state_norm_scale",
            "has_state_normalizer",
            "noise_pred_net.final_conv.1.weight",
        )
        missing = [key for key in required if key not in state]
        if missing:
            raise ValueError(f"MAM checkpoint misses required training buffers/weights: {missing}")
        if not bool(state["has_state_normalizer"].item()):
            raise ValueError("MAM checkpoint was saved without a state normalizer")
        self.obs_horizon = int(obs_horizon)
        self.pred_horizon = int(pred_horizon)
        self.act_horizon = int(act_horizon)
        self.long_backward = int(long_backward)
        self.long_forward = int(long_forward)
        self.long_window_horizon = self.long_backward + self.long_forward
        self.state_dim = int(state["state_norm_min"].numel())
        if self.state_dim not in (25, 26):
            raise ValueError(
                "real Franka MAM checkpoint must use a 25D state or an explicit "
                f"26D state-progress input, got state_dim={self.state_dim}"
            )
        self.state_progress_contract = _validate_state_progress_contract(
            state_progress_contract, self.state_dim
        )
        for key in ("state_norm_min", "state_norm_max", "state_norm_scale"):
            value = state[key]
            if value.ndim != 1 or value.numel() != self.state_dim:
                raise ValueError(
                    f"MAM checkpoint {key} must have shape [{self.state_dim}], got "
                    f"{tuple(value.shape)}"
                )
            if not torch.all(torch.isfinite(value)):
                raise ValueError(f"MAM checkpoint {key} contains NaN/Inf")
        if torch.any(state["state_norm_max"] < state["state_norm_min"]):
            raise ValueError("MAM checkpoint state normalization max is below min")
        if torch.any(state["state_norm_scale"] <= 0):
            raise ValueError("MAM checkpoint state normalization scale must be positive")
        self.action_dim = int(state["noise_pred_net.final_conv.1.weight"].shape[0])
        if self.action_dim != 7:
            raise ValueError(f"real Franka MAM checkpoint must have action_dim=7, got {self.action_dim}")
        if self.obs_horizon <= 0 or self.pred_horizon < self.obs_horizon:
            raise ValueError("invalid observation/prediction horizons")
        if self.act_horizon <= 0 or self.obs_horizon - 1 + self.act_horizon > self.pred_horizon:
            raise ValueError("act_horizon slice exceeds pred_horizon")
        if self.long_window_horizon <= 0:
            raise ValueError("aligned MAM checkpoint requires a positive long MAS window")

        camera_indices = set()
        prefix = "visual_encoder.encoders."
        for key in state:
            if key.startswith(prefix):
                camera_indices.add(int(key[len(prefix) :].split(".", 1)[0]))
        self.num_cameras = len(camera_indices) or 1
        self.visual_encoder = make_vision_encoder(
            vision_encoder, dino_model_path, self.num_cameras, out_dim=256
        )

        if any(key.startswith("mas_long_window_encoder.cnn.") for key in state):
            self.mas_encode_mode = "2DConv"
        elif any(key.startswith("mas_long_window_encoder.temporal_cnn.") for key in state):
            self.mas_encode_mode = "1DConv"
        else:
            raise ValueError("checkpoint has no recognized long-window MAS encoder")
        long_fc = state.get("mas_long_window_encoder.fc.0.weight")
        if long_fc is None:
            raise ValueError("checkpoint has no mas_long_window_encoder.fc.0.weight")
        self.long_feature_dim = int(long_fc.shape[0])
        self.mas_long_window_encoder = make_mas_encoder(
            self.mas_encode_mode, input_dim=8, output_dim=self.long_feature_dim
        )

        down_dims = _infer_down_dims(state)
        diffusion_dim = int(state["noise_pred_net.diffusion_step_encoder.1.weight"].shape[1])
        cond_key = "noise_pred_net.down_modules.0.0.cond_encoder.1.weight"
        global_cond_dim = int(state[cond_key].shape[1]) - diffusion_dim
        if global_cond_dim % self.obs_horizon:
            raise ValueError(
                f"UNet global condition {global_cond_dim} is not divisible by obs_horizon={self.obs_horizon}"
            )
        per_obs_dim = global_cond_dim // self.obs_horizon
        short_dim = per_obs_dim - 256 - self.state_dim - self.long_feature_dim
        if short_dim < 0 or short_dim % 8:
            raise ValueError(
                f"cannot infer short MAS horizon from checkpoint condition dim: {short_dim}"
            )
        self.short_horizon = short_dim // 8
        try:
            from dp_models.conditional_unet1d import ConditionalUnet1D
        except ImportError:
            from ..dp_models.conditional_unet1d import ConditionalUnet1D
        kernel_size = int(
            state["noise_pred_net.down_modules.0.0.blocks.0.block.0.weight"].shape[-1]
        )
        self.noise_pred_net = ConditionalUnet1D(
            input_dim=self.action_dim,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=diffusion_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=8,
        )
        self.register_buffer("state_norm_min", torch.zeros(self.state_dim))
        self.register_buffer("state_norm_max", torch.zeros(self.state_dim))
        self.register_buffer("state_norm_scale", torch.ones(self.state_dim))
        self.register_buffer("has_state_normalizer", torch.tensor(False, dtype=torch.bool))
        incompatible = self.load_state_dict(state, strict=False)
        # Only old checkpoints may omit non-persistent DINO buffers; every trainable key is strict.
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "MAM checkpoint architecture mismatch: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        try:
            from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
        except ImportError as exc:
            raise ImportError("MAM inference requires diffusers") from exc
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=100,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            prediction_type="epsilon",
        )
        self.action_normalizer = action_normalizer
        self.checkpoint_path = str(Path(checkpoint_path).expanduser().resolve())
        self.checkpoint_key = checkpoint_key
        self.global_cond_dim = global_cond_dim
        self.down_dims = down_dims
        self.to(device).eval().requires_grad_(False)

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        state = torch.maximum(torch.minimum(state, self.state_norm_max), self.state_norm_min)
        return ((state - self.state_norm_min) / self.state_norm_scale) * 2.0 - 1.0

    def _encode_long(
        self, value: torch.Tensor, mask: torch.Tensor, state: torch.Tensor
    ) -> torch.Tensor:
        batch = state.shape[0]
        expected = self.long_window_horizon * 8
        if value.shape != (batch, self.obs_horizon, expected) or mask.shape != value.shape:
            raise ValueError(
                f"expected long MAS {(batch, self.obs_horizon, expected)}, got "
                f"{tuple(value.shape)}/{tuple(mask.shape)}"
            )
        value = value.reshape(batch, self.obs_horizon, self.long_window_horizon, 8)
        mask = mask.reshape_as(value)
        raw_progress = value[..., -1].clone()
        value = value.clone()
        mask = mask.clone()
        value[..., :-1] *= mask[..., :-1]
        mask[..., -1] = raw_progress
        value = value.permute(0, 1, 3, 2)
        mask = mask.permute(0, 1, 3, 2)
        encoded = torch.stack((value, mask), dim=2).reshape(
            batch * self.obs_horizon, 2, 8, self.long_window_horizon
        )
        return self.mas_long_window_encoder(encoded).reshape(batch, self.obs_horizon, -1)

    def _encode_short(
        self, value: torch.Tensor, mask: torch.Tensor, state: torch.Tensor
    ) -> torch.Tensor:
        batch = state.shape[0]
        if self.short_horizon == 0:
            return state.new_empty((batch, self.obs_horizon, 0))
        expected = self.short_horizon * 8
        if value.shape != (batch, self.obs_horizon, expected) or mask.shape != value.shape:
            raise ValueError(f"expected short MAS {(batch, self.obs_horizon, expected)}")
        value = value.reshape(batch, self.obs_horizon, self.short_horizon, 8).clone()
        mask = mask.reshape_as(value)
        value[..., :-1] *= mask[..., :-1]
        return value.reshape(batch, self.obs_horizon, -1)

    @torch.no_grad()
    def predict(
        self,
        rgb: torch.Tensor,
        state: torch.Tensor,
        long_value: torch.Tensor,
        long_mask: torch.Tensor,
        short_value: torch.Tensor,
        short_mask: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return physical actions and the raw normalized diffusion slice."""
        if rgb.ndim != 6:
            raise ValueError(f"expected RGB [B,OH,N,3,H,W], got {tuple(rgb.shape)}")
        batch = rgb.shape[0]
        if rgb.shape[1:4] != (self.obs_horizon, self.num_cameras, 3):
            raise ValueError(
                f"expected RGB leading dims [B,{self.obs_horizon},{self.num_cameras},3], "
                f"got {tuple(rgb.shape)}"
            )
        if state.shape != (batch, self.obs_horizon, self.state_dim):
            raise ValueError(f"unexpected MAM state shape: {tuple(state.shape)}")
        image = rgb.reshape(
            batch * self.obs_horizon,
            self.num_cameras * 3,
            rgb.shape[-2],
            rgb.shape[-1],
        ).float() / 255.0
        visual = self.visual_encoder(image).reshape(batch, self.obs_horizon, 256)
        normalized_state = self.normalize_state(state.float())
        long_feature = self._encode_long(long_value.float(), long_mask.float(), state)
        short_feature = self._encode_short(short_value.float(), short_mask.float(), state)
        condition = torch.cat(
            (visual, normalized_state, long_feature, short_feature), dim=-1
        ).flatten(start_dim=1)
        if condition.shape[1] != self.global_cond_dim:
            raise RuntimeError(
                f"MAM condition dimension mismatch: {condition.shape[1]} != {self.global_cond_dim}"
            )
        sample = torch.randn(
            (batch, self.pred_horizon, self.action_dim), device=state.device
        )
        for timestep in self.noise_scheduler.timesteps:
            timesteps = torch.full(
                (batch,), timestep, device=sample.device, dtype=torch.long
            )
            predicted_noise = self.noise_pred_net(sample, timesteps, condition)
            sample = self.noise_scheduler.step(predicted_noise, timestep, sample).prev_sample
        start = self.obs_horizon - 1
        normalized = sample[:, start : start + self.act_horizon].cpu().numpy()
        physical = self.action_normalizer.denormalize(normalized)
        return physical.astype(np.float32), normalized.astype(np.float32)

    def metadata(self) -> dict:
        return {
            "obs_horizon": self.obs_horizon,
            "pred_horizon": self.pred_horizon,
            "act_horizon": self.act_horizon,
            "action_dim": self.action_dim,
            "state_dim": self.state_dim,
            "state_progress_index": 25 if self.state_dim == 26 else None,
            "state_progress_contract": self.state_progress_contract,
            "num_cameras": self.num_cameras,
            "mas_long_encode_mode": self.mas_encode_mode,
            "mas_long_feature_dim": self.long_feature_dim,
            "long_backward": self.long_backward,
            "long_forward": self.long_forward,
            "short_horizon": self.short_horizon,
            "unet_dims": self.down_dims,
            "state_norm_min": self.state_norm_min.detach().cpu().numpy(),
            "state_norm_max": self.state_norm_max.detach().cpu().numpy(),
            "state_norm_scale": self.state_norm_scale.detach().cpu().numpy(),
        }
