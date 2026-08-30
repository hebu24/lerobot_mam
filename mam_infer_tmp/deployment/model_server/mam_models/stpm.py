"""Frozen STPM progress model with training-identical preprocessing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn


class RewardTransformer(nn.Module):
    def __init__(
        self,
        d_model: int,
        state_dim: int,
        n_layers: int,
        n_heads: int,
        dropout: float,
        num_cameras: int,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_cameras = num_cameras
        self.lang_proj = nn.Linear(512, d_model)
        self.visual_proj = nn.Linear(512, d_model)
        self.state_proj = nn.Linear(state_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model, dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, n_layers)
        self.first_pos = nn.Parameter(torch.zeros(1, d_model))
        self.fusion_net = nn.Sequential(
            nn.LayerNorm(d_model * (num_cameras + 2)),
            nn.Linear(d_model * (num_cameras + 2), d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        images: torch.Tensor,
        language: torch.Tensor,
        state: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        batch, cameras, horizon, _ = images.shape
        visual = self.visual_proj(images)
        state_feature = self.state_proj(state).unsqueeze(1)
        language_feature = self.lang_proj(language).unsqueeze(1).unsqueeze(2)
        language_feature = language_feature.expand(batch, 1, horizon, self.d_model)
        tokens = torch.cat((visual, language_feature, state_feature), dim=1)
        tokens[:, :cameras, 0, :] += self.first_pos
        tokens = tokens.view(batch, (cameras + 2) * horizon, self.d_model)
        token_count = tokens.shape[1]
        padding = torch.arange(horizon, device=tokens.device).expand(batch, horizon)
        padding = padding >= lengths.unsqueeze(1)
        padding = padding.unsqueeze(1).expand(batch, cameras + 2, horizon).reshape(batch, -1)
        causal = torch.triu(
            torch.ones(token_count, token_count, device=tokens.device, dtype=torch.bool),
            diagonal=1,
        )
        encoded = self.transformer(
            tokens, mask=causal, src_key_padding_mask=padding, is_causal=True
        )
        encoded = encoded.view(batch, horizon, -1)
        return torch.sigmoid(self.fusion_net(encoded).squeeze(-1))


class FrozenClipEncoder(nn.Module):
    def __init__(self, model_path: str, device: torch.device):
        super().__init__()
        try:
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise ImportError("STPM inference requires transformers") from exc
        path = Path(model_path).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"local CLIP model directory does not exist: {path}")
        self.device = device
        self.model = CLIPModel.from_pretrained(str(path), local_files_only=True).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(
            str(path), local_files_only=True, use_fast=False
        )
        self.model.requires_grad_(False)

    @torch.no_grad()
    def encode_text(self, text: Sequence[str]) -> torch.Tensor:
        inputs = self.processor(
            text=list(text), return_tensors="pt", padding=True, truncation=True
        ).to(self.device)
        output = self.model.text_model(
            input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask")
        )
        return self.model.text_projection(output.pooler_output)

    @torch.no_grad()
    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        # Training passes float 0..255 tensors and explicitly sets do_rescale=False.
        inputs = self.processor(
            images=image, return_tensors="pt", do_rescale=False
        ).to(self.device)
        output = self.model.vision_model(pixel_values=inputs["pixel_values"])
        return self.model.visual_projection(output.pooler_output)


def _load_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("loading the STPM training config requires PyYAML") from exc
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"invalid STPM YAML config: {path}")
    return config


def _resolve_config_resource(value: str, config_file: Path) -> str:
    path = Path(value).expanduser()
    candidates = [path]
    if not path.is_absolute():
        candidates.extend((config_file.parent / path, config_file.parent.parent / path, Path(__file__).resolve().parents[4] / path))
    for candidate in candidates:
        if candidate.exists():
            return str(candidate.resolve())
    return str(path)


class STPMProgressModel(nn.Module):
    def __init__(
        self,
        checkpoint_path: str,
        config_path: str,
        *,
        device: torch.device,
        clip_model_path: str | None = None,
        state_norm_path: str | None = None,
    ):
        super().__init__()
        checkpoint = Path(checkpoint_path).expanduser().resolve()
        config_file = Path(config_path).expanduser().resolve()
        if not checkpoint.is_file() or not config_file.is_file():
            raise FileNotFoundError(
                f"STPM checkpoint/config not found: {checkpoint}, {config_file}"
            )
        config = _load_yaml(config_file)
        general = config["general"]
        model_config = config["model"]
        encoder_config = config["encoders"]
        self.device_obj = device
        self.task_name = str(general.get("task_description", general["task_name"]))
        camera_value = general["camera_names"]
        if isinstance(camera_value, str):
            if camera_value.lower() == "auto":
                raise ValueError("STPM config must contain concrete camera_names")
            self.camera_names = [camera_value]
        else:
            self.camera_names = list(camera_value)
        if not self.camera_names:
            raise ValueError("STPM config must contain concrete camera_names")
        self.state_paths = list(general.get("state_paths", []))
        self.state_dim = int(model_config["state_dim"])
        self.no_state = bool(model_config.get("no_state", False))
        self.n_obs_steps = int(model_config.get("n_obs_steps", general.get("n_obs_steps", config.get("dataset", {}).get("n_obs_steps", 0))))
        self.frame_gap = int(model_config.get("frame_gap", general.get("frame_gap", config.get("dataset", {}).get("frame_gap", 1))))
        if self.n_obs_steps <= 0 or self.frame_gap <= 0:
            raise ValueError(
                f"STPM config must record positive n_obs_steps/frame_gap, got "
                f"{self.n_obs_steps}/{self.frame_gap}"
            )
        clip_path = _resolve_config_resource(clip_model_path or encoder_config["vision_ckpt"], config_file)
        norm_path = Path(_resolve_config_resource(state_norm_path or general["state_norm_path"], config_file))
        if not norm_path.is_file():
            relative = config_file.parent / norm_path
            if relative.is_file():
                norm_path = relative
        if not norm_path.is_file():
            raise FileNotFoundError(
                f"STPM state normalizer does not exist: {norm_path}; pass --stpm-state-norm-path"
            )
        with norm_path.open("r", encoding="utf-8") as stream:
            stats = json.load(stream)["norm_stats"]["state"]
        mean = torch.as_tensor(stats["mean"][: self.state_dim], dtype=torch.float32)
        std = torch.as_tensor(stats["std"][: self.state_dim], dtype=torch.float32)
        if mean.numel() != self.state_dim or std.numel() != self.state_dim or torch.any(std <= 0):
            raise ValueError("STPM state normalization stats do not match state_dim")
        self.register_buffer("state_mean", mean)
        self.register_buffer("state_std", std)
        self.clip_encoder = FrozenClipEncoder(clip_path, device)
        self.reward_model = RewardTransformer(
            d_model=int(model_config["d_model"]),
            state_dim=self.state_dim,
            n_layers=int(model_config["n_layers"]),
            n_heads=int(model_config["n_heads"]),
            dropout=float(model_config["dropout"]),
            num_cameras=len(self.camera_names),
        ).to(device)
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        if "model" not in saved:
            raise KeyError(f"STPM checkpoint has no 'model' state dict: {checkpoint}")
        self.reward_model.load_state_dict(saved["model"], strict=True)
        self.eval().requires_grad_(False)
        self.checkpoint_path = str(checkpoint)
        self.config_path = str(config_file)
        self.state_norm_path = str(norm_path.resolve())

    @property
    def history_frames(self) -> int:
        return self.n_obs_steps * self.frame_gap + 1

    def sample_history(self, images: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if images.shape[0] != state.shape[0]:
            raise ValueError("STPM image/state history lengths differ")
        if images.shape[0] <= 0:
            raise ValueError("STPM history is empty")
        indices = torch.arange(
            -self.n_obs_steps * self.frame_gap,
            1,
            self.frame_gap,
            device=state.device,
        ) + images.shape[0] - 1
        indices = indices.clamp(0, images.shape[0] - 1)
        return images[indices], state[indices]

    @torch.no_grad()
    def predict_progress(self, images: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Images: ``[history,cameras,3,H,W]``; state: ``[history,state_dim]``."""
        images, state = self.sample_history(images, state)
        if images.ndim != 5 or images.shape[1] != len(self.camera_names):
            raise ValueError(
                f"STPM expects [T,{len(self.camera_names)},3,H,W], got {tuple(images.shape)}"
            )
        if state.shape[-1] != self.state_dim:
            raise ValueError(f"STPM expects state dim {self.state_dim}, got {state.shape[-1]}")
        horizon = images.shape[0]
        images = images.to(self.device_obj, dtype=torch.float32)
        state = state.to(self.device_obj, dtype=torch.float32)
        state = (state - self.state_mean) / self.state_std
        if self.no_state:
            state = torch.zeros_like(state)
        flattened = images.permute(1, 0, 2, 3, 4).reshape(-1, 3, images.shape[-2], images.shape[-1])
        image_feature = self.clip_encoder.encode_image(flattened)
        image_feature = image_feature.view(len(self.camera_names), 1, horizon, -1).permute(1, 0, 2, 3)
        language = self.clip_encoder.encode_text([self.task_name])
        lengths = torch.tensor([horizon], dtype=torch.long, device=self.device_obj)
        return self.reward_model(image_feature, language, state.unsqueeze(0), lengths)[0, -1]
