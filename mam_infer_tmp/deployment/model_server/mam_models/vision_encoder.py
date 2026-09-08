"""DINO vision encoders matching MAM training checkpoint names."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


DINO_IMAGE_SIZES = {"dino2": 252, "dino3": 256}


class DinoVisionEncoder(nn.Module):
    def __init__(self, model_path: str, out_dim: int, image_size: int, encoder_name: str):
        super().__init__()
        path = Path(model_path)
        if not path.is_dir() or not (path / "config.json").is_file():
            raise FileNotFoundError(f"invalid local {encoder_name} model directory: {path}")
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise ImportError("DINO inference requires transformers") from exc
        self.model_path = str(path)
        self.image_size = int(image_size)
        self.encoder_name = encoder_name
        self.feature_type = "cls"
        self.backbone = AutoModel.from_pretrained(str(path), local_files_only=True)
        self.backbone.eval().requires_grad_(False)
        hidden_size = int(getattr(self.backbone.config, "hidden_size", 384))
        self.proj = nn.Linear(hidden_size, out_dim)
        self.register_buffer(
            "image_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(f"DINO expects BCHW RGB, got {tuple(image.shape)}")
        image = image.float()
        if image.shape[-2:] != (self.image_size, self.image_size):
            image = F.interpolate(
                image,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        image = (image - self.image_mean) / self.image_std
        with torch.no_grad():
            output = self.backbone(pixel_values=image)
            feature = getattr(output, "pooler_output", None)
            if feature is None:
                feature = output.last_hidden_state[:, 0]
        return self.proj(feature)


class MultiCameraDinoVisionEncoder(nn.Module):
    def __init__(self, model_path: str, num_cameras: int, out_dim: int, encoder_name: str):
        super().__init__()
        if num_cameras < 2:
            raise ValueError("MultiCameraDinoVisionEncoder requires at least two cameras")
        self.num_cameras = int(num_cameras)
        image_size = DINO_IMAGE_SIZES[encoder_name]
        self.encoders = nn.ModuleList(
            [
                DinoVisionEncoder(model_path, out_dim, image_size, encoder_name)
                for _ in range(self.num_cameras)
            ]
        )
        self.fusion = nn.Linear(self.num_cameras * out_dim, out_dim)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        expected = 3 * self.num_cameras
        if image.shape[1] != expected:
            raise ValueError(f"expected {expected} RGB channels, got {image.shape[1]}")
        features = [
            encoder(camera)
            for encoder, camera in zip(self.encoders, image.split(3, dim=1), strict=True)
        ]
        return self.fusion(torch.cat(features, dim=-1))


def make_vision_encoder(name: str, model_path: str, num_cameras: int = 2, out_dim: int = 256):
    if name not in DINO_IMAGE_SIZES:
        raise ValueError(
            f"deployment currently supports aligned DINO checkpoints only, got {name!r}"
        )
    if num_cameras == 1:
        return DinoVisionEncoder(model_path, out_dim, DINO_IMAGE_SIZES[name], name)
    return MultiCameraDinoVisionEncoder(model_path, num_cameras, out_dim, name)
