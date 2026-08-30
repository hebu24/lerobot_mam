"""MAS encoders copied structurally from the MAM training implementation."""

from __future__ import annotations

import torch
import torch.nn as nn


def _make_mlp(in_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU())


class MasConv2dEncoder(nn.Module):
    def __init__(self, output_dim: int = 128):
        super().__init__()
        self.out_dim = output_dim
        self.cnn = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveMaxPool2d((1, 1))
        self.fc = _make_mlp(32, output_dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(self.cnn(x)).flatten(1))


class MasConv1dEncoder(nn.Module):
    def __init__(self, input_dim: int = 8, output_dim: int = 128):
        super().__init__()
        self.in_channels = 2
        self.mas_dim = input_dim
        self.out_dim = output_dim
        self.temporal_cnn = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(16, 32, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(32, 32, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = _make_mlp(input_dim * 32, output_dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"expected MAS [B,2,D,T], got {tuple(x.shape)}")
        batch, channels, dim, horizon = x.shape
        if channels != self.in_channels or dim != self.mas_dim:
            raise ValueError(
                f"expected MAS [B,{self.in_channels},{self.mas_dim},T], got {tuple(x.shape)}"
            )
        x = x.permute(0, 2, 1, 3).reshape(batch * dim, channels, horizon)
        x = self.pool(self.temporal_cnn(x)).flatten(1)
        return self.fc(x.reshape(batch, dim * x.shape[1]))


def make_mas_encoder(mode: str, input_dim: int, output_dim: int) -> nn.Module:
    normalized = mode.lower().replace("_", "")
    if normalized in {"2dconv", "conv2d", "2d"}:
        return MasConv2dEncoder(output_dim=output_dim)
    if normalized in {"1dconv", "conv1d", "1d"}:
        return MasConv1dEncoder(input_dim=input_dim, output_dim=output_dim)
    raise ValueError(f"unsupported MAS encode mode: {mode!r}")
