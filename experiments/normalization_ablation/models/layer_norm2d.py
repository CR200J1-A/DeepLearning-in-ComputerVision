"""Explicit NCHW LayerNorm2d implementation (no GroupNorm wrapper)."""
import torch
from torch import nn


class LayerNorm2d(nn.Module):
    """Per-sample Layer Normalization over (C, H, W) with learnable per-channel affine parameters.

    For input x of shape (N, C, H, W):
        mean = mean(x, dim=(1, 2, 3), keepdim=True)
        var  = var(x, dim=(1, 2, 3), unbiased=False, keepdim=True)
        x_hat = (x - mean) / sqrt(var + eps)
        y = gamma * x_hat + beta
    """

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        var = x.var(dim=(1, 2, 3), unbiased=False, keepdim=True)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta
