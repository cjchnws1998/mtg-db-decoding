"""Wavelet enhancement for the native P2 and P3 resolutions."""

import torch

from torch import nn

from torch.nn import functional as F

class WFEM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        bands = torch.tensor([
            [[1, 1], [1, 1]],
            [[1, -1], [1, -1]],
            [[1, 1], [-1, -1]],
            [[1, -1], [-1, 1]],
        ], dtype=torch.float32) * 0.5
        self.register_buffer("haar", bands[:, None].repeat(channels, 1, 1, 1),
                             persistent=False)
        high_channels = 3 * channels
        self.high = nn.Sequential(
            nn.Conv2d(high_channels, high_channels, 3, padding=1,
                      groups=high_channels, bias=False),
            nn.BatchNorm2d(high_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(high_channels, high_channels, 1),
        )
        self.attention = nn.Conv2d(1, 1, 3, padding=1)
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        height, width = x.shape[-2:]
        pad = (0, width % 2, 0, height % 2)
        padded = F.pad(x, pad, mode="replicate") if any(pad) else x
        bands = F.conv2d(padded, self.haar, stride=2, groups=self.channels)
        batch, _, half_h, half_w = bands.shape
        bands = bands.reshape(batch, self.channels, 4, half_h, half_w)
        high = bands[:, :, 1:].reshape(batch, 3 * self.channels, half_h, half_w)
        enhanced = self.high(high)
        enhanced = enhanced * self.attention(enhanced.mean(dim=1, keepdim=True)).sigmoid()
        enhanced = enhanced.reshape(batch, self.channels, 3, half_h, half_w)
        # The residual carries only the change to the high bands; LL cancels.
        detail = torch.cat((torch.zeros_like(bands[:, :, :1]), enhanced - bands[:, :, 1:]), dim=2)
        delta = F.conv_transpose2d(detail.flatten(1, 2), self.haar,
                                   stride=2, groups=self.channels)
        return x + self.gamma * delta[..., :height, :width]
