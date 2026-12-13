"""Residual strip context on the original ASF fusion output."""

import torch

from torch import nn

from torch.nn import functional as F

class GatedProjection(nn.Conv2d):
    """Apply an output-channel gate, folding it into the kernel for batch-1 inference."""

    def forward(self, x, channel):
        if not self.training and x.shape[0] == 1:
            return F.conv2d(x, self.weight * channel.reshape(-1, 1, 1, 1))
        return super().forward(x) * channel

class StripASF(nn.Module):
    def __init__(self, channels):
        super().__init__()
        mid = channels // 4
        self.reduce = nn.Conv2d(channels, mid, 1, bias=False)
        self.strips = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(mid, mid, (1, width), padding=(0, width // 2), groups=mid, bias=False),
                nn.Conv2d(mid, mid, (width, 1), padding=(width // 2, 0), groups=mid, bias=False),
            ) for width in (7, 11)
        )
        self.context = nn.Sequential(nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
        self.expand = GatedProjection(mid, channels, 1, bias=False)
        self.channel_gate = nn.Conv2d(mid, channels, 1)
        self.spatial_gate = nn.Conv2d(mid, 1, 1)
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        reduced = self.reduce(x)
        context = self.context(self.strips[0](reduced) + self.strips[1](reduced))
        channel = self.channel_gate(context.mean(dim=(2, 3), keepdim=True)).sigmoid()
        spatial = self.spatial_gate(context).sigmoid()
        return torch.addcmul(x, self.expand(context, channel), spatial * self.gamma)
