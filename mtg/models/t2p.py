"""Threshold-to-probability spatial modulation."""

import torch

from torch import nn

from torch.nn import functional as F

class T2P(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.project = nn.Conv2d(channels, 1, 1, bias=False)
        self.norm = nn.BatchNorm2d(1)
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.packed_inference = True

    def guide(self, threshold_features):
        return self.norm(self.project(threshold_features)).sigmoid()

    def forward(self, probability_features, threshold_features):
        return torch.addcmul(probability_features, probability_features,
                            self.alpha * self.guide(threshold_features))

    @staticmethod
    def phase_features(head, x):
        """Keep the four non-overlapping stride-2 phases in channel groups."""
        hidden = head[2](head[1](head[0](x)))
        up, norm = head[3], head[4]
        assert up.kernel_size == up.stride == (2, 2) and up.padding == (0, 0)
        weights = up.weight.permute(2, 3, 1, 0).reshape(4 * up.out_channels, up.in_channels, 1, 1)
        packed = F.conv2d(hidden, weights, up.bias.repeat(4))
        return F.batch_norm(packed, norm.running_mean.repeat(4), norm.running_var.repeat(4),
                            norm.weight.repeat(4), norm.bias.repeat(4), eps=norm.eps).relu_()

    def inference_logits(self, probability_head, threshold_head, features):
        p = self.phase_features(probability_head, features)
        t = self.phase_features(threshold_head, features)
        guide = F.conv2d(t, self.project.weight.repeat(4, 1, 1, 1), groups=4)
        norm = self.norm
        guide = F.batch_norm(guide, norm.running_mean.repeat(4), norm.running_var.repeat(4),
                             norm.weight.repeat(4), norm.bias.repeat(4), eps=norm.eps).sigmoid()
        return self.phase_logits(probability_head[-1], p, self.alpha * guide)

    @staticmethod
    def phase_logits(last, p, modulation=None):
        assert last.kernel_size == last.stride == (2, 2) and last.padding == (0, 0)
        weight = last.weight.permute(2, 3, 1, 0).reshape(4, last.in_channels, 1, 1)
        logits = F.conv2d(p, weight.repeat(4, 1, 1, 1), groups=4)
        batch, _, height, width = logits.shape
        logits = logits.reshape(batch, 4, 4, height, width)
        # Each phase shares the same spatial multiplier across its four successors.
        if modulation is not None:
            logits = torch.addcmul(logits, logits, modulation.unsqueeze(2))
        logits = logits.reshape(batch, 2, 2, 2, 2, height, width)
        logits = logits.permute(0, 1, 3, 2, 4, 5, 6).reshape(batch, 16, height, width)
        return F.pixel_shuffle(logits, 4) + last.bias.reshape(1, 1, 1, 1)
