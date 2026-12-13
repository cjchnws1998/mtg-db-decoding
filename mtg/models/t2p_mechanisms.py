"""Controlled alternatives to the original multiplicative T2P residual."""

from torch.nn import functional as F

from .t2p import T2P

class AdditiveT2P(T2P):
    def forward(self, probability_features, threshold_features):
        return probability_features + self.alpha * self.guide(threshold_features)

    def inference_logits(self, probability_head, threshold_head, features):
        p = self.phase_features(probability_head, features)
        t = self.phase_features(threshold_head, features)
        guide = F.conv2d(t, self.project.weight.repeat(4, 1, 1, 1), groups=4)
        norm = self.norm
        guide = F.batch_norm(guide, norm.running_mean.repeat(4), norm.running_var.repeat(4),
                             norm.weight.repeat(4), norm.bias.repeat(4), eps=norm.eps).sigmoid()
        channels_per_phase = probability_head[-1].in_channels
        p = p + (self.alpha * guide).repeat_interleave(channels_per_phase, dim=1)
        return self.phase_logits(probability_head[-1], p)

class DetachedT2P(T2P):
    def forward(self, probability_features, threshold_features):
        return super().forward(probability_features, threshold_features.detach())
