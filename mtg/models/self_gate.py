"""Build the gate from the probability decoder's own features."""

from torch.nn import functional as F

from .t2p import T2P

class SelfGateT2P(T2P):
    guide_from_probability = True

    def forward(self, probability_features, threshold_features):
        return super().forward(probability_features, probability_features)

    def inference_logits(self, probability_head, threshold_head, features):
        p = self.phase_features(probability_head, features)
        guide = F.conv2d(p, self.project.weight.repeat(4, 1, 1, 1), groups=4)
        norm = self.norm
        guide = F.batch_norm(guide, norm.running_mean.repeat(4), norm.running_var.repeat(4),
                             norm.weight.repeat(4), norm.bias.repeat(4), eps=norm.eps).sigmoid()
        return self.phase_logits(probability_head[-1], p, self.alpha * guide)
