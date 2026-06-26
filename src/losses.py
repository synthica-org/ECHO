import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, num_classes, smoothing=0.1, gamma=2.0, class_weights=None):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.gamma = gamma
        if class_weights is not None and not torch.is_tensor(class_weights):
            class_weights = torch.as_tensor(class_weights, dtype=torch.float32)
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits, targets, sample_weight=None):
        with torch.no_grad():
            smooth = torch.full_like(logits, self.smoothing / (self.num_classes - 1))
            smooth.scatter_(1, targets.unsqueeze(1), 1 - self.smoothing)
        log_probs = F.log_softmax(logits, dim=1)
        focal_weight = (1 - torch.exp(log_probs)) ** self.gamma
        per_sample = -(smooth * log_probs * focal_weight).sum(dim=1)
        if self.class_weights is not None:
            per_sample = per_sample * self.class_weights[targets]
        if sample_weight is not None:
            sample_weight = sample_weight.to(per_sample.device, dtype=per_sample.dtype)
            denom = sample_weight.sum().clamp_min(1.0)
            return (per_sample * sample_weight).sum() / denom
        return per_sample.mean()
