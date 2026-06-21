"""Classification losses.

A single label-smoothing focal loss is shared by the model and by every baseline
so that the comparison in src/baselines.py is fair by construction: identical
objective, identical class weighting, identical smoothing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothingFocalLoss(nn.Module):
    """Focal loss with label smoothing and optional per-class weights.

    gamma down-weights easy examples (focal term); smoothing softens the target;
    class_weights handle the residual imbalance after sampling.
    """

    def __init__(self, num_classes, smoothing=0.1, gamma=2.0, class_weights=None):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.gamma = gamma
        if class_weights is not None and not torch.is_tensor(class_weights):
            class_weights = torch.as_tensor(class_weights, dtype=torch.float32)
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits, targets):
        with torch.no_grad():
            smooth = torch.full_like(logits, self.smoothing / (self.num_classes - 1))
            smooth.scatter_(1, targets.unsqueeze(1), 1 - self.smoothing)
        log_probs = F.log_softmax(logits, dim=1)
        focal_weight = (1 - torch.exp(log_probs)) ** self.gamma
        per_sample = -(smooth * log_probs * focal_weight).sum(dim=1)
        if self.class_weights is not None:
            per_sample = per_sample * self.class_weights[targets]
        return per_sample.mean()
