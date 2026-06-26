from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedAttentionPool(nn.Module):
    """Ilse et al. 2018 gated attention pooling."""

    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.v = nn.Linear(in_dim, hidden)
        self.u = nn.Linear(in_dim, hidden)
        self.w = nn.Linear(hidden, 1)

    def forward(self, instances: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gate = torch.tanh(self.v(instances)) * torch.sigmoid(self.u(instances))
        scores = self.w(gate)
        attn = torch.softmax(scores, dim=0)
        return (attn * instances).sum(dim=0), attn.squeeze(-1)


def pool_bag(
    instances: torch.Tensor, pooler: Optional[nn.Module], mode: str = "attention"
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = instances.size(0)
    if n == 1:
        return instances[0], torch.ones(1, device=instances.device)
    if mode == "mean" or pooler is None:
        return instances.mean(dim=0), torch.full((n,), 1.0 / n, device=instances.device)
    if mode == "max":
        return instances.max(dim=0).values, torch.full((n,), 1.0 / n, device=instances.device)
    return pooler(instances)


def group_instances_by_bag(
    features: torch.Tensor, bag_ids: List[object]
) -> List[Tuple[object, torch.Tensor]]:
    bags: List[Tuple[object, List[int]]] = []
    index = {}
    for i, bag_id in enumerate(bag_ids):
        if bag_id not in index:
            index[bag_id] = len(bags)
            bags.append((bag_id, []))
        bags[index[bag_id]][1].append(i)
    return [
        (bag_id, features[torch.as_tensor(rows, device=features.device)])
        for bag_id, rows in bags
    ]


class PatientAggregator(nn.Module):
    def __init__(self, in_dim: int, mode: str = "attention", hidden: int = 128):
        super().__init__()
        self.mode = mode
        self.pool = GatedAttentionPool(in_dim, hidden) if mode == "attention" else None

    def forward(
        self, instance_feats: torch.Tensor, bag_ids: List[object]
    ) -> Tuple[torch.Tensor, List[object], List[torch.Tensor]]:
        pooled, ids, attentions = [], [], []
        for bag_id, feats in group_instances_by_bag(instance_feats, bag_ids):
            vec, attn = pool_bag(feats, self.pool, self.mode)
            pooled.append(vec)
            ids.append(bag_id)
            attentions.append(attn)
        return torch.stack(pooled, dim=0), ids, attentions
