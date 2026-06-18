from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class RelationalGraphSAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_relations: int = 6, dropout: float = 0.1):
        super().__init__()
        self.self_proj = nn.Linear(in_dim, out_dim)
        self.rel_proj = nn.ModuleList([nn.Linear(in_dim, out_dim, bias=False) for _ in range(num_relations)])
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = dropout
        self.num_relations = num_relations

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        out = self.self_proj(x)
        for r, proj in enumerate(self.rel_proj):
            mask = edge_type == r
            if not torch.any(mask):
                continue
            s = src[mask]
            d = dst[mask]
            w = edge_weight[mask]
            msg = proj(x[s]) * w.unsqueeze(1)
            agg = torch.zeros(x.size(0), out.size(1), device=x.device, dtype=x.dtype)
            agg.index_add_(0, d, msg)
            deg = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
            deg.index_add_(0, d, w)
            out = out + agg / deg.clamp_min(1e-6).unsqueeze(1)
        return self.norm(out)


class RelationalGraphSAGEEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, embed_dim: int, num_relations: int = 6, dropout: float = 0.3, relation_dropout: float = 0.1):
        super().__init__()
        self.conv1 = RelationalGraphSAGELayer(input_dim, hidden_dim, num_relations, relation_dropout)
        self.conv2 = RelationalGraphSAGELayer(hidden_dim, embed_dim, num_relations, relation_dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x, edge_index, edge_weight, edge_type))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return F.relu(self.conv2(h, edge_index, edge_weight, edge_type))
