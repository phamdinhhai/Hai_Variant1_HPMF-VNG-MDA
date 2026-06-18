from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from hpmf_mda.graph import VirtualGraphData
from .graphsage import GraphSAGEEncoder
from .relational_graphsage import RelationalGraphSAGEEncoder


class MLP(nn.Module):
    def __init__(self, dims: list[int], dropout: float = 0.3, final_activation: bool = False):
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2 or final_activation:
                layers.extend([nn.LayerNorm(dims[i + 1]), nn.ReLU(), nn.Dropout(dropout)])
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HPMFVirtualNodeModel(nn.Module):
    def __init__(self, num_mirna: int, num_disease: int, num_nodes: int, pair_feature_dim: int, node_profile_dim: int, hidden_dim: int = 128, embed_dim: int = 64, dropout: float = 0.3, graph_encoder: str = "sage", decoder_type: str = "mlp", num_edge_types: int = 6, relation_dropout: float = 0.1, hybrid_graph_blend: float = 0.5):
        super().__init__()
        self.num_mirna = num_mirna
        self.num_disease = num_disease
        self.graph_encoder_type = graph_encoder
        self.decoder_type = decoder_type
        self.hybrid_graph_blend = float(hybrid_graph_blend)
        self.node_embed = nn.Embedding(num_nodes, embed_dim)
        self.node_profile_proj = nn.Linear(node_profile_dim, embed_dim)
        if graph_encoder == "relational":
            self.graph_encoder = RelationalGraphSAGEEncoder(embed_dim, hidden_dim, embed_dim, num_edge_types, dropout, relation_dropout)
            self.sage_encoder = None
        elif graph_encoder == "hybrid":
            self.graph_encoder = RelationalGraphSAGEEncoder(embed_dim, hidden_dim, embed_dim, num_edge_types, dropout, relation_dropout)
            self.sage_encoder = GraphSAGEEncoder(embed_dim, hidden_dim, embed_dim, dropout)
        else:
            self.graph_encoder = GraphSAGEEncoder(embed_dim, hidden_dim, embed_dim, dropout)
            self.sage_encoder = None
        self.feature_encoder = MLP([pair_feature_dim, hidden_dim, embed_dim], dropout, final_activation=True)
        self.graph_pair_mlp = MLP([embed_dim * 8, hidden_dim, embed_dim], dropout, final_activation=True)
        self.gate = MLP([embed_dim * 2 + 5, hidden_dim // 2, 2], dropout)
        self.decoder = MLP([embed_dim + 5, hidden_dim, hidden_dim // 2, 1], dropout)
        self.feature_head = MLP([embed_dim + 5, hidden_dim // 2, 1], dropout)
        self.graph_head = MLP([embed_dim + 5, hidden_dim // 2, 1], dropout)
        self.node_bilinear = nn.Bilinear(embed_dim, embed_dim, 1)
        self.cluster_bilinear = nn.Bilinear(embed_dim, embed_dim, 1)
        self.score_mixer = nn.Linear(5, 1)

    def build_node_profiles(self, A_train: np.ndarray, MFS: np.ndarray, MSS: np.ndarray, DSS: np.ndarray, DFS: np.ndarray, graph: VirtualGraphData) -> torch.Tensor:
        M, D = A_train.shape
        width = max(2 * M + D, 2 * D + M)
        profiles = np.zeros((graph.num_nodes, width), dtype=np.float32)
        profiles[:M, : 2 * M + D] = np.concatenate([MFS, MSS, A_train], axis=1)
        profiles[M:M + D, : 2 * D + M] = np.concatenate([DSS, DFS, A_train.T], axis=1)
        for c in range(graph.clusters.num_mirna_clusters):
            members = np.flatnonzero(graph.clusters.mirna == c)
            if len(members):
                profiles[graph.mirna_cluster_offset + c] = profiles[members].mean(axis=0)
        for c in range(graph.clusters.num_disease_clusters):
            members = np.flatnonzero(graph.clusters.disease == c)
            if len(members):
                profiles[graph.disease_cluster_offset + c] = profiles[M + members].mean(axis=0)
        return torch.from_numpy(profiles)

    def forward(self, pair_features: torch.Tensor, degree_features: torch.Tensor, pairs: torch.Tensor, node_profiles: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor, graph: VirtualGraphData, edge_type: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        node_ids = torch.arange(node_profiles.size(0), device=node_profiles.device)
        h0 = self.node_embed(node_ids) + self.node_profile_proj(node_profiles)
        if self.graph_encoder_type == "relational":
            if edge_type is None:
                edge_type = torch.zeros(edge_weight.size(0), dtype=torch.long, device=edge_weight.device)
            H = self.graph_encoder(h0, edge_index, edge_weight, edge_type)
        elif self.graph_encoder_type == "hybrid":
            if edge_type is None:
                edge_type = torch.zeros(edge_weight.size(0), dtype=torch.long, device=edge_weight.device)
            H_rel = self.graph_encoder(h0, edge_index, edge_weight, edge_type)
            H_sage = self.sage_encoder(h0, edge_index, edge_weight)
            beta = max(0.0, min(1.0, self.hybrid_graph_blend))
            H = (1.0 - beta) * H_sage + beta * H_rel
        else:
            H = self.graph_encoder(h0, edge_index, edge_weight)
        m = pairs[:, 0]
        d = pairs[:, 1]
        cm = torch.as_tensor(graph.clusters.mirna, device=pairs.device, dtype=torch.long)[m]
        cd = torch.as_tensor(graph.clusters.disease, device=pairs.device, dtype=torch.long)[d]
        h_m = H[m]
        h_d = H[graph.disease_offset + d]
        h_cm = H[graph.mirna_cluster_offset + cm]
        h_cd = H[graph.disease_cluster_offset + cd]
        z_graph = self.graph_pair_mlp(torch.cat([h_m, h_d, h_m * h_d, torch.abs(h_m - h_d), h_cm, h_cd, h_cm * h_cd, torch.abs(h_cm - h_cd)], dim=1))
        z_feat = self.feature_encoder(pair_features)
        alpha = F.softmax(self.gate(torch.cat([z_feat, z_graph, degree_features], dim=1)), dim=1)
        z = alpha[:, :1] * z_feat + alpha[:, 1:] * z_graph
        mlp_logit = self.decoder(torch.cat([z, degree_features], dim=1)).squeeze(1)
        if self.decoder_type == "ncf_bilinear":
            feature_logit = self.feature_head(torch.cat([z_feat, degree_features], dim=1)).squeeze(1)
            graph_logit = self.graph_head(torch.cat([z_graph, degree_features], dim=1)).squeeze(1)
            node_logit = self.node_bilinear(h_m, h_d).squeeze(1)
            cluster_logit = self.cluster_bilinear(h_cm, h_cd).squeeze(1)
            logits = self.score_mixer(torch.stack([mlp_logit, feature_logit, graph_logit, node_logit, cluster_logit], dim=1)).squeeze(1)
        else:
            logits = mlp_logit
        return {"logits": logits, "score": torch.sigmoid(logits), "alpha": alpha, "z_feat": z_feat, "z_graph": z_graph}
