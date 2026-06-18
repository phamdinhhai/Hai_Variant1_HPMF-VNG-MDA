from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cluster_builder import ClusterAssignments, build_clusters


EDGE_MDA = 0
EDGE_MIRNA_SIM = 1
EDGE_DISEASE_SIM = 2
EDGE_MIRNA_CLUSTER = 3
EDGE_DISEASE_CLUSTER = 4
EDGE_CLUSTER_DENSITY = 5
NUM_EDGE_TYPES = 6


@dataclass(frozen=True)
class VirtualGraphData:
    edge_index: np.ndarray
    edge_weight: np.ndarray
    clusters: ClusterAssignments
    num_nodes: int
    num_mirna: int
    num_disease: int
    edge_type: np.ndarray | None = None

    @property
    def disease_offset(self) -> int:
        return self.num_mirna

    @property
    def mirna_cluster_offset(self) -> int:
        return self.num_mirna + self.num_disease

    @property
    def disease_cluster_offset(self) -> int:
        return self.num_mirna + self.num_disease + self.clusters.num_mirna_clusters


def _add_undirected(edges: list[tuple[int, int]], weights: list[float], edge_types: list[int], u: int, v: int, w: float, edge_type: int) -> None:
    if u == v:
        return
    edges.extend([(u, v), (v, u)])
    weights.extend([float(w), float(w)])
    edge_types.extend([int(edge_type), int(edge_type)])


def _topk_similarity_edges(S: np.ndarray, offset: int, topk: int, edge_type: int, edges: list[tuple[int, int]], weights: list[float], edge_types: list[int]) -> None:
    n = S.shape[0]
    k = min(topk + 1, n)
    for i in range(n):
        idx = np.argpartition(-S[i], kth=k - 1)[:k]
        idx = idx[idx != i]
        for j in idx[:topk]:
            if S[i, j] > 0:
                _add_undirected(edges, weights, edge_types, offset + i, offset + int(j), float(S[i, j]), edge_type)


def build_virtual_node_graph(A_train: np.ndarray, MFS: np.ndarray, MSS: np.ndarray, DSS: np.ndarray, DFS: np.ndarray, mi_clusters: int | None = None, disease_clusters: int | None = None, topk: int = 20, use_cluster_edges: bool = True, cluster_edge_min_weight: float = 0.01, seed: int = 7, soft_cluster_top_k: int = 1) -> VirtualGraphData:
    M, D = A_train.shape
    clusters = build_clusters(MFS, MSS, DSS, DFS, mi_clusters, disease_clusters, seed, soft_top_k=soft_cluster_top_k)
    cm, cd = clusters.num_mirna_clusters, clusters.num_disease_clusters
    off_d = M
    off_cm = M + D
    off_cd = M + D + cm
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    edge_types: list[int] = []

    for m, d in np.argwhere(A_train > 0):
        _add_undirected(edges, weights, edge_types, int(m), off_d + int(d), 1.0, EDGE_MDA)

    _topk_similarity_edges(0.5 * (MFS + MSS), 0, topk, EDGE_MIRNA_SIM, edges, weights, edge_types)
    _topk_similarity_edges(0.5 * (DSS + DFS), off_d, topk, EDGE_DISEASE_SIM, edges, weights, edge_types)

    for m, c in enumerate(clusters.mirna):
        _add_undirected(edges, weights, edge_types, m, off_cm + int(c), 1.0, EDGE_MIRNA_CLUSTER)
    # Soft secondary membership edges (weight 0.5 to distinguish from primary)
    for m, c in clusters.mirna_secondary:
        _add_undirected(edges, weights, edge_types, m, off_cm + int(c), 0.5, EDGE_MIRNA_CLUSTER)
    for d, c in enumerate(clusters.disease):
        _add_undirected(edges, weights, edge_types, off_d + d, off_cd + int(c), 1.0, EDGE_DISEASE_CLUSTER)
    # Soft secondary membership edges for disease
    for d, c in clusters.disease_secondary:
        _add_undirected(edges, weights, edge_types, off_d + d, off_cd + int(c), 0.5, EDGE_DISEASE_CLUSTER)

    if use_cluster_edges:
        sizes_m = np.bincount(clusters.mirna, minlength=cm).astype(np.float32)
        sizes_d = np.bincount(clusters.disease, minlength=cd).astype(np.float32)
        counts = np.zeros((cm, cd), dtype=np.float32)
        for m, d in np.argwhere(A_train > 0):
            counts[clusters.mirna[m], clusters.disease[d]] += 1.0
        denom = np.sqrt(np.maximum(sizes_m[:, None] * sizes_d[None, :], 1.0))
        density = counts / denom
        for c_m, c_d in np.argwhere(density > cluster_edge_min_weight):
            _add_undirected(edges, weights, edge_types, off_cm + int(c_m), off_cd + int(c_d), float(density[c_m, c_d]), EDGE_CLUSTER_DENSITY)

    if not edges:
        edges = [(0, 0)]
        weights = [1.0]
        edge_types = [EDGE_MDA]
    return VirtualGraphData(np.asarray(edges, dtype=np.int64).T, np.asarray(weights, dtype=np.float32), clusters, M + D + cm + cd, M, D, np.asarray(edge_types, dtype=np.int64))
