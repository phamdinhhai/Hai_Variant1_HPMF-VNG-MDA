from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans


@dataclass(frozen=True)
class ClusterAssignments:
    mirna: np.ndarray          # primary cluster id per miRNA
    disease: np.ndarray        # primary cluster id per disease
    num_mirna_clusters: int
    num_disease_clusters: int
    # Soft membership: list of (node_idx, cluster_idx) pairs beyond the primary
    mirna_secondary: list[tuple[int, int]] = field(default_factory=list)
    disease_secondary: list[tuple[int, int]] = field(default_factory=list)


def _k(n: int, requested: int | None) -> int:
    return max(2, min(n, int(requested) if requested else int(np.sqrt(n))))


def _soft_secondary(centers: np.ndarray, X: np.ndarray, primary: np.ndarray, top_k: int) -> list[tuple[int, int]]:
    """Return (node_idx, cluster_idx) pairs for the 2nd..top_k nearest clusters."""
    if top_k <= 1:
        return []
    secondary: list[tuple[int, int]] = []
    for i in range(X.shape[0]):
        dists = np.linalg.norm(centers - X[i], axis=1)
        nearest = np.argsort(dists)[:top_k]
        for c in nearest:
            if c != primary[i]:
                secondary.append((int(i), int(c)))
    return secondary


def build_clusters(MFS: np.ndarray, MSS: np.ndarray, DSS: np.ndarray, DFS: np.ndarray, mi_clusters: int | None = None, disease_clusters: int | None = None, seed: int = 7, soft_top_k: int = 1) -> ClusterAssignments:
    cm = _k(MFS.shape[0], mi_clusters)
    cd = _k(DSS.shape[0], disease_clusters)
    x_m = np.concatenate([MFS, MSS], axis=1)
    x_d = np.concatenate([DSS, DFS], axis=1)
    km_m = KMeans(n_clusters=cm, random_state=seed, n_init=10).fit(x_m)
    km_d = KMeans(n_clusters=cd, random_state=seed, n_init=10).fit(x_d)
    mirna = km_m.predict(x_m).astype(np.int64)
    disease = km_d.predict(x_d).astype(np.int64)
    mirna_sec = _soft_secondary(km_m.cluster_centers_, x_m, mirna, soft_top_k)
    disease_sec = _soft_secondary(km_d.cluster_centers_, x_d, disease, soft_top_k)
    return ClusterAssignments(mirna, disease, cm, cd, mirna_sec, disease_sec)
