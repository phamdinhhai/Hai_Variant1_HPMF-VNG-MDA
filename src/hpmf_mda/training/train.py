from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from hpmf_mda.data.features import degree_features, negative_confidence, pair_features
from hpmf_mda.data.loaders import HPMFDataset
from hpmf_mda.data.splits import FoldData
from hpmf_mda.evaluation.metrics import find_best_threshold, find_segment_thresholds, metrics_with_hard_cases
from hpmf_mda.graph import build_virtual_node_graph
from hpmf_mda.models import HPMFVirtualNodeModel


@dataclass
class FoldResult:
    metrics: dict[str, float]
    predictions: np.ndarray
    alpha_graph: np.ndarray
    pairs: np.ndarray
    labels: np.ndarray


def _tensor(x: np.ndarray, device: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.as_tensor(x, dtype=dtype, device=device)


def _eval(model: HPMFVirtualNodeModel, data: dict, pairs: np.ndarray, labels: np.ndarray, graph, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        feats = _tensor(pair_features(data["A_train"], data["MFS"], data["MSS"], data["DSS"], data["DFS"], pairs), device)
        deg = _tensor(degree_features(data["A_train"], pairs), device)
        out = model(feats, deg, _tensor(pairs, device, torch.long), data["node_profiles"], data["edge_index"], data["edge_weight"], graph, data.get("edge_type"))
    return out["score"].cpu().numpy(), out["alpha"][:, 1].cpu().numpy()


def _weighted_loss(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor, loss_type: str, focal_gamma: float) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    if loss_type == "focal":
        prob = torch.sigmoid(logits)
        pt = torch.where(labels > 0.5, prob, 1.0 - prob).clamp(1e-6, 1.0 - 1e-6)
        bce = ((1.0 - pt) ** focal_gamma) * bce
    return (bce * weights).mean()


def _pairwise_ranking_loss(logits: torch.Tensor, labels: torch.Tensor, margin: float, max_pairs: int) -> torch.Tensor:
    pos_logits = logits[labels > 0.5]
    neg_logits = logits[labels <= 0.5]
    if pos_logits.numel() == 0 or neg_logits.numel() == 0:
        return logits.new_tensor(0.0)
    n = min(int(max_pairs), int(pos_logits.numel()), int(neg_logits.numel()))
    if n <= 0:
        return logits.new_tensor(0.0)
    pos_idx = torch.randperm(pos_logits.numel(), device=logits.device)[:n]
    neg_idx = torch.randperm(neg_logits.numel(), device=logits.device)[:n]
    return F.relu(float(margin) - pos_logits[pos_idx] + neg_logits[neg_idx]).mean()


def train_fold(ds: HPMFDataset, fold: FoldData, config: dict) -> FoldResult:
    device = config.get("device", "cpu")
    torch.manual_seed(int(config.get("seed", 7)) + fold.fold)
    graph = build_virtual_node_graph(
        fold.A_train, ds.MFS, ds.MSS, ds.DSS, ds.DFS,
        mi_clusters=config.get("mi_clusters"), disease_clusters=config.get("disease_clusters"),
        topk=int(config.get("topk", 20)), use_cluster_edges=bool(config.get("use_cluster_edges", True)),
        cluster_edge_min_weight=float(config.get("cluster_edge_min_weight", 0.01)), seed=int(config.get("seed", 7)) + fold.fold,
        soft_cluster_top_k=int(config.get("soft_cluster_top_k", 1)),
    )
    sample_feats = pair_features(fold.A_train, ds.MFS, ds.MSS, ds.DSS, ds.DFS, fold.train_pairs[:1])
    node_profile_dim = max(2 * ds.num_mirna + ds.num_disease, 2 * ds.num_disease + ds.num_mirna)
    model = HPMFVirtualNodeModel(
        ds.num_mirna, ds.num_disease, graph.num_nodes, sample_feats.shape[1], node_profile_dim,
        int(config.get("hidden_dim", 128)), int(config.get("embed_dim", 64)), float(config.get("dropout", 0.3)),
        graph_encoder=str(config.get("graph_encoder", "sage")),
        decoder_type=str(config.get("decoder_type", "mlp")),
        num_edge_types=int(config.get("num_edge_types", 6)),
        relation_dropout=float(config.get("relation_dropout", 0.1)),
        hybrid_graph_blend=float(config.get("hybrid_graph_blend", 0.5)),
    ).to(device)
    node_profiles = model.build_node_profiles(fold.A_train, ds.MFS, ds.MSS, ds.DSS, ds.DFS, graph).to(device)
    edge_index = torch.as_tensor(graph.edge_index, dtype=torch.long, device=device)
    edge_weight = torch.as_tensor(graph.edge_weight, dtype=torch.float32, device=device)
    edge_type = torch.as_tensor(graph.edge_type if graph.edge_type is not None else np.zeros(len(graph.edge_weight)), dtype=torch.long, device=device)
    data = {"A_train": fold.A_train, "MFS": ds.MFS, "MSS": ds.MSS, "DSS": ds.DSS, "DFS": ds.DFS, "node_profiles": node_profiles, "edge_index": edge_index, "edge_weight": edge_weight, "edge_type": edge_type}
    opt = torch.optim.AdamW(model.parameters(), lr=float(config.get("lr", 1e-3)), weight_decay=float(config.get("weight_decay", 1e-4)))
    epochs = int(config.get("epochs", 80)); patience = int(config.get("patience", 12))
    best_state = None; best_aupr = -1.0; bad = 0

    neg_conf = negative_confidence(fold.A_train, ds.MFS, ds.MSS, ds.DSS, ds.DFS, fold.train_pairs)
    neg_power = float(config.get("negative_confidence_power", 0.7))
    neg_scale = float(config.get("negative_weight_scale", 1.35))
    pos_scale = float(config.get("positive_weight_scale", 1.0))
    train_w = np.where(fold.train_labels > 0, pos_scale, neg_scale * np.power(neg_conf, neg_power)).astype(np.float32)
    mi_deg = fold.A_train.sum(axis=1)
    disease_deg = fold.A_train.sum(axis=0)
    train_m = fold.train_pairs[:, 0]
    train_d = fold.train_pairs[:, 1]
    low_mi = mi_deg[train_m] <= np.quantile(mi_deg, 0.25)
    low_dis = disease_deg[train_d] <= np.quantile(disease_deg, 0.25)
    low_pair = low_mi | low_dis
    positive = fold.train_labels > 0
    train_w[positive & low_dis] *= float(config.get("low_disease_positive_boost", 1.0))
    train_w[positive & low_pair] *= float(config.get("low_pair_positive_boost", 1.0))
    train_w = np.clip(train_w, 0.05, float(config.get("max_sample_weight", 3.0)))

    loss_type = str(config.get("loss_type", "bce")).lower()
    focal_gamma = float(config.get("focal_gamma", 2.0))
    gate_reg_weight = float(config.get("gate_regularization_weight", 0.0))
    gate_margin = float(config.get("gate_cold_margin", 0.45))
    gate_ceiling_weight = float(config.get("gate_ceiling_weight", 0.0))
    gate_cold_ceiling = float(config.get("gate_cold_ceiling", 0.65))
    gate_global_ceiling = float(config.get("gate_global_ceiling", 0.75))
    ranking_loss_weight = float(config.get("ranking_loss_weight", 0.0))
    ranking_margin = float(config.get("ranking_margin", 0.15))
    ranking_pairs_per_epoch = int(config.get("ranking_pairs_per_epoch", 2048))

    for _ in range(epochs):
        model.train(); opt.zero_grad()
        feats = _tensor(pair_features(fold.A_train, ds.MFS, ds.MSS, ds.DSS, ds.DFS, fold.train_pairs), device)
        deg = _tensor(degree_features(fold.A_train, fold.train_pairs), device)
        labels = _tensor(fold.train_labels, device)
        weights = _tensor(train_w, device)
        out = model(feats, deg, _tensor(fold.train_pairs, device, torch.long), node_profiles, edge_index, edge_weight, graph, edge_type)
        loss = _weighted_loss(out["logits"], labels, weights, loss_type, focal_gamma)
        if gate_reg_weight > 0:
            cold_pair = deg[:, 4].clamp(0.0, 1.0)
            alpha_graph = out["alpha"][:, 1]
            gate_loss = (cold_pair * F.relu(gate_margin - alpha_graph)).mean()
            loss = loss + gate_reg_weight * gate_loss
        if gate_ceiling_weight > 0:
            cold_pair = deg[:, 4].clamp(0.0, 1.0)
            alpha_graph = out["alpha"][:, 1]
            ceiling_loss = (cold_pair * F.relu(alpha_graph - gate_cold_ceiling)).mean()
            ceiling_loss = ceiling_loss + F.relu(alpha_graph - gate_global_ceiling).mean()
            loss = loss + gate_ceiling_weight * ceiling_loss
        if ranking_loss_weight > 0:
            rank_loss = _pairwise_ranking_loss(out["logits"], labels, ranking_margin, ranking_pairs_per_epoch)
            loss = loss + ranking_loss_weight * rank_loss
        loss.backward(); opt.step()
        val_score, _ = _eval(model, data, fold.val_pairs, fold.val_labels, graph, device)
        val_aupr = average_precision_score(fold.val_labels, val_score) if len(np.unique(fold.val_labels)) > 1 else 0.0
        if val_aupr > best_aupr:
            best_aupr = float(val_aupr); bad = 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    val_score, _ = _eval(model, data, fold.val_pairs, fold.val_labels, graph, device)
    threshold: float | dict[str, float] = 0.5
    if bool(config.get("tune_threshold", True)):
        metric_name = str(config.get("threshold_metric", "balanced_f1"))
        if bool(config.get("segment_thresholds", False)):
            threshold = find_segment_thresholds(fold.A_train, fold.val_pairs, fold.val_labels, val_score, metric=metric_name)
        else:
            threshold = find_best_threshold(fold.val_labels, val_score, metric=metric_name)
    pred, alpha_graph = _eval(model, data, fold.test_pairs, fold.test_labels, graph, device)
    metrics = metrics_with_hard_cases(fold.A_train, fold.test_pairs, fold.test_labels, pred, threshold=threshold)
    metrics["fold"] = float(fold.fold)
    metrics["mean_alpha_graph"] = float(np.mean(alpha_graph))
    metrics["best_val_threshold"] = float(threshold.get("all", 0.5) if isinstance(threshold, dict) else threshold)
    if isinstance(threshold, dict):
        for key, value in threshold.items():
            metrics[f"threshold_{key}"] = float(value)
    metrics["best_val_aupr"] = float(best_aupr)
    return FoldResult(metrics, pred, alpha_graph, fold.test_pairs, fold.test_labels)
