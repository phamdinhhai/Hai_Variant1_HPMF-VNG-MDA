from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from hpmf_mda.data.features import hard_case_masks


def find_best_threshold(y_true: np.ndarray, y_score: np.ndarray, metric: str = "f1") -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return 0.5
    candidates = np.unique(np.quantile(y_score, np.linspace(0.05, 0.95, 91)))
    best_t, best_value = 0.5, -1.0
    for t in candidates:
        y_pred = (y_score >= t).astype(int)
        if metric == "balanced_f1":
            f1 = f1_score(y_true, y_pred, zero_division=0)
            precision = precision_score(y_true, y_pred, zero_division=0)
            specificity_proxy = precision_score(1 - y_true, 1 - y_pred, zero_division=0)
            value = f1 + 0.15 * precision + 0.10 * specificity_proxy
        else:
            value = f1_score(y_true, y_pred, zero_division=0)
        if value > best_value:
            best_value = float(value)
            best_t = float(t)
    return best_t


def find_segment_thresholds(A_train: np.ndarray, pairs: np.ndarray, y_true: np.ndarray, y_score: np.ndarray, metric: str = "f1") -> dict[str, float]:
    thresholds = {"all": find_best_threshold(y_true, y_score, metric=metric)}
    for name, mask in hard_case_masks(A_train, pairs).items():
        if mask.sum() >= 8 and len(np.unique(y_true[mask])) > 1:
            thresholds[name] = find_best_threshold(y_true[mask], y_score[mask], metric=metric)
    return thresholds


def _predict_with_thresholds(A_train: np.ndarray | None, pairs: np.ndarray | None, y_score: np.ndarray, threshold: float | dict[str, float]) -> np.ndarray:
    if not isinstance(threshold, dict) or A_train is None or pairs is None:
        t = float(threshold["all"] if isinstance(threshold, dict) else threshold)
        return (y_score >= t).astype(int)
    pred = (y_score >= float(threshold.get("all", 0.5))).astype(int)
    masks = hard_case_masks(A_train, pairs)
    for name in ("low_pair", "low_disease", "low_miRNA"):
        if name in threshold and name in masks:
            pred[masks[name]] = (y_score[masks[name]] >= float(threshold[name])).astype(int)
    return pred


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray, prefix: str = "", threshold: float | dict[str, float] = 0.5, A_train: np.ndarray | None = None, pairs: np.ndarray | None = None) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score)
    y_pred = _predict_with_thresholds(A_train, pairs, y_score, threshold)
    out: dict[str, float] = {}
    p = f"{prefix}_" if prefix else ""
    out[p + "auc"] = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan")
    out[p + "aupr"] = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan")
    out[p + "f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    out[p + "accuracy"] = float(accuracy_score(y_true, y_pred))
    out[p + "precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    out[p + "recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out[p + "specificity"] = float(tn / max(tn + fp, 1))
    out[p + "tp"] = float(tp); out[p + "fp"] = float(fp); out[p + "tn"] = float(tn); out[p + "fn"] = float(fn)
    return out


def metrics_with_hard_cases(A_train: np.ndarray, pairs: np.ndarray, y_true: np.ndarray, y_score: np.ndarray, threshold: float | dict[str, float] = 0.5) -> dict[str, float]:
    metrics = compute_metrics(y_true, y_score, threshold=threshold, A_train=A_train, pairs=pairs)
    for name, mask in hard_case_masks(A_train, pairs).items():
        if mask.sum() >= 2:
            local_threshold = threshold.get(name, threshold.get("all", 0.5)) if isinstance(threshold, dict) else threshold
            metrics.update(compute_metrics(y_true[mask], y_score[mask], prefix=name, threshold=local_threshold))
    return metrics
