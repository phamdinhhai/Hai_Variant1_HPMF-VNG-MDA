from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hpmf_mda.data import load_dataset, make_cv_folds
from hpmf_mda.data.features import hard_case_masks
from hpmf_mda.evaluation.metrics import metrics_with_hard_cases
from hpmf_mda.analysis.cluster_analysis import gate_analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ensemble completed Variant 1 prediction CSVs.")
    parser.add_argument("--data", type=str, default=str(ROOT / "data" / "datasets495_hpmf.npz"))
    parser.add_argument("--runs", nargs="+", required=True, help="Output run directories to ensemble.")
    parser.add_argument("--out", type=str, required=True, help="Output directory for ensemble metrics/predictions.")
    parser.add_argument("--threshold", type=float, default=0.47)
    parser.add_argument("--threshold-policy", choices=["fixed", "sweep-f1", "sweep-balanced", "sweep-constrained", "sweep-pareto"], default="fixed")
    parser.add_argument("--threshold-grid", type=str, default="0.40,0.43,0.45,0.47,0.50,0.53,0.55")
    parser.add_argument("--min-f1", type=float, default=0.0)
    parser.add_argument("--min-precision", type=float, default=0.810)
    parser.add_argument("--min-specificity", type=float, default=0.795)
    parser.add_argument("--selection-objective", choices=["balanced_guarded", "recall_guarded"], default="balanced_guarded")
    parser.add_argument("--segment-weights", type=str, default=None, help="JSON file containing per-segment run weights.")
    parser.add_argument("--segment-threshold-offsets", type=str, default="", help="Comma list such as low_miRNA=-0.01,low_disease=-0.02,low_pair=-0.01")
    parser.add_argument("--rank-blend", type=float, default=0.0, help="Blend weighted score with weighted percentile-rank scores.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Optional score sharpening temperature. 1.0 disables it.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def _load_predictions(path: Path) -> pd.DataFrame:
    csv_path = path / "predictions.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing predictions.csv in {path}")
    return pd.read_csv(csv_path)


def _load_segment_weights(path: str | None, num_runs: int) -> dict[str, np.ndarray]:
    default = np.ones(num_runs, dtype=np.float64) / num_runs
    weights = {"all": default}
    if not path:
        return weights
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = json.load(f)
    for key, value in raw.items():
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != (num_runs,):
            raise ValueError(f"Weights for segment '{key}' must have length {num_runs}, got {arr.shape}")
        if arr.sum() <= 0:
            raise ValueError(f"Weights for segment '{key}' must have positive sum")
        weights[key] = arr / arr.sum()
    if "all" not in weights:
        weights["all"] = default
    return weights


def _parse_offsets(raw: str) -> dict[str, float]:
    offsets: dict[str, float] = {}
    if not raw:
        return offsets
    for item in raw.split(","):
        if not item.strip():
            continue
        key, value = item.split("=", 1)
        offsets[key.strip()] = float(value)
    return offsets


def _percentile_rank_matrix(scores: np.ndarray) -> np.ndarray:
    ranks = np.zeros_like(scores, dtype=np.float64)
    n = scores.shape[0]
    if n <= 1:
        return ranks
    for col in range(scores.shape[1]):
        order = np.argsort(scores[:, col], kind="mergesort")
        col_rank = np.empty(n, dtype=np.float64)
        col_rank[order] = np.linspace(0.0, 1.0, n)
        ranks[:, col] = col_rank
    return ranks


def _weighted_scores(scores: np.ndarray, A_train: np.ndarray, pairs: np.ndarray, weights: dict[str, np.ndarray], rank_blend: float = 0.0) -> np.ndarray:
    score_matrix = scores
    if rank_blend > 0:
        rb = float(np.clip(rank_blend, 0.0, 1.0))
        rank_matrix = _percentile_rank_matrix(scores)
        score_matrix = (1.0 - rb) * scores + rb * rank_matrix
    out = score_matrix @ weights["all"]
    masks = hard_case_masks(A_train, pairs)
    for name in ("low_miRNA", "low_disease", "low_pair"):
        if name in weights and name in masks:
            out[masks[name]] = score_matrix[masks[name]] @ weights[name]
    return out


def _apply_temperature(score: np.ndarray, temperature: float) -> np.ndarray:
    if abs(temperature - 1.0) < 1e-9:
        return score
    score = np.clip(score, 1e-6, 1.0 - 1e-6)
    logit = np.log(score / (1.0 - score))
    return 1.0 / (1.0 + np.exp(-logit / temperature))


def _specificity(labels: np.ndarray, pred: np.ndarray) -> float:
    neg = labels == 0
    if not np.any(neg):
        return 0.0
    return float(np.mean(pred[neg] == 0))


def _predict_with_offsets(score: np.ndarray, base_threshold: float, A_train: np.ndarray, pairs: np.ndarray, offsets: dict[str, float]) -> np.ndarray:
    thresholds = np.full(score.shape, float(base_threshold), dtype=np.float64)
    if offsets:
        masks = hard_case_masks(A_train, pairs)
        for name in ("low_miRNA", "low_disease", "low_pair"):
            if name in offsets and name in masks:
                thresholds[masks[name]] = thresholds[masks[name]] + float(offsets[name])
    return (score >= thresholds).astype(int)


def _threshold_metrics(labels: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "specificity": _specificity(labels, pred),
    }


def _is_valid(probe: dict[str, float], args: argparse.Namespace, require_guard: bool) -> bool:
    if not require_guard:
        return True
    return (
        probe["f1"] >= float(args.min_f1)
        and probe["precision"] >= float(args.min_precision)
        and probe["specificity"] >= float(args.min_specificity)
    )


def _select_threshold(labels: np.ndarray, score: np.ndarray, A_train: np.ndarray, pairs: np.ndarray, offsets: dict[str, float], args: argparse.Namespace) -> tuple[float, dict[str, float]]:
    if args.threshold_policy == "fixed":
        pred = _predict_with_offsets(score, float(args.threshold), A_train, pairs, offsets)
        probe = _threshold_metrics(labels, pred)
        return float(args.threshold), {f"threshold_probe_{k}": v for k, v in probe.items()} | {"threshold_objective": 0.0, "threshold_guardrail_fallback": 0.0}
    grid = [float(x) for x in args.threshold_grid.split(",") if x.strip()]
    best_t = float(args.threshold)
    best_obj = -1e9
    best_diag: dict[str, float] = {}
    fallback: tuple[float, float, dict[str, float]] | None = None
    for t in grid:
        pred = _predict_with_offsets(score, t, A_train, pairs, offsets)
        probe = _threshold_metrics(labels, pred)
        if args.threshold_policy == "sweep-f1":
            obj = probe["f1"]
            valid = True
        elif args.threshold_policy == "sweep-balanced":
            obj = probe["f1"] + 0.10 * probe["recall"] + 0.05 * probe["specificity"]
            valid = True
        elif args.threshold_policy == "sweep-constrained":
            obj = probe["f1"] + 0.10 * probe["recall"] + 0.05 * probe["specificity"]
            valid = probe["precision"] >= args.min_precision and probe["specificity"] >= args.min_specificity and probe["f1"] >= args.min_f1
        else:
            if args.selection_objective == "recall_guarded":
                obj = probe["recall"] + 0.25 * probe["f1"] + 0.10 * probe["specificity"]
            else:
                obj = probe["f1"] + 0.20 * probe["recall"] + 0.10 * probe["specificity"]
            valid = _is_valid(probe, args, require_guard=True)
        diag = {
            "threshold_objective": float(obj),
            "threshold_probe_f1": probe["f1"],
            "threshold_probe_precision": probe["precision"],
            "threshold_probe_recall": probe["recall"],
            "threshold_probe_specificity": probe["specificity"],
        }
        if fallback is None or obj > fallback[1]:
            fallback = (t, obj, diag)
        if valid and obj > best_obj:
            best_t = t
            best_obj = obj
            best_diag = diag
    if best_obj <= -1e8 and fallback is not None:
        best_t, best_obj, best_diag = fallback
        best_diag["threshold_guardrail_fallback"] = 1.0
    else:
        best_diag["threshold_guardrail_fallback"] = 0.0
    return float(best_t), best_diag


def main() -> None:
    args = parse_args()
    ds = load_dataset(args.data)
    folds = make_cv_folds(ds.A, folds=args.folds, neg_ratio=1, seed=args.seed)
    run_dirs = [Path(run) if Path(run).is_absolute() else ROOT / run for run in args.runs]
    preds = [_load_predictions(run_dir) for run_dir in run_dirs]
    weights = _load_segment_weights(args.segment_weights, len(preds))
    offsets = _parse_offsets(args.segment_threshold_offsets)
    out_dir = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_rows: list[dict[str, float]] = []
    pred_rows: list[pd.DataFrame] = []
    gate_rows: list[pd.DataFrame] = []

    for fold in folds:
        fold_dfs = [df[df.fold == fold.fold].sort_values(["miRNA", "disease"]).reset_index(drop=True) for df in preds]
        base = fold_dfs[0]
        score_matrix = np.column_stack([df.score.to_numpy() for df in fold_dfs])
        alpha_matrix = np.column_stack([df.alpha_graph.to_numpy() for df in fold_dfs])
        pairs = base[["miRNA", "disease"]].to_numpy()
        labels = base.label.to_numpy()
        score = _weighted_scores(score_matrix, fold.A_train, pairs, weights, rank_blend=float(args.rank_blend))
        score = _apply_temperature(score, args.temperature)
        alpha_graph = _weighted_scores(alpha_matrix, fold.A_train, pairs, weights, rank_blend=0.0)
        threshold, threshold_diag = _select_threshold(labels, score, fold.A_train, pairs, offsets, args)
        metrics = metrics_with_hard_cases(fold.A_train, pairs, labels, score, threshold=threshold)
        if offsets:
            pred_offset = _predict_with_offsets(score, threshold, fold.A_train, pairs, offsets)
            probe = _threshold_metrics(labels, pred_offset)
            metrics.update({"f1": probe["f1"], "precision": probe["precision"], "recall": probe["recall"], "specificity": probe["specificity"]})
        metrics.update(threshold_diag)
        metrics["fold"] = float(fold.fold)
        metrics["ensemble_threshold"] = float(threshold)
        metrics["mean_alpha_graph"] = float(alpha_graph.mean())
        metrics["rank_blend"] = float(args.rank_blend)
        metric_rows.append(metrics)

        gate_df = gate_analysis(fold.A_train, pairs, alpha_graph)
        gate_df.insert(0, "fold", fold.fold)
        gate_rows.append(gate_df)
        pred_rows.append(pd.DataFrame({
            "fold": fold.fold,
            "miRNA": pairs[:, 0],
            "disease": pairs[:, 1],
            "label": labels,
            "score": score,
            "alpha_graph": alpha_graph,
        }))
        print(f"fold={fold.fold} auc={metrics['auc']:.4f} aupr={metrics['aupr']:.4f} f1={metrics['f1']:.4f} recall={metrics['recall']:.4f} threshold={threshold:.3f}")

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(out_dir / "metrics_by_fold.csv", index=False)
    metrics_df.mean(numeric_only=True).to_frame("mean").join(metrics_df.std(numeric_only=True).to_frame("std")).to_csv(out_dir / "metrics_summary.csv")
    pd.concat(gate_rows, ignore_index=True).to_csv(out_dir / "gate_analysis.csv", index=False)
    pd.concat(pred_rows, ignore_index=True).to_csv(out_dir / "predictions.csv", index=False)
    with open(out_dir / "ensemble_settings.json", "w", encoding="utf-8") as f:
        json.dump({
            "runs": [str(run) for run in run_dirs],
            "threshold_policy": args.threshold_policy,
            "threshold": args.threshold,
            "threshold_grid": args.threshold_grid,
            "min_f1": args.min_f1,
            "min_precision": args.min_precision,
            "min_specificity": args.min_specificity,
            "selection_objective": args.selection_objective,
            "segment_threshold_offsets": offsets,
            "segment_weights": {key: value.tolist() for key, value in weights.items()},
            "rank_blend": args.rank_blend,
            "temperature": args.temperature,
        }, f, indent=2)
    print(f"Wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
