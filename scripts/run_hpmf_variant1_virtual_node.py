from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))

from hpmf_mda.analysis.cluster_analysis import gate_analysis
from hpmf_mda.data import load_dataset, make_cv_folds, make_synthetic_dataset
from hpmf_mda.training import train_fold


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run HPMF-MDA Variant 1 with virtual/cluster nodes.")
    p.add_argument("--data", type=str, default=None, help="Dataset .npz or directory with A/MFS/MSS/DSS/DFS.csv")
    p.add_argument("--synthetic", action="store_true", help="Use a synthetic dataset for smoke testing")
    p.add_argument("--config", type=str, default=str(ROOT / "configs" / "variant1_virtual_node.yaml"))
    p.add_argument("--out", type=str, default=str(ROOT / "outputs" / "variant1_virtual_node"))
    p.add_argument("--folds", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--quick", action="store_true", help="Fast smoke-test settings")
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    if args.folds is not None:
        config["folds"] = args.folds
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.device is not None:
        config["device"] = args.device
    if args.quick:
        config.update({"folds": 2, "epochs": 8, "patience": 4, "hidden_dim": 48, "embed_dim": 24, "topk": 6})

    if args.synthetic:
        ds = make_synthetic_dataset(seed=int(config.get("seed", 7)))
    elif args.data:
        ds = load_dataset(args.data)
    else:
        raise SystemExit("Provide --data path or use --synthetic for a smoke test.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = make_cv_folds(ds.A, folds=int(config.get("folds", 5)), neg_ratio=int(config.get("neg_ratio", 1)), seed=int(config.get("seed", 7)))
    metric_rows = []
    gate_rows = []
    pred_rows = []
    for fold in folds:
        result = train_fold(ds, fold, config)
        metric_rows.append(result.metrics)
        gate_df = gate_analysis(fold.A_train, result.pairs, result.alpha_graph)
        gate_df.insert(0, "fold", fold.fold)
        gate_rows.append(gate_df)
        pred_rows.append(pd.DataFrame({
            "fold": fold.fold,
            "miRNA": result.pairs[:, 0],
            "disease": result.pairs[:, 1],
            "label": result.labels,
            "score": result.predictions,
            "alpha_graph": result.alpha_graph,
        }))
        print(f"fold={fold.fold} auc={result.metrics.get('auc'):.4f} aupr={result.metrics.get('aupr'):.4f} f1={result.metrics.get('f1'):.4f}")

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out_dir / "metrics_by_fold.csv", index=False)
    metrics.mean(numeric_only=True).to_frame("mean").join(metrics.std(numeric_only=True).to_frame("std")).to_csv(out_dir / "metrics_summary.csv")
    pd.concat(gate_rows, ignore_index=True).to_csv(out_dir / "gate_analysis.csv", index=False)
    pd.concat(pred_rows, ignore_index=True).to_csv(out_dir / "predictions.csv", index=False)
    with open(out_dir / "config_used.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"Wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
