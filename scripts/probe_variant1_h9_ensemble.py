"""Probe Variant 1 ensemble with h9 disease-focused retrain.

Run order expected:
  1. h1 precision-safe
  2. h4 balanced
  3. h5_rank rank/recall
  4. h6_rank rank/recall
  5. h9_disease disease-cluster-focused retrain

Goal: keep global guardrails while injecting h9 mainly into low_disease/low_pair.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_ENV_UTF8 = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe 5-run Variant1 ensemble including h9 disease run.")
    parser.add_argument("--data", type=str, default=str(ROOT / "data" / "datasets495_hpmf.npz"))
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--min-f1", type=float, default=0.8519)
    parser.add_argument("--min-precision", type=float, default=0.8220)
    parser.add_argument("--min-specificity", type=float, default=0.8083)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def _read_mean(summary_path: Path) -> dict[str, float]:
    df = pd.read_csv(summary_path, index_col=0)
    return {idx: float(df.loc[idx, "mean"]) for idx in df.index if "mean" in df.columns}


def _write_weights(path: Path, weights: dict[str, list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(weights, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    weight_dir = out_dir / "weights"
    run_dirs = [str(Path(run) if Path(run).is_absolute() else ROOT / run) for run in args.runs]
    if len(run_dirs) != 5:
        raise SystemExit("This probe expects exactly 5 runs: h1 h4 h5 h6 h9")

    # Weights: [h1, h4, h5, h6, h9]
    presets = {
        # Preserve known best global behavior, inject h9 mainly in sparse disease regions.
        "h9_light": {
            "all":         [0.41, 0.35, 0.12, 0.06, 0.06],
            "low_miRNA":   [0.31, 0.35, 0.18, 0.08, 0.08],
            "low_disease": [0.14, 0.42, 0.17, 0.07, 0.20],
            "low_pair":    [0.20, 0.36, 0.17, 0.08, 0.19],
        },
        # More h9 for hard-case F1, still keep h1/h4 anchors.
        "h9_medium": {
            "all":         [0.40, 0.34, 0.12, 0.05, 0.09],
            "low_miRNA":   [0.30, 0.34, 0.18, 0.07, 0.11],
            "low_disease": [0.12, 0.38, 0.16, 0.06, 0.28],
            "low_pair":    [0.18, 0.34, 0.16, 0.07, 0.25],
        },
        # Aggressive low_disease use; may trade global F1/recall.
        "h9_hardcase": {
            "all":         [0.39, 0.34, 0.11, 0.05, 0.11],
            "low_miRNA":   [0.29, 0.33, 0.18, 0.07, 0.13],
            "low_disease": [0.10, 0.34, 0.15, 0.06, 0.35],
            "low_pair":    [0.16, 0.32, 0.16, 0.06, 0.30],
        },
        # Global precision-safe variant.
        "h9_precision": {
            "all":         [0.45, 0.33, 0.10, 0.04, 0.08],
            "low_miRNA":   [0.34, 0.34, 0.17, 0.06, 0.09],
            "low_disease": [0.16, 0.40, 0.15, 0.05, 0.24],
            "low_pair":    [0.22, 0.35, 0.15, 0.06, 0.22],
        },
    }
    temperatures = [0.92, 0.95, 0.98, 1.00]
    rank_blends = [0.0, 0.03, 0.05]
    offsets = [
        "",
        "low_disease=+0.005,low_pair=+0.005",
        "low_disease=+0.01,low_pair=+0.005",
        "low_disease=+0.015,low_pair=+0.01",
    ]
    threshold_grid = "0.46,0.47,0.48,0.49,0.50,0.51,0.52,0.53,0.54"

    rows: list[dict] = []
    total = len(presets) * len(temperatures) * len(rank_blends) * len(offsets)
    idx = 0
    for preset_name, weights in presets.items():
        weight_path = weight_dir / f"{preset_name}.json"
        _write_weights(weight_path, weights)
        for temp in temperatures:
            for rb in rank_blends:
                for offset in offsets:
                    idx += 1
                    off_tag = "off" if offset else "nooff"
                    name = f"{preset_name}_t{temp:.2f}_rb{rb:.2f}_{off_tag}".replace(".", "p")
                    candidate_out = out_dir / name
                    cmd = [
                        sys.executable, str(ROOT / "scripts" / "ensemble_variant1_predictions.py"),
                        "--data", str(args.data),
                        "--runs", *run_dirs,
                        "--segment-weights", str(weight_path),
                        "--threshold-policy", "sweep-pareto",
                        "--selection-objective", "balanced_guarded",
                        "--threshold-grid", threshold_grid,
                        "--min-f1", str(args.min_f1),
                        "--min-precision", str(args.min_precision),
                        "--min-specificity", str(args.min_specificity),
                        "--rank-blend", str(rb),
                        "--temperature", str(temp),
                        "--folds", str(args.folds),
                        "--seed", str(args.seed),
                        "--out", str(candidate_out),
                    ]
                    if offset:
                        cmd.extend(["--segment-threshold-offsets", offset])
                    proc = subprocess.run(
                        cmd, cwd=ROOT, text=True, capture_output=True,
                        env=_ENV_UTF8, encoding="utf-8", errors="replace",
                    )
                    metrics_path = candidate_out / "metrics_summary.csv"
                    if not metrics_path.exists():
                        rows.append({"name": name, "error": (proc.stderr or "")[-500:]})
                        print(f"[{idx}/{total}] {name}: ERROR")
                        continue
                    metrics = _read_mean(metrics_path)
                    pass_guard = int(
                        metrics.get("f1", 0.0) >= args.min_f1
                        and metrics.get("precision", 0.0) >= args.min_precision
                        and metrics.get("specificity", 0.0) >= args.min_specificity
                    )
                    composite = (
                        metrics.get("f1", 0.0)
                        + metrics.get("recall", 0.0)
                        + metrics.get("aupr", 0.0)
                        + 0.25 * metrics.get("low_disease_f1", 0.0)
                        + 0.20 * metrics.get("low_pair_f1", 0.0)
                        + 0.15 * metrics.get("low_miRNA_f1", 0.0)
                    )
                    rows.append({
                        "name": name,
                        "preset": preset_name,
                        "temperature": temp,
                        "rank_blend": rb,
                        "offsets": offset,
                        "pass_guard": pass_guard,
                        "composite": round(composite, 6),
                        "auc": metrics.get("auc", 0.0),
                        "aupr": metrics.get("aupr", 0.0),
                        "f1": metrics.get("f1", 0.0),
                        "precision": metrics.get("precision", 0.0),
                        "recall": metrics.get("recall", 0.0),
                        "specificity": metrics.get("specificity", 0.0),
                        "low_miRNA_f1": metrics.get("low_miRNA_f1", 0.0),
                        "low_disease_f1": metrics.get("low_disease_f1", 0.0),
                        "low_pair_f1": metrics.get("low_pair_f1", 0.0),
                        "threshold": metrics.get("ensemble_threshold", 0.0),
                        "alpha_graph": metrics.get("mean_alpha_graph", 0.0),
                        "out": str(candidate_out),
                    })
                    print(
                        f"[{idx}/{total}] {name}: {'PASS' if pass_guard else 'fail'} "
                        f"f1={metrics.get('f1',0):.4f} p={metrics.get('precision',0):.4f} "
                        f"r={metrics.get('recall',0):.4f} s={metrics.get('specificity',0):.4f} "
                        f"ld={metrics.get('low_disease_f1',0):.4f} lp={metrics.get('low_pair_f1',0):.4f}"
                    )

    lb = pd.DataFrame(rows)
    if "pass_guard" in lb.columns:
        lb = lb.sort_values(["pass_guard", "composite", "aupr", "auc"], ascending=[False, False, False, False])
    lb.to_csv(out_dir / "leaderboard.csv", index=False)
    passed = lb[lb.get("pass_guard", 0) == 1] if "pass_guard" in lb.columns else lb.iloc[:0]
    print(f"\nTotal candidates: {len(lb)}")
    print(f"Passed guardrails: {len(passed)}")
    cols = ["name", "f1", "precision", "recall", "specificity", "auc", "aupr", "low_miRNA_f1", "low_disease_f1", "low_pair_f1", "composite"]
    print("\n--- Top candidates ---")
    print(lb.head(10)[[c for c in cols if c in lb.columns]].to_string(index=False))
    print(f"\nWrote leaderboard to {out_dir / 'leaderboard.csv'}")


if __name__ == "__main__":
    main()
