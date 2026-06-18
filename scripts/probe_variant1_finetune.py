"""Fine-grained probe around the best-found configuration.

Best from v2: balanced_prec_rb0p00_t0p95_nooff
  weights all=[0.43,0.37,0.13,0.07], temperature=0.95, threshold~0.482

This script micro-tunes around that sweet spot to find the absolute Pareto best:
  - Weight axis: h1 in [0.41..0.47], h4 in [0.35..0.39], h5/h6 adjusted
  - Temperature axis: [0.92..0.98]
  - Rank blend axis: [0.0, 0.03, 0.05]
  - Threshold grid: fine-grained [0.47..0.54]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

_ENV_UTF8 = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-grained probe around best Variant 1 config.")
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


def _normalize(w: list[float]) -> list[float]:
    s = sum(w)
    return [x / s for x in w]


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    weight_dir = out_dir / "weights"
    run_dirs = [str(Path(run) if Path(run).is_absolute() else ROOT / run) for run in args.runs]

    # ─── Weight grid: micro-tune around best config ─────────────
    # Best was: all=[0.43,0.37,0.13,0.07]
    # h1 is the precision anchor, h4 is balanced, h5/h6 are recall-biased
    weight_presets: dict[str, dict[str, list[float]]] = {}
    
    h1_range = [0.41, 0.43, 0.45, 0.47]
    h4_range = [0.35, 0.37, 0.39]
    
    for h1 in h1_range:
        for h4 in h4_range:
            remainder = 1.0 - h1 - h4
            if remainder < 0.10:
                continue
            # Split remainder between h5 and h6 in ~2:1 ratio
            h5 = round(remainder * 0.65, 3)
            h6 = round(remainder - h5, 3)
            name = f"w_{h1:.2f}_{h4:.2f}".replace(".", "")
            weight_presets[name] = {
                "all":         _normalize([h1, h4, h5, h6]),
                "low_miRNA":   _normalize([h1 - 0.10, h4, h5 + 0.07, h6 + 0.03]),
                "low_disease": _normalize([h1 - 0.25, h4 + 0.13, h5 + 0.09, h6 + 0.03]),
                "low_pair":    _normalize([h1 - 0.20, h4 + 0.06, h5 + 0.09, h6 + 0.05]),
            }

    temperatures = [0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98]
    rank_blends = [0.0, 0.03, 0.05]
    threshold_grid = "0.47,0.48,0.49,0.50,0.51,0.52,0.53,0.54"

    rows: list[dict] = []
    total = len(weight_presets) * len(temperatures) * len(rank_blends)
    idx = 0

    for preset_name, weights in weight_presets.items():
        weight_path = weight_dir / f"{preset_name}.json"
        _write_weights(weight_path, weights)
        for temp in temperatures:
            for rb in rank_blends:
                idx += 1
                name = f"{preset_name}_t{temp:.2f}_rb{rb:.2f}".replace(".", "p")
                candidate_out = out_dir / name
                cmd = [
                    sys.executable,
                    str(ROOT / "scripts" / "ensemble_variant1_predictions.py"),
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
                proc = subprocess.run(
                    cmd, cwd=ROOT, text=True, capture_output=True,
                    env=_ENV_UTF8, encoding="utf-8", errors="replace",
                )
                metrics_path = candidate_out / "metrics_summary.csv"
                if not metrics_path.exists():
                    rows.append({"name": name, "error": (proc.stderr or "")[-300:]})
                    print(f"[{idx}/{total}] {name}: ERROR (no metrics)")
                    continue
                metrics = _read_mean(metrics_path)
                pg = int(
                    metrics.get("f1", 0) >= args.min_f1
                    and metrics.get("precision", 0) >= args.min_precision
                    and metrics.get("specificity", 0) >= args.min_specificity
                )
                # Composite: maximize recall+aupr subject to guardrails
                obj = (
                    metrics.get("recall", 0)
                    + metrics.get("aupr", 0)
                    + 0.5 * metrics.get("auc", 0)
                    + 0.3 * metrics.get("low_miRNA_f1", 0)
                    + 0.3 * metrics.get("low_disease_f1", 0)
                    + 0.3 * metrics.get("low_pair_f1", 0)
                )
                rows.append({
                    "name": name, "preset": preset_name,
                    "temperature": temp, "rank_blend": rb,
                    "pass_guard": pg, "composite": round(obj, 6),
                    "auc": metrics.get("auc", 0),
                    "aupr": metrics.get("aupr", 0),
                    "f1": metrics.get("f1", 0),
                    "precision": metrics.get("precision", 0),
                    "recall": metrics.get("recall", 0),
                    "specificity": metrics.get("specificity", 0),
                    "low_miRNA_f1": metrics.get("low_miRNA_f1", 0),
                    "low_disease_f1": metrics.get("low_disease_f1", 0),
                    "low_pair_f1": metrics.get("low_pair_f1", 0),
                    "threshold": metrics.get("ensemble_threshold", 0),
                    "alpha_graph": metrics.get("mean_alpha_graph", 0),
                    "out": str(candidate_out),
                })
                tag = "PASS" if pg else "fail"
                print(
                    f"[{idx}/{total}] {name}: {tag} "
                    f"f1={metrics.get('f1',0):.4f} p={metrics.get('precision',0):.4f} "
                    f"r={metrics.get('recall',0):.4f} s={metrics.get('specificity',0):.4f} "
                    f"auc={metrics.get('auc',0):.4f} aupr={metrics.get('aupr',0):.4f}"
                )

    lb = pd.DataFrame(rows)
    if "pass_guard" in lb.columns:
        lb = lb.sort_values(
            ["pass_guard", "composite", "aupr", "recall"],
            ascending=[False, False, False, False],
        )
    lb.to_csv(out_dir / "leaderboard.csv", index=False)

    passed = lb[lb.get("pass_guard", 0) == 1] if "pass_guard" in lb.columns else lb.iloc[:0]
    print(f"\n{'='*80}")
    print(f"Total: {len(lb)}  |  Passed: {len(passed)}")
    if not passed.empty:
        print("\n--- Top 10 passing (sorted by composite = recall+aupr+0.5*auc+hard_case) ---")
        cols = ["name", "f1", "precision", "recall", "specificity", "auc", "aupr",
                "low_miRNA_f1", "low_disease_f1", "low_pair_f1", "composite"]
        print(passed.head(10)[[c for c in cols if c in passed.columns]].to_string(index=False))
    else:
        print("\nNo candidates passed. Top 5 closest:")
        cols = ["name", "f1", "precision", "specificity", "recall", "composite"]
        print(lb.head(5)[[c for c in cols if c in lb.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
