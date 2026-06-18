from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "ensemble_variant1_predictions.py"
SELECTOR = ROOT / "scripts" / "select_variant1_best_tradeoff.py"

BASELINE = {
    "auc": 0.9256,
    "aupr": 0.9242,
    "f1": 0.8488,
    "accuracy": 0.8392,
    "precision": 0.8014,
    "recall": 0.9024,
    "specificity": 0.7761,
}
METRICS = ["auc", "aupr", "f1", "accuracy", "precision", "recall", "specificity"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe Variant 1 ensembles with a trade-off-aware objective.")
    parser.add_argument("--data", type=str, default=str(ROOT / "data" / "datasets495_hpmf.npz"))
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threshold-grid", default="0.43,0.44,0.45,0.46,0.47,0.48,0.49,0.50,0.51,0.52,0.53")
    parser.add_argument("--min-f1", type=float, default=BASELINE["f1"])
    parser.add_argument("--min-precision", type=float, default=BASELINE["precision"])
    parser.add_argument("--min-specificity", type=float, default=BASELINE["specificity"])
    parser.add_argument("--limit", type=int, default=0, help="Optional max candidates for quick smoke runs.")
    return parser.parse_args()


def _write_weights(path: Path, weights: dict[str, list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(weights, indent=2), encoding="utf-8")


def _read_mean(summary_path: Path) -> dict[str, float]:
    df = pd.read_csv(summary_path, index_col=0)
    return {idx: float(df.loc[idx, "mean"]) for idx in df.index if "mean" in df.columns}


def _score_tradeoff(metrics: dict[str, float]) -> dict[str, float | int]:
    deltas = {m: metrics.get(m, 0.0) - BASELINE[m] for m in METRICS}
    neg = [abs(v) for v in deltas.values() if v < 0]
    pos = [v for v in deltas.values() if v > 0]
    negative_metric_count = len(neg)
    negative_delta_sum = float(sum(neg))
    max_negative_delta = float(max(neg, default=0.0))
    positive_delta_sum = float(sum(pos))
    pass_base_guard = int(
        metrics.get("f1", 0.0) >= BASELINE["f1"]
        and metrics.get("precision", 0.0) >= BASELINE["precision"]
        and metrics.get("specificity", 0.0) >= BASELINE["specificity"]
    )
    score = (
        10.0 * pass_base_guard
        - 2.0 * negative_metric_count
        - 25.0 * negative_delta_sum
        - 10.0 * max_negative_delta
        + 5.0 * positive_delta_sum
    )
    return {
        "pass_base_guard": pass_base_guard,
        "negative_metric_count": negative_metric_count,
        "negative_delta_sum": negative_delta_sum,
        "max_negative_delta": max_negative_delta,
        "positive_delta_sum": positive_delta_sum,
        "tradeoff_score": float(score),
        **{f"delta_{m}": deltas[m] for m in METRICS},
    }


def _normalize(weights: list[float]) -> list[float]:
    total = sum(weights)
    return [float(w / total) for w in weights]


def _presets(num_runs: int) -> dict[str, dict[str, list[float]]]:
    if num_runs == 4:
        return {
            "e4_base": {
                "all": [0.40, 0.35, 0.15, 0.10],
                "low_miRNA": [0.30, 0.35, 0.20, 0.15],
                "low_disease": [0.15, 0.45, 0.25, 0.15],
                "low_pair": [0.20, 0.40, 0.25, 0.15],
            },
            "e4_rank_recover": {
                "all": [0.37, 0.37, 0.17, 0.09],
                "low_miRNA": [0.27, 0.38, 0.22, 0.13],
                "low_disease": [0.13, 0.48, 0.27, 0.12],
                "low_pair": [0.18, 0.43, 0.27, 0.12],
            },
            "e4_precision_hold": {
                "all": [0.43, 0.36, 0.14, 0.07],
                "low_miRNA": [0.33, 0.37, 0.21, 0.09],
                "low_disease": [0.18, 0.48, 0.25, 0.09],
                "low_pair": [0.23, 0.43, 0.25, 0.09],
            },
            "e5_like": {
                "all": [0.45, 0.45, 0.10, 0.00],
                "low_miRNA": [0.35, 0.40, 0.20, 0.05],
                "low_disease": [0.15, 0.55, 0.25, 0.05],
                "low_pair": [0.20, 0.50, 0.25, 0.05],
            },
            "recall_recover_light": {
                "all": [0.35, 0.40, 0.17, 0.08],
                "low_miRNA": [0.25, 0.43, 0.22, 0.10],
                "low_disease": [0.12, 0.52, 0.26, 0.10],
                "low_pair": [0.17, 0.48, 0.26, 0.09],
            },
            "h6_down": {
                "all": [0.42, 0.38, 0.16, 0.04],
                "low_miRNA": [0.32, 0.40, 0.23, 0.05],
                "low_disease": [0.17, 0.52, 0.27, 0.04],
                "low_pair": [0.22, 0.48, 0.26, 0.04],
            },
        }
    if num_runs == 3:
        return {
            "e6_like": {
                "all": [0.50, 0.40, 0.10],
                "low_miRNA": [0.35, 0.45, 0.20],
                "low_disease": [0.20, 0.55, 0.25],
                "low_pair": [0.25, 0.50, 0.25],
            },
            "rank_recover_3": {
                "all": [0.43, 0.42, 0.15],
                "low_miRNA": [0.30, 0.47, 0.23],
                "low_disease": [0.16, 0.57, 0.27],
                "low_pair": [0.20, 0.52, 0.28],
            },
            "precision_3": {
                "all": [0.54, 0.38, 0.08],
                "low_miRNA": [0.40, 0.43, 0.17],
                "low_disease": [0.25, 0.55, 0.20],
                "low_pair": [0.30, 0.50, 0.20],
            },
        }
    base = [1.0 / num_runs] * num_runs
    return {"uniform": {"all": base, "low_miRNA": base, "low_disease": base, "low_pair": base}}


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    weight_dir = out_dir / "weights"
    run_dirs = [str(Path(run) if Path(run).is_absolute() else ROOT / run) for run in args.runs]
    num_runs = len(run_dirs)

    rank_blends = [0.0, 0.02, 0.04, 0.06, 0.08]
    temperatures = [0.97, 1.00, 1.03]
    offsets = [
        "",
        "low_miRNA=-0.003,low_disease=-0.003,low_pair=-0.003",
        "low_miRNA=-0.005,low_disease=-0.005,low_pair=-0.005",
    ]
    policies = [
        ("sweep-pareto", "balanced_guarded"),
        ("sweep-pareto", "recall_guarded"),
        ("sweep-balanced", "balanced_guarded"),
    ]

    rows: list[dict[str, Any]] = []
    candidate_dirs: list[str] = []
    candidate_names: list[str] = []
    count = 0

    for preset_name, weights in _presets(num_runs).items():
        normalized = {key: _normalize(value) for key, value in weights.items()}
        weight_path = weight_dir / f"{preset_name}.json"
        _write_weights(weight_path, normalized)
        for rank_blend in rank_blends:
            for temperature in temperatures:
                for offset in offsets:
                    for policy, objective in policies:
                        count += 1
                        if args.limit and count > args.limit:
                            break
                        suffix = "off" if offset else "nooff"
                        name = f"{preset_name}_rb{rank_blend:.2f}_t{temperature:.2f}_{policy}_{objective}_{suffix}".replace(".", "p")
                        candidate_out = out_dir / name
                        cmd = [
                            sys.executable,
                            str(SCRIPT),
                            "--data", str(args.data),
                            "--runs", *run_dirs,
                            "--segment-weights", str(weight_path),
                            "--threshold-policy", policy,
                            "--selection-objective", objective,
                            "--threshold-grid", args.threshold_grid,
                            "--min-f1", str(args.min_f1),
                            "--min-precision", str(args.min_precision),
                            "--min-specificity", str(args.min_specificity),
                            "--rank-blend", str(rank_blend),
                            "--temperature", str(temperature),
                            "--folds", str(args.folds),
                            "--seed", str(args.seed),
                            "--out", str(candidate_out),
                        ]
                        if offset:
                            cmd.extend(["--segment-threshold-offsets", offset])
                        proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, encoding="utf-8", errors="replace")
                        if proc.returncode != 0:
                            rows.append({"name": name, "preset": preset_name, "error": proc.stderr[-1000:], "out": str(candidate_out)})
                            continue
                        metrics = _read_mean(candidate_out / "metrics_summary.csv")
                        tradeoff = _score_tradeoff(metrics)
                        row = {
                            "name": name,
                            "preset": preset_name,
                            "rank_blend": rank_blend,
                            "temperature": temperature,
                            "threshold_policy": policy,
                            "selection_objective": objective,
                            "offsets": offset,
                            "out": str(candidate_out),
                            **{metric: metrics.get(metric, 0.0) for metric in METRICS},
                            **tradeoff,
                        }
                        rows.append(row)
                        candidate_dirs.append(str(candidate_out))
                        candidate_names.append(name)
                        print(
                            f"{name}: guard={row['pass_base_guard']} neg={row['negative_metric_count']} "
                            f"neg_sum={row['negative_delta_sum']:.4f} score={row['tradeoff_score']:.4f} "
                            f"auc={row['auc']:.4f} aupr={row['aupr']:.4f} f1={row['f1']:.4f} "
                            f"p={row['precision']:.4f} r={row['recall']:.4f} s={row['specificity']:.4f}"
                        )
                    if args.limit and count > args.limit:
                        break
                if args.limit and count > args.limit:
                    break
            if args.limit and count > args.limit:
                break

    leaderboard = pd.DataFrame(rows)
    if "tradeoff_score" in leaderboard.columns:
        leaderboard = leaderboard.sort_values(
            ["pass_base_guard", "negative_metric_count", "negative_delta_sum", "max_negative_delta", "tradeoff_score"],
            ascending=[False, True, True, True, False],
        )
    leaderboard.to_csv(out_dir / "leaderboard.csv", index=False)

    if candidate_dirs:
        cmd = [
            sys.executable,
            str(SELECTOR),
            "--candidates",
            *candidate_dirs,
            "--names",
            *candidate_names,
            "--out",
            str(out_dir / "tradeoff_selection"),
            "--min-f1",
            str(args.min_f1),
            "--min-precision",
            str(args.min_precision),
            "--min-specificity",
            str(args.min_specificity),
        ]
        subprocess.run(cmd, cwd=ROOT, check=False)

    print(f"Wrote leaderboard to {out_dir / 'leaderboard.csv'}")
    if not leaderboard.empty:
        print("Best candidate:")
        print(leaderboard.head(1).to_string(index=False))


if __name__ == "__main__":
    main()
