from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe guarded Variant 1 ensemble settings.")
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
    num_runs = len(run_dirs)

    if num_runs == 4:
        presets = {
            "e4_base": {
                "all": [0.40, 0.35, 0.15, 0.10],
                "low_miRNA": [0.30, 0.35, 0.20, 0.15],
                "low_disease": [0.15, 0.45, 0.25, 0.15],
                "low_pair": [0.20, 0.40, 0.25, 0.15],
            },
            "precision_safe": {
                "all": [0.48, 0.37, 0.10, 0.05],
                "low_miRNA": [0.38, 0.40, 0.17, 0.05],
                "low_disease": [0.22, 0.55, 0.18, 0.05],
                "low_pair": [0.28, 0.50, 0.17, 0.05],
            },
            "rank_safe": {
                "all": [0.42, 0.38, 0.15, 0.05],
                "low_miRNA": [0.32, 0.42, 0.20, 0.06],
                "low_disease": [0.18, 0.52, 0.25, 0.05],
                "low_pair": [0.23, 0.48, 0.24, 0.05],
            },
            "recall_safe": {
                "all": [0.35, 0.40, 0.17, 0.08],
                "low_miRNA": [0.25, 0.45, 0.22, 0.08],
                "low_disease": [0.12, 0.58, 0.24, 0.06],
                "low_pair": [0.18, 0.53, 0.23, 0.06],
            },
        }
    else:
        base = [1.0 / num_runs] * num_runs
        presets = {"uniform": {"all": base, "low_miRNA": base, "low_disease": base, "low_pair": base}}

    rank_blends = [0.0, 0.05, 0.10, 0.20]
    temperatures = [0.95, 1.00, 1.05]
    offsets = ["", "low_miRNA=-0.005,low_disease=-0.005,low_pair=-0.005", "low_miRNA=-0.01,low_disease=-0.01,low_pair=-0.01"]
    threshold_grid = "0.43,0.45,0.47,0.48,0.49,0.50,0.51,0.53"
    rows: list[dict[str, float | str | int]] = []

    for preset_name, weights in presets.items():
        weight_path = weight_dir / f"{preset_name}.json"
        _write_weights(weight_path, weights)
        for rank_blend in rank_blends:
            for temperature in temperatures:
                for offset in offsets:
                    name = f"{preset_name}_rb{rank_blend:.2f}_t{temperature:.2f}_{'off' if offset else 'nooff'}".replace(".", "p")
                    candidate_out = out_dir / name
                    cmd = [
                        sys.executable,
                        str(ROOT / "scripts" / "ensemble_variant1_predictions.py"),
                        "--data", str(args.data),
                        "--runs", *run_dirs,
                        "--segment-weights", str(weight_path),
                        "--threshold-policy", "sweep-pareto",
                        "--selection-objective", "recall_guarded",
                        "--threshold-grid", threshold_grid,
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
                    proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
                    if proc.returncode != 0:
                        rows.append({"name": name, "error": proc.stderr[-500:]})
                        continue
                    metrics = _read_mean(candidate_out / "metrics_summary.csv")
                    pass_guard = int(
                        metrics.get("f1", 0.0) >= args.min_f1
                        and metrics.get("precision", 0.0) >= args.min_precision
                        and metrics.get("specificity", 0.0) >= args.min_specificity
                    )
                    rows.append({
                        "name": name,
                        "preset": preset_name,
                        "rank_blend": rank_blend,
                        "temperature": temperature,
                        "offsets": offset,
                        "pass_guard": pass_guard,
                        "auc": metrics.get("auc", 0.0),
                        "aupr": metrics.get("aupr", 0.0),
                        "f1": metrics.get("f1", 0.0),
                        "precision": metrics.get("precision", 0.0),
                        "recall": metrics.get("recall", 0.0),
                        "specificity": metrics.get("specificity", 0.0),
                        "low_miRNA_f1": metrics.get("low_miRNA_f1", 0.0),
                        "low_disease_f1": metrics.get("low_disease_f1", 0.0),
                        "low_pair_f1": metrics.get("low_pair_f1", 0.0),
                        "out": str(candidate_out),
                    })
                    print(f"{name}: pass={pass_guard} auc={metrics.get('auc', 0):.4f} aupr={metrics.get('aupr', 0):.4f} f1={metrics.get('f1', 0):.4f} p={metrics.get('precision', 0):.4f} r={metrics.get('recall', 0):.4f} s={metrics.get('specificity', 0):.4f}")

    leaderboard = pd.DataFrame(rows)
    if "pass_guard" in leaderboard.columns:
        leaderboard = leaderboard.sort_values(["pass_guard", "aupr", "auc", "recall", "f1"], ascending=[False, False, False, False, False])
    leaderboard.to_csv(out_dir / "leaderboard.csv", index=False)
    print(f"Wrote leaderboard to {out_dir / 'leaderboard.csv'}")
    if not leaderboard.empty:
        print("Best candidate:")
        print(leaderboard.head(1).to_string(index=False))


if __name__ == "__main__":
    main()
