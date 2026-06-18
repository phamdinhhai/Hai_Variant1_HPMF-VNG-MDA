"""Precision-optimized probe for Variant 1 guarded ensembles.

This probe is designed specifically to address the current weaknesses:
  - Precision < 0.8220 (need +0.0055)
  - Specificity < 0.8083 (need +0.0087)
  - F1 < 0.8519 (need +0.0002)

Strategy:
  1. Precision-first weight presets (higher h1 weight)
  2. Positive segment offsets for low_disease/low_pair (reduce FP in sparse regions)
  3. Expanded threshold grid (include 0.52, 0.54, 0.56)
  4. Temperature scanning (0.85, 0.90, 0.95, 1.00)
  5. Modest rank_blend (0.0, 0.05)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

# Ensure subprocess child processes use UTF-8 encoding for stdout/stderr
_ENV_UTF8 = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precision-optimized probe for Variant 1 ensemble guardrails."
    )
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

    # ─── Precision-first weight presets ──────────────────────────
    # Key insight: increase h1 weight (precision-grounded model),
    # decrease h6 weight (recall-aggressive model)
    if num_runs == 4:
        presets = {
            # Strong precision emphasis
            "prec_v2a": {
                "all":         [0.48, 0.37, 0.10, 0.05],
                "low_miRNA":   [0.38, 0.40, 0.17, 0.05],
                "low_disease": [0.22, 0.55, 0.18, 0.05],
                "low_pair":    [0.28, 0.50, 0.17, 0.05],
            },
            # Moderate precision push with balanced hard-case
            "prec_v2b": {
                "all":         [0.45, 0.38, 0.12, 0.05],
                "low_miRNA":   [0.35, 0.38, 0.20, 0.07],
                "low_disease": [0.20, 0.52, 0.22, 0.06],
                "low_pair":    [0.25, 0.45, 0.23, 0.07],
            },
            # Precision-specificity maximizer
            "prec_spec": {
                "all":         [0.52, 0.35, 0.08, 0.05],
                "low_miRNA":   [0.42, 0.37, 0.15, 0.06],
                "low_disease": [0.28, 0.50, 0.17, 0.05],
                "low_pair":    [0.32, 0.45, 0.18, 0.05],
            },
            # Balanced but precision-safe
            "balanced_prec": {
                "all":         [0.43, 0.37, 0.13, 0.07],
                "low_miRNA":   [0.33, 0.37, 0.20, 0.10],
                "low_disease": [0.18, 0.50, 0.22, 0.10],
                "low_pair":    [0.23, 0.43, 0.22, 0.12],
            },
        }
    else:
        base = [1.0 / num_runs] * num_runs
        presets = {"uniform": {"all": base, "low_miRNA": base, "low_disease": base, "low_pair": base}}

    # ─── Exploration axes ────────────────────────────────────────
    rank_blends = [0.0, 0.05]
    temperatures = [0.90, 0.95, 1.00]

    # Positive offsets for low_disease/low_pair to reduce false positives
    offsets = [
        "",
        "low_disease=+0.01,low_pair=+0.005",
        "low_disease=+0.015,low_pair=+0.01",
        "low_disease=+0.02,low_pair=+0.01,low_miRNA=+0.005",
    ]

    # Extended threshold grid with higher values for precision
    threshold_grid = "0.45,0.47,0.48,0.49,0.50,0.51,0.52,0.53,0.54,0.56"

    rows: list[dict[str, float | str | int]] = []

    total_combos = len(presets) * len(rank_blends) * len(temperatures) * len(offsets)
    combo_idx = 0

    for preset_name, weights in presets.items():
        weight_path = weight_dir / f"{preset_name}.json"
        _write_weights(weight_path, weights)
        for rank_blend in rank_blends:
            for temperature in temperatures:
                for offset in offsets:
                    combo_idx += 1
                    name = (
                        f"{preset_name}_rb{rank_blend:.2f}_t{temperature:.2f}_"
                        f"{'off' if offset else 'nooff'}"
                    ).replace(".", "p")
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
                        "--rank-blend", str(rank_blend),
                        "--temperature", str(temperature),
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
                    # If subprocess errored but metrics file was written (unicode print bug),
                    # continue to read metrics rather than skipping.
                    if proc.returncode != 0 and not metrics_path.exists():
                        rows.append({"name": name, "error": proc.stderr[-500:]})
                        print(f"[{combo_idx}/{total_combos}] {name}: ERROR (no metrics)")
                        continue
                    if proc.returncode != 0 and metrics_path.exists():
                        # Subprocess had a print error but data was written -- continue normally
                        pass
                    metrics = _read_mean(candidate_out / "metrics_summary.csv")
                    pass_guard = int(
                        metrics.get("f1", 0.0) >= args.min_f1
                        and metrics.get("precision", 0.0) >= args.min_precision
                        and metrics.get("specificity", 0.0) >= args.min_specificity
                    )
                    # Compute composite score: penalize unmet guardrails
                    f1_margin = max(0, metrics.get("f1", 0) - args.min_f1)
                    prec_margin = max(0, metrics.get("precision", 0) - args.min_precision)
                    spec_margin = max(0, metrics.get("specificity", 0) - args.min_specificity)
                    guardrail_score = f1_margin + prec_margin + spec_margin

                    rows.append({
                        "name": name,
                        "preset": preset_name,
                        "rank_blend": rank_blend,
                        "temperature": temperature,
                        "offsets": offset,
                        "pass_guard": pass_guard,
                        "guardrail_score": round(guardrail_score, 6),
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
                    status = "PASS ✓" if pass_guard else "FAIL ✗"
                    print(
                        f"[{combo_idx}/{total_combos}] {name}: {status} "
                        f"auc={metrics.get('auc',0):.4f} aupr={metrics.get('aupr',0):.4f} "
                        f"f1={metrics.get('f1',0):.4f} p={metrics.get('precision',0):.4f} "
                        f"r={metrics.get('recall',0):.4f} s={metrics.get('specificity',0):.4f}"
                    )

    leaderboard = pd.DataFrame(rows)
    if "pass_guard" in leaderboard.columns:
        leaderboard = leaderboard.sort_values(
            ["pass_guard", "guardrail_score", "aupr", "auc", "recall", "f1"],
            ascending=[False, False, False, False, False, False],
        )
    leaderboard.to_csv(out_dir / "leaderboard.csv", index=False)
    print(f"\nWrote leaderboard to {out_dir / 'leaderboard.csv'}")

    # Print summary
    if not leaderboard.empty:
        passed = leaderboard[leaderboard.get("pass_guard", 0) == 1]
        print(f"\n{'='*80}")
        print(f"Total candidates: {len(leaderboard)}")
        print(f"Passed guardrails: {len(passed)}")
        if not passed.empty:
            print(f"\n--- Top 5 passing candidates ---")
            cols = ["name", "auc", "aupr", "f1", "precision", "recall", "specificity",
                    "low_miRNA_f1", "low_disease_f1", "low_pair_f1"]
            print(passed.head(5)[[c for c in cols if c in passed.columns]].to_string(index=False))
        else:
            print("\n⚠️ No candidate passed all guardrails.")
            print("--- Top 5 closest candidates ---")
            cols = ["name", "f1", "precision", "specificity", "recall", "auc", "aupr"]
            print(leaderboard.head(5)[[c for c in cols if c in leaderboard.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
