from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

BASELINE = {
    "auc": 0.9256,
    "aupr": 0.9242,
    "f1": 0.8488,
    "accuracy": 0.8392,
    "precision": 0.8014,
    "recall": 0.9024,
    "specificity": 0.7761,
}

E4_SAFE = {
    "f1": 0.8519355155300964,
    "precision": 0.8220438764276281,
    "specificity": 0.8082872928176796,
}

METRICS = ["auc", "aupr", "f1", "accuracy", "precision", "recall", "specificity"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank Variant 1 candidates by minimized metric trade-off.")
    parser.add_argument("--candidates", nargs="+", required=True, help="Candidate output directories containing metrics_summary.csv")
    parser.add_argument("--names", nargs="*", default=None, help="Optional candidate names matching --candidates")
    parser.add_argument("--out", default=str(ROOT / "outputs" / "variant1_tradeoff_selection"))
    parser.add_argument("--min-f1", type=float, default=BASELINE["f1"])
    parser.add_argument("--min-precision", type=float, default=BASELINE["precision"])
    parser.add_argument("--min-specificity", type=float, default=BASELINE["specificity"])
    return parser.parse_args()


def _read_mean(path: Path) -> dict[str, float]:
    df = pd.read_csv(path, index_col=0)
    return {idx: float(df.loc[idx, "mean"]) for idx in df.index if "mean" in df.columns}


def _candidate_name(path: Path, idx: int, names: list[str] | None) -> str:
    if names and idx < len(names):
        return names[idx]
    return path.name


def score_candidate(metrics: dict[str, float], args: argparse.Namespace) -> dict[str, Any]:
    deltas = {m: metrics.get(m, 0.0) - BASELINE[m] for m in METRICS}
    negative = {m: d for m, d in deltas.items() if d < 0}
    positive = {m: d for m, d in deltas.items() if d > 0}

    negative_metric_count = len(negative)
    negative_delta_sum = float(sum(abs(v) for v in negative.values()))
    max_negative_delta = float(max((abs(v) for v in negative.values()), default=0.0))
    positive_delta_sum = float(sum(positive.values()))

    pass_base_guard = int(
        metrics.get("f1", 0.0) >= args.min_f1
        and metrics.get("precision", 0.0) >= args.min_precision
        and metrics.get("specificity", 0.0) >= args.min_specificity
    )
    e4_guard_score = float(
        min(metrics.get("f1", 0.0) / E4_SAFE["f1"], 1.0)
        + min(metrics.get("precision", 0.0) / E4_SAFE["precision"], 1.0)
        + min(metrics.get("specificity", 0.0) / E4_SAFE["specificity"], 1.0)
    ) / 3.0

    # Strongly prefer candidates that keep the three current strengths above Full HPMF-MDA.
    # Then minimize both the number of degraded metrics and the degradation magnitude.
    tradeoff_score = (
        10.0 * pass_base_guard
        - 2.0 * negative_metric_count
        - 25.0 * negative_delta_sum
        - 10.0 * max_negative_delta
        + 5.0 * positive_delta_sum
        + 2.0 * e4_guard_score
    )

    row: dict[str, Any] = {
        "pass_base_guard": pass_base_guard,
        "negative_metric_count": negative_metric_count,
        "negative_delta_sum": negative_delta_sum,
        "max_negative_delta": max_negative_delta,
        "positive_delta_sum": positive_delta_sum,
        "e4_guard_score": e4_guard_score,
        "tradeoff_score": float(tradeoff_score),
    }
    for metric in METRICS:
        row[metric] = metrics.get(metric, 0.0)
        row[f"delta_{metric}"] = deltas[metric]
    return row


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    names = args.names if args.names else None
    rows: list[dict[str, Any]] = []
    for idx, raw in enumerate(args.candidates):
        candidate = Path(raw) if Path(raw).is_absolute() else ROOT / raw
        summary = candidate / "metrics_summary.csv"
        if not summary.exists():
            rows.append({"name": _candidate_name(candidate, idx, names), "out": str(candidate), "error": "missing metrics_summary.csv"})
            continue
        metrics = _read_mean(summary)
        row = score_candidate(metrics, args)
        row.insert if False else None
        rows.append({"name": _candidate_name(candidate, idx, names), "out": str(candidate), **row})

    leaderboard = pd.DataFrame(rows)
    if "tradeoff_score" in leaderboard.columns:
        leaderboard = leaderboard.sort_values(
            ["pass_base_guard", "negative_metric_count", "negative_delta_sum", "max_negative_delta", "tradeoff_score"],
            ascending=[False, True, True, True, False],
        )
    leaderboard.to_csv(out_dir / "leaderboard.csv", index=False)

    best = leaderboard.head(1).to_dict("records")[0] if not leaderboard.empty else {}
    lines = ["# Variant 1 Trade-off Selection", ""]
    if best:
        lines.extend([
            f"Best candidate: **{best.get('name')}**",
            "",
            "| Metric | Value | Delta vs Full HPMF-MDA |",
            "|---|---:|---:|",
        ])
        for metric in METRICS:
            lines.append(f"| {metric} | {best.get(metric, 0.0):.6f} | {best.get('delta_' + metric, 0.0):+.6f} |")
        lines.extend([
            "",
            f"- Negative metric count: `{best.get('negative_metric_count')}`",
            f"- Negative delta sum: `{best.get('negative_delta_sum'):.6f}`",
            f"- Max negative delta: `{best.get('max_negative_delta'):.6f}`",
            f"- Trade-off score: `{best.get('tradeoff_score'):.6f}`",
            f"- Output: `{best.get('out')}`",
        ])
    (out_dir / "best_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_dir / 'leaderboard.csv'}")
    if best:
        print(pd.DataFrame([best]).to_string(index=False))


if __name__ == "__main__":
    main()
