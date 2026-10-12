"""Summarize runtime JSONL files into paper-ready CSV, JSON, and Markdown."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable


ORDER = {"Drift Planner": 0, "Flow Planner": 1, "Diffusion Planner": 2}


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def metric_stats(rows: list[dict], key: str) -> dict:
    values = [float(row[key]) for row in rows]
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "median": statistics.median(values),
        "p95": quantile(values, 0.95),
        "min": min(values),
        "max": max(values),
    }


def unique_value(rows: list[dict], key: str):
    values = sorted({row.get(key) for row in rows}, key=lambda value: str(value))
    return values[0] if len(values) == 1 else values


def summarize_group(rows: list[dict]) -> dict:
    return {
        "count": len(rows),
        "scenario_count": len({row["scenario_token"] for row in rows}),
        "prediction_horizon_points": unique_value(rows, "prediction_horizon_points"),
        "native_future_len": unique_value(rows, "native_future_len"),
        "solver_steps": unique_value(rows, "solver_steps"),
        "model_nfe": unique_value(rows, "model_nfe"),
        "model_ms": metric_stats(rows, "model_ms"),
        "planner_ms": metric_stats(rows, "planner_ms"),
        "pre_post_ms": metric_stats(rows, "pre_post_ms"),
        "gpu": unique_value(rows, "gpu"),
        "torch_version": unique_value(rows, "torch_version"),
        "cuda_version": unique_value(rows, "cuda_version"),
        "checkpoint": unique_value(rows, "checkpoint"),
        "scorer_checkpoint": unique_value(rows, "scorer_checkpoint"),
    }


def load_rows(paths: Iterable[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
    if not rows:
        raise ValueError("No benchmark rows found")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path, help="JSONL files or directories")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=None)
    parser.add_argument("--expected-count-per-scenario", type=int, default=None)
    args = parser.parse_args()

    paths: list[Path] = []
    for item in args.inputs:
        paths.extend(sorted(item.glob("*.jsonl")) if item.is_dir() else [item])
    rows = load_rows(paths)

    by_planner: dict[str, list[dict]] = defaultdict(list)
    by_planner_scenario: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        by_planner[row["planner"]].append(row)
        by_planner_scenario[(row["planner"], row["scenario_token"])].append(row)

    if args.expected_count is not None:
        bad = {name: len(group) for name, group in by_planner.items() if len(group) != args.expected_count}
        if bad:
            raise ValueError(f"Unexpected measurement counts: {bad}; expected {args.expected_count}")

    if args.expected_count_per_scenario is not None:
        bad = {
            f"{name}::{token}": len(group)
            for (name, token), group in by_planner_scenario.items()
            if len(group) != args.expected_count_per_scenario
        }
        if bad:
            raise ValueError(
                "Unexpected per-scenario measurement counts: "
                f"{bad}; expected {args.expected_count_per_scenario}"
            )

    token_sets = {
        name: {row["scenario_token"] for row in group}
        for name, group in by_planner.items()
    }
    if len({frozenset(tokens) for tokens in token_sets.values()}) > 1:
        raise ValueError(f"Planner scenario sets differ: {token_sets}")

    summary = {name: summarize_group(group) for name, group in by_planner.items()}
    per_scenario = {
        f"{name}::{token}": summarize_group(group)
        for (name, token), group in by_planner_scenario.items()
    }
    diffusion_model_mean = summary.get("Diffusion Planner", {}).get("model_ms", {}).get("mean")
    diffusion_planner_mean = summary.get("Diffusion Planner", {}).get("planner_ms", {}).get("mean")
    for stats in summary.values():
        stats["model_speedup_vs_diffusion"] = (
            diffusion_model_mean / stats["model_ms"]["mean"] if diffusion_model_mean else None
        )
        stats["planner_speedup_vs_diffusion"] = (
            diffusion_planner_mean / stats["planner_ms"]["mean"] if diffusion_planner_mean else None
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": {
            "timing": "wall-clock perf_counter_ns with CUDA synchronize before and after",
            "warmup_rows_excluded": True,
            "precision": "checkpoint/native PyTorch precision",
            "batch_size": 1,
        },
        "aggregate": summary,
        "per_scenario": per_scenario,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    planners = sorted(summary, key=lambda name: (ORDER.get(name, 99), name))
    columns = [
        "planner", "count", "scenario_count", "prediction_horizon_points", "solver_steps", "model_nfe",
        "model_mean_ms", "model_std_ms", "model_median_ms", "model_p95_ms",
        "planner_mean_ms", "planner_std_ms", "planner_median_ms", "planner_p95_ms",
        "model_speedup_vs_diffusion", "planner_speedup_vs_diffusion", "gpu",
    ]
    with (args.output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for name in planners:
            stats = summary[name]
            writer.writerow({
                "planner": name,
                "count": stats["count"],
                "scenario_count": stats["scenario_count"],
                "prediction_horizon_points": stats["prediction_horizon_points"],
                "solver_steps": stats["solver_steps"],
                "model_nfe": stats["model_nfe"],
                "model_mean_ms": stats["model_ms"]["mean"],
                "model_std_ms": stats["model_ms"]["std"],
                "model_median_ms": stats["model_ms"]["median"],
                "model_p95_ms": stats["model_ms"]["p95"],
                "planner_mean_ms": stats["planner_ms"]["mean"],
                "planner_std_ms": stats["planner_ms"]["std"],
                "planner_median_ms": stats["planner_ms"]["median"],
                "planner_p95_ms": stats["planner_ms"]["p95"],
                "model_speedup_vs_diffusion": stats["model_speedup_vs_diffusion"],
                "planner_speedup_vs_diffusion": stats["planner_speedup_vs_diffusion"],
                "gpu": stats["gpu"],
            })

    lines = [
        "| Planner | Horizon | Solver steps | Measured NFE | Model latency (ms) | Full planner latency (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in planners:
        stats = summary[name]
        lines.append(
            f"| {name} | {stats['prediction_horizon_points']} | {stats['solver_steps']} | "
            f"{stats['model_nfe']} | {stats['model_ms']['mean']:.3f} ± {stats['model_ms']['std']:.3f} | "
            f"{stats['planner_ms']['mean']:.3f} ± {stats['planner_ms']['std']:.3f} |"
        )
    lines.extend([
        "",
        "Values are mean ± sample standard deviation over synchronized, batch-size-1 planning ticks.",
        "Model latency includes each planner's native encoder/generator forward path; full planner latency also includes scene preprocessing, scoring/selection, and trajectory conversion.",
    ])
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
