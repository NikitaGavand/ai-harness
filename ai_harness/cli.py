#!/usr/bin/env python3
"""
AI Harness CLI — Command-line interface for workflow orchestration and evaluation.
"""

import argparse
import json
import sys
import logging
from pathlib import Path
from typing import Optional

from ai_harness import HarnessEngine
from ai_harness.models import ProviderConfig, ProviderType
from ai_harness.storage import JsonFileStorage, SQLiteStorage
from ai_harness.evaluator import Evaluator, LatencyMetric, TokenEfficiencyMetric, CostMetric

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("ai_harness.cli")


def cmd_run(args):
    """Run a workflow."""
    storage = _get_storage(args.storage)
    engine = HarnessEngine(storage=storage)

    workflow = engine.load_workflow(args.workflow)

    inputs = {}
    if args.input:
        for item in args.input:
            key, value = item.split("=", 1)
            inputs[key] = value
    if args.input_file:
        with open(args.input_file, "r") as f:
            inputs.update(json.load(f))

    result = engine.run(workflow, inputs=inputs, dry_run=args.dry_run)

    print(f"\n{'='*60}")
    print(f"Run ID:    {result.run_id}")
    print(f"Workflow:  {result.workflow_name}")
    print(f"Status:    {result.status}")
    print(f"Tokens:    {result.total_tokens}")
    print(f"Cost:      ${result.total_cost_usd:.4f}")
    print(f"Duration:  {result.total_duration_ms:.0f}ms")
    print(f"{'='*60}")

    if args.output:
        with open(args.output, "w") as f:
            json.dump({
                "run_id": result.run_id,
                "status": result.status,
                "outputs": result.outputs,
                "total_tokens": result.total_tokens,
                "total_cost_usd": result.total_cost_usd,
                "total_duration_ms": result.total_duration_ms,
            }, f, indent=2, default=str)
        print(f"\nResult saved to: {args.output}")

    if result.status != "success":
        sys.exit(1)


def cmd_evaluate(args):
    """Evaluate a previous run."""
    storage = _get_storage(args.storage)
    run = storage.get_run(args.run_id)

    if not run:
        print(f"Error: Run '{args.run_id}' not found.", file=sys.stderr)
        sys.exit(1)

    metrics = []
    if args.latency_threshold:
        metrics.append(LatencyMetric(threshold_ms=args.latency_threshold))
    if args.token_target:
        metrics.append(TokenEfficiencyMetric(target_tokens=args.token_target))
    if args.budget:
        metrics.append(CostMetric(budget_usd=args.budget))

    evaluator = Evaluator(metrics=metrics or None)
    evaluation = evaluator.evaluate(run)

    print(f"\n{'='*60}")
    print(f"Evaluation for run: {args.run_id}")
    print(f"Overall Score: {evaluation.scores.get('overall', 0):.2f}")
    print(f"Passed: {'✅' if evaluation.passed else '❌'}")
    print(f"{'='*60}")
    print("Metrics:")
    for name, score in evaluation.metrics.items():
        bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
        print(f"  {name:20s} [{bar}] {score:.2f}")
    print(f"\nNotes: {evaluation.notes}")

    storage.save_evaluation(evaluation)


def cmd_list(args):
    """List recent runs."""
    storage = _get_storage(args.storage)
    runs = storage.list_runs(limit=args.limit)

    print(f"\n{'Run ID':<14} {'Workflow':<25} {'Status':<10} {'Tokens':<8} {'Cost':<10} {'Duration':<10}")
    print("-" * 85)
    for run in runs:
        print(f"{run.run_id:<14} {run.workflow_name:<25} {run.status:<10} "
              f"{run.total_tokens:<8} ${run.total_cost_usd:<9.4f} {run.total_duration_ms:<9.0f}ms")


def cmd_compare(args):
    """Compare multiple runs."""
    storage = _get_storage(args.storage)
    runs = [storage.get_run(rid) for rid in args.run_ids]
    runs = [r for r in runs if r]

    if len(runs) < 2:
        print("Error: Need at least 2 valid runs to compare.", file=sys.stderr)
        sys.exit(1)

    evaluator = Evaluator()
    comparison = evaluator.compare(runs)

    print(f"\n{'='*60}")
    print("Run Comparison")
    print(f"{'='*60}")
    print(f"\nRankings:")
    for i, rank in enumerate(comparison["rankings"], 1):
        status = "✅" if rank["passed"] else "❌"
        print(f"  {i}. {rank['run_id']} — Score: {rank['score']:.2f} {status}")
    print(f"\nBest Run: {comparison['best_run']}")


def _get_storage(storage_type: str):
    if storage_type == "sqlite":
        return SQLiteStorage()
    return JsonFileStorage()


def main():
    parser = argparse.ArgumentParser(
        prog="ai-harness",
        description="Orchestrate and evaluate AI-assisted development workflows",
    )
    parser.add_argument("--storage", choices=["json", "sqlite"], default="json",
                        help="Storage backend (default: json)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # run
    run_parser = subparsers.add_parser("run", help="Run a workflow")
    run_parser.add_argument("workflow", help="Path to workflow YAML/JSON file")
    run_parser.add_argument("--input", "-i", action="append", help="Input variable (key=value)")
    run_parser.add_argument("--input-file", "-f", help="JSON file with input variables")
    run_parser.add_argument("--output", "-o", help="Output file for results")
    run_parser.add_argument("--dry-run", action="store_true", help="Render prompts without calling AI")
    run_parser.set_defaults(func=cmd_run)

    # evaluate
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a run")
    eval_parser.add_argument("run_id", help="Run ID to evaluate")
    eval_parser.add_argument("--latency-threshold", type=float, default=5000, help="Latency threshold in ms")
    eval_parser.add_argument("--token-target", type=int, default=2000, help="Target token count")
    eval_parser.add_argument("--budget", type=float, default=0.10, help="Cost budget in USD")
    eval_parser.set_defaults(func=cmd_evaluate)

    # list
    list_parser = subparsers.add_parser("list", help="List recent runs")
    list_parser.add_argument("--limit", "-n", type=int, default=20, help="Number of runs to show")
    list_parser.set_defaults(func=cmd_list)

    # compare
    compare_parser = subparsers.add_parser("compare", help="Compare multiple runs")
    compare_parser.add_argument("run_ids", nargs="+", help="Run IDs to compare")
    compare_parser.set_defaults(func=cmd_compare)

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger("ai_harness").setLevel(logging.DEBUG)

    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
