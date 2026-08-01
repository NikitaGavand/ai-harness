"""Tests for evaluation framework."""

import pytest
from datetime import datetime
from ai_harness.models import RunResult, WorkflowStep, StepStatus
from ai_harness.evaluator import (
    Evaluator, LatencyMetric, TokenEfficiencyMetric, CostMetric,
    OutputLengthMetric, JsonValidityMetric, RegexMatchMetric,
)


class TestMetrics:
    def test_latency_metric_good(self):
        metric = LatencyMetric(threshold_ms=1000)
        run = RunResult(
            steps=[WorkflowStep(id="s1", name="S1", provider="p", model="m", prompt_template="",
                                duration_ms=500, status=StepStatus.SUCCESS)],
        )
        assert metric.compute(run) == 0.5

    def test_latency_metric_excellent(self):
        metric = LatencyMetric(threshold_ms=1000)
        run = RunResult(
            steps=[WorkflowStep(id="s1", name="S1", provider="p", model="m", prompt_template="",
                                duration_ms=100, status=StepStatus.SUCCESS)],
        )
        assert metric.compute(run) == 0.9

    def test_token_efficiency(self):
        metric = TokenEfficiencyMetric(target_tokens=1000)
        run = RunResult(total_tokens=500)
        assert metric.compute(run) == 1.0

        run2 = RunResult(total_tokens=2000)
        assert metric.compute(run2) == 0.5

    def test_cost_metric(self):
        metric = CostMetric(budget_usd=0.10)
        run = RunResult(total_cost_usd=0.05)
        assert metric.compute(run) == 1.0

        run2 = RunResult(total_cost_usd=0.20)
        assert metric.compute(run2) == 0.5

    def test_json_validity(self):
        metric = JsonValidityMetric()
        run = RunResult(
            steps=[WorkflowStep(id="s1", name="S1", provider="p", model="m", prompt_template="",
                                outputs={"text": '{"key": "value"}'}, status=StepStatus.SUCCESS)],
        )
        assert metric.compute(run) == 1.0

        run2 = RunResult(
            steps=[WorkflowStep(id="s1", name="S1", provider="p", model="m", prompt_template="",
                                outputs={"text": "not json"}, status=StepStatus.SUCCESS)],
        )
        assert metric.compute(run2) == 0.0

    def test_regex_match(self):
        metric = RegexMatchMetric([r"def ", r"class "])
        run = RunResult(
            steps=[WorkflowStep(id="s1", name="S1", provider="p", model="m", prompt_template="",
                                outputs={"text": "def hello(): pass"}, status=StepStatus.SUCCESS)],
        )
        assert metric.compute(run) == 0.5


class TestEvaluator:
    def test_evaluate_pass(self):
        evaluator = Evaluator()
        run = RunResult(
            steps=[WorkflowStep(id="s1", name="S1", provider="p", model="m", prompt_template="",
                                duration_ms=100, tokens_used=500, status=StepStatus.SUCCESS)],
            total_tokens=500,
            total_cost_usd=0.01,
            total_duration_ms=100,
        )
        result = evaluator.evaluate(run)
        assert "overall" in result.scores
        assert isinstance(result.passed, bool)
        assert result.notes

    def test_compare_runs(self):
        evaluator = Evaluator()
        runs = [
            RunResult(run_id="r1", total_tokens=100, total_cost_usd=0.01, total_duration_ms=100),
            RunResult(run_id="r2", total_tokens=2000, total_cost_usd=0.50, total_duration_ms=10000),
        ]
        comparison = evaluator.compare(runs)
        assert comparison["best_run"] == "r1"
        assert len(comparison["rankings"]) == 2
