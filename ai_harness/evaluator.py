"""
Evaluation framework for workflow runs.
"""

import re
import json
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
import logging

from .models import RunResult, EvaluationResult

logger = logging.getLogger("ai_harness.evaluator")


class Metric:
    """Base class for evaluation metrics."""

    def __init__(self, name: str, weight: float = 1.0):
        self.name = name
        self.weight = weight

    def compute(self, run_result: RunResult, **kwargs) -> float:
        """Compute metric score (0.0 to 1.0)."""
        raise NotImplementedError


class LatencyMetric(Metric):
    """Evaluate step latency against thresholds."""

    def __init__(self, threshold_ms: float = 5000, weight: float = 1.0):
        super().__init__("latency", weight)
        self.threshold_ms = threshold_ms

    def compute(self, run_result: RunResult, **kwargs) -> float:
        if not run_result.steps:
            return 0.0
        max_latency = max((s.duration_ms or 0) for s in run_result.steps)
        score = 1.0 - min(max_latency / self.threshold_ms, 1.0)
        return max(score, 0.0)


class TokenEfficiencyMetric(Metric):
    """Evaluate token usage efficiency."""

    def __init__(self, target_tokens: int = 2000, weight: float = 1.0):
        super().__init__("token_efficiency", weight)
        self.target_tokens = target_tokens

    def compute(self, run_result: RunResult, **kwargs) -> float:
        if run_result.total_tokens == 0:
            return 0.0
        ratio = self.target_tokens / max(run_result.total_tokens, 1)
        return min(ratio, 1.0)


class CostMetric(Metric):
    """Evaluate cost against budget."""

    def __init__(self, budget_usd: float = 0.10, weight: float = 1.0):
        super().__init__("cost", weight)
        self.budget_usd = budget_usd

    def compute(self, run_result: RunResult, **kwargs) -> float:
        if run_result.total_cost_usd == 0:
            return 1.0
        ratio = self.budget_usd / max(run_result.total_cost_usd, 0.001)
        return min(ratio, 1.0)


class OutputLengthMetric(Metric):
    """Evaluate output length against expectations."""

    def __init__(self, min_chars: int = 100, max_chars: int = 5000, weight: float = 1.0):
        super().__init__("output_length", weight)
        self.min_chars = min_chars
        self.max_chars = max_chars

    def compute(self, run_result: RunResult, **kwargs) -> float:
        texts = []
        for step in run_result.steps:
            text = step.outputs.get("text", "")
            if text:
                texts.append(text)

        if not texts:
            return 0.0

        total_len = sum(len(t) for t in texts)
        if total_len < self.min_chars:
            return total_len / self.min_chars
        elif total_len > self.max_chars:
            return max(1.0 - (total_len - self.max_chars) / self.max_chars, 0.0)
        return 1.0


class JsonValidityMetric(Metric):
    """Check if output is valid JSON."""

    def __init__(self, weight: float = 1.0):
        super().__init__("json_validity", weight)

    def compute(self, run_result: RunResult, **kwargs) -> float:
        texts = [s.outputs.get("text", "") for s in run_result.steps if s.outputs.get("text")]
        if not texts:
            return 0.0

        valid = 0
        for text in texts:
            try:
                json.loads(text)
                valid += 1
            except:
                pass
        return valid / len(texts)


class RegexMatchMetric(Metric):
    """Check if output matches expected regex patterns."""

    def __init__(self, patterns: List[str], weight: float = 1.0):
        super().__init__("regex_match", weight)
        self.patterns = [re.compile(p) for p in patterns]

    def compute(self, run_result: RunResult, **kwargs) -> float:
        texts = [s.outputs.get("text", "") for s in run_result.steps if s.outputs.get("text")]
        if not texts or not self.patterns:
            return 0.0

        matches = 0
        total = len(texts) * len(self.patterns)
        for text in texts:
            for pattern in self.patterns:
                if pattern.search(text):
                    matches += 1
        return matches / total


class Evaluator:
    """Orchestrates evaluation of workflow runs."""

    DEFAULT_METRICS = [
        LatencyMetric(threshold_ms=5000, weight=1.0),
        TokenEfficiencyMetric(target_tokens=2000, weight=0.8),
        CostMetric(budget_usd=0.10, weight=1.0),
        OutputLengthMetric(min_chars=100, max_chars=5000, weight=0.5),
    ]

    def __init__(self, metrics: Optional[List[Metric]] = None):
        self.metrics = metrics or self.DEFAULT_METRICS

    def evaluate(
        self,
        run_result: RunResult,
        criteria: Optional[Dict[str, Any]] = None,
    ) -> EvaluationResult:
        """Evaluate a run result and return scores."""
        scores = {}
        total_weight = 0.0
        weighted_sum = 0.0

        for metric in self.metrics:
            try:
                score = metric.compute(run_result, **(criteria or {}))
                scores[metric.name] = round(score, 4)
                weighted_sum += score * metric.weight
                total_weight += metric.weight
            except Exception as e:
                logger.warning(f"Metric '{metric.name}' failed: {e}")
                scores[metric.name] = 0.0

        overall = weighted_sum / total_weight if total_weight > 0 else 0.0

        # Check pass criteria
        passed = overall >= (criteria or {}).get("min_score", 0.6)

        result = EvaluationResult(
            run_id=run_result.run_id,
            workflow_id=run_result.workflow_id,
            metrics=scores,
            scores={"overall": round(overall, 4), **scores},
            passed=passed,
            notes=self._generate_notes(scores, overall),
        )

        logger.info(f"Evaluation: overall={overall:.2f}, passed={passed}")
        return result

    def compare(self, results: List[RunResult]) -> Dict[str, Any]:
        """Compare multiple run results."""
        evaluations = [self.evaluate(r) for r in results]

        comparison = {
            "runs": [e.run_id for e in evaluations],
            "overall_scores": {e.run_id: e.scores.get("overall", 0) for e in evaluations},
            "best_run": None,
            "rankings": [],
        }

        # Rank by overall score
        ranked = sorted(evaluations, key=lambda e: e.scores.get("overall", 0), reverse=True)
        comparison["rankings"] = [
            {"run_id": e.run_id, "score": e.scores.get("overall", 0), "passed": e.passed}
            for e in ranked
        ]
        if ranked:
            comparison["best_run"] = ranked[0].run_id

        return comparison

    def _generate_notes(self, scores: Dict[str, float], overall: float) -> str:
        notes = []
        if overall >= 0.9:
            notes.append("Excellent performance across all metrics.")
        elif overall >= 0.7:
            notes.append("Good performance with minor areas for improvement.")
        elif overall >= 0.5:
            notes.append("Acceptable performance. Review flagged metrics.")
        else:
            notes.append("Poor performance. Significant optimization needed.")

        low_metrics = [name for name, score in scores.items() if score < 0.5]
        if low_metrics:
            notes.append(f"Low scores: {', '.join(low_metrics)}.")

        return " ".join(notes)
