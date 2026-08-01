"""
Workflow definition, loading, and execution.
"""

import yaml
import json
import re
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime
import logging

from .models import Workflow, WorkflowStep, StepStatus, RunResult
from .providers.base import ProviderRegistry

logger = logging.getLogger("ai_harness.workflow")


class WorkflowLoader:
    """Load workflows from YAML/JSON definitions."""

    @staticmethod
    def from_yaml(path: str) -> Workflow:
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return WorkflowLoader._from_dict(data)

    @staticmethod
    def from_json(path: str) -> Workflow:
        with open(path, "r") as f:
            data = json.load(f)
        return WorkflowLoader._from_dict(data)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> Workflow:
        return WorkflowLoader._from_dict(data)

    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> Workflow:
        steps = []
        for step_data in data.get("steps", []):
            step = WorkflowStep(
                id=step_data.get("id", f"step_{len(steps)}"),
                name=step_data.get("name", ""),
                provider=step_data.get("provider", "openai"),
                model=step_data.get("model", "gpt-4o-mini"),
                prompt_template=step_data.get("prompt", ""),
                temperature=step_data.get("temperature", 0.7),
                max_tokens=step_data.get("max_tokens"),
                system_prompt=step_data.get("system"),
                inputs=step_data.get("inputs", {}),
                metadata=step_data.get("metadata", {}),
            )
            steps.append(step)

        return Workflow(
            name=data.get("name", "Untitled"),
            description=data.get("description", ""),
            version=data.get("version", "1.0"),
            steps=steps,
            variables=data.get("variables", {}),
            tags=data.get("tags", []),
        )


class WorkflowRunner:
    """Execute workflows step by step with variable interpolation."""

    def __init__(self, provider_registry: ProviderRegistry = None):
        self.registry = provider_registry or ProviderRegistry
        self._providers: Dict[str, Any] = {}
        self._context: Dict[str, Any] = {}

    def run(
        self,
        workflow: Workflow,
        inputs: Optional[Dict[str, Any]] = None,
        dry_run: bool = False,
    ) -> RunResult:
        """Execute a workflow and return the result."""
        result = RunResult(
            workflow_id=workflow.id,
            workflow_name=workflow.name,
            status="running",
        )

        # Initialize context with workflow variables and inputs
        self._context = {**workflow.variables, **(inputs or {})}

        logger.info(f"Starting workflow: {workflow.name} (run: {result.run_id})")

        for step in workflow.steps:
            if dry_run:
                step.status = StepStatus.SKIPPED
                step.outputs = {"dry_run": True, "rendered_prompt": self._render_prompt(step)}
                result.steps.append(step)
                continue

            try:
                self._execute_step(step)
                result.steps.append(step)
                result.total_tokens += step.tokens_used
                result.total_cost_usd += step.cost_usd
                result.total_duration_ms += step.duration_ms or 0

                # Store step output in context for downstream steps
                self._context[f"step.{step.id}.output"] = step.outputs.get("text", "")
                self._context[f"step.{step.id}"] = step.outputs

            except Exception as e:
                step.status = StepStatus.FAILED
                step.error = str(e)
                result.steps.append(step)
                result.status = "failed"
                result.error = f"Step '{step.name}' failed: {e}"
                logger.error(result.error)
                return result

        result.status = "success"
        result.completed_at = datetime.utcnow()
        result.outputs = self._context

        logger.info(
            f"Workflow completed: {workflow.name} | "
            f"Tokens: {result.total_tokens} | "
            f"Cost: ${result.total_cost_usd:.4f} | "
            f"Duration: {result.total_duration_ms:.0f}ms"
        )

        return result

    def _execute_step(self, step: WorkflowStep):
        """Execute a single workflow step."""
        step.status = StepStatus.RUNNING
        step.started_at = datetime.utcnow()

        # Render prompt with context
        rendered_prompt = self._render_prompt(step)
        rendered_system = self._render_template(step.system_prompt) if step.system_prompt else None

        # Get provider
        provider = self._get_provider(step.provider)

        # Execute
        response = provider.complete(
            prompt=rendered_prompt,
            system_prompt=rendered_system,
            temperature=step.temperature,
            max_tokens=step.max_tokens,
            model=step.model,
        )

        step.completed_at = datetime.utcnow()
        step.duration_ms = response["latency_ms"]
        step.tokens_used = response["tokens_used"]
        step.cost_usd = provider.estimate_cost(
            response["prompt_tokens"],
            response["completion_tokens"]
        )
        step.outputs = {
            "text": response["text"],
            "model": response["model"],
            "finish_reason": response["finish_reason"],
            "latency_ms": response["latency_ms"],
        }
        step.status = StepStatus.SUCCESS

        logger.debug(f"Step '{step.name}' completed: {step.tokens_used} tokens in {step.duration_ms:.0f}ms")

    def _render_prompt(self, step: WorkflowStep) -> str:
        """Render prompt template with inputs and context."""
        prompt = step.prompt_template
        # Inject step inputs
        for key, value in step.inputs.items():
            prompt = prompt.replace(f"{{{{ inputs.{key} }}}}", str(value))
        # Inject context variables
        prompt = self._render_template(prompt)
        return prompt

    def _render_template(self, template: str) -> str:
        """Replace {{ variable }} placeholders with context values."""
        if not template:
            return ""
        pattern = r"\{\{\s*([\w.]+)\s*\}\}"

        def replace(match):
            key = match.group(1)
            if key in self._context:
                return str(self._context[key])
            # Try nested access: step.step_id.output
            parts = key.split(".")
            val = self._context
            for part in parts:
                if isinstance(val, dict) and part in val:
                    val = val[part]
                else:
                    return match.group(0)  # keep original if not found
            return str(val)

        return re.sub(pattern, replace, template)

    def _get_provider(self, name: str):
        """Get or create a provider instance."""
        if name not in self._providers:
            # For demo, create a default config if not registered
            from .models import ProviderConfig, ProviderType
            config = ProviderConfig(
                name=name,
                type=ProviderType.OPENAI,
                default_model="gpt-4o-mini",
            )
            self._providers[name] = self.registry.create(config)
        return self._providers[name]


class HarnessEngine:
    """Main engine for managing workflows, runs, and evaluation."""

    def __init__(self, storage=None):
        self.storage = storage
        self.runner = WorkflowRunner()

    def load_workflow(self, path: str) -> Workflow:
        """Load a workflow from file."""
        ext = Path(path).suffix.lower()
        if ext in (".yaml", ".yml"):
            return WorkflowLoader.from_yaml(path)
        elif ext == ".json":
            return WorkflowLoader.from_json(path)
        else:
            raise ValueError(f"Unsupported workflow format: {ext}")

    def run(
        self,
        workflow: Workflow,
        inputs: Optional[Dict[str, Any]] = None,
        dry_run: bool = False,
    ) -> RunResult:
        """Run a workflow."""
        result = self.runner.run(workflow, inputs, dry_run)
        if self.storage and not dry_run:
            self.storage.save_run(result)
        return result

    def evaluate(
        self,
        run_result: RunResult,
        criteria: Optional[Dict[str, Any]] = None,
    ) -> "EvaluationResult":
        """Evaluate a workflow run."""
        from .evaluator import Evaluator
        evaluator = Evaluator()
        return evaluator.evaluate(run_result, criteria)
