"""Tests for workflow engine."""

import pytest
from ai_harness.models import Workflow, WorkflowStep, StepStatus
from ai_harness.workflow import WorkflowLoader, WorkflowRunner


class TestWorkflowLoader:
    def test_from_dict_basic(self):
        data = {
            "name": "Test Workflow",
            "description": "A test",
            "steps": [
                {
                    "id": "step1",
                    "name": "First Step",
                    "provider": "openai",
                    "model": "gpt-4o-mini",
                    "prompt": "Hello {{ inputs.name }}",
                    "inputs": {"name": "{{ inputs.name }}"},
                }
            ],
        }
        wf = WorkflowLoader.from_dict(data)
        assert wf.name == "Test Workflow"
        assert len(wf.steps) == 1
        assert wf.steps[0].id == "step1"

    def test_from_yaml_file(self, tmp_path):
        yaml_content = """
name: "YAML Test"
steps:
  - id: s1
    name: "Step One"
    provider: openai
    model: gpt-4o-mini
    prompt: "Test prompt"
"""
        path = tmp_path / "test.yaml"
        path.write_text(yaml_content)
        wf = WorkflowLoader.from_yaml(str(path))
        assert wf.name == "YAML Test"
        assert wf.steps[0].name == "Step One"


class TestWorkflowRunner:
    def test_render_template(self):
        runner = WorkflowRunner()
        runner._context = {"name": "World", "step.prev.output": "Previous result"}

        step = WorkflowStep(
            id="test",
            name="Test",
            provider="openai",
            model="gpt-4o-mini",
            prompt_template="Hello {{ inputs.name }}, previous: {{ step.prev.output }}",
            inputs={"name": "{{ inputs.name }}"},
        )
        rendered = runner._render_prompt(step)
        assert "Hello World" in rendered
        assert "Previous result" in rendered

    def test_dry_run(self):
        runner = WorkflowRunner()
        wf = Workflow(
            name="Dry Run Test",
            steps=[
                WorkflowStep(
                    id="s1",
                    name="Step 1",
                    provider="openai",
                    model="gpt-4o-mini",
                    prompt_template="Test {{ inputs.val }}",
                    inputs={"val": "{{ inputs.val }}"},
                )
            ],
        )
        result = runner.run(wf, inputs={"val": "hello"}, dry_run=True)
        assert result.status == "success"
        assert result.steps[0].status == StepStatus.SKIPPED
        assert "hello" in result.steps[0].outputs["rendered_prompt"]
