# AI Harness

**Orchestrate and Evaluate AI-Assisted Development Workflows**

AI Harness is a production-grade framework for defining, running, and evaluating multi-step AI workflows. It provides a unified interface for multiple LLM providers, built-in evaluation metrics, and both CLI and web dashboard interfaces.

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Workflow  │────▶│   Engine    │────▶│  Provider   │
│   YAML/JSON │     │   Runner    │     │  (OpenAI,   │
└─────────────┘     └──────┬──────┘     │  Anthropic) │
                           │            └─────────────┘
                    ┌──────┴──────┐
                    │  Evaluator  │
                    │  (Metrics)  │
                    └──────┬──────┘
                           │
                    ┌──────┴──────┐
                    │   Storage   │
                    │(JSON/SQLite)│
                    └─────────────┘
```

## Quick Start

### Installation

```bash
pip install -r requirements.txt
# or
pip install -e .
```

### Define a Workflow

```yaml
# examples/code_review.yaml
name: "Code Review Assistant"
steps:
  - id: analyze
    name: "Analyze Code"
    provider: openai
    model: gpt-4o-mini
    temperature: 0.3
    system: "You are a senior software engineer."
    prompt: |
      Review this code:
      {{ inputs.code }}
      Output JSON with keys: issues, suggestions, severity.
    inputs:
      code: "{{ inputs.code }}"
```

### Run via CLI

```bash
# Set API key
export OPENAI_API_KEY="sk-..."

# Run workflow
ai-harness run examples/code_review.yaml -i code="def hello(): pass"

# Dry run (render prompts without calling AI)
ai-harness run examples/code_review.yaml --dry-run

# Evaluate a run
ai-harness evaluate <run-id> --budget 0.05

# List recent runs
ai-harness list

# Compare multiple runs
ai-harness compare <run-id-1> <run-id-2>
```

### Run via Web Dashboard

```bash
uvicorn ai_harness.web:app --reload
# Open http://localhost:8000
```

### Run via Python API

```python
from ai_harness import HarnessEngine
from ai_harness.storage import SQLiteStorage

engine = HarnessEngine(storage=SQLiteStorage())
workflow = engine.load_workflow("examples/code_review.yaml")

result = engine.run(workflow, inputs={"code": "def hello(): pass"})
print(f"Tokens: {result.total_tokens}, Cost: ${result.total_cost_usd:.4f}")

evaluation = engine.evaluate(result)
print(f"Score: {evaluation.scores['overall']:.2f}, Passed: {evaluation.passed}")
```

## Workflow Format

Workflows are defined in YAML or JSON with the following structure:

```yaml
name: "Workflow Name"
description: "What this workflow does"
version: "1.0"
tags: ["tag1", "tag2"]
variables:
  global_var: "value"

steps:
  - id: step_1
    name: "Step Name"
    provider: openai          # or anthropic, azure_openai
    model: gpt-4o-mini
    temperature: 0.7
    max_tokens: 2000
    system: "System prompt"
    prompt: "User prompt with {{ inputs.var }} and {{ step.prev_step.output }}"
    inputs:
      var: "{{ inputs.var }}"
    metadata:
      key: value
```

### Variable Interpolation

- `{{ inputs.key }}` — Workflow input variables
- `{{ step.step_id.output }}` — Output from a previous step
- `{{ variables.global_var }}` — Global workflow variables

## Evaluation Metrics

Built-in metrics (all return scores 0.0–1.0):

| Metric | Description | Configurable |
|--------|-------------|-------------|
| **Latency** | Step completion time vs threshold | `threshold_ms` |
| **Token Efficiency** | Token usage vs target | `target_tokens` |
| **Cost** | Actual cost vs budget | `budget_usd` |
| **Output Length** | Output size within expected range | `min/max_chars` |
| **JSON Validity** | Output parses as valid JSON | — |
| **Regex Match** | Output matches expected patterns | `patterns` |

## Providers

| Provider | Type | Models | Authentication |
|----------|------|--------|---------------|
| OpenAI | `openai` | gpt-4o, gpt-4o-mini, gpt-4-turbo | `OPENAI_API_KEY` |
| Anthropic | `anthropic` | claude-3-5-sonnet, claude-3-opus | `ANTHROPIC_API_KEY` |
| Azure OpenAI | `azure_openai` | Deployed models | `AZURE_OPENAI_ENDPOINT` + key |

Custom providers can be registered via `ProviderRegistry.register()`.

## Storage Backends

- **JSON File** (`JsonFileStorage`) — Default, human-readable, git-friendly
- **SQLite** (`SQLiteStorage`) — Production, queryable, performant

## Project Structure

```
ai-harness/
├── ai_harness/
│   ├── __init__.py
│   ├── models.py           # Data models
│   ├── workflow.py         # Workflow loader & runner
│   ├── evaluator.py        # Evaluation framework
│   ├── storage.py          # Storage backends
│   ├── cli.py              # Command-line interface
│   ├── web.py              # FastAPI dashboard
│   └── providers/
│       ├── base.py         # Provider interface
│       └── openai_provider.py
├── examples/
│   ├── code_review.yaml
│   ├── test_generator.yaml
│   └── doc_generator.json
├── tests/
├── requirements.txt
├── pyproject.toml
└── README.md
```

## License

MIT
