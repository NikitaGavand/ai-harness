"""
FastAPI web dashboard for AI Harness.
"""

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Dict, List, Optional, Any
import json

from ..workflow import WorkflowLoader, HarnessEngine
from ..storage import JsonFileStorage, SQLiteStorage
from ..evaluator import Evaluator

app = FastAPI(title="AI Harness", version="1.0.0")
storage = JsonFileStorage()


class RunRequest(BaseModel):
    workflow_path: str
    inputs: Optional[Dict[str, Any]] = {}
    dry_run: bool = False


class EvaluateRequest(BaseModel):
    run_id: str
    criteria: Optional[Dict[str, Any]] = {}


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>AI Harness Dashboard</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body { font-family: -apple-system, system-ui, sans-serif; background: #0f172a; color: #e2e8f0; }
            .header { background: #1e293b; padding: 20px 40px; border-bottom: 1px solid #334155; }
            .header h1 { font-size: 24px; color: #38bdf8; }
            .container { max-width: 1200px; margin: 0 auto; padding: 30px 40px; }
            .card { background: #1e293b; border-radius: 12px; padding: 24px; margin-bottom: 20px; border: 1px solid #334155; }
            .card h2 { font-size: 16px; color: #94a3b8; margin-bottom: 16px; text-transform: uppercase; letter-spacing: 0.05em; }
            .stat-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }
            .stat { background: #0f172a; padding: 20px; border-radius: 8px; text-align: center; }
            .stat-value { font-size: 32px; font-weight: bold; color: #38bdf8; }
            .stat-label { font-size: 12px; color: #64748b; margin-top: 4px; }
            table { width: 100%; border-collapse: collapse; }
            th { text-align: left; padding: 12px; color: #64748b; font-size: 12px; text-transform: uppercase; border-bottom: 1px solid #334155; }
            td { padding: 12px; border-bottom: 1px solid #1e293b; font-size: 13px; font-family: monospace; }
            .status-success { color: #4ade80; }
            .status-failed { color: #f87171; }
            .badge { padding: 2px 8px; border-radius: 4px; font-size: 11px; }
            .badge-passed { background: #064e3b; color: #4ade80; }
            .badge-failed { background: #450a0a; color: #f87171; }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🔧 AI Harness Dashboard</h1>
        </div>
        <div class="container">
            <div class="card">
                <h2>Overview</h2>
                <div class="stat-grid">
                    <div class="stat">
                        <div class="stat-value" id="total-runs">-</div>
                        <div class="stat-label">Total Runs</div>
                    </div>
                    <div class="stat">
                        <div class="stat-value" id="success-rate">-</div>
                        <div class="stat-label">Success Rate</div>
                    </div>
                    <div class="stat">
                        <div class="stat-value" id="total-tokens">-</div>
                        <div class="stat-label">Total Tokens</div>
                    </div>
                    <div class="stat">
                        <div class="stat-value" id="total-cost">-</div>
                        <div class="stat-label">Total Cost</div>
                    </div>
                </div>
            </div>
            <div class="card">
                <h2>Recent Runs</h2>
                <table>
                    <thead>
                        <tr><th>Run ID</th><th>Workflow</th><th>Status</th><th>Tokens</th><th>Cost</th><th>Duration</th></tr>
                    </thead>
                    <tbody id="runs-table"></tbody>
                </table>
            </div>
        </div>
        <script>
            async function loadData() {
                const res = await fetch('/api/runs');
                const runs = await res.json();

                document.getElementById('total-runs').textContent = runs.length;
                const success = runs.filter(r => r.status === 'success').length;
                document.getElementById('success-rate').textContent = 
                    runs.length ? Math.round(success / runs.length * 100) + '%' : '0%';
                const tokens = runs.reduce((a, r) => a + (r.total_tokens || 0), 0);
                document.getElementById('total-tokens').textContent = tokens.toLocaleString();
                const cost = runs.reduce((a, r) => a + (r.total_cost_usd || 0), 0);
                document.getElementById('total-cost').textContent = '$' + cost.toFixed(2);

                const tbody = document.getElementById('runs-table');
                tbody.innerHTML = runs.slice(0, 20).map(r => `
                    <tr>
                        <td>${r.run_id}</td>
                        <td>${r.workflow_name}</td>
                        <td class="status-${r.status}">${r.status}</td>
                        <td>${r.total_tokens || 0}</td>
                        <td>$${(r.total_cost_usd || 0).toFixed(4)}</td>
                        <td>${Math.round(r.total_duration_ms || 0)}ms</td>
                    </tr>
                `).join('');
            }
            loadData();
            setInterval(loadData, 5000);
        </script>
    </body>
    </html>
    """


@app.get("/api/runs")
def list_runs(limit: int = 100):
    runs = storage.list_runs(limit=limit)
    return [
        {
            "run_id": r.run_id,
            "workflow_id": r.workflow_id,
            "workflow_name": r.workflow_name,
            "status": r.status,
            "total_tokens": r.total_tokens,
            "total_cost_usd": r.total_cost_usd,
            "total_duration_ms": r.total_duration_ms,
            "started_at": r.started_at.isoformat() if r.started_at else None,
        }
        for r in runs
    ]


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    run = storage.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return {
        "run_id": run.run_id,
        "workflow_name": run.workflow_name,
        "status": run.status,
        "outputs": run.outputs,
        "total_tokens": run.total_tokens,
        "total_cost_usd": run.total_cost_usd,
        "total_duration_ms": run.total_duration_ms,
        "error": run.error,
    }


@app.post("/api/runs")
def create_run(request: RunRequest):
    engine = HarnessEngine(storage=storage)
    workflow = engine.load_workflow(request.workflow_path)
    result = engine.run(workflow, inputs=request.inputs, dry_run=request.dry_run)
    return {
        "run_id": result.run_id,
        "status": result.status,
        "total_tokens": result.total_tokens,
        "total_cost_usd": result.total_cost_usd,
        "total_duration_ms": result.total_duration_ms,
    }


@app.post("/api/evaluate")
def evaluate_run(request: EvaluateRequest):
    run = storage.get_run(request.run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    evaluator = Evaluator()
    evaluation = evaluator.evaluate(run, request.criteria)
    storage.save_evaluation(evaluation)

    return {
        "run_id": evaluation.run_id,
        "overall_score": evaluation.scores.get("overall", 0),
        "metrics": evaluation.metrics,
        "passed": evaluation.passed,
        "notes": evaluation.notes,
    }


@app.get("/api/evaluations/{run_id}")
def get_evaluation(run_id: str):
    eval_result = storage.get_evaluation(run_id)
    if not eval_result:
        raise HTTPException(status_code=404, detail="Evaluation not found")
    return {
        "run_id": eval_result.run_id,
        "overall_score": eval_result.scores.get("overall", 0),
        "metrics": eval_result.metrics,
        "passed": eval_result.passed,
        "notes": eval_result.notes,
    }
