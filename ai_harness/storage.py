"""
Storage backends for workflow runs and evaluations.
"""

import json
import sqlite3
from typing import Dict, List, Optional, Any
from datetime import datetime
from pathlib import Path
import logging

from .models import RunResult, EvaluationResult

logger = logging.getLogger("ai_harness.storage")


class StorageBackend:
    """Abstract storage backend."""

    def save_run(self, result: RunResult) -> str:
        raise NotImplementedError

    def get_run(self, run_id: str) -> Optional[RunResult]:
        raise NotImplementedError

    def list_runs(self, workflow_id: Optional[str] = None, limit: int = 100) -> List[RunResult]:
        raise NotImplementedError

    def save_evaluation(self, evaluation: EvaluationResult) -> str:
        raise NotImplementedError

    def get_evaluation(self, run_id: str) -> Optional[EvaluationResult]:
        raise NotImplementedError


class JsonFileStorage(StorageBackend):
    """Simple JSON file-based storage."""

    def __init__(self, base_dir: str = "./harness_runs"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir = self.base_dir / "runs"
        self.evals_dir = self.base_dir / "evaluations"
        self.runs_dir.mkdir(exist_ok=True)
        self.evals_dir.mkdir(exist_ok=True)

    def save_run(self, result: RunResult) -> str:
        path = self.runs_dir / f"{result.run_id}.json"
        with open(path, "w") as f:
            json.dump(self._run_to_dict(result), f, indent=2, default=str)
        logger.info(f"Saved run: {path}")
        return str(path)

    def get_run(self, run_id: str) -> Optional[RunResult]:
        path = self.runs_dir / f"{run_id}.json"
        if not path.exists():
            return None
        with open(path, "r") as f:
            data = json.load(f)
        return self._dict_to_run(data)

    def list_runs(self, workflow_id=None, limit=100) -> List[RunResult]:
        runs = []
        for path in sorted(self.runs_dir.glob("*.json"), reverse=True)[:limit]:
            with open(path, "r") as f:
                data = json.load(f)
            if workflow_id is None or data.get("workflow_id") == workflow_id:
                runs.append(self._dict_to_run(data))
        return runs

    def save_evaluation(self, evaluation: EvaluationResult) -> str:
        path = self.evals_dir / f"{evaluation.run_id}.json"
        with open(path, "w") as f:
            json.dump(evaluation.__dict__, f, indent=2, default=str)
        return str(path)

    def get_evaluation(self, run_id: str) -> Optional[EvaluationResult]:
        path = self.evals_dir / f"{run_id}.json"
        if not path.exists():
            return None
        with open(path, "r") as f:
            data = json.load(f)
        return EvaluationResult(**data)

    def _run_to_dict(self, result: RunResult) -> Dict:
        return {
            "run_id": result.run_id,
            "workflow_id": result.workflow_id,
            "workflow_name": result.workflow_name,
            "status": result.status,
            "started_at": result.started_at.isoformat(),
            "completed_at": result.completed_at.isoformat() if result.completed_at else None,
            "total_tokens": result.total_tokens,
            "total_cost_usd": result.total_cost_usd,
            "total_duration_ms": result.total_duration_ms,
            "outputs": result.outputs,
            "error": result.error,
            "metadata": result.metadata,
        }

    def _dict_to_run(self, data: Dict) -> RunResult:
        return RunResult(
            run_id=data["run_id"],
            workflow_id=data["workflow_id"],
            workflow_name=data["workflow_name"],
            status=data["status"],
            total_tokens=data.get("total_tokens", 0),
            total_cost_usd=data.get("total_cost_usd", 0.0),
            total_duration_ms=data.get("total_duration_ms", 0.0),
            outputs=data.get("outputs", {}),
            error=data.get("error"),
            metadata=data.get("metadata", {}),
        )


class SQLiteStorage(StorageBackend):
    """SQLite-backed storage for production use."""

    def __init__(self, db_path: str = "./harness.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    workflow_id TEXT,
                    workflow_name TEXT,
                    status TEXT,
                    started_at TEXT,
                    completed_at TEXT,
                    total_tokens INTEGER,
                    total_cost_usd REAL,
                    total_duration_ms REAL,
                    outputs TEXT,
                    error TEXT,
                    metadata TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS evaluations (
                    run_id TEXT PRIMARY KEY,
                    workflow_id TEXT,
                    metrics TEXT,
                    scores TEXT,
                    passed INTEGER,
                    evaluated_at TEXT,
                    notes TEXT
                )
            """)

    def save_run(self, result: RunResult) -> str:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    result.run_id, result.workflow_id, result.workflow_name,
                    result.status, result.started_at.isoformat(),
                    result.completed_at.isoformat() if result.completed_at else None,
                    result.total_tokens, result.total_cost_usd, result.total_duration_ms,
                    json.dumps(result.outputs), result.error, json.dumps(result.metadata)
                )
            )
        return result.run_id

    def get_run(self, run_id: str) -> Optional[RunResult]:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not row:
            return None
        return self._row_to_run(row)

    def list_runs(self, workflow_id=None, limit=100) -> List[RunResult]:
        with sqlite3.connect(self.db_path) as conn:
            if workflow_id:
                rows = conn.execute(
                    "SELECT * FROM runs WHERE workflow_id = ? ORDER BY started_at DESC LIMIT ?",
                    (workflow_id, limit)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [self._row_to_run(row) for row in rows]

    def save_evaluation(self, evaluation: EvaluationResult) -> str:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO evaluations VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    evaluation.run_id, evaluation.workflow_id,
                    json.dumps(evaluation.metrics), json.dumps(evaluation.scores),
                    int(evaluation.passed), evaluation.evaluated_at.isoformat(),
                    evaluation.notes
                )
            )
        return evaluation.run_id

    def get_evaluation(self, run_id: str) -> Optional[EvaluationResult]:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT * FROM evaluations WHERE run_id = ?", (run_id,)).fetchone()
        if not row:
            return None
        return EvaluationResult(
            run_id=row[0], workflow_id=row[1],
            metrics=json.loads(row[2]), scores=json.loads(row[3]),
            passed=bool(row[4]), notes=row[6]
        )

    def _row_to_run(self, row) -> RunResult:
        return RunResult(
            run_id=row[0], workflow_id=row[1], workflow_name=row[2],
            status=row[3], total_tokens=row[6] or 0,
            total_cost_usd=row[7] or 0.0, total_duration_ms=row[8] or 0.0,
            outputs=json.loads(row[9]) if row[9] else {},
            error=row[10], metadata=json.loads(row[11]) if row[11] else {}
        )
