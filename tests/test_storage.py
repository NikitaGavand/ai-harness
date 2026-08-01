"""Tests for storage backends."""

import pytest
from datetime import datetime
from ai_harness.models import RunResult, EvaluationResult
from ai_harness.storage import JsonFileStorage, SQLiteStorage


class TestJsonFileStorage:
    def test_save_and_get_run(self, tmp_path):
        storage = JsonFileStorage(base_dir=str(tmp_path / "harness"))
        run = RunResult(
            run_id="test-123",
            workflow_id="wf-1",
            workflow_name="Test",
            status="success",
            total_tokens=100,
            total_cost_usd=0.01,
        )
        storage.save_run(run)
        retrieved = storage.get_run("test-123")
        assert retrieved is not None
        assert retrieved.workflow_name == "Test"

    def test_list_runs(self, tmp_path):
        storage = JsonFileStorage(base_dir=str(tmp_path / "harness"))
        for i in range(3):
            storage.save_run(RunResult(run_id=f"r{i}", workflow_name=f"W{i}"))
        runs = storage.list_runs(limit=10)
        assert len(runs) == 3


class TestSQLiteStorage:
    def test_save_and_get_run(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        storage = SQLiteStorage(db_path)
        run = RunResult(
            run_id="sql-123",
            workflow_name="SQL Test",
            status="success",
            total_tokens=200,
        )
        storage.save_run(run)
        retrieved = storage.get_run("sql-123")
        assert retrieved is not None
        assert retrieved.workflow_name == "SQL Test"

    def test_save_evaluation(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        storage = SQLiteStorage(db_path)
        eval_result = EvaluationResult(
            run_id="sql-123",
            metrics={"latency": 0.9},
            scores={"overall": 0.85},
            passed=True,
        )
        storage.save_evaluation(eval_result)
        retrieved = storage.get_evaluation("sql-123")
        assert retrieved is not None
        assert retrieved.passed is True
