from __future__ import annotations

import json
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from curator_new.curator.evals.evaluator import EvalCap
from curator_new.curator.evals.models import CuratorRunResult, EvalQuery


def test_ac22_init_raises_if_run_dir_does_not_exist(tmp_path):
    """AC22: __init__ raises ValueError if runs/{run_id}/ does not exist."""
    with pytest.raises(ValueError, match="nonexistent-run"):
        EvalCap(run_id="nonexistent-run", runs_root=tmp_path / "runs")


@pytest.mark.asyncio
async def test_ac23_evaluate_empty_raises(tmp_path):
    """AC23: evaluate([]) raises ValueError."""
    runs_root = tmp_path / "runs"
    (runs_root / "test-run").mkdir(parents=True)

    cap = EvalCap(run_id="test-run", runs_root=runs_root)
    with pytest.raises(ValueError, match="empty"):
        await cap.evaluate([], [])


@pytest.mark.asyncio
async def test_ac24_eval_results_jsonl_is_valid(tmp_path):
    """AC24: eval_results.jsonl lines are parseable as CuratorEvalResult."""
    from curator_new.curator.evals.rubric import CuratorEvaluation

    runs_root = tmp_path / "runs"
    (runs_root / "test-run").mkdir(parents=True)

    run_results = [
        CuratorRunResult(
            run_id="test-run",
            config_id="abc123",
            query_id="q1",
            query="SEO fundamentals",
            timestamp=datetime.utcnow(),
            pool=[],
            results=[],
            stage_timings={},
        )
    ]
    queries = [EvalQuery(query_id="q1", query="SEO fundamentals")]

    mock_evaluation = CuratorEvaluation(
        query="SEO fundamentals",
        relevance_score=4,
        relevance_reasoning="Good",
        level_appropriateness_score=3,
        level_appropriateness_reasoning="OK",
        topical_coverage_score=4,
        topical_coverage_reasoning="Solid",
        conciseness_score=5,
        conciseness_reasoning="Tight",
        coverage_gaps=[],
        weakest_inclusion=None,
    )

    mock_response = MagicMock()
    mock_response.message.parsed = mock_evaluation

    with patch(
        "curator_new.curator.evals.evaluator.ModelAsync",
    ) as mock_model_cls:
        mock_model = AsyncMock()
        mock_model.query = AsyncMock(return_value=mock_response)
        mock_model_cls.return_value = mock_model

        cap = EvalCap(run_id="test-run", runs_root=runs_root)

        with patch(
            "curator_new.curator.evals.evaluator.fetch_course",
            new=AsyncMock(return_value=None),
        ):
            await cap.evaluate(run_results, queries)

    jsonl_path = runs_root / "test-run" / "eval_results.jsonl"
    assert jsonl_path.exists()

    lines = jsonl_path.read_text().strip().split("\n")
    assert len(lines) == 1

    parsed = json.loads(lines[0])
    required_fields = [
        "run_id", "config_id", "query_id", "query",
        "relevance_score", "total_score", "quality_tier",
        "coverage_gaps",
    ]
    for field in required_fields:
        assert field in parsed, f"Missing field: {field}"


@pytest.mark.asyncio
async def test_evaluate_raises_on_run_id_mismatch(tmp_path):
    """evaluate() raises ValueError if any run_result.run_id != self.run_id."""
    runs_root = tmp_path / "runs"
    (runs_root / "run-a").mkdir(parents=True)

    cap = EvalCap(run_id="run-a", runs_root=runs_root)

    mismatched = CuratorRunResult(
        run_id="run-b",
        config_id="abc",
        query_id="q1",
        query="SEO",
        timestamp=datetime.utcnow(),
        pool=[],
        results=[],
        stage_timings={},
    )

    with pytest.raises(ValueError, match="run_id"):
        await cap.evaluate([mismatched], [])
