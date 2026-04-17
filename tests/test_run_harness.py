from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from curator_new.curator.evals.models import CuratorConfig, EvalQuery
from curator_new.curator.evals.harness import RunHarness


def _base_config() -> CuratorConfig:
    return CuratorConfig(
        document_content="description",
        embedding_model="intfloat/e5-large-v2",
    )


def test_ac16_init_raises_if_run_id_already_exists(tmp_path):
    """AC16: __init__ raises ValueError if runs/{run_id}/ already exists."""
    runs_root = tmp_path / "runs"
    (runs_root / "test-run").mkdir(parents=True)

    with pytest.raises(ValueError, match="test-run"):
        RunHarness(config=_base_config(), run_id="test-run", runs_root=runs_root)


@pytest.mark.asyncio
async def test_ac17_execute_empty_list_raises(tmp_path):
    """AC17: execute([]) raises ValueError."""
    harness = RunHarness(config=_base_config(), run_id="test-run", runs_root=tmp_path / "runs")

    with pytest.raises(ValueError, match="empty"):
        await harness.execute([])


@pytest.mark.asyncio
async def test_ac18_execute_raises_on_duplicate_query_id(tmp_path):
    """AC18: execute(queries) raises ValueError if any query_id is duplicated."""
    harness = RunHarness(config=_base_config(), run_id="test-run", runs_root=tmp_path / "runs")

    queries = [
        EvalQuery(query_id="q1", query="SEO fundamentals"),
        EvalQuery(query_id="q1", query="SEO advanced"),
    ]
    with pytest.raises(ValueError, match="q1"):
        await harness.execute(queries)


@pytest.mark.asyncio
async def test_ac19_ac20_run_results_jsonl_one_line_per_query(tmp_path):
    """AC19 + AC20: run_results.jsonl has one valid JSON line per query."""
    runs_root = tmp_path / "runs"
    harness = RunHarness(config=_base_config(), run_id="test-run", runs_root=runs_root)

    queries = [
        EvalQuery(query_id="q1", query="SEO"),
        EvalQuery(query_id="q2", query="Python"),
    ]

    with patch(
        "curator_new.curator.evals.harness.CuratorPipeline",
    ) as mock_pipeline_cls:
        mock_pipeline = AsyncMock()
        mock_pipeline.run = AsyncMock(return_value=([], {}))
        mock_pipeline_cls.return_value = mock_pipeline

        await harness.execute(queries)

    jsonl_path = runs_root / "test-run" / "run_results.jsonl"
    assert jsonl_path.exists()

    lines = jsonl_path.read_text().strip().split("\n")
    assert len(lines) == 2, f"Expected 2 lines, got {len(lines)}"

    for line in lines:
        parsed = json.loads(line)
        assert "query_id" in parsed
        assert "results" in parsed


@pytest.mark.asyncio
async def test_run_results_stage_timings_keys(tmp_path):
    """run_results.jsonl entries must have stage_timings with exactly the three required keys."""
    runs_root = tmp_path / "runs"
    harness = RunHarness(config=_base_config(), run_id="test-run", runs_root=runs_root)

    queries = [EvalQuery(query_id="q1", query="SEO")]

    with patch("curator_new.curator.evals.harness.CuratorPipeline") as mock_pipeline_cls:
        mock_pipeline = AsyncMock()
        mock_pipeline.run = AsyncMock(return_value=(
            [],
            {"embedding": 0.1, "retrieval": 0.2, "reranking": 0.3},
        ))
        mock_pipeline_cls.return_value = mock_pipeline
        await harness.execute(queries)

    jsonl_path = runs_root / "test-run" / "run_results.jsonl"
    line = json.loads(jsonl_path.read_text().strip())
    assert set(line["stage_timings"].keys()) == {"embedding", "retrieval", "reranking"}
