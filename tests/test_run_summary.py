from __future__ import annotations

import json
from datetime import datetime

import pytest

from curator_new.curator.evals.models import (
    CuratorConfig,
    CuratorEvalResult,
    RunSummary,
)


def _base_config() -> CuratorConfig:
    return CuratorConfig(
        document_content="description",
        embedding_model="intfloat/e5-large-v2",
    )


def _eval_result(**kwargs) -> CuratorEvalResult:
    defaults = dict(
        run_id="r1",
        config_id="abc",
        config_label=None,
        query_id="q1",
        query="SEO",
        timestamp=datetime.utcnow(),
        n_courses_returned=3,
        returned_course_ids=[1, 2, 3],
        returned_course_titles=["A", "B", "C"],
        pool_size=10,
        relevance_score=4,
        level_appropriateness_score=3,
        topical_coverage_score=4,
        conciseness_score=5,
        total_score=20,
        quality_tier="Acceptable",
        relevance_reasoning="good",
        level_appropriateness_reasoning="ok",
        topical_coverage_reasoning="solid",
        conciseness_reasoning="tight",
        coverage_gaps=["technical SEO"],
        weakest_inclusion=None,
    )
    defaults.update(kwargs)
    return CuratorEvalResult(**defaults)


def test_from_results_raises_on_empty():
    with pytest.raises(ValueError, match="empty"):
        RunSummary.from_results(
            config=_base_config(),
            eval_results=[],
            run_id="r1",
        )


def test_from_results_n_queries():
    results = [_eval_result(query_id=f"q{i}") for i in range(5)]
    summary = RunSummary.from_results(
        config=_base_config(), eval_results=results, run_id="r1"
    )
    assert summary.n_queries == 5


def test_from_results_total_score_mean():
    results = [
        _eval_result(query_id="q1", total_score=20),
        _eval_result(query_id="q2", total_score=16),
    ]
    summary = RunSummary.from_results(
        config=_base_config(), eval_results=results, run_id="r1"
    )
    assert summary.total_score.mean == 18.0


def test_save_writes_valid_json(tmp_path):
    results = [_eval_result()]
    summary = RunSummary.from_results(
        config=_base_config(), eval_results=results, run_id="r1"
    )
    path = tmp_path / "summary.json"
    summary.save(path)

    parsed = json.loads(path.read_text())
    assert parsed["run_id"] == "r1"
    assert "total_score" in parsed


def test_save_raises_if_parent_missing(tmp_path):
    results = [_eval_result()]
    summary = RunSummary.from_results(
        config=_base_config(), eval_results=results, run_id="r1"
    )
    with pytest.raises(FileNotFoundError):
        summary.save(tmp_path / "nonexistent" / "summary.json")
