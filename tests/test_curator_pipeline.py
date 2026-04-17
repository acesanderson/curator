from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from curator_new.curator.evals.models import CuratorConfig, CuratorIndexError
from curator_new.curator.pipeline import CuratorPipeline


def _base_config(**kwargs) -> CuratorConfig:
    return CuratorConfig(
        document_content="description",
        embedding_model="intfloat/e5-large-v2",
        **kwargs,
    )


# ---------------------------------------------------------------------------
# AC4–AC7: __init__ validation
# ---------------------------------------------------------------------------


def test_ac4_init_raises_curator_index_error_when_empty():
    """AC4: __init__ raises CuratorIndexError when count_indexed returns 0."""
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=0),
    ):
        with pytest.raises(CuratorIndexError):
            CuratorPipeline(_base_config())


def test_ac5_init_raises_valueerror_hyde_missing_model():
    """AC5: ValueError when query_strategy='hyde' and hyde_model is None."""
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        with pytest.raises(ValueError, match="hyde_model"):
            CuratorPipeline(_base_config(
                query_strategy="hyde",
                hyde_prompt_variant="course_description",
                hyde_model=None,
            ))


def test_ac6_init_raises_valueerror_hyde_missing_prompt_variant():
    """AC6: ValueError when query_strategy='hyde' and hyde_prompt_variant is None."""
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        with pytest.raises(ValueError, match="hyde_prompt_variant"):
            CuratorPipeline(_base_config(
                query_strategy="hyde",
                hyde_model="claude-haiku-4-5-20251001",
                hyde_prompt_variant=None,
            ))


def test_ac7_init_raises_valueerror_when_n_results_less_than_k():
    """AC7: ValueError when n_results < k."""
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        with pytest.raises(ValueError, match="n_results"):
            CuratorPipeline(_base_config(n_results=3, k=5))


# ---------------------------------------------------------------------------
# AC8–AC11: run() behavior
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac8_run_raises_valueerror_when_course_missing_from_mongo():
    """AC8: run() raises ValueError when pgvector returns ID absent from MongoDB."""
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        pipeline = CuratorPipeline(_base_config())

    with (
        patch(
            "curator_new.curator.pipeline.embed_query",
            new=AsyncMock(return_value=[0.1] * 384),
        ),
        patch(
            "curator_new.curator.pipeline.query_similar",
            new=AsyncMock(return_value=[
                {"course_admin_id": 999, "document_text": "doc", "similarity": 0.9}
            ]),
        ),
        patch(
            "curator_new.curator.pipeline.fetch_course",
            new=AsyncMock(return_value=None),
        ),
    ):
        with pytest.raises(ValueError, match="999"):
            await pipeline.run("SEO fundamentals")


@pytest.mark.asyncio
async def test_ac9_run_propagates_headwater_exceptions():
    """AC9: run() propagates headwater client exceptions without wrapping."""
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        pipeline = CuratorPipeline(_base_config())

    class HeadwaterError(Exception):
        pass

    with patch(
        "curator_new.curator.pipeline.embed_query",
        new=AsyncMock(side_effect=HeadwaterError("server down")),
    ):
        with pytest.raises(HeadwaterError, match="server down"):
            await pipeline.run("SEO fundamentals")


@pytest.mark.asyncio
async def test_ac10_run_returns_at_most_k_results():
    """AC10: run() returns list of length <= config.k."""
    config = _base_config(k=3, n_results=10)
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        pipeline = CuratorPipeline(config)

    mock_course = MagicMock()
    mock_course.course_admin_id = 1
    mock_course.course_title = "Test Course"
    mock_course.course_toc = "chapter 1"

    mock_rerank_doc = MagicMock()
    mock_rerank_doc.id = 1
    mock_rerank_result = MagicMock()
    mock_rerank_result.document = mock_rerank_doc
    mock_rerank_result.score = 0.9
    mock_rerank_response = MagicMock()
    mock_rerank_response.results = [mock_rerank_result]

    with (
        patch(
            "curator_new.curator.pipeline.embed_query",
            new=AsyncMock(return_value=[0.1] * 384),
        ),
        patch(
            "curator_new.curator.pipeline.query_similar",
            new=AsyncMock(return_value=[
                {"course_admin_id": 1, "document_text": "doc", "similarity": 0.9},
            ]),
        ),
        patch(
            "curator_new.curator.pipeline.fetch_course",
            new=AsyncMock(return_value=mock_course),
        ),
        patch(
            "curator_new.curator.pipeline.HeadwaterAsyncClient",
        ) as mock_client_cls,
    ):
        mock_client = AsyncMock()
        mock_client.reranker.rerank = AsyncMock(return_value=mock_rerank_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client_cls.return_value = mock_client

        results, timings = await pipeline.run("SEO fundamentals")

    assert len(results) <= config.k


@pytest.mark.asyncio
async def test_ac11_run_returns_results_descending_score():
    """AC11: run() returns results ordered by descending score."""
    config = _base_config(k=3, n_results=10)
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        pipeline = CuratorPipeline(config)

    pgvector_rows = [
        {"course_admin_id": i, "document_text": f"doc{i}", "similarity": 0.8}
        for i in [1, 2, 3]
    ]
    reranker_scores = {1: 0.7, 2: 0.9, 3: 0.5}

    def make_rerank_result(course_id, score):
        doc = MagicMock()
        doc.id = course_id
        result = MagicMock()
        result.document = doc
        result.score = score
        return result

    mock_rerank_response = MagicMock()
    mock_rerank_response.results = [
        make_rerank_result(cid, score) for cid, score in reranker_scores.items()
    ]

    def make_course(course_id):
        c = MagicMock()
        c.course_admin_id = course_id
        c.course_title = f"Course {course_id}"
        c.course_toc = "toc"
        return c

    async def mock_load_course(cid):
        return make_course(cid)

    with (
        patch(
            "curator_new.curator.pipeline.embed_query",
            new=AsyncMock(return_value=[0.1] * 384),
        ),
        patch(
            "curator_new.curator.pipeline.query_similar",
            new=AsyncMock(return_value=pgvector_rows),
        ),
        patch(
            "curator_new.curator.pipeline.fetch_course",
            side_effect=mock_load_course,
        ),
        patch(
            "curator_new.curator.pipeline.HeadwaterAsyncClient",
        ) as mock_client_cls,
    ):
        mock_client = AsyncMock()
        mock_client.reranker.rerank = AsyncMock(return_value=mock_rerank_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client_cls.return_value = mock_client

        results, timings = await pipeline.run("SEO fundamentals")

    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True), f"Scores not descending: {scores}"


@pytest.mark.asyncio
async def test_run_returns_stage_timings_with_correct_keys():
    """run() returns (candidates, stage_timings) where timings has embedding/retrieval/reranking."""
    config = _base_config(k=1, n_results=5)
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        pipeline = CuratorPipeline(config)

    mock_course = MagicMock()
    mock_course.course_admin_id = 1
    mock_course.course_title = "Test"
    mock_course.course_toc = "toc"

    mock_rerank_doc = MagicMock()
    mock_rerank_doc.id = 1
    mock_rerank_result = MagicMock()
    mock_rerank_result.document = mock_rerank_doc
    mock_rerank_result.score = 0.9
    mock_rerank_response = MagicMock()
    mock_rerank_response.results = [mock_rerank_result]

    with (
        patch("curator_new.curator.pipeline.embed_query", new=AsyncMock(return_value=[0.1] * 384)),
        patch("curator_new.curator.pipeline.query_similar", new=AsyncMock(return_value=[
            {"course_admin_id": 1, "similarity": 0.9},
        ])),
        patch("curator_new.curator.pipeline.fetch_course", new=AsyncMock(return_value=mock_course)),
        patch("curator_new.curator.pipeline.HeadwaterAsyncClient") as mock_client_cls,
    ):
        mock_client = AsyncMock()
        mock_client.reranker.rerank = AsyncMock(return_value=mock_rerank_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client_cls.return_value = mock_client

        candidates, timings = await pipeline.run("SEO")

    assert set(timings.keys()) == {"embedding", "retrieval", "reranking"}
    assert all(isinstance(v, float) for v in timings.values())
