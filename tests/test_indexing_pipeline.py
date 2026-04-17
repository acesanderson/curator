from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from curator_new.curator.evals.models import CuratorConfig
from curator_new.curator.pipeline import IndexingPipeline


def _base_config() -> CuratorConfig:
    return CuratorConfig(
        document_content="description",
        embedding_model="intfloat/e5-large-v2",
    )


@pytest.mark.asyncio
async def test_ac12_run_empty_list_raises_before_any_call():
    """AC12: run([]) raises ValueError before any external call."""
    pipeline = IndexingPipeline(_base_config())

    with patch(
        "curator_new.curator.pipeline.fetch_courses_by_ids", new=AsyncMock()
    ) as mock_load:
        with pytest.raises(ValueError, match="empty"):
            await pipeline.run([])

    mock_load.assert_not_called()


@pytest.mark.asyncio
async def test_ac13_run_raises_valueerror_when_course_missing_from_mongo():
    """AC13: run([id]) raises ValueError when id is not found in courses table."""
    pipeline = IndexingPipeline(_base_config())

    with patch(
        "curator_new.curator.pipeline.fetch_courses_by_ids",
        new=AsyncMock(return_value=[]),  # course not in DB → empty list
    ):
        with pytest.raises(ValueError, match="42"):
            await pipeline.run([42])


@pytest.mark.asyncio
async def test_ac14_run_raises_valueerror_when_description_empty():
    """AC14: run([id]) raises ValueError when course.course_description is empty."""
    pipeline = IndexingPipeline(_base_config())

    mock_course = MagicMock()
    mock_course.course_admin_id = 99
    mock_course.course_description = ""

    with patch(
        "curator_new.curator.pipeline.fetch_courses_by_ids",
        new=AsyncMock(return_value=[mock_course]),
    ):
        with pytest.raises(ValueError, match="99"):
            await pipeline.run([99])
