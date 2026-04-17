from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from curator_new.database.courses import PostgresCourse


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_course(course_id: int) -> PostgresCourse:
    return PostgresCourse(
        course_admin_id=course_id,
        course_title=f"Course {course_id}",
        course_description="A description.",
        course_toc_verbose="Chapter 1.",
    )


async def _aiter(items):
    for item in items:
        yield item


def _mock_pool(rows: list[dict]) -> MagicMock:
    """Return a mock asyncpg pool whose cursor yields the given rows."""
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = _aiter(rows)
    mock_conn.transaction.return_value.__aenter__ = AsyncMock(return_value=None)
    mock_conn.transaction.return_value.__aexit__ = AsyncMock(return_value=None)

    mock_pool = MagicMock()
    mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)
    return mock_pool, mock_conn


# ---------------------------------------------------------------------------
# fetch_pending_enrichment
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_pending_queries_with_null_filter():
    """fetch_pending_enrichment uses WHERE synthetic_summary IS NULL."""
    from curator_new.database.courses import fetch_pending_enrichment

    mock_pool, mock_conn = _mock_pool([])

    with patch("curator_new.database.courses.get_pool", new=AsyncMock(return_value=mock_pool)):
        await fetch_pending_enrichment()

    sql_used = mock_conn.cursor.call_args[0][0]
    assert "synthetic_summary IS NULL" in sql_used


@pytest.mark.asyncio
async def test_fetch_pending_returns_postgres_courses():
    """fetch_pending_enrichment deserializes rows into PostgresCourse objects."""
    from curator_new.database.courses import fetch_pending_enrichment

    row = {
        "course_admin_id": 42,
        "course_title": "Python Basics",
        "course_description": "Learn Python.",
        "course_toc": None,
        "course_toc_verbose": "Chapter 1.",
        "synced_at": None,
    }
    mock_pool, _ = _mock_pool([row])

    with patch("curator_new.database.courses.get_pool", new=AsyncMock(return_value=mock_pool)):
        courses = await fetch_pending_enrichment()

    assert len(courses) == 1
    assert courses[0].course_admin_id == 42
    assert courses[0].course_title == "Python Basics"


@pytest.mark.asyncio
async def test_fetch_pending_returns_empty_when_all_enriched():
    """fetch_pending_enrichment returns [] when no courses have NULL synthetic_summary."""
    from curator_new.database.courses import fetch_pending_enrichment

    mock_pool, _ = _mock_pool([])

    with patch("curator_new.database.courses.get_pool", new=AsyncMock(return_value=mock_pool)):
        courses = await fetch_pending_enrichment()

    assert courses == []


# ---------------------------------------------------------------------------
# write_summaries
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_write_summaries_executes_update_for_each_result():
    """write_summaries calls executemany with (summary, course_admin_id) pairs."""
    from curator_new.database.courses import write_summaries

    mock_conn = MagicMock()
    mock_conn.executemany = AsyncMock()

    mock_pool = MagicMock()
    mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

    results = [(1, "Summary for course 1"), (2, "Summary for course 2")]

    with patch("curator_new.database.courses.get_pool", new=AsyncMock(return_value=mock_pool)):
        await write_summaries(results)

    mock_conn.executemany.assert_called_once()
    sql, rows = mock_conn.executemany.call_args[0]
    assert "UPDATE" in sql
    assert "synthetic_summary" in sql
    assert ("Summary for course 1", 1) in rows
    assert ("Summary for course 2", 2) in rows


# ---------------------------------------------------------------------------
# run_enrichment
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_enrichment_returns_zero_when_nothing_pending():
    """run_enrichment returns 0 immediately when all courses are already enriched."""
    from curator_new.database.enrich import run_enrichment

    with patch(
        "curator_new.database.enrich.fetch_pending_enrichment",
        new=AsyncMock(return_value=[]),
    ) as mock_fetch:
        result = await run_enrichment()

    assert result == 0
    mock_fetch.assert_called_once()


@pytest.mark.asyncio
async def test_run_enrichment_calls_enrich_once_per_batch():
    """run_enrichment splits courses into batches and calls enrich for each."""
    from curator_new.database.enrich import run_enrichment

    courses = [_make_course(i) for i in range(5)]
    # batch_size=2 → batches of [0,1], [2,3], [4] → 3 enrich calls

    with (
        patch(
            "curator_new.database.enrich.fetch_pending_enrichment",
            new=AsyncMock(return_value=courses),
        ),
        patch(
            "curator_new.database.enrich.enrich",
            new=AsyncMock(side_effect=lambda batch: [f"summary {c.course_admin_id}" for c in batch]),
        ) as mock_enrich,
        patch("curator_new.database.enrich.write_summaries", new=AsyncMock()),
    ):
        await run_enrichment(batch_size=2)

    assert mock_enrich.call_count == 3


@pytest.mark.asyncio
async def test_run_enrichment_writes_after_each_batch():
    """run_enrichment calls write_summaries after every batch, not just at the end."""
    from curator_new.database.enrich import run_enrichment

    courses = [_make_course(i) for i in range(4)]
    # batch_size=2 → 2 batches → write_summaries called twice

    with (
        patch(
            "curator_new.database.enrich.fetch_pending_enrichment",
            new=AsyncMock(return_value=courses),
        ),
        patch(
            "curator_new.database.enrich.enrich",
            new=AsyncMock(side_effect=lambda batch: [f"s{c.course_admin_id}" for c in batch]),
        ),
        patch("curator_new.database.enrich.write_summaries", new=AsyncMock()) as mock_write,
    ):
        await run_enrichment(batch_size=2)

    assert mock_write.call_count == 2


@pytest.mark.asyncio
async def test_run_enrichment_returns_total_count():
    """run_enrichment returns the total number of courses enriched."""
    from curator_new.database.enrich import run_enrichment

    courses = [_make_course(i) for i in range(7)]

    with (
        patch(
            "curator_new.database.enrich.fetch_pending_enrichment",
            new=AsyncMock(return_value=courses),
        ),
        patch(
            "curator_new.database.enrich.enrich",
            new=AsyncMock(side_effect=lambda batch: [f"s{c.course_admin_id}" for c in batch]),
        ),
        patch("curator_new.database.enrich.write_summaries", new=AsyncMock()),
    ):
        result = await run_enrichment(batch_size=3)

    assert result == 7


@pytest.mark.asyncio
async def test_run_enrichment_pairs_summaries_with_correct_course_ids():
    """run_enrichment zips summaries with course_admin_ids in order before writing."""
    from curator_new.database.enrich import run_enrichment

    courses = [_make_course(10), _make_course(20)]
    summaries = ["Summary A", "Summary B"]

    with (
        patch(
            "curator_new.database.enrich.fetch_pending_enrichment",
            new=AsyncMock(return_value=courses),
        ),
        patch(
            "curator_new.database.enrich.enrich",
            new=AsyncMock(return_value=summaries),
        ),
        patch("curator_new.database.enrich.write_summaries", new=AsyncMock()) as mock_write,
    ):
        await run_enrichment(batch_size=10)

    written = mock_write.call_args[0][0]
    assert written == [(10, "Summary A"), (20, "Summary B")]
