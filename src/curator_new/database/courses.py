from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from pydantic import BaseModel

from curator_new.database.pool import get_pool

if TYPE_CHECKING:
    from kramer.courses.Course import Course


SETUP_SQL = """
CREATE TABLE IF NOT EXISTS courses (
    course_admin_id     INTEGER PRIMARY KEY,
    course_title        TEXT NOT NULL,
    course_description  TEXT,
    course_toc          TEXT,
    course_toc_verbose  TEXT,
    course_transcript   TEXT,
    synthetic_summary   TEXT,
    synced_at           TIMESTAMPTZ DEFAULT NOW()
);
"""

_UPSERT_SQL = """
INSERT INTO courses
    (course_admin_id, course_title, course_description,
     course_toc, course_toc_verbose, course_transcript, synced_at)
VALUES ($1, $2, $3, $4, $5, $6, NOW())
ON CONFLICT (course_admin_id) DO UPDATE SET
    course_title       = EXCLUDED.course_title,
    course_description = EXCLUDED.course_description,
    course_toc         = EXCLUDED.course_toc,
    course_toc_verbose = EXCLUDED.course_toc_verbose,
    course_transcript  = EXCLUDED.course_transcript,
    synced_at          = NOW()
"""


class PostgresCourse(BaseModel):
    """
    Flattened representation of a LinkedIn Learning course stored in postgres.
    All text fields are pre-computed from the kramer Course object at sync time.
    """

    course_admin_id: int
    course_title: str
    course_description: str | None = None
    course_toc: str | None = None
    course_toc_verbose: str | None = None
    course_transcript: str | None = None
    synthetic_summary: str | None = None
    synced_at: datetime | None = None

    @classmethod
    def from_course(cls, course: Course) -> PostgresCourse:
        """Flatten a kramer Course into a PostgresCourse, computing all text fields."""

        def clean(text: str | None) -> str | None:
            if not text:
                return None
            return text.replace("\x00", "")

        return cls(
            course_admin_id=course.course_admin_id,
            course_title=clean(course.course_title) or course.course_title,
            course_description=clean(course.course_description),
            course_toc=clean(course.course_TOC),
            course_toc_verbose=clean(course.course_TOC_verbose),
            course_transcript=clean(course.course_transcript),
        )

    async def to_mongo(self) -> Course | None:
        """
        Fetch the full kramer Course object from MongoDB for this course.
        Returns None if the course is no longer present in MongoDB.
        """
        from curator_new.database.mongo import load_course

        return await load_course(self.course_admin_id)


# ---------------------------------------------------------------------------
# Table setup
# ---------------------------------------------------------------------------


_MIGRATE_SQL = """
ALTER TABLE courses ADD COLUMN IF NOT EXISTS synthetic_summary TEXT;
"""


async def setup_table(dbname: str = "curator") -> None:
    pool = await get_pool(dbname=dbname)
    async with pool.acquire() as conn:
        await conn.execute(SETUP_SQL)
        await conn.execute(_MIGRATE_SQL)


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------


async def upsert_courses(
    courses: list[PostgresCourse],
    dbname: str = "curator",
) -> None:
    """Batch-upsert a list of PostgresCourse records."""
    pool = await get_pool(dbname=dbname)
    rows = [
        (
            c.course_admin_id,
            c.course_title,
            c.course_description,
            c.course_toc,
            c.course_toc_verbose,
            c.course_transcript,
        )
        for c in courses
    ]
    async with pool.acquire() as conn:
        await conn.executemany(_UPSERT_SQL, rows)


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------


async def fetch_course(
    course_admin_id: int,
    dbname: str = "curator",
) -> PostgresCourse | None:
    """Fetch a single course by course_admin_id. Returns None if not found."""
    pool = await get_pool(dbname=dbname)
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM courses WHERE course_admin_id = $1",
            course_admin_id,
        )
    return PostgresCourse(**dict(row)) if row else None


async def fetch_courses_by_ids(
    course_ids: list[int],
    include_transcript: bool = False,
    dbname: str = "curator",
) -> list[PostgresCourse]:
    """Fetch multiple courses by ID in a single query."""
    cols = (
        "course_admin_id, course_title, course_description, "
        "course_toc, course_toc_verbose, course_transcript, synthetic_summary, synced_at"
        if include_transcript
        else
        "course_admin_id, course_title, course_description, "
        "course_toc, course_toc_verbose, synthetic_summary, synced_at"
    )
    pool = await get_pool(dbname=dbname)
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"SELECT {cols} FROM courses WHERE course_admin_id = ANY($1)",
            course_ids,
        )
    return [PostgresCourse(**dict(row)) for row in rows]


async def fetch_all_courses(
    dbname: str = "curator",
    include_transcript: bool = False,
) -> list[PostgresCourse]:
    """Return all courses from postgres, streamed via server-side cursor.

    Set include_transcript=False (default) to skip the large transcript column,
    which is not needed for most pipeline operations (e.g. synthetic summary generation).
    """
    cols = (
        "course_admin_id, course_title, course_description, "
        "course_toc, course_toc_verbose, course_transcript, synced_at"
        if include_transcript
        else
        "course_admin_id, course_title, course_description, "
        "course_toc, course_toc_verbose, synced_at"
    )
    pool = await get_pool(dbname=dbname)
    courses = []
    async with pool.acquire() as conn:
        async with conn.transaction():
            async for row in conn.cursor(f"SELECT {cols} FROM courses"):
                courses.append(PostgresCourse(**dict(row)))
    return courses


async def fetch_all_course_ids(dbname: str = "curator") -> set[int]:
    """Return the set of all course_admin_ids currently in postgres."""
    pool = await get_pool(dbname=dbname)
    async with pool.acquire() as conn:
        rows = await conn.fetch("SELECT course_admin_id FROM courses")
    return {row["course_admin_id"] for row in rows}


async def fetch_pending_enrichment(dbname: str = "curator") -> list[PostgresCourse]:
    """Return courses that have not yet had a synthetic summary generated."""
    sql = (
        "SELECT course_admin_id, course_title, course_description, "
        "course_toc, course_toc_verbose, synced_at "
        "FROM courses WHERE synthetic_summary IS NULL"
        " AND course_description IS NOT NULL"
        " AND course_toc_verbose IS NOT NULL"
    )
    pool = await get_pool(dbname=dbname)
    courses = []
    async with pool.acquire() as conn:
        async with conn.transaction():
            async for row in conn.cursor(sql):
                courses.append(PostgresCourse(**dict(row)))
    return courses


_WRITE_SUMMARY_SQL = """
UPDATE courses SET synthetic_summary = $1 WHERE course_admin_id = $2
"""


async def write_summaries(
    results: list[tuple[int, str]],
    dbname: str = "curator",
) -> None:
    """Batch-update synthetic_summary for a list of (course_admin_id, summary) pairs."""
    pool = await get_pool(dbname=dbname)
    rows = [(summary, course_admin_id) for course_admin_id, summary in results]
    async with pool.acquire() as conn:
        await conn.executemany(_WRITE_SUMMARY_SQL, rows)


if __name__ == "__main__":
    import asyncio

    courses = asyncio.run(fetch_all_courses())
    print(f"Loaded {len(courses)} courses")
    for c in courses[:3]:
        print(c.course_admin_id, c.course_title)
