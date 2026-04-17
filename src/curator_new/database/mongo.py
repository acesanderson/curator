from __future__ import annotations

from typing import TYPE_CHECKING

from kramer.database.MongoDB_CRUD import (
    get_all_course_ids_from_mongodb_sync,
    get_course_by_id_from_mongodb,
    get_course_by_id_from_mongodb_sync,
)

if TYPE_CHECKING:
    from kramer.courses.Course import Course


def load_course_sync(course_admin_id: int) -> Course | None:
    """
    Load a single Course object from MongoDB by course_admin_id.
    Returns None if the course is not found.
    """
    return get_course_by_id_from_mongodb_sync(course_admin_id)


async def load_course(course_admin_id: int) -> Course | None:
    """
    Async: load a single Course object from MongoDB by course_admin_id.
    Returns None if the course is not found.
    """
    return await get_course_by_id_from_mongodb(course_admin_id)


def load_all_course_ids() -> set[int]:
    """
    Return the full set of course_admin_ids present in MongoDB.
    Used by IndexingPipeline to determine which courses need indexing.
    """
    return get_all_course_ids_from_mongodb_sync()
