from __future__ import annotations

from pathlib import Path

from conduit.batch import ConduitOptions, GenerationParams, Verbosity
from conduit.config import settings
from conduit.core.prompt.prompt_loader import PromptLoader
from headwater_api.classes import BatchRequest
from headwater_client.client.headwater_client_async import HeadwaterAsyncClient

from curator_new.database.courses import (
    PostgresCourse,
    fetch_pending_enrichment,
    write_summaries,
)

PROMPTS_PATH = Path(__file__).parent / "prompts"
PROMPT_LOADER = PromptLoader(PROMPTS_PATH)
SYNTHETIC_SUMMARY_PROMPT_STR = PROMPT_LOADER["synthetic_summary"]
PROJECT_NAME = "curator"
CACHE = settings.default_cache(PROJECT_NAME)
headwater = HeadwaterAsyncClient().conduit


async def enrich(courses: list[PostgresCourse]) -> list[str]:
    """Generate synthetic summaries for a batch of courses.

    Returns one summary string per course, in the same order as the input.
    """
    params = GenerationParams(model="gpt-oss:latest", temperature=0.3)
    options = ConduitOptions(
        project_name=PROJECT_NAME,
        cache=CACHE,
        verbosity=Verbosity.SILENT,
    )
    input_variables_list = [
        {
            "course_description": c.course_description,
            "course_toc_verbose": c.course_toc_verbose,
        }
        for c in courses
    ]
    batch_request = BatchRequest(
        prompt_str=SYNTHETIC_SUMMARY_PROMPT_STR.prompt_string,
        prompt_strings_list=[],
        input_variables_list=input_variables_list,
        params=params,
        options=options,
    )
    batch = await headwater.query_batch(batch_request)
    return [str(result.content) for result in batch.results]


async def run_enrichment(
    batch_size: int = 50,
    dbname: str = "curator",
) -> int:
    """Generate synthetic summaries for all courses that don't have one yet.

    Idempotent: skips courses where synthetic_summary IS NOT NULL.
    Writes results to postgres after each batch so progress is preserved on failure.

    Returns the total number of courses enriched.
    """
    pending = await fetch_pending_enrichment(dbname=dbname)
    if not pending:
        return 0

    total = 0
    for i in range(0, len(pending), batch_size):
        batch = pending[i : i + batch_size]
        summaries = await enrich(batch)
        results = [(c.course_admin_id, s) for c, s in zip(batch, summaries)]
        await write_summaries(results, dbname=dbname)
        total += len(batch)

    return total
