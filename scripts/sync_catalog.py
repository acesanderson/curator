"""
Catalog sync: pull new courses from MongoDB, upsert into postgres, then generate
synthetic summaries for any courses that don't have one yet.

Usage:
    python scripts/sync_catalog.py                        # sync new courses only
    python scripts/sync_catalog.py --full-sync            # sync all courses from MongoDB
    python scripts/sync_catalog.py --ids 123 456 789      # sync specific course IDs
    python scripts/sync_catalog.py --skip-enrich          # sync only, no summaries
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from kramer.database.MongoDB_CRUD import get_all_course_ids_from_mongodb_sync
from curator_new.database.courses import PostgresCourse, fetch_all_course_ids, fetch_pending_enrichment, setup_table, upsert_courses
from curator_new.database.enrich import enrich, write_summaries
from curator_new.database.mongo import load_course_sync

console = Console()

_CONCURRENCY = 10
_SYNC_BATCH_SIZE = 200
_ENRICH_BATCH_SIZE = 50


def _make_progress() -> Progress:
    return Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )


async def sync(course_ids: list[int]) -> None:
    await setup_table()

    sem = asyncio.Semaphore(_CONCURRENCY)
    n_ok = 0
    n_skip = 0
    total = len(course_ids)

    with _make_progress() as progress:
        task = progress.add_task("Syncing catalog", total=total)

        async def fetch_one(cid: int) -> PostgresCourse | None:
            async with sem:
                course = await asyncio.to_thread(load_course_sync, cid)
            progress.advance(task)
            if course is None:
                return None
            return PostgresCourse.from_course(course)

        for start in range(0, total, _SYNC_BATCH_SIZE):
            batch_ids = course_ids[start : start + _SYNC_BATCH_SIZE]
            results = await asyncio.gather(*[fetch_one(cid) for cid in batch_ids])
            batch = [r for r in results if r is not None]
            n_skip += len(results) - len(batch)

            if batch:
                await upsert_courses(batch)
                n_ok += len(batch)

    console.print(f"Sync complete: {n_ok} upserted, {n_skip} skipped.")


async def enrich_pending() -> None:
    total_in_db = len(await fetch_all_course_ids())
    pending = await fetch_pending_enrichment()
    already_done = total_in_db - len(pending)

    console.print(
        f"Summaries: {already_done} already done, {len(pending)} pending."
    )

    if not pending:
        return

    n_done = 0

    with _make_progress() as progress:
        task = progress.add_task("Generating summaries", total=len(pending))

        for i in range(0, len(pending), _ENRICH_BATCH_SIZE):
            batch = pending[i : i + _ENRICH_BATCH_SIZE]
            summaries = await enrich(batch)
            results = [(c.course_admin_id, s) for c, s in zip(batch, summaries)]
            await write_summaries(results)
            n_done += len(batch)
            progress.advance(task, len(batch))

    console.print(f"Enrich complete: {n_done} summaries generated.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync courses from MongoDB and generate synthetic summaries."
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        type=int,
        metavar="COURSE_ADMIN_ID",
        help="Sync specific course IDs only. Omit to sync all.",
    )
    parser.add_argument(
        "--full-sync",
        action="store_true",
        help="Sync all courses from MongoDB, not just new ones.",
    )
    parser.add_argument(
        "--skip-enrich",
        action="store_true",
        help="Run sync only; skip synthetic summary generation.",
    )
    args = parser.parse_args()

    async def run() -> None:
        if args.ids:
            course_ids = args.ids
            console.print(f"Syncing {len(course_ids)} specified courses.")
        else:
            console.print("Fetching all course IDs from MongoDB...")
            all_ids = set(get_all_course_ids_from_mongodb_sync())
            console.print(f"Found {len(all_ids)} courses in MongoDB.")

            if args.full_sync:
                course_ids = list(all_ids)
            else:
                existing_ids = await fetch_all_course_ids()
                new_ids = all_ids - existing_ids
                console.print(f"{len(existing_ids)} already in postgres, {len(new_ids)} new.")
                course_ids = list(new_ids)

        await sync(course_ids)

        if not args.skip_enrich:
            await enrich_pending()

    asyncio.run(run())


if __name__ == "__main__":
    main()
