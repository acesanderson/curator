"""
Run embeddings indexing for all models × all document_content variants (36 configs total).

Usage:
    python scripts/run_indexing.py
    python scripts/run_indexing.py --dry-run
    python scripts/run_indexing.py --model intfloat/e5-large-v2   # single model only
"""
from __future__ import annotations

import argparse
import asyncio
import logging

from rich.console import Console
from rich.logging import RichHandler
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from curator_new.curator.evals.models import CuratorConfig
from curator_new.curator.pipeline import IndexingPipeline
from curator_new.database.pgvector import count_indexed, setup_table
from curator_new.database.pool import get_pool

logging.basicConfig(
    level=logging.WARNING,  # suppress batch-level chatter during indexing
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
)

console = Console()

# (model, query_instruction_prefix, document_instruction_prefix)
_MODELS: list[tuple[str, str | None, str | None]] = [
    ("sentence-transformers/all-MiniLM-L6-v2",  None,                                                    None),
    ("sentence-transformers/all-mpnet-base-v2",  None,                                                    None),
    ("intfloat/e5-large-v2",                     "query:",                                                "passage:"),
    ("nomic-ai/nomic-embed-text-v1.5",            "search_query:",                                         "search_document:"),
    ("google/embeddinggemma-300m",                None,                                                    None),
    ("BAAI/bge-m3",                              None,                                                    None),
    ("BAAI/bge-base-en-v1.5",                     "Represent this sentence for searching relevant passages:", None),
    ("Snowflake/snowflake-arctic-embed-l",         "Represent this sentence for searching relevant passages:", None),
    ("Alibaba-NLP/gte-large-en-v1.5",             None,                                                    None),
]

_CONTENT_VARIANTS = ["description", "description_toc", "transcript", "llm_summary"]

_ID_QUERIES: dict[str, str] = {
    "description":     "SELECT course_admin_id FROM courses WHERE course_description IS NOT NULL",
    "description_toc": "SELECT course_admin_id FROM courses WHERE course_description IS NOT NULL",
    "transcript":      "SELECT course_admin_id FROM courses WHERE course_transcript IS NOT NULL",
    "llm_summary":     "SELECT course_admin_id FROM courses WHERE synthetic_summary IS NOT NULL",
}


async def fetch_ids_for_variant(content: str, dbname: str = "curator") -> list[int]:
    pool = await get_pool(dbname=dbname)
    async with pool.acquire() as conn:
        rows = await conn.fetch(_ID_QUERIES[content])
    return [r["course_admin_id"] for r in rows]


async def run(model_filter: str | None, dry_run: bool) -> None:
    models = [m for m in _MODELS if model_filter is None or m[0] == model_filter]

    if not models:
        console.print(f"[red]No model matched: {model_filter!r}[/red]")
        return

    total_configs = len(models) * len(_CONTENT_VARIANTS)
    console.rule(f"[bold]Indexing {total_configs} configs ({len(models)} models × {len(_CONTENT_VARIANTS)} content types)[/bold]")

    # Pre-fetch course ID lists (same across all models)
    if not dry_run:
        console.print("Fetching course ID lists...")
    id_lists: dict[str, list[int]] = {}
    for content in _CONTENT_VARIANTS:
        id_lists[content] = await fetch_ids_for_variant(content)

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        overall = progress.add_task("Overall", total=total_configs)

        for model, query_prefix, doc_prefix in models:
            console.rule(f"[cyan]{model}[/cyan]")

            if not dry_run:
                await setup_table(model)

            for content in _CONTENT_VARIANTS:
                course_ids = id_lists[content]
                label = f"{model.split('/')[-1]:<32} {content}"

                if dry_run:
                    console.print(f"[dim]dry-run[/dim]  {label}  ({len(course_ids):,} courses)")
                    progress.advance(overall)
                    continue

                already = await count_indexed(content, model)
                if already >= len(course_ids):
                    console.print(f"[green]skip[/green]    {label}  ({already:,} already indexed)")
                    progress.advance(overall)
                    continue

                task = progress.add_task(label, total=len(course_ids))

                config = CuratorConfig(
                    document_content=content,
                    embedding_model=model,
                    query_instruction_prefix=query_prefix,
                    document_instruction_prefix=doc_prefix,
                )
                pipeline = IndexingPipeline(config)
                await pipeline.run(course_ids)

                progress.update(task, completed=len(course_ids))
                final = await count_indexed(content, model)
                console.print(f"[green]done[/green]    {label}  ({final:,} indexed)")
                progress.advance(overall)

    console.rule("[bold green]Complete[/bold green]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Index all 36 embedding configs.")
    parser.add_argument("--model", default=None, help="Run a single model only (full HF name).")
    parser.add_argument("--dry-run", action="store_true", help="Print counts without indexing.")
    args = parser.parse_args()
    asyncio.run(run(args.model, args.dry_run))


if __name__ == "__main__":
    main()
