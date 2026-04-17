"""
Quick retrieval probe — no reranking, raw cosine similarity only.

Usage:
    python scripts/probe_query.py "SEO Foundations"
    python scripts/probe_query.py "SEO Foundations" --model sentence-transformers/all-MiniLM-L6-v2 --k 5
"""
from __future__ import annotations

import argparse
import asyncio

from rich.console import Console
from rich.table import Table

from curator_new.database.embeddings import embed_query
from curator_new.database.pgvector import query_similar
from curator_new.database.pool import get_pool

console = Console()

_CONTENT_VARIANTS = ["description", "description_toc", "transcript", "llm_summary"]


async def fetch_titles(course_ids: list[int]) -> dict[int, str]:
    pool = await get_pool(dbname="curator")
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT course_admin_id, course_title FROM courses WHERE course_admin_id = ANY($1)",
            course_ids,
        )
    return {r["course_admin_id"]: r["course_title"] for r in rows}


async def run(query: str, model: str, k: int) -> None:
    console.print(f"\n[bold]Query:[/bold] {query!r}  |  [bold]Model:[/bold] {model}  |  [bold]k=[/bold]{k}\n")

    embedding = await embed_query(query, model)

    table = Table(show_header=True, header_style="bold cyan", expand=True)
    table.add_column("Rank", width=4, justify="right")
    for variant in _CONTENT_VARIANTS:
        table.add_column(variant, ratio=1)

    # Fetch results for all 4 variants
    results_per_variant: list[list[tuple[str, float]]] = []
    for variant in _CONTENT_VARIANTS:
        rows = await query_similar(
            query_embedding=embedding,
            document_content=variant,
            embedding_model=model,
            n_results=k,
        )
        all_ids = [r["course_admin_id"] for r in rows]
        titles = await fetch_titles(all_ids)
        results_per_variant.append([
            (titles.get(r["course_admin_id"], str(r["course_admin_id"])), r["similarity"])
            for r in rows
        ])

    for rank in range(k):
        cells = []
        for variant_results in results_per_variant:
            if rank < len(variant_results):
                title, sim = variant_results[rank]
                # Truncate long titles
                if len(title) > 48:
                    title = title[:45] + "..."
                cells.append(f"{title}\n[dim]{sim:.3f}[/dim]")
            else:
                cells.append("")
        table.add_row(str(rank + 1), *cells)

    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="Natural language query")
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    asyncio.run(run(args.query, args.model, args.k))


if __name__ == "__main__":
    main()
