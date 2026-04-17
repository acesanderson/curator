"""
Smoke test — generate one embedding per model to confirm all 9 are reachable and returning
the expected vector dimension before kicking off the full indexing run.

Usage:
    python scripts/probe_models.py
"""
from __future__ import annotations

import asyncio

from rich.console import Console
from rich.table import Table

from curator_new.database.embeddings import embed_query
from curator_new.database.pgvector import _MODEL_DIM

console = Console()

# (model, query_instruction_prefix)
_MODELS: list[tuple[str, str | None]] = [
    ("sentence-transformers/all-MiniLM-L6-v2",  None),
    ("sentence-transformers/all-mpnet-base-v2",  None),
    ("intfloat/e5-large-v2",                    "query:"),
    ("nomic-ai/nomic-embed-text-v1.5",           "search_query:"),
    ("google/embeddinggemma-300m",               None),
    ("BAAI/bge-m3",                              None),
    ("BAAI/bge-base-en-v1.5",                    "Represent this sentence for searching relevant passages:"),
    ("Snowflake/snowflake-arctic-embed-l",        "Represent this sentence for searching relevant passages:"),
    ("Alibaba-NLP/gte-large-en-v1.5",            None),
]

_TEST_TEXT = "SEO Foundations"


async def probe(model: str, prefix: str | None) -> tuple[int, str | None]:
    """Returns (actual_dim, error_message). error_message is None on success."""
    try:
        vec = await embed_query(_TEST_TEXT, model, instruction_prefix=prefix)
        return len(vec), None
    except Exception as e:
        return 0, str(e)


async def run() -> None:
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Model", no_wrap=True)
    table.add_column("Prefix", style="dim")
    table.add_column("Expected dim", justify="right")
    table.add_column("Actual dim", justify="right")
    table.add_column("Status")

    all_ok = True
    for model, prefix in _MODELS:
        expected = _MODEL_DIM[model]
        actual, err = await probe(model, prefix)

        if err:
            status = f"[red]FAIL[/red] {err[:60]}"
            dim_cell = "[red]—[/red]"
            all_ok = False
        elif actual != expected:
            status = f"[yellow]DIM MISMATCH[/yellow]"
            dim_cell = f"[yellow]{actual}[/yellow]"
            all_ok = False
        else:
            status = "[green]OK[/green]"
            dim_cell = str(actual)

        table.add_row(
            model,
            prefix or "",
            str(expected),
            dim_cell,
            status,
        )

    console.print(table)
    if all_ok:
        console.print("\n[bold green]All models healthy — ready to index.[/bold green]")
    else:
        console.print("\n[bold red]One or more models failed. Fix before indexing.[/bold red]")


if __name__ == "__main__":
    asyncio.run(run())
