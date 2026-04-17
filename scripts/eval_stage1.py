"""
Stage 1 eval: Recall@k across all 36 embedding configs (9 models × 4 content variants).

For each config, embeds every query and retrieves top-k candidates from pgvector.
Recall@k = |retrieved ∩ relevant| / |relevant|. Requires relevant_course_ids populated.

Usage:
    python scripts/eval_stage1.py                           # uses eval_queries.jsonl, k=30
    python scripts/eval_stage1.py --queries data/annotations/queries.jsonl
    python scripts/eval_stage1.py --k 20
    python scripts/eval_stage1.py --model intfloat/e5-large-v2  # single model
    python scripts/eval_stage1.py --content llm_summary         # single content variant
    python scripts/eval_stage1.py --out results/stage1.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING

from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from curator_new.database.embeddings import embed_query
from curator_new.database.pgvector import query_similar
from curator_new.curator.evals.models import EvalQuery

if TYPE_CHECKING:
    pass

logging.basicConfig(
    level=logging.WARNING,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
)

console = Console()

_PROJECT_ROOT = Path(__file__).parent.parent

# Mirrors run_indexing.py — must stay in sync with how docs were indexed.
# (model, query_instruction_prefix)
_MODELS: list[tuple[str, str | None]] = [
    ("sentence-transformers/all-MiniLM-L6-v2",  None),
    ("sentence-transformers/all-mpnet-base-v2",  None),
    ("intfloat/e5-large-v2",                     "query:"),
    ("nomic-ai/nomic-embed-text-v1.5",            "search_query:"),
    ("google/embeddinggemma-300m",                None),
    ("BAAI/bge-m3",                              None),
    ("BAAI/bge-base-en-v1.5",                     "Represent this sentence for searching relevant passages:"),
    ("Snowflake/snowflake-arctic-embed-l",         "Represent this sentence for searching relevant passages:"),
    ("Alibaba-NLP/gte-large-en-v1.5",             None),
]

_CONTENT_VARIANTS = ["description", "description_toc", "transcript", "llm_summary"]


def _short(model: str) -> str:
    return model.split("/")[-1]


def load_queries(path: Path) -> list[EvalQuery]:
    queries = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        q = EvalQuery.model_validate_json(line)
        if q.relevant_course_ids:
            queries.append(q)
    return queries


async def run(
    queries_path: Path,
    k: int,
    model_filter: str | None,
    content_filter: str | None,
    out_path: Path | None,
) -> None:
    queries = load_queries(queries_path)
    if not queries:
        console.print("[red]No queries with relevant_course_ids found. Populate the jsonl first.[/red]")
        return

    console.print(f"Loaded [bold]{len(queries)}[/bold] queries with ground truth.")

    models = [m for m in _MODELS if model_filter is None or m[0] == model_filter]
    contents = [c for c in _CONTENT_VARIANTS if content_filter is None or c == content_filter]

    if not models:
        console.print(f"[red]No model matched: {model_filter!r}[/red]")
        return
    if not contents:
        console.print(f"[red]No content variant matched: {content_filter!r}[/red]")
        return

    console.rule(f"[bold]Stage 1: Recall@{k} — {len(models)} models × {len(contents)} content variants[/bold]")

    # Embed each query once per model (embedding is model-specific, not content-specific)
    console.print("Embedding queries...")
    embeddings: dict[str, dict[str, list[float]]] = {}  # model -> query_id -> vector
    for model, prefix in models:
        short = _short(model)
        console.print(f"  [{short}]")
        embeddings[model] = {}
        for q in queries:
            vec = await embed_query(q.query, model, prefix)
            embeddings[model][q.query_id] = vec

    # Retrieve and score all 36 (or filtered) configs
    records: list[dict] = []

    for model, _ in models:
        short = _short(model)
        for content in contents:
            per_query: list[dict] = []
            for q in queries:
                assert q.relevant_course_ids is not None
                vec = embeddings[model][q.query_id]
                hits = await query_similar(vec, content, model, n_results=k)
                retrieved_ids = {row["course_admin_id"] for row in hits}
                relevant_ids = q.relevant_course_ids
                hits_in_relevant = retrieved_ids & relevant_ids
                recall = len(hits_in_relevant) / len(relevant_ids)
                per_query.append({
                    "query_id": q.query_id,
                    "query": q.query,
                    "n_relevant": len(relevant_ids),
                    "n_retrieved": len(retrieved_ids),
                    "n_hits": len(hits_in_relevant),
                    f"recall_at_{k}": recall,
                })

            recall_values = [r[f"recall_at_{k}"] for r in per_query]
            record = {
                "embedding_model": model,
                "document_content": content,
                f"mean_recall_at_{k}": mean(recall_values),
                "min_recall": min(recall_values),
                "max_recall": max(recall_values),
                "per_query": per_query,
            }
            records.append(record)
            console.print(
                f"  {short:<40} {content:<18} "
                f"recall@{k}={mean(recall_values):.3f}  "
                f"(min={min(recall_values):.3f} max={max(recall_values):.3f})"
            )

    # Sort by mean recall descending
    records.sort(key=lambda r: r[f"mean_recall_at_{k}"], reverse=True)

    # Print summary table
    table = Table(title=f"Stage 1 — Recall@{k} (ranked)", show_lines=False)
    table.add_column("Rank", style="dim", width=5)
    table.add_column("Model", no_wrap=True)
    table.add_column("Content", no_wrap=True)
    table.add_column(f"Mean R@{k}", justify="right")
    table.add_column("Min", justify="right")
    table.add_column("Max", justify="right")

    for i, r in enumerate(records, 1):
        mean_r = r[f"mean_recall_at_{k}"]
        color = "green" if mean_r >= 0.8 else ("yellow" if mean_r >= 0.5 else "red")
        table.add_row(
            str(i),
            _short(r["embedding_model"]),
            r["document_content"],
            f"[{color}]{mean_r:.3f}[/{color}]",
            f"{r['min_recall']:.3f}",
            f"{r['max_recall']:.3f}",
        )

    console.print(table)

    # Save results
    if out_path is None:
        runs_dir = _PROJECT_ROOT / "runs"
        runs_dir.mkdir(exist_ok=True)
        out_path = runs_dir / f"stage1_recall_at_{k}.jsonl"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    console.print(f"\nResults saved to [bold]{out_path}[/bold]")


def main() -> None:
    default_queries = _PROJECT_ROOT / "eval_queries.jsonl"

    parser = argparse.ArgumentParser(description="Stage 1 eval: Recall@k across 36 embedding configs.")
    parser.add_argument("--queries", type=Path, default=default_queries, help="Path to eval queries jsonl.")
    parser.add_argument("--k", type=int, default=30, help="Number of candidates to retrieve (default: 30).")
    parser.add_argument("--model", default=None, help="Restrict to a single model (full HF name).")
    parser.add_argument("--content", default=None, choices=_CONTENT_VARIANTS, help="Restrict to one content variant.")
    parser.add_argument("--out", type=Path, default=None, help="Output jsonl path (default: runs/stage1_recall_at_k.jsonl).")
    args = parser.parse_args()

    asyncio.run(run(args.queries, args.k, args.model, args.content, args.out))


if __name__ == "__main__":
    main()
