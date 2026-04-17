# Curator

Curator is a retrieval and ranking system for LinkedIn Learning courses. It implements a multi-stage search architecture that combines semantic vector retrieval via pgvector with neural reranking to transform natural language training needs into precise course recommendations.

## Quick Start

### Installation

Curator uses `uv` for dependency management and requires a PostgreSQL instance with the `pgvector` extension.

```bash
# Install dependencies and project in editable mode
uv sync

# Initialize database tables
python scripts/sync_catalog.py --skip-enrich
```

### Basic Retrieval Example

The following example demonstrates how to configure and run the retrieval pipeline.

```python
import asyncio
from curator_new import CuratorConfig, CuratorPipeline

async def main():
    # Configure the pipeline strategy
    config = CuratorConfig(
        document_content="description_toc",
        embedding_model="intfloat/e5-large-v2",
        query_instruction_prefix="query:",
        document_instruction_prefix="passage:",
        reranker_model="bge",
        k=5
    )

    # Initialize and run
    curator = CuratorPipeline(config)
    results, timings = await curator.run("Intermediate Python for data science")

    for i, candidate in enumerate(results, 1):
        print(f"{i}. {candidate.course_title} (Score: {candidate.score:.4f})")

if __name__ == "__main__":
    asyncio.run(main())
```

## Architecture Overview

Curator operates in two distinct phases: an offline indexing pipeline and an online retrieval pipeline.

### 1. Indexing Pipeline (Offline)
The system flattens course metadata from MongoDB into a local PostgreSQL instance. It then generates synthetic documents—such as LLM-generated summaries or concatenated Tables of Contents—and embeds them into specialized `pgvector` tables.

*   **Catalog Sync**: `scripts/sync_catalog.py` migrates courses from MongoDB to Postgres.
*   **Enrichment**: Generates retrieval-optimized summaries using LLMs.
*   **Indexing**: `IndexingPipeline` processes courses in batches to generate embeddings for any of the 9 supported models.

### 2. Curator Pipeline (Online)
When a query is received, the system executes a two-stage retrieval process:
1.  **Stage 1 (Retrieval)**: The query is embedded and a cosine similarity search is performed against the configured `pgvector` table to identify the top `n` candidates.
2.  **Stage 2 (Reranking)**: The candidate pool is passed to a cross-encoder reranker (via the Headwater service) to refine the order and select the final top `k` results.

## Key Components

| Component | Description |
| :--- | :--- |
| `CuratorConfig` | A frozen Pydantic model defining all hyperparameters (models, k-factors, content variants). |
| `IndexingPipeline` | Orchestrates batch embedding and idempotent upserts to the vector store. |
| `CuratorPipeline` | Manages the query-time flow from embedding to final reranking. |
| `RunHarness` | Evaluation utility for executing batch queries and persisting results for analysis. |
| `EvalCap` | LLM-as-a-judge component that scores results against a multi-dimensional rubric. |

## Administrative Scripts

The project includes several CLI utilities for system maintenance and evaluation:

*   `scripts/sync_catalog.py`: Synchronizes course metadata and generates synthetic summaries.
*   `scripts/run_indexing.py`: Generates embeddings for all 36 possible configuration variants (9 models × 4 content types).
*   `scripts/eval_stage1.py`: Calculates Recall@K metrics across different embedding configurations.
*   `scripts/probe_query.py`: Interactive CLI tool to test raw vector similarity without reranking.
*   `scripts/smoke_reranker.py`: Validates connectivity and performance of the reranking service.

## Configuration Options

The `CuratorConfig` object supports the following primary parameters:

| Parameter | Options |
| :--- | :--- |
| `document_content` | `description`, `description_toc`, `transcript`, `llm_summary` |
| `embedding_model` | `e5-large-v2`, `nomic-embed-text-v1.5`, `bge-m3`, `all-MiniLM-L6-v2`, etc. |
| `reranker_model` | `bge`, `cohere`, `flash`, `colbert` |
| `n_results` | Number of candidates to retrieve in Stage 1 (default: 30) |
| `k` | Final number of courses to return after Reranking (default: 5) |

## Database Requirements

Curator requires PostgreSQL 16+ with the following setup:
*   `vector` extension installed and active.
*   A database named `curator` (configurable via `pool.py`).
*   Connectivity to the Headwater API for embedding and reranking services.
