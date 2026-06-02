# Curator — Agent Instructions

Location: `/Users/bianders/vibe/curator-new`

## What This Is

A retrieval primitive for LinkedIn Learning courses. Takes a natural language training need query, returns top-k ranked courses. Not a curriculum planner — pure retrieval.

Pipeline: `IndexingPipeline` (offline, embeds courses → pgvector) + `CuratorPipeline` (online, embed query → retrieve → rerank).

## Current Status

- All 13 original tasks complete. **42 tests pass.**
- **36 embedding configs indexed** (9 models × 4 document_content fields): 13,063 courses for description/description_toc/llm_summary, 12,832 for transcript.
- First probe query run across all 9 models on `llm_summary` — see `memory/early_embedding_results.md`.
- Reranker smoke test done — bugs found and fixed locally, **not yet deployed to Caruana**.

## What Needs Doing Next (priority order)

1. **Deploy headwater fixes** — push headwater-server changes to Caruana, `uv sync`, restart; fix `llm-layerwise` transformers issue (see `memory/reranker.md`)
2. **Re-run reranker smoke test** — confirm all local models pass after restart
3. **Load annotation data into EvalQuery format** — parse xlsx at `data/annotations/English Top Competencies on-demand mapping_FEB.xlsx`, emit jsonl with `relevant_course_ids`
4. **Run Stage 1 eval** — Recall@30 across 36 embedding configs
5. **Run Stage 2 eval** — Precision@5 across reranker candidates on top 2-3 embedding configs
6. **Fix `runs/` path** — `Path("runs")` in `harness.py` and `evaluator.py` is CWD-relative; anchor via `__file__`

## Eval Strategy

**Stage 1 (Embedding eval):** Optimize for Recall@30. Best embedding config (document_content × embedding_model) from 36-config matrix. Golden dataset: 29 competencies from annotation xlsx — each competency = one query, listed course IDs = ground truth.

**Stage 2 (Reranker eval):** Optimize for Precision@5. Run only on top 2-3 embedding configs from Stage 1. 10 reranker models registered in headwater. See `memory/reranker.md` for model status.

## Key Architectural Rules

- **Postgres only** for pipeline operations. MongoDB confined to `database/` layer (kramer sync only).
- **Single postgres DB**: `curator` on Caruana (172.16.0.4)
- **Never use multiple `asyncio.run()` calls** in the same script — the pool is bound to the event loop.
- **HNSW, not IVFFlat** — no training pass needed, better recall at this scale.

## Headwater-Server Changes Not Yet Deployed

Modified in `embedding_model.py` (local only):
- `_bge_m3_handler`: batch_size=16; `_nomic_handler`: batch_size=32; `_gte_large_handler`: batch_size=32 (new method)
- `_get_handler`: added explicit match cases for bge-m3, nomic, gte-large
- Model eviction: removed `.cpu()` call to avoid race with in-flight inference
- `_TRUST_REMOTE_CODE_MODELS`: added `Alibaba-NLP/gte-large-en-v1.5`

## The 9 Embedding Models

| Short name | HF name | Dim |
|---|---|---|
| `bge-m3` | BAAI/bge-m3 | 1024 |
| `bge-base-en-v1.5` | BAAI/bge-base-en-v1.5 | 768 |
| `snowflake-arctic-embed-l` | Snowflake/snowflake-arctic-embed-l | 1024 |
| `gte-large-en-v1.5` | Alibaba-NLP/gte-large-en-v1.5 | 1024 |
| `all-mpnet-base-v2` | sentence-transformers/all-mpnet-base-v2 | 768 |
| `all-MiniLM-L6-v2` | sentence-transformers/all-MiniLM-L6-v2 | 384 |
| `nomic-embed-text-v1.5` | nomic-ai/nomic-embed-text-v1.5 | 768 |
| `e5-large-v2` | intfloat/e5-large-v2 | 1024 |
| `embeddinggemma-300m` | google/embeddinggemma-300m | 768 |
