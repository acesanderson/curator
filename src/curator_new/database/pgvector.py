from __future__ import annotations

from typing import TYPE_CHECKING

from curator_new.database.pool import get_pool

if TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

_MODEL_TABLE: dict[str, str] = {
    "sentence-transformers/all-MiniLM-L6-v2":  "emb_all_minilm_l6_v2",
    "sentence-transformers/all-mpnet-base-v2":  "emb_all_mpnet_base_v2",
    "intfloat/e5-large-v2":                    "emb_e5_large_v2",
    "nomic-ai/nomic-embed-text-v1.5":           "emb_nomic_embed_text_v1_5",
    "google/embeddinggemma-300m":               "emb_embeddinggemma_300m",
    "BAAI/bge-m3":                             "emb_bge_m3",
    "BAAI/bge-base-en-v1.5":                   "emb_bge_base_en_v1_5",
    "Snowflake/snowflake-arctic-embed-l":       "emb_snowflake_arctic_embed_l",
    "Alibaba-NLP/gte-large-en-v1.5":           "emb_gte_large_en_v1_5",
}

_MODEL_DIM: dict[str, int] = {
    "sentence-transformers/all-MiniLM-L6-v2":  384,
    "sentence-transformers/all-mpnet-base-v2":  768,
    "intfloat/e5-large-v2":                    1024,
    "nomic-ai/nomic-embed-text-v1.5":           768,
    "google/embeddinggemma-300m":               768,
    "BAAI/bge-m3":                             1024,
    "BAAI/bge-base-en-v1.5":                   768,
    "Snowflake/snowflake-arctic-embed-l":       1024,
    "Alibaba-NLP/gte-large-en-v1.5":           1024,
}


def _table(embedding_model: str) -> str:
    try:
        return _MODEL_TABLE[embedding_model]
    except KeyError:
        raise ValueError(f"Unknown embedding model: {embedding_model!r}")


# ---------------------------------------------------------------------------
# Table setup
# ---------------------------------------------------------------------------


async def setup_table(embedding_model: str, dbname: str = "curator") -> None:
    """
    Create the embedding table and HNSW index for a single model if they don't exist.
    Safe to call repeatedly — all DDL is IF NOT EXISTS.
    """
    table = _table(embedding_model)
    dim = _MODEL_DIM[embedding_model]
    sql = f"""
    CREATE EXTENSION IF NOT EXISTS vector;

    CREATE TABLE IF NOT EXISTS {table} (
        course_admin_id  INTEGER       NOT NULL,
        document_content TEXT          NOT NULL,
        embedding        vector({dim}) NOT NULL,
        indexed_at       TIMESTAMPTZ   DEFAULT NOW(),
        PRIMARY KEY (course_admin_id, document_content)
    );

    CREATE INDEX IF NOT EXISTS {table}_hnsw_idx
        ON {table}
        USING hnsw (embedding vector_cosine_ops);
    """
    pool = await get_pool(dbname=dbname)
    async with pool.acquire() as conn:
        await conn.execute(sql)


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------


async def upsert_embeddings_batch(
    course_ids: list[int],
    document_content: str,
    embedding_model: str,
    embeddings: list[list[float]],
    dbname: str = "curator",
) -> None:
    """
    Batch-upsert embeddings for a list of courses.

    course_ids and embeddings must be the same length and aligned by position.
    On conflict (same primary key), replaces the existing embedding.
    Safe to re-run — fully idempotent.
    """
    table = _table(embedding_model)
    sql = f"""
    INSERT INTO {table} (course_admin_id, document_content, embedding)
    VALUES ($1, $2, $3::vector)
    ON CONFLICT (course_admin_id, document_content)
    DO UPDATE SET
        embedding  = EXCLUDED.embedding,
        indexed_at = NOW()
    """
    rows = [
        (cid, document_content, str(emb))
        for cid, emb in zip(course_ids, embeddings)
    ]
    pool = await get_pool(dbname=dbname)
    async with pool.acquire() as conn:
        await conn.executemany(sql, rows)


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------


async def query_similar(
    query_embedding: list[float],
    document_content: str,
    embedding_model: str,
    n_results: int = 30,
    dbname: str = "curator",
) -> list[dict]:
    """
    Return the top n_results courses by cosine similarity to query_embedding,
    filtered to the given (document_content, embedding_model) index variant.

    Returns a list of dicts with keys:
        course_admin_id : int
        similarity      : float  (0–1, higher is more similar)
    """
    table = _table(embedding_model)
    pool = await get_pool(dbname=dbname)
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"""
            SELECT
                course_admin_id,
                1 - (embedding <=> $1::vector) AS similarity
            FROM {table}
            WHERE document_content = $2
            ORDER BY embedding <=> $1::vector
            LIMIT $3
            """,
            str(query_embedding),
            document_content,
            n_results,
        )
    return [dict(row) for row in rows]


async def count_indexed(
    document_content: str,
    embedding_model: str,
    dbname: str = "curator",
) -> int:
    """Return the number of courses indexed under a given config combination."""
    table = _table(embedding_model)
    pool = await get_pool(dbname=dbname)
    async with pool.acquire() as conn:
        result = await conn.fetchval(
            f"SELECT COUNT(*) FROM {table} WHERE document_content = $1",
            document_content,
        )
    return result
