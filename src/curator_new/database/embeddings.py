from __future__ import annotations

from typing import TYPE_CHECKING

from headwater_client.client.headwater_client_async import HeadwaterAsyncClient
from headwater_api.classes import EmbeddingsRequest, ChromaBatch, QuickEmbeddingRequest

if TYPE_CHECKING:
    pass


async def embed_query(text: str, model: str, instruction_prefix: str | None = None) -> list[float]:
    """
    Generate a single embedding vector for a query string.
    Used at retrieval time (CuratorPipeline._retrieve).

    Prepends instruction_prefix to text before embedding if provided
    (e.g. "query:" for E5, "search_query:" for Nomic).

    Uses QuickEmbeddingRequest — single text, minimal overhead.
    """
    if instruction_prefix:
        text = f"{instruction_prefix} {text}"
    async with HeadwaterAsyncClient() as client:
        response = await client.embeddings.quick_embedding(
            QuickEmbeddingRequest(query=text, model=model)
        )
    return response.embedding


async def embed_documents(
    course_ids: list[int],
    documents: list[str],
    model: str,
    instruction_prefix: str | None = None,
) -> list[list[float]]:
    """
    Batch-embed a list of course documents for indexing.
    Used at index time (IndexingPipeline).

    Prepends instruction_prefix to each document if provided
    (e.g. "passage:" for E5, "search_document:" for Nomic).

    course_ids and documents must be the same length and aligned by position.
    Uses EmbeddingsRequest with ChromaBatch — batch processing, server-side efficiency.
    """
    if instruction_prefix:
        documents = [f"{instruction_prefix} {doc}" for doc in documents]

    batch = ChromaBatch(
        ids=[str(cid) for cid in course_ids],
        documents=documents,
    )
    async with HeadwaterAsyncClient() as client:
        response = await client.embeddings.generate_embeddings(
            EmbeddingsRequest(model=model, batch=batch)
        )
    return response.embeddings
