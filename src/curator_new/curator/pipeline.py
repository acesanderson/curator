"""
Core retrieval and ranking pipeline for LinkedIn Learning course recommendations in Curator.

This module provides two complementary pipelines: IndexingPipeline handles the offline preparation
of course embeddings for semantic search, while CuratorPipeline orchestrates the online query flow
of embedding → vector retrieval → neural reranking. Together they form the complete course
recommendation system, transforming training needs into ranked course candidates.

CuratorPipeline validates its configuration and index state at construction time, then processes
queries through three stages: embedding the query string using the configured model, retrieving
the top n_results candidates via pgvector cosine similarity, and reranking the pool down to
top-k results using the Headwater reranker service. IndexingPipeline handles the prerequisite
work of generating synthetic documents per course (description, description+TOC, or LLM summary),
embedding them in batches, and persisting to pgvector in an idempotent manner.

Usage:
```python
# Index courses once per (document_content, embedding_model) config variant
config = CuratorConfig(document_content="description_toc", embedding_model="e5-large-v2", ...)
indexer = IndexingPipeline(config)
await indexer.run(course_ids=[1001, 1002, ...])

# Then run queries against the indexed corpus
curator = CuratorPipeline(config)
ranked_courses = await curator.run("machine learning fundamentals")
```
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import time
from typing import TYPE_CHECKING

from headwater_api.classes import RerankDocument, RerankRequest
from headwater_client.client.headwater_client_async import HeadwaterAsyncClient

from curator_new.curator.evals.models import (
    CourseCandidate,
    CuratorConfig,
    CuratorIndexError,
)
from curator_new.database.courses import fetch_course, fetch_courses_by_ids
from curator_new.database.embeddings import embed_documents, embed_query
from curator_new.database.pgvector import count_indexed, query_similar, upsert_embeddings_batch

if TYPE_CHECKING:
    from curator_new.database.courses import PostgresCourse

logger = logging.getLogger("curator")

_INDEX_BATCH_SIZE = 256


class IndexingPipeline:
    """
    Offline pipeline. Generates a document per course, embeds it, upserts to pgvector.
    Run once per (document_content, embedding_model) variant before CuratorPipeline queries.
    """

    def __init__(self, config: CuratorConfig) -> None:
        self.config = config

    async def run(self, course_ids: list[int]) -> None:
        """
        Generate, embed, and index a synthetic document for each course_admin_id.

        Raises ValueError if course_ids is empty.
        Raises ValueError if any course_id is not found in the courses table.
        Raises ValueError if the required field for document_content is empty.
        Raises immediately on headwater failure.
        Safe to re-run (upserts are idempotent for content, indexed_at will differ).
        """
        if not course_ids:
            raise ValueError("course_ids is empty — nothing to index")

        logger.info(
            "IndexingPipeline.run started",
            extra={
                "total": len(course_ids),
                "embedding_model": self.config.embedding_model,
                "document_content": self.config.document_content,
            },
        )

        include_transcript = self.config.document_content == "transcript"

        # Process in batches: one postgres fetch → one headwater call → one upsert per iteration.
        # Keeps memory bounded — important for transcripts (~150KB each).
        for start in range(0, len(course_ids), _INDEX_BATCH_SIZE):
            batch_ids = course_ids[start : start + _INDEX_BATCH_SIZE]
            t = time.monotonic()

            courses = await fetch_courses_by_ids(batch_ids, include_transcript=include_transcript)
            course_map = {c.course_admin_id: c for c in courses}

            batch_docs = []
            for cid in batch_ids:
                course = course_map.get(cid)
                if course is None:
                    raise ValueError(f"Course {cid} not found in courses table")
                batch_docs.append(self._generate_document_from_course(course))

            embeddings = await embed_documents(
                batch_ids,
                batch_docs,
                self.config.embedding_model,
                self.config.document_instruction_prefix,
            )

            await upsert_embeddings_batch(
                batch_ids,
                self.config.document_content,
                self.config.embedding_model,
                embeddings,
            )

            logger.info(
                "Batch indexed",
                extra={
                    "batch_start": start,
                    "batch_end": start + len(batch_ids),
                    "elapsed_seconds": time.monotonic() - t,
                },
            )

        logger.info(
            "IndexingPipeline.run complete",
            extra={"total_indexed": len(course_ids)},
        )

    def _generate_document_from_course(self, course: PostgresCourse) -> str:
        """
        Produce the text that will be embedded for this course.
        Raises ValueError if the required field is empty.
        """
        cid = course.course_admin_id

        if self.config.document_content == "description":
            if not course.course_description:
                raise ValueError(f"Course {cid} has empty course_description — cannot index")
            return course.course_description

        if self.config.document_content == "description_toc":
            if not course.course_description:
                raise ValueError(f"Course {cid} has empty course_description — cannot index")
            return f"{course.course_description}\n\n{course.course_toc}"

        if self.config.document_content == "transcript":
            if not course.course_transcript:
                raise ValueError(f"Course {cid} has empty course_transcript — cannot index")
            return course.course_transcript

        if self.config.document_content == "llm_summary":
            if not course.synthetic_summary:
                raise ValueError(f"Course {cid} has no synthetic_summary — cannot index")
            return course.synthetic_summary

        raise ValueError(f"Unknown document_content: {self.config.document_content!r}")


class CuratorPipeline:
    """
    Online pipeline. Takes a query string, retrieves candidates, reranks, returns top-k.
    Validates config at construction time. Raises before any query is attempted.
    """

    def __init__(self, config: CuratorConfig) -> None:
        self.config = config

        if config.n_results < config.k:
            raise ValueError(
                f"n_results ({config.n_results}) must be >= k ({config.k})"
            )
        if config.query_strategy == "hyde":
            if config.hyde_model is None:
                raise ValueError("hyde_model is required when query_strategy='hyde'")
            if config.hyde_prompt_variant is None:
                raise ValueError(
                    "hyde_prompt_variant is required when query_strategy='hyde'"
                )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            indexed_count = ex.submit(
                asyncio.run,
                count_indexed(config.document_content, config.embedding_model),
            ).result()
        if indexed_count == 0:
            raise CuratorIndexError(
                f"No courses indexed for embedding_model={config.embedding_model!r}, "
                f"document_content={config.document_content!r}. "
                "Run IndexingPipeline.run() first."
            )

    async def run(self, query: str) -> tuple[list[CourseCandidate], dict[str, float]]:
        """
        Embed query → retrieve → rerank → return (top config.k candidates, stage_timings).

        stage_timings keys: "embedding", "retrieval", "reranking" (wall-clock seconds each).
        Returns up to k results ordered by descending score.
        Raises ValueError if any course_admin_id from pgvector is absent from the courses table.
        """
        config = self.config

        logger.info(
            "CuratorPipeline.run called",
            extra={"query": query[:80], "config_id": config.config_id},
        )

        t = time.monotonic()
        embedding = await embed_query(query, config.embedding_model, config.query_instruction_prefix)
        embedding_seconds = time.monotonic() - t

        t = time.monotonic()
        raw_candidates = await self._retrieve_with_embedding(embedding)
        retrieval_seconds = time.monotonic() - t
        logger.info(
            "Retrieval complete",
            extra={"pool_size": len(raw_candidates), "retrieval_seconds": retrieval_seconds},
        )

        t = time.monotonic()
        results = await self._rerank(raw_candidates, query)
        reranking_seconds = time.monotonic() - t
        logger.info(
            "Reranking complete",
            extra={"result_count": len(results), "reranking_seconds": reranking_seconds},
        )

        stage_timings = {
            "embedding": embedding_seconds,
            "retrieval": retrieval_seconds,
            "reranking": reranking_seconds,
        }
        logger.info(
            "CuratorPipeline.run complete",
            extra={
                "config_id": config.config_id,
                "result_count": len(results),
                "total_seconds": sum(stage_timings.values()),
            },
        )

        return results, stage_timings

    async def _retrieve_with_embedding(self, embedding: list[float]) -> list[CourseCandidate]:
        """
        Run cosine similarity search using a pre-computed embedding, load course titles.
        Raises ValueError if any returned course_admin_id is absent from the courses table.
        """
        rows = await query_similar(
            query_embedding=embedding,
            document_content=self.config.document_content,
            embedding_model=self.config.embedding_model,
            n_results=self.config.n_results,
        )

        course_ids = [r["course_admin_id"] for r in rows]
        courses: list[PostgresCourse | None] = await asyncio.gather(
            *[fetch_course(cid) for cid in course_ids]
        )

        for cid, course in zip(course_ids, courses):
            if course is None:
                raise ValueError(
                    f"course_admin_id {cid} returned by pgvector not found in courses table "
                    "— run sync_catalog to reconcile"
                )

        title_map = {c.course_admin_id: c.course_title for c in courses}  # type: ignore[union-attr]

        return [
            CourseCandidate(
                course_admin_id=r["course_admin_id"],
                course_title=title_map[r["course_admin_id"]],
                score=r["similarity"],
            )
            for r in rows
        ]

    async def _rerank(
        self,
        candidates: list[CourseCandidate],
        query: str,
    ) -> list[CourseCandidate]:
        """
        Score all candidates against the query using the headwater reranker.
        Returns top config.k candidates ordered by descending score.
        """
        rerank_texts = await self._build_rerank_texts(candidates)

        documents = [
            RerankDocument(text=text, id=c.course_admin_id)
            for c, text in zip(candidates, rerank_texts)
        ]

        request = RerankRequest(
            query=query,
            documents=documents,
            model_name=self.config.reranker_model,
            k=self.config.k,
        )

        async with HeadwaterAsyncClient() as client:
            response = await client.reranker.rerank(request)

        score_map = {int(r.document.id): r.score for r in response.results}

        results = [
            CourseCandidate(
                course_admin_id=c.course_admin_id,
                course_title=c.course_title,
                score=score_map[c.course_admin_id],
            )
            for c in candidates
            if c.course_admin_id in score_map
        ]
        results.sort(key=lambda c: c.score, reverse=True)
        return results

    async def _build_rerank_texts(self, candidates: list[CourseCandidate]) -> list[str]:
        """
        Load the reranking document text for each candidate from the courses table.
        """
        field = self.config.rerank_document_field
        course_ids = [c.course_admin_id for c in candidates]
        courses: list[PostgresCourse | None] = await asyncio.gather(
            *[fetch_course(cid) for cid in course_ids]
        )
        course_map = {c.course_admin_id: c for c in courses if c is not None}

        texts = []
        for candidate in candidates:
            course = course_map.get(candidate.course_admin_id)
            if course is None:
                texts.append(candidate.course_title)
                continue
            if field == "course_description":
                texts.append(course.course_description or candidate.course_title)
            elif field == "course_toc":
                texts.append(course.course_toc or candidate.course_title)
            else:
                texts.append(course.course_toc_verbose or candidate.course_title)

        return texts
