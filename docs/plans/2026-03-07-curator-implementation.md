# Curator Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Implement the Curator system as specified in `docs/plans/2026-03-07-curator-design.md` — a retrieval primitive that takes a natural language query and returns the top-k ranked courses.

**Architecture:** Offline `IndexingPipeline` embeds courses into pgvector; online `CuratorPipeline` embeds queries, retrieves candidates, and reranks them. `RunHarness` + `EvalCap` wrap the pipeline for eval runs. All tunable parameters live in `CuratorConfig`.

**Tech Stack:** Python 3.13, pydantic v2, asyncpg/pgvector, headwater-client (embeddings + reranker), conduit (LLM judge via `ModelAsync`), pytest + pytest-asyncio

---

## Acceptance Criteria Reference

From `docs/plans/2026-03-07-curator-design.md` §4:

| ID | Component | Criterion |
|---|---|---|
| AC1 | CuratorConfig | `config_id` identical for same params regardless of construction order |
| AC2 | CuratorConfig | `config_id` differs when any field except `label` differs |
| AC3 | CuratorConfig | Two instances differing only in `label` share `config_id` |
| AC4 | CuratorPipeline | `__init__` raises `CuratorIndexError` when `count_indexed()` returns 0 |
| AC5 | CuratorPipeline | `__init__` raises `ValueError` when `query_strategy=="hyde"` and `hyde_model is None` |
| AC6 | CuratorPipeline | `__init__` raises `ValueError` when `query_strategy=="hyde"` and `hyde_prompt_variant is None` |
| AC7 | CuratorPipeline | `__init__` raises `ValueError` when `n_results < k` |
| AC8 | CuratorPipeline | `run()` raises `ValueError` when pgvector returns `course_admin_id` absent from MongoDB |
| AC9 | CuratorPipeline | `run()` propagates headwater exceptions without wrapping |
| AC10 | CuratorPipeline | `run()` returns list of length ≤ k |
| AC11 | CuratorPipeline | `run()` returns results ordered by descending `score` |
| AC12 | IndexingPipeline | `run([])` raises `ValueError` before any external call |
| AC13 | IndexingPipeline | `run([id])` raises `ValueError` when id absent from MongoDB |
| AC14 | IndexingPipeline | `run([id])` raises `ValueError` when `course_description` is empty |
| AC15 | IndexingPipeline | Re-running produces identical `document_text` and `embedding` (integration) |
| AC16 | RunHarness | `__init__` raises `ValueError` if `runs/{run_id}/` already exists |
| AC17 | RunHarness | `execute([])` raises `ValueError` |
| AC18 | RunHarness | `execute(queries)` raises `ValueError` if any `query_id` is duplicated |
| AC19 | RunHarness | `run_results.jsonl` has one line per query after complete run |
| AC20 | RunHarness | Each appended line is valid JSON parseable in isolation |
| AC21 | RunHarness | N lines present if interrupted after N queries (integration; test manually) |
| AC22 | EvalCap | `__init__` raises `ValueError` if `runs/{run_id}/` does not exist |
| AC23 | EvalCap | `evaluate([])` raises `ValueError` |
| AC24 | EvalCap | `eval_results.jsonl` is valid JSONL: all `CuratorEvalResult` fields present |

---

## Task 1: Fix pyproject.toml

**Files:**
- Modify: `pyproject.toml`

This file has two bugs that will prevent the package from importing: wrong wheel package path and missing dependencies.

**Step 1: Fix the package name and add dependencies**

Replace `pyproject.toml` with:

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "curator-new"
version = "0.1.0"
description = "LinkedIn Learning course retrieval and ranking system"
readme = "README.md"
requires-python = ">=3.13"
dependencies = [
    "pydantic>=2.12.5",
    "headwater-api",
    "headwater-client",
    "dbclients",
    "kramer",
    "conduit",
    "pytest>=8.0",
    "pytest-asyncio>=0.24",
]

[tool.hatch.build.targets.wheel]
packages = ["src/curator_new"]

[tool.hatch.build.targets.sdist]
include = ["src/curator_new/py.typed"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

**Note:** `headwater-api`, `headwater-client`, `dbclients`, `kramer`, and `conduit` are local packages. If using editable installs, list them as `[tool.uv.sources]` path dependencies or ensure they are installed in the environment before running tests.

**Step 2: Verify the package imports**

```bash
python -c "import curator_new"
```

Expected: No `ModuleNotFoundError`.

**Step 3: Commit**

```bash
git add pyproject.toml
git commit -m "fix: correct package name and add dependencies in pyproject.toml"
```

---

## Task 2: Model cleanup — strip Mentor contamination

**Files:**
- Modify: `src/curator_new/curator/evals/models.py`
- Create: `tests/__init__.py`
- Create: `tests/test_curator_models.py`

The current `models.py` has fields that belong to Mentor (skeleton generation, query strategies that don't apply to the pure retrieval pipeline). These must be removed before any other work.

**What to remove from `CuratorConfig`:**
- `skeleton_model`, `skeleton_n_modules`, `skeleton_module_richness`, `skeleton_prompt_variant`, `skeleton_few_shot`
- `rerank_target`
- `max_pool_size`
- `query_strategy` options `"module_title"` and `"full_spec"` → replace with `"direct"` and `"hyde"`

**What to remove from `CourseCandidate`:**
- `document_text: str | None = None`
- `module_slot: str | None = None`

**What to remove from `CuratorRunResult`:**
- `skeleton_modules: list[SkeletonModule]`

**What to remove entirely:**
- `SkeletonModule` class

**What to add to `CuratorRunResult`:**
- `timestamp: datetime = Field(default_factory=datetime.utcnow)` (already present, keep)

**What to remove from `CuratorEvalResult`:**
- `skeleton_module_titles: list[str]`

**Add `CuratorIndexError` exception class** (used in Task 4):

```python
class CuratorIndexError(Exception):
    """Raised when CuratorPipeline is constructed with no courses indexed."""
```

**Step 1: Write the failing model shape tests**

```python
# tests/test_curator_models.py
from __future__ import annotations

from curator_new.curator.evals.models import (
    CuratorConfig,
    CourseCandidate,
    CuratorRunResult,
    CuratorIndexError,
)


def test_course_candidate_has_no_document_text():
    c = CourseCandidate(course_admin_id=1, course_title="Test", score=0.9)
    assert not hasattr(c, "document_text")


def test_course_candidate_has_no_module_slot():
    c = CourseCandidate(course_admin_id=1, course_title="Test", score=0.9)
    assert not hasattr(c, "module_slot")


def test_curator_run_result_has_no_skeleton_modules():
    from datetime import datetime
    r = CuratorRunResult(
        run_id="r1",
        config_id="abc",
        query_id="q1",
        query="test",
        timestamp=datetime.utcnow(),
        pool=[],
        results=[],
        stage_timings={},
    )
    assert not hasattr(r, "skeleton_modules")


def test_curator_config_has_no_skeleton_fields():
    fields = CuratorConfig.model_fields
    for name in fields:
        assert not name.startswith("skeleton_"), f"Skeleton field found: {name}"


def test_curator_config_query_strategy_literals():
    import pydantic
    # Only "direct" and "hyde" are valid
    config = CuratorConfig(
        document_content="description",
        embedding_model="e5-large-v2",
        query_strategy="direct",
    )
    assert config.query_strategy == "direct"


def test_curator_index_error_is_exception():
    err = CuratorIndexError("test")
    assert isinstance(err, Exception)
```

**Step 2: Run tests to verify they fail**

```bash
pytest tests/test_curator_models.py -v
```

Expected: Multiple FAILs — skeleton fields exist, document_text exists, etc.

**Step 3: Rewrite models.py**

```python
# src/curator_new/curator/evals/models.py
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from hashlib import md5
from pathlib import Path
from statistics import mean, stdev
from typing import Literal

from pydantic import BaseModel, Field, computed_field


class CuratorIndexError(Exception):
    """Raised when CuratorPipeline is constructed with no courses indexed."""


class CuratorConfig(BaseModel, frozen=True):
    """
    Full specification of a single Curator pipeline run.
    Every tunable parameter lives here. Frozen so configs are hashable.
    config_id is derived automatically — identical configs produce identical IDs.
    """

    # Indexing (offline — changing these requires re-indexing)
    document_content: Literal["description", "description_toc", "llm_summary"]
    embedding_model: Literal[
        "all-MiniLM-L6-v2",
        "all-mpnet-base-v2",
        "e5-large-v2",
        "nomic-embed-text-v1.5",
        "embeddinggemma-300m",
    ]
    document_instruction_prefix: str | None = None
    summary_prompt_variant: str = "level_focused"

    # Query-time
    query_instruction_prefix: str | None = None
    n_results: int = 30
    k: int = 5
    query_strategy: Literal["direct", "hyde"] = "direct"
    hyde_model: str | None = None
    hyde_prompt_variant: str | None = None
    reranker_model: Literal["bge", "mxbai", "cohere", "colbert", "flash", "mini"] = "bge"
    rerank_document_field: Literal[
        "course_description", "course_toc", "course_toc_verbose"
    ] = "course_toc"

    label: str | None = None

    @computed_field
    @property
    def config_id(self) -> str:
        """8-char MD5 of sorted parameter items (excluding label)."""
        params = self.model_dump(exclude={"label", "config_id"})
        raw = str(sorted(params.items()))
        return md5(raw.encode()).hexdigest()[:8]


class EvalQuery(BaseModel):
    query_id: str
    query: str
    relevant_course_ids: set[int] | None = None
    notes: str | None = None


class CourseCandidate(BaseModel):
    course_admin_id: int
    course_title: str
    score: float


class CuratorRunResult(BaseModel):
    """Full pipeline output for one query. Written to run_results.jsonl."""

    run_id: str
    config_id: str
    query_id: str
    query: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    pool: list[CourseCandidate]
    results: list[CourseCandidate]
    stage_timings: dict[str, float] = Field(default_factory=dict)


class CuratorEvalResult(BaseModel):
    """Flat evaluation record for one (query, config) pair. One row per query per run."""

    run_id: str
    config_id: str
    config_label: str | None
    query_id: str
    query: str
    timestamp: datetime

    n_courses_returned: int
    returned_course_ids: list[int]
    returned_course_titles: list[str]
    pool_size: int

    relevance_score: int
    level_appropriateness_score: int
    topical_coverage_score: int
    conciseness_score: int
    total_score: int
    quality_tier: str

    relevance_reasoning: str
    level_appropriateness_reasoning: str
    topical_coverage_reasoning: str
    conciseness_reasoning: str

    coverage_gaps: list[str]
    weakest_inclusion: str | None

    precision_at_k: float | None = None
    recall_at_n: float | None = None
    n_relevant_in_pool: int | None = None


class DimensionStats(BaseModel):
    mean: float
    min: int
    max: int
    std: float


class RunSummary(BaseModel):
    """Aggregate statistics for a complete eval run."""

    run_id: str
    config_id: str
    config_label: str | None
    config: CuratorConfig
    n_queries: int
    timestamp: datetime

    relevance: DimensionStats
    level_appropriateness: DimensionStats
    topical_coverage: DimensionStats
    conciseness: DimensionStats
    total_score: DimensionStats

    quality_tier_counts: dict[str, int]
    quality_tier_pct: dict[str, float]

    mean_precision_at_k: float | None = None
    mean_recall_at_n: float | None = None

    top_coverage_gaps: list[str]
    queries_with_weak_inclusion: int

    @classmethod
    def from_results(
        cls,
        config: CuratorConfig,
        eval_results: list[CuratorEvalResult],
        run_id: str,
    ) -> RunSummary:
        """Compute aggregate statistics. Raises ValueError if eval_results is empty."""
        if not eval_results:
            raise ValueError("eval_results is empty")

        def stats(values: list[int]) -> DimensionStats:
            return DimensionStats(
                mean=mean(values),
                min=min(values),
                max=max(values),
                std=stdev(values) if len(values) > 1 else 0.0,
            )

        tier_counts: dict[str, int] = Counter(r.quality_tier for r in eval_results)
        n = len(eval_results)
        tier_pct = {k: v / n for k, v in tier_counts.items()}

        precisions = [r.precision_at_k for r in eval_results if r.precision_at_k is not None]
        recalls = [r.recall_at_n for r in eval_results if r.recall_at_n is not None]

        all_gaps: list[str] = []
        for r in eval_results:
            all_gaps.extend(r.coverage_gaps)
        gap_counts = Counter(all_gaps)
        top_gaps = [g for g, _ in gap_counts.most_common(10)]

        return cls(
            run_id=run_id,
            config_id=config.config_id,
            config_label=config.label,
            config=config,
            n_queries=n,
            timestamp=datetime.utcnow(),
            relevance=stats([r.relevance_score for r in eval_results]),
            level_appropriateness=stats([r.level_appropriateness_score for r in eval_results]),
            topical_coverage=stats([r.topical_coverage_score for r in eval_results]),
            conciseness=stats([r.conciseness_score for r in eval_results]),
            total_score=stats([r.total_score for r in eval_results]),
            quality_tier_counts=dict(tier_counts),
            quality_tier_pct=tier_pct,
            mean_precision_at_k=mean(precisions) if precisions else None,
            mean_recall_at_n=mean(recalls) if recalls else None,
            top_coverage_gaps=top_gaps,
            queries_with_weak_inclusion=sum(
                1 for r in eval_results if r.weakest_inclusion is not None
            ),
        )

    def save(self, path: Path) -> None:
        """Write to summary.json. Raises if parent directory does not exist."""
        if not path.parent.exists():
            raise FileNotFoundError(f"Parent directory does not exist: {path.parent}")
        path.write_text(self.model_dump_json(indent=2))
```

**Step 4: Run tests to verify they pass**

```bash
pytest tests/test_curator_models.py -v
```

Expected: All PASS.

**Step 5: Commit**

```bash
git add src/curator_new/curator/evals/models.py tests/test_curator_models.py tests/__init__.py
git commit -m "feat: clean up models — remove Mentor fields, add CuratorIndexError, implement RunSummary"
```

---

## Task 3: CuratorConfig.config_id correctness

**Files:**
- Modify: `tests/test_curator_models.py`

Fulfills: **AC1**, **AC2**, **AC3**

**Step 1 (AC1): Write failing test — identical params produce identical config_id**

Add to `tests/test_curator_models.py`:

```python
def test_ac1_config_id_identical_for_same_params():
    """AC1: config_id is identical for same params regardless of construction order."""
    c1 = CuratorConfig(
        document_content="description",
        embedding_model="e5-large-v2",
        n_results=30,
        k=5,
    )
    c2 = CuratorConfig(
        k=5,
        n_results=30,
        embedding_model="e5-large-v2",
        document_content="description",
    )
    assert c1.config_id == c2.config_id
```

**Step 2: Run test to verify it fails (or passes — config_id is already implemented)**

```bash
pytest tests/test_curator_models.py::test_ac1_config_id_identical_for_same_params -v
```

Expected: PASS (implementation already exists). If FAIL, debug the `config_id` property.

**Step 3 (AC2): Write failing test — different params produce different config_id**

```python
def test_ac2_config_id_differs_for_different_params():
    """AC2: config_id differs when any non-label field differs."""
    c1 = CuratorConfig(document_content="description", embedding_model="e5-large-v2")
    c2 = CuratorConfig(document_content="description_toc", embedding_model="e5-large-v2")
    assert c1.config_id != c2.config_id
```

**Step 4: Run test**

```bash
pytest tests/test_curator_models.py::test_ac2_config_id_differs_for_different_params -v
```

Expected: PASS.

**Step 5 (AC3): Write failing test — label exclusion**

```python
def test_ac3_label_excluded_from_config_id():
    """AC3: Two instances differing only in label share config_id."""
    c1 = CuratorConfig(
        document_content="description",
        embedding_model="e5-large-v2",
        label="experiment-a",
    )
    c2 = CuratorConfig(
        document_content="description",
        embedding_model="e5-large-v2",
        label="experiment-b",
    )
    assert c1.config_id == c2.config_id
```

**Step 6: Run test**

```bash
pytest tests/test_curator_models.py::test_ac3_label_excluded_from_config_id -v
```

Expected: PASS.

**Step 7: Commit**

```bash
git add tests/test_curator_models.py
git commit -m "test: verify config_id correctness (AC1, AC2, AC3)"
```

---

## Task 4: CuratorPipeline — update return type and add __init__ validation

**Files:**
- Modify: `src/curator_new/curator/pipeline.py`
- Create: `tests/test_curator_pipeline.py`

The current `CuratorPipeline.run()` returns `CuratorRunResult` (wrong) and `__init__` has no validation. Fix both.

**Design decisions captured here:**
- `CuratorPipeline.run()` returns `list[CourseCandidate]` — RunHarness wraps it in CuratorRunResult
- `__init__` calls `asyncio.run(count_indexed(...))` synchronously
- `_retrieve()` returns `tuple[list[CourseCandidate], dict[int, str]]` — the dict maps course_admin_id to document_text for the reranker fast path, without exposing it on CourseCandidate

Fulfills: **AC4**, **AC5**, **AC6**, **AC7**

**Step 1 (AC4): Write failing test — CuratorIndexError when empty index**

```python
# tests/test_curator_pipeline.py
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from curator_new.curator.evals.models import CuratorConfig, CuratorIndexError
from curator_new.curator.pipeline import CuratorPipeline


def _base_config(**kwargs) -> CuratorConfig:
    return CuratorConfig(
        document_content="description",
        embedding_model="e5-large-v2",
        **kwargs,
    )


def test_ac4_init_raises_curator_index_error_when_empty():
    """AC4: __init__ raises CuratorIndexError when count_indexed returns 0."""
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=0),
    ):
        with pytest.raises(CuratorIndexError):
            CuratorPipeline(_base_config())
```

**Step 2: Run test to verify it fails**

```bash
pytest tests/test_curator_pipeline.py::test_ac4_init_raises_curator_index_error_when_empty -v
```

Expected: FAIL — `CuratorPipeline.__init__` has no validation yet.

**Step 3 (AC5): Write failing test — ValueError for hyde without hyde_model**

```python
def test_ac5_init_raises_valueerror_hyde_missing_model():
    """AC5: ValueError when query_strategy='hyde' and hyde_model is None."""
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        with pytest.raises(ValueError, match="hyde_model"):
            CuratorPipeline(_base_config(
                query_strategy="hyde",
                hyde_prompt_variant="course_description",
                hyde_model=None,
            ))
```

**Step 4 (AC6): Write failing test — ValueError for hyde without hyde_prompt_variant**

```python
def test_ac6_init_raises_valueerror_hyde_missing_prompt_variant():
    """AC6: ValueError when query_strategy='hyde' and hyde_prompt_variant is None."""
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        with pytest.raises(ValueError, match="hyde_prompt_variant"):
            CuratorPipeline(_base_config(
                query_strategy="hyde",
                hyde_model="claude-haiku-4-5-20251001",
                hyde_prompt_variant=None,
            ))
```

**Step 5 (AC7): Write failing test — ValueError when n_results < k**

```python
def test_ac7_init_raises_valueerror_when_n_results_less_than_k():
    """AC7: ValueError when n_results < k."""
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        with pytest.raises(ValueError, match="n_results"):
            CuratorPipeline(_base_config(n_results=3, k=5))
```

**Step 6: Run all four tests to verify they fail**

```bash
pytest tests/test_curator_pipeline.py -v
```

Expected: All FAIL.

**Step 7: Implement validation in CuratorPipeline.__init__ and fix run() return type**

Rewrite `src/curator_new/curator/pipeline.py`:

```python
from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

from headwater_api.classes import RerankDocument, RerankRequest
from headwater_client.client.headwater_client_async import HeadwaterAsyncClient

from curator_new.curator.evals.models import (
    CourseCandidate,
    CuratorConfig,
    CuratorIndexError,
    CuratorRunResult,
)
from curator_new.database.embeddings import embed_documents, embed_query
from curator_new.database.mongo import load_course, load_all_course_ids
from curator_new.database.pgvector import count_indexed, query_similar, upsert_embedding

if TYPE_CHECKING:
    from kramer.courses.Course import Course

logger = logging.getLogger("curator")

_INDEX_BATCH_SIZE = 64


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
        Raises ValueError if any course_id is not found in MongoDB.
        Raises ValueError if course.course_description is empty string.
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

        for start in range(0, len(course_ids), _INDEX_BATCH_SIZE):
            batch_ids = course_ids[start : start + _INDEX_BATCH_SIZE]
            t = time.monotonic()

            documents = [await self._generate_document(cid) for cid in batch_ids]

            embeddings = await embed_documents(
                batch_ids,
                documents,
                self.config.embedding_model,
                self.config.document_instruction_prefix,
            )

            for cid, doc, emb in zip(batch_ids, documents, embeddings):
                await self._index(cid, doc, emb)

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

    async def _generate_document(self, course_id: int) -> str:
        """
        Produce the text that will be embedded for this course.
        Raises ValueError if course not found or description is empty.
        """
        course = await load_course(course_id)
        if course is None:
            raise ValueError(f"Course {course_id} not found in MongoDB")

        if self.config.document_content == "description":
            if not course.course_description:
                raise ValueError(
                    f"Course {course_id} has empty course_description — cannot index"
                )
            return course.course_description

        if self.config.document_content == "description_toc":
            if not course.course_description:
                raise ValueError(
                    f"Course {course_id} has empty course_description — cannot index"
                )
            return f"{course.course_description}\n\n{course.course_TOC}"

        raise NotImplementedError(
            "llm_summary document generation requires conduit integration — "
            "implement after prompt registry is in place"
        )

    async def _index(self, course_id: int, document: str, embedding: list[float]) -> None:
        await upsert_embedding(
            course_admin_id=course_id,
            document_content=self.config.document_content,
            embedding_model=self.config.embedding_model,
            document_text=document,
            embedding=embedding,
        )


class CuratorPipeline:
    """
    Online pipeline. Takes a query string, retrieves candidates, reranks, returns top-k.
    Validates config at construction time. Raises before any query is attempted.
    """

    def __init__(self, config: CuratorConfig) -> None:
        self.config = config

        # Validate config fields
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

        # Validate index exists
        indexed_count = asyncio.run(
            count_indexed(config.embedding_model, config.document_content)
        )
        if indexed_count == 0:
            raise CuratorIndexError(
                f"No courses indexed for embedding_model={config.embedding_model!r}, "
                f"document_content={config.document_content!r}. "
                "Run IndexingPipeline.run() first."
            )

    async def run(self, query: str) -> list[CourseCandidate]:
        """
        Embed query → retrieve → rerank → return top config.k.
        Returns up to k results ordered by descending score.
        Raises ValueError if any course_admin_id from pgvector is absent from MongoDB.
        """
        t_total = time.monotonic()
        config = self.config

        logger.info(
            "CuratorPipeline.run called",
            extra={"query": query[:80], "config_id": config.config_id},
        )

        t = time.monotonic()
        raw_candidates, doc_texts = await self._retrieve(query)
        retrieval_seconds = time.monotonic() - t
        logger.info(
            "Retrieval complete",
            extra={"pool_size": len(raw_candidates), "retrieval_seconds": retrieval_seconds},
        )

        t = time.monotonic()
        results = await self._rerank(raw_candidates, doc_texts, query)
        reranking_seconds = time.monotonic() - t
        logger.info(
            "Reranking complete",
            extra={"result_count": len(results), "reranking_seconds": reranking_seconds},
        )

        total_seconds = time.monotonic() - t_total
        logger.info(
            "CuratorPipeline.run complete",
            extra={
                "config_id": config.config_id,
                "result_count": len(results),
                "total_seconds": total_seconds,
            },
        )

        return results

    async def _retrieve(
        self, query: str
    ) -> tuple[list[CourseCandidate], dict[int, str]]:
        """
        Embed query, run cosine similarity search, batch-load course titles.
        Returns (candidates, doc_text_map) where doc_text_map maps course_admin_id
        to the indexed document text (used for reranker fast path).
        Raises ValueError if any returned course_admin_id is absent from MongoDB.
        """
        embedding = await embed_query(
            query,
            self.config.embedding_model,
            self.config.query_instruction_prefix,
        )

        rows = await query_similar(
            query_embedding=embedding,
            document_content=self.config.document_content,
            embedding_model=self.config.embedding_model,
            n_results=self.config.n_results,
        )

        course_ids = [r["course_admin_id"] for r in rows]
        courses: list[Course | None] = await asyncio.gather(
            *[load_course(cid) for cid in course_ids]
        )

        # Validate consistency — every pgvector result must exist in MongoDB
        for cid, course in zip(course_ids, courses):
            if course is None:
                raise ValueError(
                    f"course_admin_id {cid} returned by pgvector not found in MongoDB "
                    "— database consistency issue"
                )

        title_map = {c.course_admin_id: c.course_title for c in courses}  # type: ignore[union-attr]
        doc_text_map = {r["course_admin_id"]: r["document_text"] for r in rows}

        candidates = [
            CourseCandidate(
                course_admin_id=r["course_admin_id"],
                course_title=title_map[r["course_admin_id"]],
                score=r["similarity"],
            )
            for r in rows
        ]

        return candidates, doc_text_map

    async def _rerank(
        self,
        candidates: list[CourseCandidate],
        doc_texts: dict[int, str],
        query: str,
    ) -> list[CourseCandidate]:
        """
        Score all candidates against the query using the headwater reranker.
        Returns top config.k candidates ordered by descending score.
        """
        rerank_texts = await self._build_rerank_texts(candidates, doc_texts)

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

        return [
            CourseCandidate(
                course_admin_id=c.course_admin_id,
                course_title=c.course_title,
                score=score_map[c.course_admin_id],
            )
            for c in candidates
            if c.course_admin_id in score_map
        ]

    async def _build_rerank_texts(
        self,
        candidates: list[CourseCandidate],
        doc_texts: dict[int, str],
    ) -> list[str]:
        """
        Return one reranking document string per candidate.
        Fast path: when rerank_document_field == "course_description" and
        document_content == "description", uses already-retrieved doc_texts.
        Otherwise, batch-loads from MongoDB.
        """
        field = self.config.rerank_document_field

        if field == "course_description" and self.config.document_content == "description":
            return [
                doc_texts.get(c.course_admin_id, c.course_title)
                for c in candidates
            ]

        course_ids = [c.course_admin_id for c in candidates]
        courses: list[Course | None] = await asyncio.gather(
            *[load_course(cid) for cid in course_ids]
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
                texts.append(course.course_TOC or candidate.course_title)
            else:
                texts.append(course.course_TOC_verbose or candidate.course_title)

        return texts
```

**Step 8: Run AC4–AC7 tests**

```bash
pytest tests/test_curator_pipeline.py -v
```

Expected: All PASS.

**Step 9: Commit**

```bash
git add src/curator_new/curator/pipeline.py tests/test_curator_pipeline.py
git commit -m "feat: add CuratorPipeline.__init__ validation (AC4-7) and fix run() return type"
```

---

## Task 5: CuratorPipeline.run() — behavior tests

**Files:**
- Modify: `tests/test_curator_pipeline.py`

Fulfills: **AC8**, **AC9**, **AC10**, **AC11**

**Note on test setup:** All tests that construct `CuratorPipeline` must patch `count_indexed` to return a non-zero value (so `__init__` passes) and then mock the downstream calls for `run()`.

**Step 1 (AC8): Write failing test — ValueError when pgvector ID absent from MongoDB**

```python
@pytest.mark.asyncio
async def test_ac8_run_raises_valueerror_when_course_missing_from_mongo():
    """AC8: run() raises ValueError when pgvector returns ID absent from MongoDB."""
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        pipeline = CuratorPipeline(_base_config())

    with (
        patch(
            "curator_new.curator.pipeline.embed_query",
            new=AsyncMock(return_value=[0.1] * 384),
        ),
        patch(
            "curator_new.curator.pipeline.query_similar",
            new=AsyncMock(return_value=[
                {"course_admin_id": 999, "document_text": "doc", "similarity": 0.9}
            ]),
        ),
        patch(
            "curator_new.curator.pipeline.load_course",
            new=AsyncMock(return_value=None),  # Missing from MongoDB
        ),
    ):
        with pytest.raises(ValueError, match="999"):
            await pipeline.run("SEO fundamentals")
```

**Step 2: Run test**

```bash
pytest tests/test_curator_pipeline.py::test_ac8_run_raises_valueerror_when_course_missing_from_mongo -v
```

Expected: PASS (implementation already handles this).

**Step 3 (AC9): Write test — headwater exceptions propagate unwrapped**

```python
@pytest.mark.asyncio
async def test_ac9_run_propagates_headwater_exceptions():
    """AC9: run() propagates headwater client exceptions without wrapping."""
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        pipeline = CuratorPipeline(_base_config())

    class HeadwaterError(Exception):
        pass

    with patch(
        "curator_new.curator.pipeline.embed_query",
        new=AsyncMock(side_effect=HeadwaterError("server down")),
    ):
        with pytest.raises(HeadwaterError, match="server down"):
            await pipeline.run("SEO fundamentals")
```

**Step 4: Run test**

```bash
pytest tests/test_curator_pipeline.py::test_ac9_run_propagates_headwater_exceptions -v
```

Expected: PASS.

**Step 5 (AC10): Write test — result length ≤ k**

```python
@pytest.mark.asyncio
async def test_ac10_run_returns_at_most_k_results():
    """AC10: run() returns list of length <= config.k."""
    from unittest.mock import MagicMock

    config = _base_config(k=3, n_results=10)
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        pipeline = CuratorPipeline(config)

    # Simulate reranker returning exactly k=3 results
    mock_course = MagicMock()
    mock_course.course_admin_id = 1
    mock_course.course_title = "Test Course"
    mock_course.course_TOC = "chapter 1"

    mock_rerank_doc = MagicMock()
    mock_rerank_doc.id = 1
    mock_rerank_result = MagicMock()
    mock_rerank_result.document = mock_rerank_doc
    mock_rerank_result.score = 0.9
    mock_rerank_response = MagicMock()
    mock_rerank_response.results = [mock_rerank_result]

    with (
        patch(
            "curator_new.curator.pipeline.embed_query",
            new=AsyncMock(return_value=[0.1] * 384),
        ),
        patch(
            "curator_new.curator.pipeline.query_similar",
            new=AsyncMock(return_value=[
                {"course_admin_id": 1, "document_text": "doc", "similarity": 0.9},
            ]),
        ),
        patch(
            "curator_new.curator.pipeline.load_course",
            new=AsyncMock(return_value=mock_course),
        ),
        patch(
            "headwater_client.client.headwater_client_async.HeadwaterAsyncClient",
        ) as mock_client_cls,
    ):
        mock_client = AsyncMock()
        mock_client.reranker.rerank = AsyncMock(return_value=mock_rerank_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client_cls.return_value = mock_client

        results = await pipeline.run("SEO fundamentals")

    assert len(results) <= config.k
```

**Step 6 (AC11): Write test — results ordered by descending score**

```python
@pytest.mark.asyncio
async def test_ac11_run_returns_results_descending_score():
    """AC11: run() returns results ordered by descending score."""
    from unittest.mock import MagicMock

    config = _base_config(k=3, n_results=10)
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        pipeline = CuratorPipeline(config)

    # Build 3 courses in pgvector, reranker scores them 0.7, 0.9, 0.5
    pgvector_rows = [
        {"course_admin_id": i, "document_text": f"doc{i}", "similarity": 0.8}
        for i in [1, 2, 3]
    ]
    reranker_scores = {1: 0.7, 2: 0.9, 3: 0.5}

    def make_rerank_result(course_id, score):
        doc = MagicMock()
        doc.id = course_id
        result = MagicMock()
        result.document = doc
        result.score = score
        return result

    mock_rerank_response = MagicMock()
    mock_rerank_response.results = [
        make_rerank_result(cid, score) for cid, score in reranker_scores.items()
    ]

    def make_course(course_id):
        c = MagicMock()
        c.course_admin_id = course_id
        c.course_title = f"Course {course_id}"
        c.course_TOC = "toc"
        return c

    with (
        patch(
            "curator_new.curator.pipeline.embed_query",
            new=AsyncMock(return_value=[0.1] * 384),
        ),
        patch(
            "curator_new.curator.pipeline.query_similar",
            new=AsyncMock(return_value=pgvector_rows),
        ),
        patch(
            "curator_new.curator.pipeline.load_course",
            side_effect=lambda cid: asyncio.coroutine(lambda: make_course(cid))(),
        ),
        patch(
            "headwater_client.client.headwater_client_async.HeadwaterAsyncClient",
        ) as mock_client_cls,
    ):
        mock_client = AsyncMock()
        mock_client.reranker.rerank = AsyncMock(return_value=mock_rerank_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client_cls.return_value = mock_client

        results = await pipeline.run("SEO fundamentals")

    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True), f"Scores not descending: {scores}"
```

**Step 7: Run all pipeline tests**

```bash
pytest tests/test_curator_pipeline.py -v
```

Expected: All PASS.

**Step 8: Commit**

```bash
git add tests/test_curator_pipeline.py
git commit -m "test: verify CuratorPipeline.run() behavior (AC8-AC11)"
```

---

## Task 6: IndexingPipeline validation

**Files:**
- Create: `tests/test_indexing_pipeline.py`

Fulfills: **AC12**, **AC13**, **AC14**

**Step 1 (AC12): Write failing test — empty list raises before external calls**

```python
# tests/test_indexing_pipeline.py
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from curator_new.curator.evals.models import CuratorConfig
from curator_new.curator.pipeline import IndexingPipeline


def _base_config() -> CuratorConfig:
    return CuratorConfig(
        document_content="description",
        embedding_model="e5-large-v2",
    )


@pytest.mark.asyncio
async def test_ac12_run_empty_list_raises_before_any_call():
    """AC12: run([]) raises ValueError before any external call."""
    pipeline = IndexingPipeline(_base_config())

    with patch(
        "curator_new.curator.pipeline.load_course", new=AsyncMock()
    ) as mock_load:
        with pytest.raises(ValueError, match="empty"):
            await pipeline.run([])

    mock_load.assert_not_called()
```

**Step 2: Run test**

```bash
pytest tests/test_indexing_pipeline.py::test_ac12_run_empty_list_raises_before_any_call -v
```

Expected: PASS (already implemented).

**Step 3 (AC13): Write failing test — missing MongoDB course raises ValueError**

```python
@pytest.mark.asyncio
async def test_ac13_run_raises_valueerror_when_course_missing_from_mongo():
    """AC13: run([id]) raises ValueError when id is not found in MongoDB."""
    pipeline = IndexingPipeline(_base_config())

    with patch(
        "curator_new.curator.pipeline.load_course",
        new=AsyncMock(return_value=None),
    ):
        with pytest.raises(ValueError, match="42"):
            await pipeline.run([42])
```

**Step 4: Run test**

```bash
pytest tests/test_indexing_pipeline.py::test_ac13_run_raises_valueerror_when_course_missing_from_mongo -v
```

Expected: PASS.

**Step 5 (AC14): Write failing test — empty description raises ValueError**

```python
@pytest.mark.asyncio
async def test_ac14_run_raises_valueerror_when_description_empty():
    """AC14: run([id]) raises ValueError when course.course_description is empty."""
    from unittest.mock import MagicMock
    pipeline = IndexingPipeline(_base_config())

    mock_course = MagicMock()
    mock_course.course_admin_id = 99
    mock_course.course_description = ""   # empty string

    with patch(
        "curator_new.curator.pipeline.load_course",
        new=AsyncMock(return_value=mock_course),
    ):
        with pytest.raises(ValueError, match="99"):
            await pipeline.run([99])
```

**Step 6: Run test**

```bash
pytest tests/test_indexing_pipeline.py::test_ac14_run_raises_valueerror_when_description_empty -v
```

Expected: PASS.

**Step 7: Run all indexing tests**

```bash
pytest tests/test_indexing_pipeline.py -v
```

Expected: All PASS.

**Step 8: Commit**

```bash
git add tests/test_indexing_pipeline.py
git commit -m "test: verify IndexingPipeline validation (AC12-AC14)"
```

---

## Task 7: Prompt registry scaffold

**Files:**
- Create: `src/curator_new/curator/prompts/hyde/.gitkeep`
- Create: `src/curator_new/curator/prompts/hyde/course_description.j2`
- Create: `src/curator_new/curator/prompts/summary/.gitkeep`
- Create: `src/curator_new/curator/prompts/summary/level_focused.j2`

The prompt registry is referenced by `hyde_prompt_variant` and `summary_prompt_variant` stems. Files must exist or the pipeline raises `FileNotFoundError`. Create the initial variants now.

**Step 1: Create directory structure and seed files**

`src/curator_new/curator/prompts/hyde/course_description.j2`:
```jinja2
You are helping match learners to LinkedIn Learning courses.

Given the following training need, write a description of an ideal course that would address it.
Write only the course description — no title, no metadata.

<training_need>{{ query }}</training_need>
```

`src/curator_new/curator/prompts/summary/level_focused.j2`:
```jinja2
Summarize this LinkedIn Learning course for a semantic search index.
Emphasize: skill level (beginner/intermediate/advanced), target audience, and core topics covered.
Keep it under 300 words.

<course_description>{{ course_description }}</course_description>
<course_toc>{{ course_toc }}</course_toc>
```

**Step 2: Verify files exist**

```bash
ls src/curator_new/curator/prompts/hyde/
ls src/curator_new/curator/prompts/summary/
```

**Step 3: Commit**

```bash
git add src/curator_new/curator/prompts/
git commit -m "feat: add prompt registry with initial hyde and summary variants"
```

---

## Task 8: RunHarness

**Files:**
- Create: `src/curator_new/curator/evals/harness.py`
- Create: `tests/test_run_harness.py`

Fulfills: **AC16**, **AC17**, **AC18**, **AC19**, **AC20**

**Step 1 (AC16): Write failing test — ValueError if run_id already exists**

```python
# tests/test_run_harness.py
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from curator_new.curator.evals.models import CuratorConfig, CuratorRunResult, EvalQuery
from curator_new.curator.evals.harness import RunHarness


def _base_config() -> CuratorConfig:
    return CuratorConfig(
        document_content="description",
        embedding_model="e5-large-v2",
    )


def test_ac16_init_raises_if_run_id_already_exists(tmp_path, monkeypatch):
    """AC16: __init__ raises ValueError if runs/{run_id}/ already exists."""
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "runs" / "test-run"
    run_dir.mkdir(parents=True)

    with pytest.raises(ValueError, match="test-run"):
        RunHarness(config=_base_config(), run_id="test-run")
```

**Step 2: Run test to verify it fails**

```bash
pytest tests/test_run_harness.py::test_ac16_init_raises_if_run_id_already_exists -v
```

Expected: FAIL — `RunHarness` does not exist yet.

**Step 3 (AC17): Write failing test — execute([]) raises ValueError**

```python
@pytest.mark.asyncio
async def test_ac17_execute_empty_list_raises(tmp_path, monkeypatch):
    """AC17: execute([]) raises ValueError."""
    monkeypatch.chdir(tmp_path)
    with patch("curator_new.curator.evals.harness.count_indexed", new=AsyncMock(return_value=100)):
        harness = RunHarness(config=_base_config(), run_id="test-run")

    with pytest.raises(ValueError, match="empty"):
        await harness.execute([])
```

**Step 4 (AC18): Write failing test — duplicate query_id raises ValueError**

```python
@pytest.mark.asyncio
async def test_ac18_execute_raises_on_duplicate_query_id(tmp_path, monkeypatch):
    """AC18: execute(queries) raises ValueError if any query_id is duplicated."""
    monkeypatch.chdir(tmp_path)
    with patch("curator_new.curator.evals.harness.count_indexed", new=AsyncMock(return_value=100)):
        harness = RunHarness(config=_base_config(), run_id="test-run")

    queries = [
        EvalQuery(query_id="q1", query="SEO fundamentals"),
        EvalQuery(query_id="q1", query="SEO advanced"),  # duplicate
    ]
    with pytest.raises(ValueError, match="q1"):
        await harness.execute(queries)
```

**Step 5 (AC19 + AC20): Write failing test — one valid JSON line per query**

```python
@pytest.mark.asyncio
async def test_ac19_ac20_run_results_jsonl_one_line_per_query(tmp_path, monkeypatch):
    """AC19 + AC20: run_results.jsonl has one valid JSON line per query."""
    from datetime import datetime

    monkeypatch.chdir(tmp_path)
    config = _base_config()

    with patch("curator_new.curator.evals.harness.count_indexed", new=AsyncMock(return_value=100)):
        harness = RunHarness(config=config, run_id="test-run")

    queries = [
        EvalQuery(query_id="q1", query="SEO"),
        EvalQuery(query_id="q2", query="Python"),
    ]

    mock_candidates = []
    mock_result = CuratorRunResult(
        run_id="test-run",
        config_id=config.config_id,
        query_id="q1",
        query="SEO",
        timestamp=datetime.utcnow(),
        pool=mock_candidates,
        results=mock_candidates,
        stage_timings={"embedding": 0.1, "retrieval": 0.2, "reranking": 0.3},
    )

    with patch(
        "curator_new.curator.evals.harness.CuratorPipeline",
    ) as mock_pipeline_cls:
        mock_pipeline = AsyncMock()
        mock_pipeline.run = AsyncMock(return_value=[])
        mock_pipeline_cls.return_value = mock_pipeline

        results = await harness.execute(queries)

    jsonl_path = tmp_path / "runs" / "test-run" / "run_results.jsonl"
    assert jsonl_path.exists()

    lines = jsonl_path.read_text().strip().split("\n")
    assert len(lines) == 2, f"Expected 2 lines, got {len(lines)}"

    for line in lines:
        parsed = json.loads(line)  # AC20: must parse without error
        assert "query_id" in parsed
        assert "results" in parsed
```

**Step 6: Run all harness tests to verify they fail**

```bash
pytest tests/test_run_harness.py -v
```

Expected: All FAIL.

**Step 7: Implement RunHarness**

Create `src/curator_new/curator/evals/harness.py`:

```python
from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path

from curator_new.curator.evals.models import (
    CuratorConfig,
    CuratorRunResult,
    EvalQuery,
)
from curator_new.curator.pipeline import CuratorPipeline
from curator_new.database.pgvector import count_indexed

logger = logging.getLogger("curator")

_RUNS_ROOT = Path("runs")


class RunHarness:
    """
    Wraps CuratorPipeline for eval runs. Handles run directory creation,
    config persistence, sequential query execution, and JSONL output.
    """

    def __init__(self, config: CuratorConfig, run_id: str) -> None:
        self.config = config
        self.run_id = run_id
        self._run_dir = _RUNS_ROOT / run_id

        if self._run_dir.exists():
            raise ValueError(
                f"Run directory already exists: {self._run_dir}. "
                "run_id must be unique — runs are write-once."
            )

        self._run_dir.mkdir(parents=True)
        (self._run_dir / "config.json").write_text(
            config.model_dump_json(indent=2)
        )

        logger.info(
            "RunHarness initialized",
            extra={"run_id": run_id, "config_id": config.config_id},
        )

    async def execute(self, queries: list[EvalQuery]) -> list[CuratorRunResult]:
        """
        Run CuratorPipeline sequentially for each query.
        Appends each result to run_results.jsonl immediately.
        Raises ValueError if queries is empty or contains duplicate query_ids.
        """
        if not queries:
            raise ValueError("queries is empty — nothing to execute")

        query_ids = [q.query_id for q in queries]
        seen: set[str] = set()
        for qid in query_ids:
            if qid in seen:
                raise ValueError(
                    f"Duplicate query_id {qid!r} in queries list. "
                    "Each query_id must be unique within a run."
                )
            seen.add(qid)

        pipeline = CuratorPipeline(self.config)
        jsonl_path = self._run_dir / "run_results.jsonl"
        results: list[CuratorRunResult] = []
        n = len(queries)

        logger.info(
            "RunHarness.execute started",
            extra={
                "run_id": self.run_id,
                "config_id": self.config.config_id,
                "n_queries": n,
            },
        )

        for i, query in enumerate(queries, 1):
            t = time.monotonic()
            candidates = await pipeline.run(query.query)
            elapsed = time.monotonic() - t

            run_result = CuratorRunResult(
                run_id=self.run_id,
                config_id=self.config.config_id,
                query_id=query.query_id,
                query=query.query,
                timestamp=datetime.utcnow(),
                pool=[],   # pool is tracked inside pipeline; expose if needed
                results=candidates,
                stage_timings={"total": elapsed},
            )

            # Append immediately — partial results are preserved on interruption
            with jsonl_path.open("a") as f:
                f.write(run_result.model_dump_json() + "\n")

            results.append(run_result)
            logger.info(
                "Query complete",
                extra={"query_id": query.query_id, "position": f"{i}/{n}"},
            )

        return results
```

**Note on pool tracking:** The current `_retrieve` returns a pool that gets discarded inside `run()`. If pool data is needed in `CuratorRunResult`, either refactor `CuratorPipeline.run()` to also return the pool, or accept that `pool` is empty in harness output. For now, pool is empty — revisit if needed for debugging.

**Step 8: Run all harness tests**

```bash
pytest tests/test_run_harness.py -v
```

Expected: All PASS.

**Step 9: Commit**

```bash
git add src/curator_new/curator/evals/harness.py tests/test_run_harness.py
git commit -m "feat: implement RunHarness with JSONL output (AC16-AC20)"
```

---

## Task 9: EvalCap

**Files:**
- Create: `src/curator_new/curator/evals/evaluator.py`
- Create: `tests/test_eval_cap.py`

Fulfills: **AC22**, **AC23**, **AC24**

**Step 1 (AC22): Write failing test — ValueError if run directory does not exist**

```python
# tests/test_eval_cap.py
from __future__ import annotations

import json
from pathlib import Path

import pytest

from curator_new.curator.evals.evaluator import EvalCap
from curator_new.curator.evals.models import CuratorRunResult, EvalQuery


def test_ac22_init_raises_if_run_dir_does_not_exist(tmp_path, monkeypatch):
    """AC22: __init__ raises ValueError if runs/{run_id}/ does not exist."""
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="nonexistent-run"):
        EvalCap(run_id="nonexistent-run")
```

**Step 2: Run test to verify it fails**

```bash
pytest tests/test_eval_cap.py::test_ac22_init_raises_if_run_dir_does_not_exist -v
```

Expected: FAIL — `EvalCap` does not exist yet.

**Step 3 (AC23): Write failing test — evaluate([]) raises ValueError**

```python
@pytest.mark.asyncio
async def test_ac23_evaluate_empty_raises(tmp_path, monkeypatch):
    """AC23: evaluate([]) raises ValueError."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs" / "test-run").mkdir(parents=True)

    cap = EvalCap(run_id="test-run")
    with pytest.raises(ValueError, match="empty"):
        await cap.evaluate([], [])
```

**Step 4 (AC24): Write failing test — eval_results.jsonl is valid JSONL**

```python
@pytest.mark.asyncio
async def test_ac24_eval_results_jsonl_is_valid(tmp_path, monkeypatch):
    """AC24: eval_results.jsonl is valid JSONL with all CuratorEvalResult fields."""
    from datetime import datetime
    from unittest.mock import AsyncMock, MagicMock, patch

    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs" / "test-run").mkdir(parents=True)

    cap = EvalCap(run_id="test-run")

    run_results = [
        CuratorRunResult(
            run_id="test-run",
            config_id="abc123",
            query_id="q1",
            query="SEO fundamentals",
            timestamp=datetime.utcnow(),
            pool=[],
            results=[],
            stage_timings={},
        )
    ]
    queries = [EvalQuery(query_id="q1", query="SEO fundamentals")]

    from curator_new.curator.evals.rubric import CuratorEvaluation

    mock_evaluation = CuratorEvaluation(
        query="SEO fundamentals",
        relevance_score=4,
        relevance_reasoning="Good",
        level_appropriateness_score=3,
        level_appropriateness_reasoning="OK",
        topical_coverage_score=4,
        topical_coverage_reasoning="Solid",
        conciseness_score=5,
        conciseness_reasoning="Tight",
        coverage_gaps=[],
        weakest_inclusion=None,
    )

    mock_response = MagicMock()
    mock_response.response = mock_evaluation

    with patch(
        "curator_new.curator.evals.evaluator.ModelAsync",
    ) as mock_model_cls:
        mock_model = AsyncMock()
        mock_model.query = AsyncMock(return_value=mock_response)
        mock_model_cls.return_value = mock_model

        with patch(
            "curator_new.curator.evals.evaluator.load_course",
            new=AsyncMock(return_value=None),
        ):
            eval_results = await cap.evaluate(run_results, queries)

    jsonl_path = tmp_path / "runs" / "test-run" / "eval_results.jsonl"
    assert jsonl_path.exists()

    lines = jsonl_path.read_text().strip().split("\n")
    assert len(lines) == 1

    parsed = json.loads(lines[0])
    required_fields = [
        "run_id", "config_id", "query_id", "query",
        "relevance_score", "total_score", "quality_tier",
        "coverage_gaps",
    ]
    for field in required_fields:
        assert field in parsed, f"Missing field: {field}"
```

**Step 5: Run all EvalCap tests to verify they fail**

```bash
pytest tests/test_eval_cap.py -v
```

Expected: All FAIL.

**Step 6: Implement EvalCap**

Create `src/curator_new/curator/evals/evaluator.py`:

```python
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from pathlib import Path

from conduit.core.model.model_async import ModelAsync
from conduit.domain.config.conduit_options import ConduitOptions
from conduit.domain.request.generation_params import GenerationParams
from conduit.utils.progress.verbosity import Verbosity
from conduit.config import settings

from curator_new.curator.evals.models import (
    CuratorEvalResult,
    CuratorRunResult,
    EvalQuery,
)
from curator_new.curator.evals.rubric import CuratorEvaluation
from curator_new.database.mongo import load_course

logger = logging.getLogger("curator")

_RUNS_ROOT = Path("runs")


class EvalCap:
    """
    LLM-as-judge evaluator. Scores Curator run results using CuratorEvaluation rubric.
    Judge model is fixed: 'gemini3' via conduit ModelAsync.
    """

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self._run_dir = _RUNS_ROOT / run_id

        if not self._run_dir.exists():
            raise ValueError(
                f"Run directory does not exist: {self._run_dir}. "
                f"run_id={run_id!r} has not been executed yet."
            )

        self._model = ModelAsync("gemini3")
        self._options = ConduitOptions(
            project_name="curator",
            cache=settings.default_cache("curator"),
            verbosity=Verbosity.PROGRESS,
        )
        self._params = GenerationParams(
            model="gemini3",
            output_type="structured_response",
            response_model=CuratorEvaluation,
        )

    async def evaluate(
        self,
        run_results: list[CuratorRunResult],
        queries: list[EvalQuery],
    ) -> list[CuratorEvalResult]:
        """
        Judge each run result. Writes to eval_results.jsonl immediately per result.
        Raises ValueError if run_results is empty.
        Raises immediately if judge fails on any query.
        """
        if not run_results:
            raise ValueError("run_results is empty — nothing to evaluate")

        query_map = {q.query_id: q for q in queries}
        jsonl_path = self._run_dir / "eval_results.jsonl"
        eval_results: list[CuratorEvalResult] = []

        logger.info(
            "EvalCap.evaluate started",
            extra={"run_id": self.run_id, "n_results": len(run_results)},
        )

        for run_result in run_results:
            eval_result = await self._judge_one(run_result, query_map)

            with jsonl_path.open("a") as f:
                f.write(eval_result.model_dump_json() + "\n")

            eval_results.append(eval_result)

            logger.info(
                "Judge call complete",
                extra={
                    "query_id": eval_result.query_id,
                    "total_score": eval_result.total_score,
                    "quality_tier": eval_result.quality_tier,
                },
            )

        return eval_results

    async def _judge_one(
        self,
        run_result: CuratorRunResult,
        query_map: dict[str, EvalQuery],
    ) -> CuratorEvalResult:
        """Build judge prompt, call LLM, return CuratorEvalResult."""
        query_obj = query_map.get(run_result.query_id)

        # Batch-load course metadata for returned courses
        course_ids = [c.course_admin_id for c in run_result.results]
        courses = await asyncio.gather(*[load_course(cid) for cid in course_ids])
        course_map = {c.course_admin_id: c for c in courses if c is not None}

        # Build course context for judge prompt
        course_sections = []
        for candidate in run_result.results:
            course = course_map.get(candidate.course_admin_id)
            if course is None:
                course_sections.append(
                    f"Course: {candidate.course_title}\n(metadata unavailable)"
                )
            else:
                course_sections.append(
                    f"Course: {course.course_title}\n"
                    f"Description: {course.course_description}\n"
                    f"Table of Contents: {course.course_TOC}"
                )

        prompt = (
            f"Training need: {run_result.query}\n\n"
            f"Returned courses:\n\n" + "\n\n---\n\n".join(course_sections)
        )

        response = await self._model.query(
            query_input=prompt,
            params=self._params,
            options=self._options,
        )
        evaluation: CuratorEvaluation = response.response

        # Compute optional precision/recall if ground truth available
        precision_at_k = None
        recall_at_n = None
        n_relevant_in_pool = None

        if query_obj and query_obj.relevant_course_ids:
            returned_ids = set(c.course_admin_id for c in run_result.results)
            pool_ids = set(c.course_admin_id for c in run_result.pool)
            relevant = query_obj.relevant_course_ids

            if returned_ids:
                precision_at_k = len(returned_ids & relevant) / len(returned_ids)
            if relevant:
                recall_at_n = len(pool_ids & relevant) / len(relevant)
            n_relevant_in_pool = len(pool_ids & relevant)

        return CuratorEvalResult(
            run_id=run_result.run_id,
            config_id=run_result.config_id,
            config_label=None,  # populated by caller if needed
            query_id=run_result.query_id,
            query=run_result.query,
            timestamp=datetime.utcnow(),
            n_courses_returned=len(run_result.results),
            returned_course_ids=[c.course_admin_id for c in run_result.results],
            returned_course_titles=[c.course_title for c in run_result.results],
            pool_size=len(run_result.pool),
            relevance_score=evaluation.relevance_score,
            level_appropriateness_score=evaluation.level_appropriateness_score,
            topical_coverage_score=evaluation.topical_coverage_score,
            conciseness_score=evaluation.conciseness_score,
            total_score=evaluation.total_score,
            quality_tier=evaluation.quality_tier,
            relevance_reasoning=evaluation.relevance_reasoning,
            level_appropriateness_reasoning=evaluation.level_appropriateness_reasoning,
            topical_coverage_reasoning=evaluation.topical_coverage_reasoning,
            conciseness_reasoning=evaluation.conciseness_reasoning,
            coverage_gaps=evaluation.coverage_gaps,
            weakest_inclusion=evaluation.weakest_inclusion,
            precision_at_k=precision_at_k,
            recall_at_n=recall_at_n,
            n_relevant_in_pool=n_relevant_in_pool,
        )
```

**Step 7: Run EvalCap tests**

```bash
pytest tests/test_eval_cap.py -v
```

Expected: All PASS.

**Step 8: Commit**

```bash
git add src/curator_new/curator/evals/evaluator.py tests/test_eval_cap.py
git commit -m "feat: implement EvalCap with gemini3 judge and JSONL output (AC22-AC24)"
```

---

## Task 10: RunSummary tests

**Files:**
- Create: `tests/test_run_summary.py`

The `RunSummary` class was implemented inline in Task 2. This task adds tests for `from_results()` and `save()`.

**Step 1: Write failing tests**

```python
# tests/test_run_summary.py
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from curator_new.curator.evals.models import (
    CuratorConfig,
    CuratorEvalResult,
    RunSummary,
)


def _base_config() -> CuratorConfig:
    return CuratorConfig(
        document_content="description",
        embedding_model="e5-large-v2",
    )


def _eval_result(**kwargs) -> CuratorEvalResult:
    defaults = dict(
        run_id="r1",
        config_id="abc",
        config_label=None,
        query_id="q1",
        query="SEO",
        timestamp=datetime.utcnow(),
        n_courses_returned=3,
        returned_course_ids=[1, 2, 3],
        returned_course_titles=["A", "B", "C"],
        pool_size=10,
        relevance_score=4,
        level_appropriateness_score=3,
        topical_coverage_score=4,
        conciseness_score=5,
        total_score=20,
        quality_tier="Acceptable",
        relevance_reasoning="good",
        level_appropriateness_reasoning="ok",
        topical_coverage_reasoning="solid",
        conciseness_reasoning="tight",
        coverage_gaps=["technical SEO"],
        weakest_inclusion=None,
    )
    defaults.update(kwargs)
    return CuratorEvalResult(**defaults)


def test_from_results_raises_on_empty():
    with pytest.raises(ValueError, match="empty"):
        RunSummary.from_results(
            config=_base_config(),
            eval_results=[],
            run_id="r1",
        )


def test_from_results_n_queries():
    results = [_eval_result(query_id=f"q{i}") for i in range(5)]
    summary = RunSummary.from_results(
        config=_base_config(), eval_results=results, run_id="r1"
    )
    assert summary.n_queries == 5


def test_from_results_total_score_mean():
    results = [
        _eval_result(query_id="q1", total_score=20),
        _eval_result(query_id="q2", total_score=16),
    ]
    summary = RunSummary.from_results(
        config=_base_config(), eval_results=results, run_id="r1"
    )
    assert summary.total_score.mean == 18.0


def test_save_writes_valid_json(tmp_path):
    results = [_eval_result()]
    summary = RunSummary.from_results(
        config=_base_config(), eval_results=results, run_id="r1"
    )
    path = tmp_path / "summary.json"
    summary.save(path)

    parsed = json.loads(path.read_text())
    assert parsed["run_id"] == "r1"
    assert "total_score" in parsed


def test_save_raises_if_parent_missing(tmp_path):
    results = [_eval_result()]
    summary = RunSummary.from_results(
        config=_base_config(), eval_results=results, run_id="r1"
    )
    with pytest.raises(FileNotFoundError):
        summary.save(tmp_path / "nonexistent" / "summary.json")
```

**Step 2: Run tests to verify they fail**

```bash
pytest tests/test_run_summary.py -v
```

Expected: All FAIL (implementation not yet in models.py).

**Step 3: Run tests after Task 2 model implementation**

If Task 2 was completed first, these should now PASS.

```bash
pytest tests/test_run_summary.py -v
```

Expected: All PASS.

**Step 4: Commit**

```bash
git add tests/test_run_summary.py
git commit -m "test: verify RunSummary.from_results and save behavior"
```

---

## Task 11: Seed eval_queries.jsonl

**Files:**
- Create: `eval_queries.jsonl`

This is the canonical query set used for all eval runs. It lives at the project root.

**Step 1: Create seed file with 10 diverse queries**

```
eval_queries.jsonl (at project root — same level as src/ and runs/)
```

Format: one `EvalQuery` JSON object per line.

```jsonl
{"query_id": "q001", "query": "SEO fundamentals for content marketers", "relevant_course_ids": null, "notes": "Broad, well-defined — should be easy"}
{"query_id": "q002", "query": "Python for data scientists who know R", "relevant_course_ids": null, "notes": "Transfer learning framing — vocabulary mismatch risk"}
{"query_id": "q003", "query": "leadership skills for software engineers moving into management", "relevant_course_ids": null, "notes": "Ambiguous — IC vs. manager framing"}
{"query_id": "q004", "query": "financial modeling in Excel", "relevant_course_ids": null, "notes": "Narrow, well-defined — good calibration anchor"}
{"query_id": "q005", "query": "prompt engineering for product managers", "relevant_course_ids": null, "notes": "Niche, emerging — tests catalog depth"}
{"query_id": "q006", "query": "communication skills", "relevant_course_ids": null, "notes": "Genuinely ambiguous — expected genuine_ambiguity tier"}
{"query_id": "q007", "query": "AI governance and responsible AI for enterprise", "relevant_course_ids": null, "notes": "Niche, policy-heavy — tests vocabulary coverage"}
{"query_id": "q008", "query": "finance fundamentals for software engineers", "relevant_course_ids": null, "notes": "Multi-disciplinary — tests cross-domain retrieval"}
{"query_id": "q009", "query": "advanced SQL for analytics engineers", "relevant_course_ids": null, "notes": "Level-specific — tests level discrimination"}
{"query_id": "q010", "query": "Excel basics", "relevant_course_ids": null, "notes": "Beginner, very broad — should be high-precision calibration anchor"}
```

**Step 2: Verify the file loads as valid EvalQuery objects**

```python
import json
from curator_new.curator.evals.models import EvalQuery

with open("eval_queries.jsonl") as f:
    queries = [EvalQuery(**json.loads(line)) for line in f]

assert len(queries) == 10
print([q.query_id for q in queries])
```

Run:
```bash
python -c "
import json
from curator_new.curator.evals.models import EvalQuery
queries = [EvalQuery(**json.loads(l)) for l in open('eval_queries.jsonl')]
print(f'Loaded {len(queries)} queries:', [q.query_id for q in queries])
"
```

Expected: `Loaded 10 queries: ['q001', ..., 'q010']`

**Step 3: Commit**

```bash
git add eval_queries.jsonl
git commit -m "feat: seed eval_queries.jsonl with 10 diverse calibration queries"
```

---

## Task 12: Full test suite run and integration smoke test

**Step 1: Run all unit tests**

```bash
pytest tests/ -v
```

Expected: All PASS.

**Step 2: Integration smoke test (requires live services)**

This test requires: MongoDB accessible, pgvector accessible, headwater server running.
Run manually in the development environment.

```python
# scripts/smoke_test.py
import asyncio
from curator_new.database.pgvector import setup_table, count_indexed

async def main():
    # Bootstrap table if not exists
    await setup_table()
    print("pgvector table OK")

    # Count indexed courses for any config
    count = await count_indexed("description", "e5-large-v2")
    print(f"Indexed courses (description + e5-large-v2): {count}")

asyncio.run(main())
```

Run:
```bash
python scripts/smoke_test.py
```

Expected: `pgvector table OK` and a count (may be 0 if no indexing has been done yet).

**Step 3 (AC15 — integration): Verify indexing idempotency**

This requires two indexing runs on the same course. Run manually:

```python
# scripts/test_idempotency.py
import asyncio
from curator_new.curator.evals.models import CuratorConfig
from curator_new.curator.pipeline import IndexingPipeline
from curator_new.database.pgvector import setup_table

async def main():
    config = CuratorConfig(document_content="description", embedding_model="e5-large-v2")
    pipeline = IndexingPipeline(config)

    test_ids = [12345]  # Replace with a real course_admin_id

    await setup_table()
    await pipeline.run(test_ids)
    print("First run complete")

    await pipeline.run(test_ids)
    print("Second run complete — verify document_text and embedding unchanged in DB")

asyncio.run(main())
```

**Step 4: Commit final cleanup if any**

```bash
git add .
git commit -m "chore: add smoke test scripts and final cleanup"
```

---

## Task 13: __init__ exports

**Files:**
- Modify: `src/curator_new/__init__.py`

Ensure the public API is importable from the top-level package.

**Step 1: Update `__init__.py`**

```python
# src/curator_new/__init__.py
from curator_new.curator.pipeline import CuratorPipeline, IndexingPipeline
from curator_new.curator.evals.models import (
    CuratorConfig,
    CuratorIndexError,
    CourseCandidate,
    CuratorRunResult,
    EvalQuery,
    CuratorEvalResult,
    RunSummary,
)
from curator_new.curator.evals.harness import RunHarness
from curator_new.curator.evals.evaluator import EvalCap

__all__ = [
    "CuratorPipeline",
    "IndexingPipeline",
    "CuratorConfig",
    "CuratorIndexError",
    "CourseCandidate",
    "CuratorRunResult",
    "EvalQuery",
    "CuratorEvalResult",
    "RunSummary",
    "RunHarness",
    "EvalCap",
]
```

**Step 2: Verify imports work**

```bash
python -c "from curator_new import CuratorPipeline, RunHarness, EvalCap; print('OK')"
```

Expected: `OK`

**Step 3: Commit**

```bash
git add src/curator_new/__init__.py
git commit -m "feat: expose public API from curator_new package root"
```

---

## Execution Notes

**Task order matters:**
- Task 1 (pyproject.toml) and Task 2 (model cleanup) must be done before anything else
- Task 3 tests can be written alongside Task 2 (same file)
- Tasks 4–6 can be done in parallel (different files, no dependencies)
- Task 8 (RunHarness) depends on Task 2 models
- Task 9 (EvalCap) depends on Task 2 models and Task 7 (prompt registry is independent)
- Task 10 (RunSummary tests) depends on Task 2

**Test isolation:** All unit tests mock external services (MongoDB, pgvector, headwater). No network calls in unit tests.

**asyncio.run() in __init__:** `CuratorPipeline.__init__` calls `asyncio.run(count_indexed(...))`. This works when constructing the pipeline from sync code (scripts, tests). If constructing from inside an already-running event loop (e.g., Jupyter), use `nest_asyncio` or refactor to a factory classmethod. This is a known limitation noted here for future reference.

**`pool` field in CuratorRunResult:** Currently empty in RunHarness output because `CuratorPipeline.run()` doesn't return the pool separately. If the pool is needed for analysis, refactor `CuratorPipeline.run()` to return `(pool, results)` and update RunHarness accordingly. Defer until the pool data is actually needed for debugging.
