from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from hashlib import md5
from pathlib import Path
from statistics import mean, stdev
from typing import Literal

from pydantic import BaseModel, Field, computed_field, field_validator


class CuratorIndexError(Exception):
    """Raised when CuratorPipeline is constructed with no courses indexed."""


class CuratorConfig(BaseModel, frozen=True):
    """
    Full specification of a single Curator pipeline run.
    Every tunable parameter lives here. Frozen so configs are hashable.
    config_id is derived automatically — identical configs produce identical IDs.
    """

    # Indexing (offline — changing these requires re-indexing)
    document_content: Literal["description", "description_toc", "transcript", "llm_summary"]
    embedding_model: Literal[
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2",
        "intfloat/e5-large-v2",
        "nomic-ai/nomic-embed-text-v1.5",
        "google/embeddinggemma-300m",
        "BAAI/bge-m3",
        "BAAI/bge-base-en-v1.5",
        "Snowflake/snowflake-arctic-embed-l",
        "Alibaba-NLP/gte-large-en-v1.5",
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
        """8-char MD5 of sorted parameter items (excluding label and config_id)."""
        params = self.model_dump(exclude={"label", "config_id"})
        raw = str(sorted(params.items()))
        return md5(raw.encode()).hexdigest()[:8]


class EvalQuery(BaseModel):
    query_id: str
    query: str
    relevant_course_ids: set[int] | None = None
    notes: str | None = None

    @field_validator("relevant_course_ids")
    @classmethod
    def _no_empty_set(cls, v: set[int] | None) -> set[int] | None:
        if v is not None and len(v) == 0:
            raise ValueError(
                "relevant_course_ids must be None or a non-empty set — "
                "an empty set causes division by zero in Recall@N"
            )
        return v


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
