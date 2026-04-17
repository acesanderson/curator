from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from conduit.core.model.model_async import ModelAsync
from conduit.domain.config.conduit_options import ConduitOptions
from conduit.domain.request.generation_params import GenerationParams
from conduit.utils.progress.verbosity import Verbosity
from conduit.config import load_settings

from curator_new.curator.evals.models import (
    CuratorEvalResult,
    CuratorRunResult,
    EvalQuery,
)
from curator_new.curator.evals.rubric import CuratorEvaluation
from curator_new.database.courses import fetch_course

if TYPE_CHECKING:
    from curator_new.database.courses import PostgresCourse

logger = logging.getLogger("curator")

_DEFAULT_RUNS_ROOT = Path(__file__).resolve().parents[4] / "runs"


class EvalCap:
    """
    LLM-as-judge evaluator. Scores Curator run results using CuratorEvaluation rubric.
    Judge model is fixed: 'gemini3' via conduit ModelAsync.
    """

    def __init__(self, run_id: str, runs_root: Path | None = None) -> None:
        self.run_id = run_id
        self._run_dir = (runs_root if runs_root is not None else _DEFAULT_RUNS_ROOT) / run_id

        if not self._run_dir.exists():
            raise ValueError(
                f"Run directory does not exist: {self._run_dir}. "
                f"run_id={run_id!r} has not been executed yet."
            )

        settings = load_settings()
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
        """
        if not run_results:
            raise ValueError("run_results is empty — nothing to evaluate")

        mismatched = [r.run_id for r in run_results if r.run_id != self.run_id]
        if mismatched:
            raise ValueError(
                f"run_results contain run_id values that don't match this EvalCap's "
                f"run_id ({self.run_id!r}). Mismatched: {mismatched}. "
                "Do not mix results from different runs."
            )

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

        course_ids = [c.course_admin_id for c in run_result.results]
        courses: list[PostgresCourse | None] = await asyncio.gather(
            *[fetch_course(cid) for cid in course_ids]
        )
        course_map = {c.course_admin_id: c for c in courses if c is not None}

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
                    f"Table of Contents: {course.course_toc}"
                )

        prompt = (
            f"Training need: {run_result.query}\n\n"
            "Returned courses:\n\n" + "\n\n---\n\n".join(course_sections)
        )

        response = await self._model.query(
            query_input=prompt,
            params=self._params,
            options=self._options,
        )
        evaluation: CuratorEvaluation = response.message.parsed

        precision_at_k = None
        recall_at_n = None
        n_relevant_in_pool = None

        if query_obj and query_obj.relevant_course_ids:
            returned_ids = {c.course_admin_id for c in run_result.results}
            pool_ids = {c.course_admin_id for c in run_result.pool}
            relevant = query_obj.relevant_course_ids

            if returned_ids:
                precision_at_k = len(returned_ids & relevant) / len(returned_ids)
            if relevant:
                recall_at_n = len(pool_ids & relevant) / len(relevant)
            n_relevant_in_pool = len(pool_ids & relevant)

        return CuratorEvalResult(
            run_id=run_result.run_id,
            config_id=run_result.config_id,
            config_label=None,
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
