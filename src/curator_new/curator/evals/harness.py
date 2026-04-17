from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from curator_new.curator.evals.models import (
    CuratorConfig,
    CuratorRunResult,
    EvalQuery,
)
from curator_new.curator.pipeline import CuratorPipeline

logger = logging.getLogger("curator")

_DEFAULT_RUNS_ROOT = Path(__file__).resolve().parents[4] / "runs"


class RunHarness:
    """
    Wraps CuratorPipeline for eval runs. Handles run directory creation,
    config persistence, sequential query execution, and JSONL output.
    """

    def __init__(
        self,
        config: CuratorConfig,
        run_id: str,
        runs_root: Path | None = None,
    ) -> None:
        self.config = config
        self.run_id = run_id
        self._run_dir = (runs_root if runs_root is not None else _DEFAULT_RUNS_ROOT) / run_id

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

        seen: set[str] = set()
        for q in queries:
            if q.query_id in seen:
                raise ValueError(
                    f"Duplicate query_id {q.query_id!r} in queries list. "
                    "Each query_id must be unique within a run."
                )
            seen.add(q.query_id)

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
            candidates, stage_timings = await pipeline.run(query.query)

            run_result = CuratorRunResult(
                run_id=self.run_id,
                config_id=self.config.config_id,
                query_id=query.query_id,
                query=query.query,
                timestamp=datetime.utcnow(),
                pool=[],
                results=candidates,
                stage_timings=stage_timings,
            )

            with jsonl_path.open("a") as f:
                f.write(run_result.model_dump_json() + "\n")

            results.append(run_result)
            logger.info(
                "Query complete",
                extra={"query_id": query.query_id, "position": f"{i}/{n}"},
            )

        return results
