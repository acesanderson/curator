# Design Doc Gap Fixes — Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the four code-level gaps identified in the adversarial design review: injectable `runs_root` (fixes broken tests), `stage_timings` sub-key contract, `EvalCap` run_id mismatch guard, and empty `relevant_course_ids` validation.

**Architecture:** Three targeted changes to existing modules. `CuratorPipeline.run()` changes its return type to expose sub-stage timings. `RunHarness` and `EvalCap` accept an explicit `runs_root` parameter so tests can use `tmp_path` without `chdir`. `EvalCap` adds a run_id mismatch guard. `EvalQuery` gets a pydantic validator rejecting empty `relevant_course_ids`.

**Tech Stack:** Python 3.13, pydantic v2, pytest, pytest-asyncio

---

## File Map

| File | Change |
|---|---|
| `src/curator_new/curator/evals/harness.py` | Add `runs_root` param; unpack tuple from `CuratorPipeline.run()` |
| `src/curator_new/curator/evals/evaluator.py` | Add `runs_root` param; add run_id mismatch guard |
| `src/curator_new/curator/evals/models.py` | Add `EvalQuery` validator rejecting empty `relevant_course_ids` |
| `src/curator_new/curator/pipeline.py` | `CuratorPipeline.run()` returns `tuple[list[CourseCandidate], dict[str, float]]` |
| `tests/test_run_harness.py` | Update mocks for tuple return; pass `runs_root=tmp_path/"runs"` |
| `tests/test_eval_cap.py` | Pass `runs_root=tmp_path/"runs"`; add run_id mismatch + empty-set tests |
| `tests/test_curator_pipeline.py` | Update assertions for tuple return; add stage_timings key test |
| `tests/test_curator_models.py` | Add `EvalQuery` empty-set validator test |

---

## Chunk 1: Injectable runs_root + EvalQuery validator

### Task 1: Make `runs_root` injectable in `RunHarness` and `EvalCap`

The `_RUNS_ROOT` anchor fix (changed from `Path("runs")` to `Path(__file__).parents[4] / "runs"`) broke all existing tests that used `monkeypatch.chdir(tmp_path)` to control the runs directory. The fix: accept `runs_root: Path | None = None` in `__init__`, defaulting to the anchored path.

**Files:**
- Modify: `src/curator_new/curator/evals/harness.py`
- Modify: `src/curator_new/curator/evals/evaluator.py`
- Modify: `tests/test_run_harness.py`
- Modify: `tests/test_eval_cap.py`

- [ ] **Step 1: Update `RunHarness.__init__` to accept `runs_root`**

In `src/curator_new/curator/evals/harness.py`, change:
```python
_RUNS_ROOT = Path(__file__).resolve().parents[4] / "runs"

class RunHarness:
    def __init__(self, config: CuratorConfig, run_id: str) -> None:
        self.config = config
        self.run_id = run_id
        self._run_dir = _RUNS_ROOT / run_id
```
To:
```python
_DEFAULT_RUNS_ROOT = Path(__file__).resolve().parents[4] / "runs"

class RunHarness:
    def __init__(
        self,
        config: CuratorConfig,
        run_id: str,
        runs_root: Path | None = None,
    ) -> None:
        self.config = config
        self.run_id = run_id
        self._run_dir = (runs_root if runs_root is not None else _DEFAULT_RUNS_ROOT) / run_id
```

- [ ] **Step 2: Update `EvalCap.__init__` to accept `runs_root`**

In `src/curator_new/curator/evals/evaluator.py`, change:
```python
_RUNS_ROOT = Path(__file__).resolve().parents[4] / "runs"

class EvalCap:
    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self._run_dir = _RUNS_ROOT / run_id
```
To:
```python
_DEFAULT_RUNS_ROOT = Path(__file__).resolve().parents[4] / "runs"

class EvalCap:
    def __init__(self, run_id: str, runs_root: Path | None = None) -> None:
        self.run_id = run_id
        self._run_dir = (runs_root if runs_root is not None else _DEFAULT_RUNS_ROOT) / run_id
```

- [ ] **Step 3: Update `test_run_harness.py` — replace `monkeypatch.chdir` with explicit `runs_root`**

Replace every occurrence of:
```python
monkeypatch.chdir(tmp_path)
RunHarness(config=_base_config(), run_id="test-run")
```
With:
```python
RunHarness(config=_base_config(), run_id="test-run", runs_root=tmp_path / "runs")
```

And for the test that pre-creates the directory:
```python
# Before
monkeypatch.chdir(tmp_path)
run_dir = tmp_path / "runs" / "test-run"
run_dir.mkdir(parents=True)
RunHarness(config=_base_config(), run_id="test-run")

# After
runs_root = tmp_path / "runs"
run_dir = runs_root / "test-run"
run_dir.mkdir(parents=True)
RunHarness(config=_base_config(), run_id="test-run", runs_root=runs_root)
```

Remove all `monkeypatch` parameters from these test functions.

- [ ] **Step 4: Update `test_eval_cap.py` — replace `monkeypatch.chdir` with explicit `runs_root`**

Replace every occurrence of:
```python
monkeypatch.chdir(tmp_path)
(tmp_path / "runs" / "test-run").mkdir(parents=True)
EvalCap(run_id="test-run")
```
With:
```python
runs_root = tmp_path / "runs"
(runs_root / "test-run").mkdir(parents=True)
EvalCap(run_id="test-run", runs_root=runs_root)
```

Remove all `monkeypatch` parameters from these test functions.

- [ ] **Step 5: Run tests**

```bash
cd /Users/bianders/vibe/curator-new
uv run pytest tests/test_run_harness.py tests/test_eval_cap.py -v
```

Expected: all previously passing tests pass again.

- [ ] **Step 6: Commit**

```bash
git add src/curator_new/curator/evals/harness.py \
        src/curator_new/curator/evals/evaluator.py \
        tests/test_run_harness.py \
        tests/test_eval_cap.py
git commit -m "fix: make runs_root injectable in RunHarness and EvalCap for test isolation"
```

---

### Task 2: Add `EvalQuery` validator rejecting empty `relevant_course_ids`

Empty set (`set()`) is not `None` — it passes the `if relevant_course_ids` guard at call sites but causes division by zero in Recall@N computation. Reject it at construction time.

**Files:**
- Modify: `src/curator_new/curator/evals/models.py`
- Modify: `tests/test_curator_models.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_curator_models.py`:

```python
def test_evalquery_rejects_empty_relevant_course_ids():
    """EvalQuery with relevant_course_ids=set() must raise ValidationError."""
    from pydantic import ValidationError
    with pytest.raises(ValidationError, match="relevant_course_ids"):
        EvalQuery(query_id="q1", query="SEO", relevant_course_ids=set())
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_curator_models.py::test_evalquery_rejects_empty_relevant_course_ids -v
```

Expected: FAIL — no validation error raised.

- [ ] **Step 3: Add validator to `EvalQuery`**

In `src/curator_new/curator/evals/models.py`, add the import and validator:

```python
from pydantic import BaseModel, Field, computed_field, field_validator
```

Add to `EvalQuery`:
```python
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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/test_curator_models.py::test_evalquery_rejects_empty_relevant_course_ids -v
```

Expected: PASS.

- [ ] **Step 5: Run full model tests**

```bash
uv run pytest tests/test_curator_models.py -v
```

Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/curator_new/curator/evals/models.py tests/test_curator_models.py
git commit -m "feat: reject empty relevant_course_ids on EvalQuery to prevent Recall@N division by zero"
```

---

## Chunk 2: stage_timings contract + EvalCap run_id guard

### Task 3: `CuratorPipeline.run()` returns stage_timings

The spec requires `CuratorRunResult.stage_timings` to contain exactly the keys `"embedding"`, `"retrieval"`, and `"reranking"`. Currently `RunHarness` sets `{"total": elapsed}` because `CuratorPipeline.run()` doesn't expose sub-timings. Fix: change the return type to `tuple[list[CourseCandidate], dict[str, float]]`.

**Files:**
- Modify: `src/curator_new/curator/pipeline.py`
- Modify: `src/curator_new/curator/evals/harness.py`
- Modify: `tests/test_curator_pipeline.py`
- Modify: `tests/test_run_harness.py`

- [ ] **Step 1: Write the failing stage_timings test**

Add to `tests/test_curator_pipeline.py`:

```python
@pytest.mark.asyncio
async def test_run_returns_stage_timings_with_correct_keys():
    """run() returns (candidates, stage_timings) where timings has embedding/retrieval/reranking."""
    config = _base_config(k=1, n_results=5)
    with patch(
        "curator_new.curator.pipeline.count_indexed",
        new=AsyncMock(return_value=100),
    ):
        pipeline = CuratorPipeline(config)

    mock_course = MagicMock()
    mock_course.course_admin_id = 1
    mock_course.course_title = "Test"
    mock_course.course_toc = "toc"

    mock_rerank_doc = MagicMock()
    mock_rerank_doc.id = 1
    mock_rerank_result = MagicMock()
    mock_rerank_result.document = mock_rerank_doc
    mock_rerank_result.score = 0.9
    mock_rerank_response = MagicMock()
    mock_rerank_response.results = [mock_rerank_result]

    with (
        patch("curator_new.curator.pipeline.embed_query", new=AsyncMock(return_value=[0.1] * 384)),
        patch("curator_new.curator.pipeline.query_similar", new=AsyncMock(return_value=[
            {"course_admin_id": 1, "similarity": 0.9},
        ])),
        patch("curator_new.curator.pipeline.fetch_course", new=AsyncMock(return_value=mock_course)),
        patch("curator_new.curator.pipeline.HeadwaterAsyncClient") as mock_client_cls,
    ):
        mock_client = AsyncMock()
        mock_client.reranker.rerank = AsyncMock(return_value=mock_rerank_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client_cls.return_value = mock_client

        candidates, timings = await pipeline.run("SEO")

    assert set(timings.keys()) == {"embedding", "retrieval", "reranking"}
    assert all(isinstance(v, float) for v in timings.values())
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_curator_pipeline.py::test_run_returns_stage_timings_with_correct_keys -v
```

Expected: FAIL — `run()` returns a list, not a tuple.

- [ ] **Step 3: Update `CuratorPipeline.run()` to return `tuple[list[CourseCandidate], dict[str, float]]`**

In `src/curator_new/curator/pipeline.py`, update the `run` method:

```python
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
    raw_candidates = await self._retrieve_with_embedding(query, embedding)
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
    total_seconds = sum(stage_timings.values())

    logger.info(
        "CuratorPipeline.run complete",
        extra={"config_id": config.config_id, "result_count": len(results), "total_seconds": total_seconds},
    )

    return results, stage_timings
```

Also add the helper that `run()` now delegates the embedding step to, to avoid double-embedding:

```python
async def _retrieve_with_embedding(self, query: str, embedding: list[float]) -> list[CourseCandidate]:
    """Run cosine similarity search using a pre-computed embedding."""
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
```

Remove the old `_retrieve` method. The new `_retrieve_with_embedding` takes a pre-computed embedding rather than computing one itself.

- [ ] **Step 4: Update `RunHarness.execute()` to unpack the tuple**

In `src/curator_new/curator/evals/harness.py`, update the execute loop:

```python
# Before
candidates = await pipeline.run(query.query)
# ... build CuratorRunResult with stage_timings={"total": elapsed}

# After
candidates, stage_timings = await pipeline.run(query.query)
# ... build CuratorRunResult with stage_timings=stage_timings
```

Remove the `t = time.monotonic()` / `elapsed = time.monotonic() - t` timing logic from `execute()` — the pipeline now owns all timing.

- [ ] **Step 5: Update existing pipeline tests for tuple return**

In `tests/test_curator_pipeline.py`, update every test that does:
```python
results = await pipeline.run("SEO fundamentals")
```
To:
```python
results, timings = await pipeline.run("SEO fundamentals")
```

And update the harness mock in `tests/test_run_harness.py`:
```python
# Before
mock_pipeline.run = AsyncMock(return_value=[])

# After
mock_pipeline.run = AsyncMock(return_value=([], {}))
```

- [ ] **Step 6: Run all affected tests**

```bash
uv run pytest tests/test_curator_pipeline.py tests/test_run_harness.py -v
```

Expected: all pass, including `test_run_returns_stage_timings_with_correct_keys`.

- [ ] **Step 7: Add stage_timings key test for RunHarness output**

Add to `tests/test_run_harness.py`:

```python
@pytest.mark.asyncio
async def test_run_results_stage_timings_keys(tmp_path):
    """run_results.jsonl entries must have stage_timings with exactly the three required keys."""
    import json
    runs_root = tmp_path / "runs"
    harness = RunHarness(config=_base_config(), run_id="test-run", runs_root=runs_root)

    queries = [EvalQuery(query_id="q1", query="SEO")]

    with patch("curator_new.curator.evals.harness.CuratorPipeline") as mock_pipeline_cls:
        mock_pipeline = AsyncMock()
        mock_pipeline.run = AsyncMock(return_value=(
            [],
            {"embedding": 0.1, "retrieval": 0.2, "reranking": 0.3},
        ))
        mock_pipeline_cls.return_value = mock_pipeline
        await harness.execute(queries)

    jsonl_path = runs_root / "test-run" / "run_results.jsonl"
    line = json.loads(jsonl_path.read_text().strip())
    assert set(line["stage_timings"].keys()) == {"embedding", "retrieval", "reranking"}
```

- [ ] **Step 8: Run test**

```bash
uv run pytest tests/test_run_harness.py::test_run_results_stage_timings_keys -v
```

Expected: PASS.

- [ ] **Step 9: Commit**

```bash
git add src/curator_new/curator/pipeline.py \
        src/curator_new/curator/evals/harness.py \
        tests/test_curator_pipeline.py \
        tests/test_run_harness.py
git commit -m "feat: CuratorPipeline.run() returns stage_timings with embedding/retrieval/reranking keys"
```

---

### Task 4: `EvalCap` run_id mismatch guard

`EvalCap.evaluate()` currently writes results to `self._run_dir` regardless of which run the results came from. If `run_results` contains entries with a different `run_id`, they get written to the wrong directory silently. Add a validation guard.

**Files:**
- Modify: `src/curator_new/curator/evals/evaluator.py`
- Modify: `tests/test_eval_cap.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_eval_cap.py`:

```python
@pytest.mark.asyncio
async def test_evaluate_raises_on_run_id_mismatch(tmp_path):
    """evaluate() raises ValueError if any run_result.run_id != self.run_id."""
    from datetime import datetime
    runs_root = tmp_path / "runs"
    (runs_root / "run-a").mkdir(parents=True)

    cap = EvalCap(run_id="run-a", runs_root=runs_root)

    mismatched = CuratorRunResult(
        run_id="run-b",       # <-- wrong run_id
        config_id="abc",
        query_id="q1",
        query="SEO",
        timestamp=datetime.utcnow(),
        pool=[],
        results=[],
        stage_timings={},
    )

    with pytest.raises(ValueError, match="run_id"):
        await cap.evaluate([mismatched], [])
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_eval_cap.py::test_evaluate_raises_on_run_id_mismatch -v
```

Expected: FAIL — no error raised currently.

- [ ] **Step 3: Add run_id mismatch guard to `EvalCap.evaluate()`**

In `src/curator_new/curator/evals/evaluator.py`, add at the top of `evaluate()` after the empty-list check:

```python
async def evaluate(
    self,
    run_results: list[CuratorRunResult],
    queries: list[EvalQuery],
) -> list[CuratorEvalResult]:
    if not run_results:
        raise ValueError("run_results is empty — nothing to evaluate")

    mismatched = [r.run_id for r in run_results if r.run_id != self.run_id]
    if mismatched:
        raise ValueError(
            f"run_results contain run_id values that don't match this EvalCap's run_id "
            f"({self.run_id!r}). Mismatched: {mismatched}. "
            "Do not mix results from different runs."
        )

    # ... rest of method unchanged
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/test_eval_cap.py::test_evaluate_raises_on_run_id_mismatch -v
```

Expected: PASS.

- [ ] **Step 5: Run full test suite**

```bash
uv run pytest -v
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/curator_new/curator/evals/evaluator.py tests/test_eval_cap.py
git commit -m "feat: EvalCap.evaluate() validates run_id consistency across all run_results"
```

---

## Final Verification

- [ ] **Run the complete test suite and confirm all pass**

```bash
uv run pytest -v --tb=short
```

Expected output: all tests green. Count should be ≥ 46 (42 existing + 4 new).
