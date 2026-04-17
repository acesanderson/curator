# Curator System Design

**Date:** 2026-03-07
**Scope:** Indexing pipeline, query pipeline, eval harness. Excludes Mentor.

---

## 1. Goal

Curator takes a natural language query describing a training need and returns the k most relevant courses from the LinkedIn Learning library, ranked by reranker score. It is a retrieval primitive — not a sequencer, not a curriculum planner. Higher-level workflows (Mentor) call it; it knows nothing about them.

---

## 2. Constraints and Non-Goals

**In scope:**
- Offline indexing of the full course library into pgvector
- Multiple simultaneous index variants: different `(document_content, embedding_model)` pairs can coexist in pgvector for side-by-side eval comparison
- Query-time pipeline: embed → retrieve → (optionally) HyDE → rerank → return top-k
- Eval harness: run pipeline against a query set, judge with LLM, produce flat output for analysis
- Hand-annotation scorer CLI for calibrating the LLM judge
- Config-driven hyperparameter search to find the golden config

**Not in scope:**
- Curriculum skeleton generation (Mentor)
- Course sequencing or ordering (Mentor)
- Multi-query fan-out / per-module retrieval (Mentor)
- Deduplication across multiple retrieval queries (Mentor)
- Any user-facing API, CLI entry point, or web interface
- Retry logic on external service failures
- Result caching at the query level — do not cache `(query, config_id)` pairs
- Parallel query execution inside `RunHarness` — queries run sequentially
- Course filtering by active/archived status — index all course_ids provided; caller filters
- Document truncation strategy — if a document exceeds the embedding model's token limit, that is the caller's problem; the pipeline does not truncate
- The `LI Level` metadata field — it is unreliable and must not be used
- Score normalization or threshold filtering on `CourseCandidate.score` — scores are returned as-is from the reranker; callers interpret them
- Query embedding caching — `embed_query` is called fresh on every `CuratorPipeline.run()` invocation; no LRU or memoization of `(text, model)` pairs

**Constraints:**
- `course_admin_id` is the canonical identifier throughout. Titles are for display only.
- Precision over recall. A tight, correct set is better than a comprehensive noisy one.
- All tunable parameters live in `CuratorConfig`. Evals select the golden config; humans do not hand-tune.
- Intermediate outputs at every stage are logged for failure attribution.
- No retries. External failures (headwater server, MongoDB, pgvector) raise immediately.
- `runs/` directory is anchored to the project root (the directory containing `src/`). All run output paths are resolved relative to it.

---

## 3. Interface Contracts

### 3.1 Data shapes

```python
class CuratorConfig(BaseModel, frozen=True):
    # --- Indexing (offline; changing these requires re-indexing) ---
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
    document_instruction_prefix: str | None = None   # "passage:" (E5), "search_document:" (Nomic)
    summary_prompt_variant: str = "level_focused"    # stem in prompts/summary/; only used when document_content == "llm_summary"

    # --- Query-time ---
    query_instruction_prefix: str | None = None      # "query:" (E5), "search_query:" (Nomic)
    n_results: int = 30                              # pool size before reranking; must be >= k
    k: int = 5                                       # final results returned after reranking
    query_strategy: Literal["direct", "hyde"] = "direct"
    hyde_model: str | None = None                    # required if query_strategy == "hyde"
    hyde_prompt_variant: str | None = None           # required if query_strategy == "hyde"; stem in prompts/hyde/
    reranker_model: Literal["bge", "mxbai", "cohere", "colbert", "flash", "mini"] = "bge"
    rerank_document_field: Literal[
        "course_description", "course_toc", "course_toc_verbose"
    ] = "course_toc"

    label: str | None = None  # human-readable, excluded from config_id hash

    @computed_field
    @property
    def config_id(self) -> str:
        """8-char MD5 of sorted parameter items (excluding label). Order-insensitive."""
        ...


class CourseCandidate(BaseModel):
    course_admin_id: int
    course_title: str    # display only
    score: float         # reranker score; higher is more relevant


class CuratorRunResult(BaseModel):
    """Full pipeline output for one query. Written to run_results.jsonl."""
    run_id: str
    config_id: str
    query_id: str
    query: str
    timestamp: datetime
    pool: list[CourseCandidate]     # pre-rerank; up to n_results candidates
    results: list[CourseCandidate]  # post-rerank; up to k candidates, descending score
    stage_timings: dict[str, float] # keys: "embedding", "retrieval", "reranking" (seconds)


class EvalQuery(BaseModel):
    query_id: str        # stable across runs — never reassign or reuse
    query: str
    relevant_course_ids: set[int] | None = None   # ground truth; enables precision@k / recall@N
    notes: str | None = None
```

### 3.2 Indexing pipeline

```python
class IndexingPipeline:
    def __init__(self, config: CuratorConfig) -> None: ...

    async def run(self, course_ids: list[int]) -> None:
        """
        Generate a document for each course, embed in batch, upsert to pgvector.

        - Empty course_ids list: raises ValueError immediately, no DB calls made.
        - course_admin_id not found in the postgres courses table: raises ValueError with the
          missing ID. (Source is postgres, not MongoDB — IndexingPipeline reads from courses table.)
        - Required field for the configured document_content variant is empty: raises ValueError
          with the course_admin_id. Required fields by variant:
            "description"     → course_description must be non-empty
            "description_toc" → course_description must be non-empty
            "transcript"      → course_transcript must be non-empty
            "llm_summary"     → synthetic_summary must be non-empty
        - headwater server failure: raises immediately.
        - Safe to re-run: upserts are idempotent. Re-running with identical inputs produces
          identical embedding values per (course_admin_id, document_content) row; indexed_at
          will differ.

        Document text produced per variant (the string embedded into the index):
            "description"     → course_description
            "description_toc" → course_description + "\n\n" + course_toc
            "transcript"      → course_transcript
            "llm_summary"     → synthetic_summary

        Logs at INFO: total courses to index, batch progress (every 64 courses),
        and final count on completion.
        """
```

### 3.3 Query pipeline

```python
class CuratorPipeline:
    def __init__(self, config: CuratorConfig) -> None:
        """
        Validates config at construction time. Raises before any query is attempted.

        Raises CuratorIndexError if count_indexed(embedding_model, document_content) == 0.
        Raises ValueError if query_strategy == "hyde" and hyde_model is None.
        Raises ValueError if query_strategy == "hyde" and hyde_prompt_variant is None.
        Raises ValueError if n_results < k.
        """

    async def run(self, query: str) -> list[CourseCandidate]:
        """
        Embed query → retrieve → rerank → return top config.k.

        - Returns up to config.k results. If the index contains fewer than k courses,
          returns however many exist — does not raise.
        - Raises ValueError if any course_admin_id returned by pgvector is absent from
          MongoDB. This signals a database consistency issue.
        - Raises immediately on any headwater server failure (embedding or reranking).
        - Results are ordered by descending reranker score.

        Logs at INFO: query (truncated to 80 chars), config_id, pool size, result count,
        and total wall-clock time.
        """
```

### 3.4 Eval harness

```python
class RunHarness:
    def __init__(self, config: CuratorConfig, run_id: str) -> None:
        """
        Raises ValueError if run_id directory already exists under runs/.
        Raises ValueError if any query_id appears more than once in the query list
        passed to execute().
        Creates runs/{run_id}/ and writes config.json at construction time.
        """

    async def execute(self, queries: list[EvalQuery]) -> list[CuratorRunResult]:
        """
        Runs CuratorPipeline sequentially (not concurrently) for each query.
        Writes each CuratorRunResult to run_results.jsonl immediately after completion
        — do not buffer. Partial results are preserved if execution is interrupted.
        Raises ValueError if queries list is empty.
        """


class EvalCap:
    def __init__(self, run_id: str) -> None:
        """
        Judge model is fixed: "gemini3" via conduit ModelAsync.
        run_id must correspond to an existing runs/{run_id}/ directory; raises
        ValueError if it does not exist.
        """

    async def evaluate(
        self,
        run_results: list[CuratorRunResult],
        queries: list[EvalQuery],
    ) -> list[CuratorEvalResult]:
        """
        For each run result:
          1. Batch-load course metadata (title, description, TOC) from MongoDB for
             all returned course_admin_ids.
          2. Call LLM judge with query + rich course metadata.
          3. Write CuratorEvalResult to eval_results.jsonl immediately on completion.

        Runs judge calls sequentially. If the judge fails on any query, the exception
        propagates immediately. Results written so far are preserved on disk.
        Raises ValueError if run_results is empty.
        """
```

### 3.5 RunSummary

```python
class DimensionStats(BaseModel):
    mean: float
    min: int
    max: int
    std: float


class RunSummary(BaseModel):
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

    quality_tier_counts: dict[str, int]   # tier name → count
    quality_tier_pct: dict[str, float]    # tier name → fraction (0.0–1.0)

    mean_precision_at_k: float | None     # None if no query has relevant_course_ids
    mean_recall_at_n: float | None        # None if no query has relevant_course_ids

    top_coverage_gaps: list[str]          # top 10 most frequent gap strings across all queries
    queries_with_weak_inclusion: int      # count of results where weakest_inclusion is not None

    @classmethod
    def from_results(
        cls,
        config: CuratorConfig,
        eval_results: list[CuratorEvalResult],
        run_id: str,
    ) -> RunSummary:
        """
        Compute aggregate statistics across all eval results for this run.
        Raises ValueError if eval_results is empty.
        """

    def save(self, path: Path) -> None:
        """Write to summary.json. Raises if parent directory does not exist."""
```

### 3.6 Output directory structure

All paths are relative to the project root (directory containing `src/`).

```
runs/
  {run_id}/
    config.json           written at RunHarness.__init__ time
    run_results.jsonl     one line appended per query as it completes
    eval_results.jsonl    one line appended per query as it completes
    summary.json          written by RunSummary.save()
```

**File format:** UTF-8, newline-delimited JSON. Each line is a complete JSON object.
No trailing newline required. Files are not locked between writes.

### 3.7 LLM judge

**Model:** `"gemini3"` (conduit alias). Fixed — not parameterizable. Using a different
model family than any pipeline model breaks circularity.

**Input per query:**
- The original query string
- For each returned course: `course_title`, `course_description`, `course_TOC`
- The rubric (field descriptions in `CuratorEvaluation` double as prompt instructions)

**Structured output:** `CuratorEvaluation` pydantic model (defined in `rubric.py`). Fields:

| Field | Type | Notes |
|---|---|---|
| `query` | `str` | Verbatim query, echoed back by judge |
| `relevance_score` | `Literal[1,2,3,4,5]` | Are courses on-topic? 5 = every course is a direct match |
| `relevance_reasoning` | `str` | 2-3 sentences, cite specific courses |
| `level_appropriateness_score` | `Literal[1,2,3,4,5]` | Right level range for the need? |
| `level_appropriateness_reasoning` | `str` | Note if foundational course is present |
| `topical_coverage_score` | `Literal[1,2,3,4,5]` | Key sub-topics covered? |
| `topical_coverage_reasoning` | `str` | Reference specific sub-topics |
| `conciseness_score` | `Literal[1,2,3,4,5]` | Free of redundant courses? |
| `conciseness_reasoning` | `str` | Identify redundant/marginal inclusions |
| `coverage_gaps` | `list[str]` | Specific missing sub-topics; empty if complete |
| `weakest_inclusion` | `str \| None` | Title + one-sentence reason; None if all defensible |
| `total_score` | `int` | Computed: `relevance*2 + level + topical + conciseness`. Range 5–25 |
| `quality_tier` | `Literal["Production Ready","Acceptable","Needs Improvement","Failing"]` | Derived: ≥21→Production Ready, ≥16→Acceptable, ≥11→Needs Improvement, else Failing |

`total_score` and `quality_tier` are computed in `model_post_init` — do not set them in the prompt.

**Instantiation pattern:**

```python
from conduit.core.model.model_async import ModelAsync
from conduit.domain.config.conduit_options import ConduitOptions
from conduit.domain.request.generation_params import GenerationParams
from conduit.utils.progress.verbosity import Verbosity
from conduit.config import settings

model = ModelAsync("gemini3")

options = ConduitOptions(
    project_name="curator",
    cache=settings.default_cache("curator"),
    verbosity=Verbosity.PROGRESS,
)

params = GenerationParams(
    model="gemini3",
    output_type="structured_response",
    response_model=CuratorEvaluation,
)

result = await model.query(query_input=prompt, params=params, options=options)
# result.message.parsed is a CuratorEvaluation instance
```

---

## 4. Acceptance Criteria

**CuratorConfig:**
- `config_id` is identical for two instances with identical parameter values, regardless of construction order.
- `config_id` differs for any two instances that differ on any field except `label`.
- Two instances differing only in `label` produce the same `config_id`.

**CuratorPipeline:**
- `__init__` raises `CuratorIndexError` when `count_indexed(embedding_model, document_content)` returns 0.
- `__init__` raises `ValueError` when `query_strategy == "hyde"` and `hyde_model is None`.
- `__init__` raises `ValueError` when `query_strategy == "hyde"` and `hyde_prompt_variant is None`.
- `__init__` raises `ValueError` when `n_results < k`.
- `run()` raises `ValueError` when any `course_admin_id` from pgvector is absent from MongoDB.
- `run()` propagates headwater client exceptions without wrapping them.
- `run()` returns a list of length ≤ k, never more than k elements.
- `run()` returns results ordered by descending `score`.
- `run()` emits an INFO log record with logger name `"curator"` and fields `config_id`, `result_count`, and `total_seconds` on every successful call.
- `run()` returns a `CuratorRunResult` where `stage_timings` contains exactly the keys `"embedding"`, `"retrieval"`, and `"reranking"`, each a `float` (wall-clock seconds).

**IndexingPipeline:**
- `run([])` raises `ValueError` before making any external call.
- `run([id])` raises `ValueError` when `id` is not found in MongoDB.
- `run([id])` raises `ValueError` when `course.course_description` is empty string.
- Running `run(course_ids)` twice with identical inputs produces identical `embedding` values in the pgvector table per `(course_admin_id, document_content)` row; `indexed_at` may differ.

**RunHarness:**
- `__init__` raises `ValueError` if `runs/{run_id}/` already exists.
- `execute([])` raises `ValueError`.
- `execute(queries)` raises `ValueError` if any `query_id` is duplicated within the list.
- `run_results.jsonl` contains one line per query after a complete run.
- Each line appended to `run_results.jsonl` is valid JSON parseable in isolation.
- If execution is interrupted after N queries, `run_results.jsonl` contains exactly N valid lines.

**EvalCap:**
- `__init__` raises `ValueError` if `runs/{run_id}/` does not exist.
- `evaluate([])` raises `ValueError`.
- Each line in `eval_results.jsonl` is parseable as `CuratorEvalResult.model_validate_json(line)` without error.
- `precision_at_k` and `recall_at_n` are `None` for any query whose `EvalQuery.relevant_course_ids` is `None`; they are `float` values in `[0.0, 1.0]` otherwise.

**RunSummary:**
- `from_results(config, [], run_id)` raises `ValueError`.
- `from_results` returns a `RunSummary` where `n_queries` equals `len(eval_results)`.
- `from_results` returns a `RunSummary` where `mean_precision_at_k` is `None` when no result has a non-`None` `precision_at_k`.
- `save(path)` raises `FileNotFoundError` if `path.parent` does not exist.
- `save(path)` writes a file parseable as `RunSummary.model_validate_json(path.read_text())` without error.

---

## 5. Error Handling / Failure Modes

| Failure | Behavior |
|---|---|
| `(embedding_model, document_content)` has no indexed rows | `CuratorIndexError` at `CuratorPipeline.__init__` |
| `n_results < k` | `ValueError` at `CuratorPipeline.__init__` |
| `query_strategy == "hyde"` but `hyde_model` or `hyde_prompt_variant` is `None` | `ValueError` at `CuratorPipeline.__init__` |
| `course_admin_id` from pgvector not in postgres courses table | `ValueError` — database consistency issue |
| Required field for configured `document_content` variant is empty during indexing | `ValueError` — do not index empty documents |
| `IndexingPipeline.run([])` | `ValueError` before any external call |
| Headwater server unreachable (embed or rerank) | Propagate immediately, no retry |
| MongoDB connection failure | Propagate immediately |
| pgvector connection failure | Propagate immediately |
| `hyde_prompt_variant` stem not found in `prompts/hyde/` | `FileNotFoundError` at query time |
| `summary_prompt_variant` stem not found in `prompts/summary/` | `FileNotFoundError` at indexing time |
| `RunHarness` run_id already exists | `ValueError` at `RunHarness.__init__` |
| `EvalCap` run_id does not exist | `ValueError` at `EvalCap.__init__` |
| Judge fails mid-batch | Propagate immediately; results written to disk so far are preserved |
| Pool size < k (fewer courses indexed than k) | Return what exists; do not raise |
| Duplicate `query_id` in queries passed to `execute()` | `ValueError` before any pipeline call |

---

## 6. Code Example

```python
from curator_new.curator.pipeline import IndexingPipeline, CuratorPipeline
from curator_new.curator.evals.harness import RunHarness
from curator_new.curator.evals.evaluator import EvalCap
from curator_new.curator.evals.models import CuratorConfig, EvalQuery, RunSummary
from curator_new.database.mongo import load_all_course_ids
from pathlib import Path

config = CuratorConfig(
    label="e5-toc-bge",
    document_content="description_toc",
    embedding_model="e5-large-v2",
    document_instruction_prefix="passage:",
    query_instruction_prefix="query:",
    n_results=30,
    k=5,
    reranker_model="bge",
    rerank_document_field="course_toc",
)

# --- Indexing (run once per index variant) ---
indexer = IndexingPipeline(config)
await indexer.run(list(load_all_course_ids()))

# --- Single query ---
curator = CuratorPipeline(config)  # raises CuratorIndexError if not indexed
results = await curator.run("SEO for financial services companies")
# -> [CourseCandidate(course_admin_id=..., course_title="...", score=0.94), ...]

# --- Eval run ---
queries = [EvalQuery(query_id="q001", query="SEO for financial services companies")]
harness = RunHarness(config=config, run_id="run_20260307_e5_toc_bge")
run_results = await harness.execute(queries)

evaluator = EvalCap(run_id="run_20260307_e5_toc_bge")
eval_results = await evaluator.evaluate(run_results, queries)

summary = RunSummary.from_results(config=config, eval_results=eval_results, run_id="run_20260307_e5_toc_bge")
summary.save(Path("runs/run_20260307_e5_toc_bge/summary.json"))
```

---

## 7. Observability

All logging uses the standard `logging` module. Logger name: `"curator"`.

| Event | Level | Fields |
|---|---|---|
| `IndexingPipeline.run` started | INFO | total courses, embedding_model, document_content |
| Batch indexed | INFO | batch_start, batch_end, elapsed_seconds |
| `IndexingPipeline.run` complete | INFO | total_indexed, total_elapsed_seconds |
| `CuratorPipeline.run` called | INFO | query (truncated 80 chars), config_id |
| Retrieval complete | INFO | pool_size, retrieval_seconds |
| Reranking complete | INFO | result_count, reranking_seconds |
| `CuratorPipeline.run` complete | INFO | config_id, result_count, total_seconds |
| `RunHarness.execute` started | INFO | run_id, config_id, n_queries |
| Query complete | INFO | query_id, position (e.g. "3/50") |
| `EvalCap.evaluate` started | INFO | run_id, n_results |
| Judge call complete | INFO | query_id, total_score, quality_tier |

No prompt content, course descriptions, or query text is logged beyond the 80-char query truncation. These may contain sensitive data.

**Stage timings** are captured on every `CuratorRunResult`:
```python
stage_timings: dict[str, float]
# keys: "embedding", "retrieval", "reranking"
# values: wall-clock seconds
```

---

## 8. Domain Language

| Term | Definition |
|---|---|
| **query** | A natural language string describing a training need. The sole runtime input to the Curator. |
| **course** | A LinkedIn Learning course. Identified exclusively by `course_admin_id` (int). Title is display-only. |
| **index variant** | One `(document_content, embedding_model)` combination in the pgvector table. Multiple variants can coexist for eval comparison. |
| **document** | The text generated per course and embedded into the index. Shape determined by `document_content`. |
| **embedding** | A float vector representation of a document or query, produced by the configured `embedding_model`. |
| **pool** | The pre-rerank candidate set returned by pgvector after vector similarity search. Up to `n_results` courses. |
| **candidate** | A single `CourseCandidate` at any post-retrieval stage. |
| **reranker** | A cross-encoder that scores (query, document) pairs. Always receives the full pool as a single batch. |
| **k** | The maximum number of results returned after reranking. A `CuratorConfig` field; part of `config_id`. |
| **run** | One execution of `RunHarness.execute()` against a query set under a fixed `CuratorConfig`. Identified by `run_id`. |
| **config** | A `CuratorConfig` instance. Uniquely identified by `config_id` (hash of parameter values). |
| **golden config** | The `CuratorConfig` that maximizes eval metrics across the canonical query set. |
| **judge** | The LLM (`"gemini3"`) evaluating Curator output quality using the `CuratorEvaluation` rubric. |
| **annotation** | Human scores on a Curator result, produced via `scorer.py`. Stored alongside judge scores. |
| **document text** | The string generated per course by `IndexingPipeline._generate_document_from_course()` and embedded into the index. Shape is determined by `document_content`: `"description"` → `course_description`; `"description_toc"` → `course_description + "\n\n" + course_toc`; `"transcript"` → `course_transcript`; `"llm_summary"` → `synthetic_summary`. |
| **run_id** | A caller-supplied string uniquely identifying one `RunHarness` execution. Used as the directory name under `runs/`. Must be unique across all past runs — runs are write-once. |
| **instruction prefix** | A string prepended to query or document text before embedding, required by asymmetric models. Query prefixes: E5 `"query:"`, Nomic `"search_query:"`, BGE-base/Snowflake `"Represent this sentence for searching relevant passages:"`. Document prefixes: E5 `"passage:"`, Nomic `"search_document:"`. Symmetric models (MiniLM, MPNet, BGE-M3, GTE-large, EmbeddingGemma) use `None`. |

---

## 9. Invalid State Transitions

- **Re-use a `query_id`** in `eval_queries.jsonl` for a different query — forbidden. Append only.
- **Call `CuratorPipeline.run()`** before the index is built — raises `CuratorIndexError` at `__init__`.
- **Set `query_strategy="hyde"` without `hyde_model` or `hyde_prompt_variant`** — raises `ValueError` at `__init__`.
- **Set `n_results < k`** — raises `ValueError` at `CuratorPipeline.__init__`.
- **Include `label` in the `config_id` hash** — forbidden. Two configs differing only in `label` must share a `config_id`.
- **Use `course_title` as an identifier** — titles are display-only. All inter-stage identity uses `course_admin_id`.
- **Index a course with an empty `course_description`** — raises `ValueError`. Empty documents corrupt the index.
- **Create a `RunHarness` with a `run_id` that already exists** — raises `ValueError`. Runs are write-once.
- **Pass `document_content != "llm_summary"` but reference `summary_prompt_variant`** — the field is silently ignored; this is not an error, but the variant has no effect.
- **Pass `relevant_course_ids=set()` (empty set, not `None`)** — forbidden. An empty set causes division by zero when computing Recall@N. Callers must either omit the field (`None`) or provide at least one ID.
- **Pass `run_results` to `EvalCap.evaluate()` where any `run_result.run_id` differs from the `run_id` passed to `EvalCap.__init__`** — forbidden. Results from a different run must not be evaluated under a different run directory. Behavior is undefined and output will be written to the wrong path.
