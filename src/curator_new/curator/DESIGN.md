# Curator: Pipeline Design

## Role

The Curator takes a user query (a natural language training need) and returns a ranked pool of
candidate courses identified by `course_admin_id`. For the learning path use case, it is called
once per module slot in a curriculum skeleton, producing a diverse multi-query pool that the
Mentor will select from and sequence.

The Curator is evaluated independently of the Mentor using stage-isolated evals.

---

## Design Principles

- Precision over recall. A tight, correct candidate set is more valuable than a comprehensive
  but noisy one.
- `course_admin_id` is the canonical identifier at every stage. Titles are for display only.
- All tunable parameters are treated as configuration. Evals select the golden config.
- Intermediate outputs at every stage are logged for failure attribution.
- The vocabulary mismatch problem (foundational courses under-ranked due to simpler language)
  is addressed at Stage 0 (document content) and Stage 2 (query construction), not papered
  over downstream.

---

## Pipeline Stages

### Stage 0: Document Preparation (Offline)

One-time job that builds the vector index. Changing any parameter here requires full re-indexing.

**What to embed:**
The current index embeds only `course_description` (the marketing blurb). This is insufficient.
Richer options, in order of preference:

1. **LLM-generated prose summary** - Feed `course_description` + `course_TOC` to an LLM and
   generate a ~150-word natural language summary: what the course covers, at what level, for
   whom, and what a learner can do after completing it. Embeds and retrieves as natural language
   with no query-document asymmetry. One-time cost across the library.

2. **Description + TOC concatenation** - Cheaper to generate but mixes prose and structured
   list text. Length dominance and formatting artifacts may degrade embedding quality. Viable
   fallback if LLM summary generation is not feasible.

3. **Description only** - Current state. Insufficient for level-aware retrieval.

**Document instruction prefix** (if using a prompted embedding model):
```
search_document: <document text>
```

**Tunable parameters:**

| Parameter | Options |
|---|---|
| Document content | description / description+TOC / LLM summary |
| Summary model | claude-haiku, gpt-4o-mini, gemini-flash (speed matters at scale) |
| Summary prompt | topic focus / level focus / outcomes focus |
| Embedding model | all-MiniLM-L6-v2 / all-mpnet-base-v2 / e5-large-v2 / nomic-embed-text-v1.5 / embeddinggemma-300m |
| Document instruction prefix | none / `passage:` (E5) / `search_document:` (Nomic) |
| Truncation strategy | truncate description / truncate TOC / truncate from end |

**Notes on embedding model selection:**
- MiniLM and mpnet are symmetric models. No instruction prefix support.
- E5-large-v2 and Nomic-embed-text-v1.5 support asymmetric query/document prefixes.
  For a retrieval task, these are better suited. Prefer one of these.
- EmbeddingGemma: evaluate on a held-out set before committing to full re-index.

---

### Stage 1: Curriculum Skeleton Generation

The user query is expanded into a structured curriculum skeleton before any retrieval occurs.
This is the primary mechanism for enforcing topical breadth and level diversity across the
candidate pool.

**Input:** raw user query (e.g., "I want to learn SEO")

**Output:** a `Curriculum` object with N modules, each containing:
- `title`: short module label (e.g., "Keyword Research Fundamentals")
- `description`: 1-2 sentence description of what this module covers
- `learning_objectives`: 2-4 bullet points

Each module becomes an independent retrieval query in Stage 2. The skeleton is also passed
to the Mentor as sequencing scaffolding.

**Tunable parameters:**

| Parameter | Options |
|---|---|
| Model | claude-sonnet / claude-haiku / gpt-4o / gpt-4o-mini / gemini-flash |
| Prompt template | see `prompts/skeleton.jinja2` |
| Number of modules | 3 / 4 / 5 / 6 / 8 |
| Module description richness | title only / title+description / title+description+objectives |
| Few-shot examples | none / 1-3 examples from golden dataset |
| Structured output schema | `Curriculum` pydantic model (fixed) |

**Eval hook:** skeleton quality can be assessed independently. For a set of known queries,
human reviewers rate whether the generated skeleton is a plausible canonical curriculum for
the topic. This is cheap to run (20-30 queries) and should be done before tuning downstream
stages.

---

### Stage 2: Query Construction

Each module in the skeleton is converted into a retrieval query string. The module spec is
richer than the original user query - it includes title, description, and learning objectives -
and naturally encodes the level and topical focus needed to retrieve the right courses.

**Query construction strategies:**

1. **Full module spec** - Concatenate module title + description + learning objectives into a
   single query string. Rich signal, directly reflects what the module needs.

2. **HyDE (Hypothetical Document Embedding)** - Use an LLM to generate a hypothetical course
   description (or TOC) for what an ideal course filling this module slot would look like. Embed
   that hypothetical document as the query. Maximizes query-document symmetry when documents
   are LLM-generated summaries. Adds one LLM call per module at query time.

3. **Module title only** - Fast and simple, but loses the richer context from description and
   objectives. Baseline.

**Query instruction prefix** (if using a prompted embedding model):
```
search_query: <query text>       # Nomic
query: <query text>              # E5
```

**Tunable parameters:**

| Parameter | Options |
|---|---|
| Query construction strategy | module title / full spec / HyDE |
| HyDE model | claude-haiku / gpt-4o-mini (latency matters here) |
| HyDE prompt | hypothetical course description / hypothetical TOC |
| Query instruction prefix | none / `query:` / `search_query:` |

---

### Stage 3: Retrieval (EBR)

Vector similarity search against the Chroma collection, one query per module.

**Tunable parameters:**

| Parameter | Options |
|---|---|
| n_results per module | 10 / 20 / 30 |
| Embedding model | must match Stage 0 index |

**Notes:**
- The embedding model used at query time must match the model used to build the index.
  Stage 0 and Stage 3 model choices are coupled.
- n_results controls the size of the per-module candidate set before deduplication. Larger
  n_results increases recall at the cost of a noisier pool for the reranker.

---

### Stage 4: Pool Assembly

Results from all per-module retrievals are merged into a single candidate pool.

**Operations:**
1. Deduplicate by `course_admin_id`. Keep the instance with the highest similarity score
   when a course appears in multiple module results.
2. Optionally cap pool size before passing to the reranker.

**Tunable parameters:**

| Parameter | Options |
|---|---|
| Deduplication strategy | exact ID match (default) / semantic similarity threshold |
| Max pool size | 20 / 50 / unbounded |

---

### Stage 5: Reranking

The deduplicated pool is reranked against a query. The reranker (a cross-encoder) scores
each course's content against the query and returns the top k.

**Critical design decision - what to rerank against:**
- **User query** - Simple, fast. The original training need. May favor relevance over
  curriculum fit.
- **Module description** - Per-module reranking. More targeted but requires running the
  reranker N times (once per module). May produce better per-slot precision.
- **Full curriculum skeleton** - Provides the most context but is a longer input;
  cross-encoders may truncate or lose signal.

**Reranker input per course:** `course_TOC` (not `course_description`). The TOC contains
the level-indicative chapter structure that allows the reranker to distinguish a foundations
course from an intermediate one. This is the fix for the variable-named-TOC-but-using-description
bug in the legacy implementation.

**Batch ranking:** Pass all candidate documents at once rather than one at a time. Produces
properly normalized comparative scores and is significantly faster.

**Tunable parameters:**

| Parameter | Options |
|---|---|
| Reranker model | bge-reranker-large / mxbai-rerank-large-v1 / cohere / colbert / flashrank |
| Rerank target | user query / module description / full curriculum |
| Rerank scope | global (full pool) / per-module |
| Document field for reranking | course_description / course_TOC / course_TOC_verbose |
| k (final output size) | 3 / 5 / 8 / 10 |

---

## Output

```python
list[CuratorResult]

@dataclass
class CuratorResult:
    course_admin_id: int
    course_title: str       # for display only
    score: float
    module_slot: str | None  # which skeleton module this was retrieved for
```

`module_slot` is preserved from Stage 2 retrieval to give the Mentor a hint about intended
placement, though the Mentor is not required to respect it.

---

## Golden Dataset

### Structure

```python
@dataclass
class CuratorGoldenExample:
    query: str                          # natural language training need
    relevant_course_ids: set[int]       # ground truth: courses that belong in a path for this query
    query_variants: list[str]           # alternative phrasings of the same need (optional)
```

### Sourcing

Existing learning paths in the SQL tables are the primary source. Mining approach:

1. Extract (learning_path_title, course_id_list) from the SQL tables.
2. Treat the learning path title as the canonical query.
3. The `relevant_course_ids` set is the courses in that path.
4. Optionally generate 2-3 query variants per example using an LLM (e.g., "I want to learn
   [topic]", "train my team on [topic]", "beginner course sequence for [topic]") to test
   query robustness.

Target dataset size: 100-200 examples covering diverse topics. Prioritize topic diversity
over volume.

---

## Eval Pipeline

### Metric: Precision@k and Recall@N

For each golden example:
- **Recall@N**: of the correct courses, how many appear anywhere in the pre-rerank pool
  (Stage 4 output)? Measures retrieval ceiling.
- **Precision@k**: of the top-k reranked courses, how many are in `relevant_course_ids`?
  Measures final output quality. Primary metric given precision-over-recall design goal.

### Stage-Isolated Evals

**Retrieval eval (Stages 0-4):**
Measures recall@N. Tells you whether the correct courses are entering the pool at all.
If recall@N is low, the problem is in document content, embedding model, or query construction.

**Reranker eval (Stage 5):**
Fix the input pool (use ground truth courses + N random contaminants). Measure precision@k.
Tells you whether the reranker can identify correct courses from a mixed pool, independently
of retrieval quality.

**End-to-end Curator eval:**
Full pipeline, measure precision@k on final output. Only run this after stage-isolated evals
show acceptable performance at each stage.

### Configuration Search

Each combination of tunable parameters is a configuration. The eval pipeline scores each
configuration on the golden dataset and ranks them by precision@k.

Suggested search order (highest expected impact first):
1. Document content (Stage 0) - fixes vocabulary mismatch at the source
2. Embedding model (Stage 0/3) - E5 vs MiniLM is a meaningful gap
3. Rerank target and document field (Stage 5) - TOC vs description changes reranker signal
4. Query construction strategy (Stage 2) - full spec vs HyDE
5. k and n_results values - tune after above are fixed

Note: Stage 0 changes require full re-indexing. Batch Stage 0 experiments together to
minimize re-indexing cost.

---

## Implementation Notes

- The `CuratorConfig` dataclass captures the full parameter set for a given run.
  Every eval run logs its config alongside its scores.
- Stage 0 (indexing) is a separate offline script, not part of the query-time pipeline.
- The query-time pipeline (Stages 1-5) should be runnable end-to-end with a single
  `Curate(query, config)` call that returns `list[CuratorResult]`.
- The eval harness runs `Curate(query, config)` for each (query, config) pair in the
  golden dataset and computes precision@k.
