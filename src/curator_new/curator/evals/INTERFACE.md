# Curator Eval Interface

## Overview

Three components in sequence:

```
EvalQuery list + CuratorConfig
        ↓
    RunHarness          runs the Curator pipeline, captures all stage outputs
        ↓
CuratorRunResult list   intermediate - one per query, all stage outputs attached
        ↓
    EvalCap             runs LLM-as-judge, computes metrics, flattens to rows
        ↓
CuratorEvalResult list  flat - one row per query, every field at the top level
        ↓
    RunSummary          aggregate stats across all queries for this config
```

All data models are defined in `models.py`.
Output is written to a run directory: `runs/{run_id}/`.

---

## Input

### 1. CuratorConfig

Defines the full parameter set for one pipeline variant. Every tunable parameter is a field.
`config_id` is derived automatically as an 8-character hash of the parameter values -
identical configs produce identical IDs, preventing duplicate runs.

```python
config = CuratorConfig(
    label="e5-llm-summary-bge-lnd",        # human-readable, optional
    # Stage 0: offline — changing these requires re-indexing Chroma
    document_content="llm_summary",
    embedding_model="e5-large-v2",
    document_instruction_prefix="passage:",
    summary_prompt_variant="level_focused", # named variant from prompts/summary/
    # Stage 1: skeleton generation
    skeleton_model="claude-haiku-4-5-20251001",
    skeleton_n_modules=5,
    skeleton_module_richness="title_description_objectives",
    skeleton_prompt_variant="lnd_persona",  # named variant from prompts/skeleton/
    skeleton_few_shot=False,
    # Stage 2: query construction
    query_strategy="full_spec",
    query_instruction_prefix="query:",
    hyde_prompt_variant=None,               # set if query_strategy == "hyde"
    # Stage 3: retrieval
    n_results=30,
    # Stage 4: pool assembly
    max_pool_size=50,
    # Stage 5: reranking
    reranker_model="bge",
    rerank_target="user_query",
    rerank_document_field="course_toc",
    k=5,
)
```

**Two classes of parameters:**

- **Stage 0 parameters** (`document_content`, `embedding_model`, `document_instruction_prefix`,
  `summary_prompt_variant`) are offline — changing them requires re-indexing Chroma. Batch
  Stage 0 experiments together to minimise re-indexing cost.

- **All other parameters** are query-time and can be varied freely between runs without
  re-indexing. These form the primary hyperparameter search space.

**Prompt parameters** (`skeleton_prompt_variant`, `summary_prompt_variant`, `hyde_prompt_variant`)
reference named Jinja2 templates stored in `curator/prompts/`. Adding a new prompt variant
means adding a file to that directory — no schema changes required. See `EVALS.md` for the
full prompt registry layout and tuning sequencing guidance.

### 2. EvalQuery list

A list of queries to evaluate against this config. Ground truth course IDs are optional -
include them when evaluating against the golden dataset to unlock precision@k and recall@N.

```python
queries = [
    EvalQuery(
        query_id="q001",
        query="I want to learn SEO from scratch",
        relevant_course_ids={4314028, 3892011, 2847103},  # from golden dataset
    ),
    EvalQuery(
        query_id="q002",
        query="Python for data science",
        relevant_course_ids=None,  # LLM judge only, no ground truth
    ),
]
```

Query IDs should be stable across runs so results for the same query can be compared
across different configs.

---

## Running

```python
from curator_new.curator.evals.harness import RunHarness
from curator_new.curator.evals.evaluator import EvalCap

run_id = "run_20260307_e5_llm_summary"

# Step 1: run the pipeline
harness = RunHarness(config=config, run_id=run_id)
run_results = await harness.execute(queries)
# -> list[CuratorRunResult], written to runs/{run_id}/run_results.jsonl

# Step 2: evaluate
evaluator = EvalCap(judge_model="gpt-4o", run_id=run_id)
eval_results = await evaluator.evaluate(run_results, queries)
# -> list[CuratorEvalResult], written to runs/{run_id}/eval_results.jsonl

# Step 3: summarize
summary = RunSummary.from_results(config=config, eval_results=eval_results, run_id=run_id)
summary.save(f"runs/{run_id}/summary.json")
```

---

## Output

### Directory structure

```
runs/
  {run_id}/
    config.json           full CuratorConfig, human-readable
    run_results.jsonl     one CuratorRunResult per line (intermediate, for debugging)
    eval_results.jsonl    one CuratorEvalResult per line (flat, for analysis)
    summary.json          aggregate metrics for this run
```

### eval_results.jsonl — the primary analysis artifact

One JSON object per line. Every field is a scalar or flat list - no nested objects.
Load directly into pandas:

```python
import pandas as pd
df = pd.read_json("runs/run_001/eval_results.jsonl", lines=True)
```

Example row:

```json
{
  "run_id": "run_20260307_e5_llm_summary",
  "config_id": "a3f8c201",
  "config_label": "e5-llm-summary-bge",
  "query_id": "q001",
  "query": "I want to learn SEO from scratch",
  "timestamp": "2026-03-07T10:30:00",

  "n_courses_returned": 5,
  "returned_course_ids": [4314028, 3892011, 2847103, 1923847, 3849201],
  "returned_course_titles": ["SEO Foundations", "SEO: Keyword Research", "..."],
  "skeleton_module_titles": ["Intro to SEO", "Keyword Research", "On-Page SEO", "Technical SEO", "Analytics"],
  "pool_size": 18,

  "relevance_score": 4,
  "level_appropriateness_score": 3,
  "topical_coverage_score": 4,
  "conciseness_score": 5,
  "total_score": 20,
  "quality_tier": "Production Ready",

  "relevance_reasoning": "All five courses are directly about SEO...",
  "level_appropriateness_reasoning": "SEO Foundations is present but no advanced course...",
  "topical_coverage_reasoning": "Keyword research and on-page SEO well covered...",
  "conciseness_reasoning": "No redundant inclusions, every course covers distinct ground...",

  "coverage_gaps": ["technical SEO", "local SEO"],
  "weakest_inclusion": "SEO: Social Media Integration - tangential to core SEO skills",

  "precision_at_k": 0.8,
  "recall_at_n": 0.67,
  "n_relevant_in_pool": 3
}
```

### Useful analysis patterns

```python
# Compare configs by mean total score
df.groupby(["config_id", "config_label"])["total_score"].mean().sort_values(ascending=False)

# Dimension breakdown by config
df.groupby("config_id")[
    ["relevance_score", "level_appropriateness_score",
     "topical_coverage_score", "conciseness_score"]
].mean()

# Quality tier distribution per config
df.groupby(["config_id", "quality_tier"]).size().unstack(fill_value=0)

# Queries failing on level (find vocabulary mismatch failures)
df[df["level_appropriateness_score"] <= 2][["query", "config_label", "level_appropriateness_reasoning"]]

# Most commonly cited coverage gaps across all runs
from collections import Counter
all_gaps = [gap for gaps in df["coverage_gaps"] for gap in gaps]
Counter(all_gaps).most_common(20)

# Config comparison on precision@k (when ground truth available)
df.dropna(subset=["precision_at_k"]).groupby("config_id")["precision_at_k"].mean()
```

### summary.json — quick config comparison

```json
{
  "run_id": "run_20260307_e5_llm_summary",
  "config_id": "a3f8c201",
  "config_label": "e5-llm-summary-bge",
  "n_queries": 50,
  "total_score": {"mean": 19.4, "min": 11, "max": 25, "std": 3.1},
  "relevance": {"mean": 4.1, "min": 2, "max": 5, "std": 0.7},
  "level_appropriateness": {"mean": 3.2, "min": 1, "max": 5, "std": 1.1},
  "topical_coverage": {"mean": 3.8, "min": 2, "max": 5, "std": 0.9},
  "conciseness": {"mean": 4.3, "min": 2, "max": 5, "std": 0.6},
  "quality_tier_counts": {
    "Production Ready": 22, "Acceptable": 18, "Needs Improvement": 8, "Failing": 2
  },
  "quality_tier_pct": {
    "Production Ready": 0.44, "Acceptable": 0.36, "Needs Improvement": 0.16, "Failing": 0.04
  },
  "mean_precision_at_k": 0.74,
  "mean_recall_at_n": 0.61,
  "top_coverage_gaps": ["technical SEO", "local SEO", "Excel pivot tables", "..."],
  "queries_with_weak_inclusion": 14
}
```

---

## Comparing Multiple Configs

Load multiple runs into a single dataframe:

```python
import pandas as pd
from pathlib import Path

runs_dir = Path("runs/")
frames = [
    pd.read_json(p, lines=True)
    for p in runs_dir.glob("*/eval_results.jsonl")
]
df = pd.concat(frames, ignore_index=True)

# Now compare across all configs on the same query set
pivot = df.pivot_table(
    index="query_id",
    columns="config_label",
    values="total_score"
)
```

For this to be meaningful, run multiple configs against the **same query list** with
**stable query_ids**. Keep a canonical `eval_queries.jsonl` file that all runs are
evaluated against.

---

## Canonical Eval Query File

```
curator/evals/
  eval_queries.jsonl    the canonical query set (stable query_ids, evolves slowly)
  rubric.py
  models.py
  harness.py
  evaluator.py
  EVALS.md
  INTERFACE.md
```

`eval_queries.jsonl` is the source of truth for what gets evaluated. Add queries
to it as the golden dataset grows. Never remove or re-ID existing queries - only append.
