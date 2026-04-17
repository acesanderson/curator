# Curator Eval Methodology

## Goal

Measure and optimize the quality of Curator output: given a user query describing a training need,
did the Curator return the right candidate courses?

Primary design constraint: **precision over recall**. A tight, correct set is more valuable than
a comprehensive but noisy one.

---

## Primary Approach: LLM-as-Judge with Human Calibration

### The Loop

1. Run Curator on a set of queries, collect result sets
2. Run LLM-as-judge on each (query, result_set) pair using `CuratorEvaluation` rubric
3. Hand-annotate the same examples independently
4. Compare scores: categorize disagreements, identify systematic rubric failures
5. Refine rubric, repeat

The rubric is the pydantic model in `rubric.py`. The Field descriptions double as prompt
instructions - updating the rubric updates the prompt automatically.

### Calibration Notes

- **Do not maximize agreement rate.** Agreement on easy cases is not signal. The informative
  examples are the disagreements. Categorize them: ambiguous rubric, LLM misapplication,
  or human inconsistency.

- **Measure your own noise floor.** Re-annotate 10 examples from the original set one week
  later without looking at prior scores. Human self-agreement is typically ~80%. Any LLM-human
  disagreement rate below this threshold is not meaningful signal for rubric changes.

- **Hold out 10 examples.** Of each 50-example annotation batch, hold 10 back. Do not use
  them to refine the rubric. Use them after each rubric iteration to check whether improvements
  generalized or overfit to the 40 training examples.

- **Use a different model for judging than for pipeline steps.** If skeleton generation uses
  Claude Sonnet, the judge should use GPT-4o or Gemini, and vice versa. Breaks the most direct
  circularity loop.

### Stopping Condition

Stop iterating on the rubric when disagreement patterns stop teaching you something new about
what "good" means. This is a qualitative judgment. A reasonable heuristic: when two consecutive
rubric iterations produce no new disagreement categories on the hold-out set.

---

## Hand Annotation Scorer

The scorer is a terminal CLI tool (`scorer.py`) that works through a queue of Curator
results awaiting human annotation. It is the primary mechanism for calibrating the LLM
judge and building the golden dataset.

### Design Principles (from reference implementation)

**Queue-based, resumable.** The scorer scans `runs/annotations/` for eval results that
have LLM judge scores but no human annotation yet. It works through them sequentially
and saves each annotation immediately on completion. Quitting mid-session loses nothing.

**Score blind.** The human annotator scores first. LLM judge scores are revealed only
after the human submits, to prevent anchoring. The scorer then displays a side-by-side
comparison and prompts for notes on any disagreement. This comparison is what drives
rubric refinement.

**Component judgments, not holistic scores.** The scorer asks for each rubric dimension
independently (relevance, level, topical coverage, conciseness), mirroring the structure
of `CuratorEvaluation`. It does not ask "rate this result 1-5 overall." Holistic scores
are less stable and harder to disagree on productively.

**Unannotatable escape hatch.** Some queries have no confident ground truth - the topic
is too ambiguous, the library coverage is too thin, or the correct answer is genuinely
contested. These are flagged as `unannotatable` rather than forced into a score. They
are excluded from precision@k but retained for analysis.

**Tier classification.** Every annotated result is tagged with one of three tiers:

| Tier | Meaning | Primary use |
|---|---|---|
| `calibration_anchor` | Clear-cut case, correct answer is obvious | Validating the LLM judge; should never flip across rubric iterations |
| `gold_question` | Edge case, answer is interesting or debatable | Most informative for rubric refinement |
| `genuine_ambiguity` | No confident ground truth | Excluded from precision@k; flags library gaps or query design issues |

Prefer a mix of all three. Calibration anchors validate the judge; gold questions
improve it; genuine ambiguities surface the limits of the eval methodology itself.

**Status mode.** `python scorer.py --status` shows queue state (annotated / pending /
not ready) without entering the annotation loop. Useful for tracking progress across
annotation sessions.

### What the Scorer Displays Per Result

For each result awaiting annotation:

1. The query string
2. The returned courses: title + short description + key TOC sections (enough to judge
   level and relevance without reading the full course)
3. Coverage gaps flagged by the LLM judge (shown after human scores are submitted)
4. The LLM judge's scores per dimension (shown after human scores are submitted)
5. Side-by-side diff of human vs. LLM scores for any disagreeing dimensions

### Annotation Fields Saved

```python
{
    "unannotatable": False,
    "relevance_score": 4,
    "level_appropriateness_score": 3,
    "topical_coverage_score": 4,
    "conciseness_score": 5,
    "coverage_gaps": ["technical SEO", "local SEO"],
    "weakest_inclusion": "Content Marketing Foundations",
    "tier": "gold_question",
    "comment": "Level score docked because no foundational course present",
    "annotated_at": "2026-03-07T10:30:00Z",
    "llm_agreement": {              # computed at save time
        "relevance": True,
        "level_appropriateness": False,
        "topical_coverage": True,
        "conciseness": True,
    }
}
```

`llm_agreement` per dimension is computed automatically at save time by comparing
human scores to the LLM judge scores already in the eval result. This drives the
rubric iteration analysis without requiring a separate comparison step.

### Scorer Implementation

See `scorer.py` in this directory. Run from the project root:

```
python -m curator_new.curator.evals.scorer            # work through the queue
python -m curator_new.curator.evals.scorer --status   # show queue state
```

---

## Golden Dataset: Byproduct of Annotation

Every hand-annotated batch produces ground truth examples. Structure:

```python
@dataclass
class CuratorGoldenExample:
    query: str
    relevant_course_ids: set[int]      # courses that belong in a result set for this query
    irrelevant_course_ids: set[int]    # confirmed non-relevant courses (from annotation)
    coverage_gaps: list[str]           # sub-topics missing from the library or hard to retrieve
    annotated_at: str                  # ISO date
    notes: str                         # annotator observations
```

Target: 150-200 annotated examples covering diverse topics. Deliberately include:
- Broad, well-defined topics (easy cases - "Python for data science", "Excel fundamentals")
- Niche or emerging topics ("AI governance", "prompt engineering for product managers")
- Ambiguous queries ("communication skills", "leadership for engineers")
- Multi-disciplinary needs ("finance for software engineers")

Avoid over-indexing on topics where you have confident opinions. Hard cases are more valuable
for rubric calibration than easy ones.

---

## Eval Strategies

### Strategy 1: LLM-as-Judge (Primary, MVP)

**Role:** Fast directional signal on configuration changes. Primary metric during iteration.

**When to run:** Any time a tunable parameter changes (embedding model, document content,
reranker model, prompt template, etc.)

**Metric:** Mean `total_score` and `quality_tier` distribution across eval set.

**Limitations:**
- Circular if judge model matches pipeline model
- Judge stability requires averaging over multiple runs for close comparisons
- Popularity bias: well-known courses score better regardless of fit

**Implementation:** Pass query + course set (title + description + TOC per course) to the
judge. Request structured output matching `CuratorEvaluation`. Log the full model instance.

---

### Strategy 2: Hard Negative Eval (Targeted Regression Testing)

**Role:** Directly tests the vocabulary mismatch failure mode. Use after any Stage 0 or
Stage 5 change to verify that foundational courses are not being under-ranked.

**Construction:** Run the Curator on learning path topics. Courses returned that are NOT
in the ground truth learning path for that topic, but are topically adjacent, are hard
negative candidates. Human spot-check to filter out legitimately relevant courses that
happen not to be in the learning path.

**Metric:** Does the Curator rank `correct_course` above `hard_negative_course` for a
given query? Binary pass/fail per triple.

**Key triples to construct:**
- (query, foundational_course, intermediate_course_in_same_topic) - tests level discrimination
- (query, on_topic_course, adjacent_topic_course) - tests topical precision

**When to run:** After re-indexing with new document content or embedding model.
Not needed for prompt-only changes.

---

### Strategy 3: Existing Learning Paths as Ground Truth

**Role:** Baseline and regression detection. Imperfect but free.

**Sourcing:** SQL tables → (learning_path_topic, course_id_list) pairs. Topic becomes the
query; course_id_list becomes `relevant_course_ids`.

**Metric:** precision@k and recall@N against the course_id set.

**Limitations:**
- Anchors optimization to historical human curation decisions of unknown quality
- Learning path titles are not representative of real user query phrasing
- A course not in the learning path may still be a valid Curator result (false negatives)

**Appropriate use:** Catching catastrophic regressions. Not suitable for fine-grained
parameter optimization. Do not treat high precision@k here as evidence of quality - it
may mean you've optimized toward past mistakes.

---

### Strategy 4: Synthetic Query Generation (Index Health Only)

**Role:** Smoke test after re-indexing. Not an optimization metric.

**Method:** For a sample of courses, generate 3-5 natural language queries that should
retrieve that course. Measure whether the course appears in the top N results.

**Value add:** Detecting "dark" courses - courses that are unretrievable for any reasonable
query due to poor description content, embedding outliers, or niche vocabulary. Useful for
catalog quality monitoring and identifying courses that need description improvement.

**Not useful for:** Ranking quality, configuration optimization, or any comparison between
pipeline variants.

---

## Stage-Isolated Eval Hooks

Each stage has an independent eval hook. Run these in isolation before end-to-end eval
to attribute failures to specific stages.

| Hook | Stage | Metric | What failure means |
|---|---|---|---|
| Retrieval eval | Post-Stage 4 (pool) | recall@N | Correct courses not entering pool - fix document content or embedding model |
| Reranker eval | Post-Stage 5 | precision@k on fixed pool | Reranker can't discriminate - fix reranker model or document field |
| End-to-end eval | Post-Stage 5 | precision@k full pipeline | Composite quality measure |

For the reranker eval specifically: inject known-correct courses into the pool alongside
N random contaminants and measure whether reranker surfaces the correct courses. This
isolates reranker quality from retrieval quality.

---

## Hyperparameter Tuning Strategy

The Curator has two distinct types of tunable parameters that require different optimization
approaches.

### Space 1: Finite / Enumerable Parameters

These are standard hyperparameters. Grid search applies directly.

| Parameter | Type |
|---|---|
| `document_content` | 3 discrete options |
| `embedding_model` | 5 discrete options |
| `document_instruction_prefix` | discrete (model-specific, or None) |
| `query_instruction_prefix` | discrete (model-specific, or None) |
| `query_strategy` | 2 discrete options (`direct`, `hyde`) |
| `reranker_model` | 6 discrete options |
| `rerank_document_field` | 3 discrete options |
| `n_results`, `k` | integer ranges |
| `summary_prompt_variant` | N discrete named variants (see prompt registry below) |
| `hyde_prompt_variant` | N discrete named variants |

Each combination is a `CuratorConfig` instance; `config_id` ensures identical configs
don't run twice. Note: `document_content` and `embedding_model` changes require
re-indexing — batch those experiments together.

### Space 2: Prompt-Dependent Parameters (Infinite)

Two pipeline steps involve prompts, each with a different optimization approach:

**Stage 0 — document summary generation (offline, `llm_summary` only)**
Lowest priority. Offline and one-time. Main variation axis is emphasis: level, topics,
audience, outcomes. Write 3-5 named variants and treat as a discrete hyperparameter
(`summary_prompt_variant`). Re-index for each and eval. DSPy is overkill here.

**HyDE — hypothetical document generation (query-time, if enabled)**
If `query_strategy == "hyde"`, an LLM generates a hypothetical course description that
is embedded instead of the raw query. Main variation axis: emphasize level vs. content
vs. skill outcomes. 2-3 named variants (`hyde_prompt_variant`), treat as discrete.
Use Daisy for instruction-level search once variants are stable (see below).

**EvalCap — LLM judge**
Handled separately via the human calibration loop. Not part of config search.

### Prompt Registry

Rather than encoding raw prompt strings in `CuratorConfig`, store named prompt variants
in a registry directory and reference them by name:

```
curator/prompts/
  skeleton/
    lnd_persona.jinja2
    curriculum_specialist.jinja2
    direct.jinja2
  summary/
    level_focused.jinja2
    topics_focused.jinja2
    outcomes_focused.jinja2
  hyde/
    course_description.jinja2
    toc_style.jinja2
```

`CuratorConfig` then carries:
```python
skeleton_prompt_variant: str = "lnd_persona"   # filename stem
summary_prompt_variant: str = "level_focused"
hyde_prompt_variant: str | None = None
```

This converts prompt variation into a discrete hyperparameter. New variants are written
to the registry and included in the sweep without changing the config schema.

### Daisy for Instruction-Level Optimization

Once hyperparameters are stable and the eval set has 50+ annotated examples, use
**Daisy** (`$VIBE/daisy-project`) to run MIPROv2 instruction-level search on the HyDE
prompt step (the highest-leverage prompt-dependent parameter in the Curator).

Daisy wraps DSPy's MIPROv2 optimizer and returns portable plain-Python artifacts —
no DSPy dependency needed at inference time.

```python
import dspy
from daisy import optimize

class HyDEModule(dspy.Module):
    def __init__(self):
        self.generate = dspy.ChainOfThought("query -> hypothetical_course_description")

    def forward(self, query):
        return self.generate(query=query)

def metric(example, prediction):
    # Score by running the full Curator with the hypothetical doc as query
    # and comparing returned course IDs against relevant_course_ids
    # Must return a finite float
    ...

result = optimize(
    module=HyDEModule(),
    trainset=[{"query": q.query, "relevant_ids": q.relevant_course_ids} for q in annotated_queries],
    input_keys=["query"],
    metric=metric,
    lm="anthropic/claude-haiku-4-5-20251001",
    auto="light",
)

# Extract and store the optimized instruction
for artifact in result.predictors:
    print(artifact.instructions)  # paste into your hyde prompt template
    print(artifact.demos)         # use as few-shot examples
```

**Key Daisy constraints to keep in mind:**
- Metric function must return a finite `float` (not bool, not int)
- Do not call `optimize()` concurrently — `dspy.configure()` is global state
- Daisy deep-copies your module; your original is never modified
- If `result.improved` is False, `result.predictors` holds the pre-optimization baseline
- Need 50+ annotated `EvalQuery` examples with `relevant_course_ids` before this is meaningful

### Recommended Sequencing

**Never tune prompts and hyperparameters simultaneously.** Hold one constant while
varying the other.

1. **Establish a baseline** with `query_strategy="direct"`, a fast embedding model, and
   a single reranker. Do not touch prompt variants yet.
2. **Tune finite hyperparameters** (embedding model, document_content, reranker model,
   rerank_document_field, k, n_results). Highest expected impact, fast to iterate.
   Batch document_content changes to minimize re-indexing cost.
3. **Tune HyDE** by enabling `query_strategy="hyde"` and adding named variants to
   `prompts/hyde/`. Treat `hyde_prompt_variant` as a discrete hyperparameter.
4. **Apply Daisy to HyDE** once hyperparameters are locked and 50+ annotated examples
   are available. Daisy against a moving eval target produces noise, not signal.
5. **Tune Stage 0 prompt variants** last — offline and requires re-indexing.

### What Not to Do

- Do not run Daisy before hyperparameters are stable.
- Do not include raw prompt strings in `CuratorConfig`. Use the prompt registry.
- Do not treat Stage 0 prompt variants as high priority — they require re-indexing
  and have lower expected impact than query-time parameters.
- Do not call `daisy.optimize()` concurrently in the same process.

---

## Progression: From LLM Judge to Cheaper Alternatives

| Data volume | Recommended approach |
|---|---|
| 0-200 examples | LLM-as-judge (haiku or equivalent) with refined rubric |
| ~500 examples | Embedding classifier (logistic regression on course-set feature vectors) |
| 1000+ examples | Fine-tuned judge model (LoRA on Llama 8B or equivalent) |

Fine-tuning format when you get there: `(query + course_set + rubric) -> (reasoning + score)`.
Include reasoning in the output - models fine-tuned to produce reasoning before scoring
generalize better than those fine-tuned on score labels alone.

At the scale of this project (hundreds of eval runs, not millions), haiku-class API costs
are negligible. Do not over-engineer the judge infrastructure prematurely.
