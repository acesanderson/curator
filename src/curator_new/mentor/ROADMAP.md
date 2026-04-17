# Mentor: Roadmap and Design POV

## Role

The Mentor is the sequencing layer. It receives a user query and the Curator's output (a ranked
pool of candidate courses identified by `course_admin_id`) and produces an ordered list of courses
that forms a coherent learning path: topically complete, scaffolded from foundational to advanced.

The Mentor is designed and evaluated independently of the Curator. It is eval'd by feeding it
known-good course pools (from ground truth learning paths) and measuring sequence quality.

---

## Inputs and Outputs

**Input:**
- User query (natural language training need)
- Candidate pool from Curator: list of `(course_admin_id, course_title, score)` tuples
- Full `Course` objects hydrated from MongoDB (available on demand)

**Output:**
- Ordered list of `course_admin_id` values representing the final learning path sequence

Titles and copy are derived downstream from IDs. The Mentor never outputs titles as identifiers.

---

## Pipeline Design (Current POV)

### Step 1: Curriculum Skeleton Generation

A single structured-output LLM call takes the user query and produces a `Curriculum` object:
- Topic
- Target audience
- List of modules, each with: title, description, learning objectives

This is the scaffold against which courses will be selected and sequenced. It encodes the
expected level progression (foundational -> intermediate -> advanced) implicitly through
module ordering.

**Key change from legacy:** One LLM call with structured output, not two calls (free text ->
JSON conversion). The skeleton is generated once and drives both retrieval (in the Curator)
and selection/sequencing here.

### Step 2: Course-to-Module Assignment (Selection)

Given the candidate pool and the curriculum skeleton, an LLM assigns courses to module slots.
Each course is evaluated against the module it best fits, using `course_TOC` (not just
`course_description`) as the primary content signal.

This step answers: "which course best fills the keyword research slot in the SEO curriculum?"

Output: a mapping of `module -> course_admin_id` (with some modules potentially unfilled if
no good candidate exists).

### Step 3: Sequencing

Given the module-to-course assignments, the final ordered sequence is assembled. Module order
from the skeleton drives course order. Where a module has no course assigned, it is dropped.

This may be a deterministic step (follow skeleton order) or an LLM step if reordering based
on actual course content is warranted. TBD based on eval results.

---

## Key Design Decisions

- `course_TOC` is the primary context provided to the selection LLM, not `course_description`.
- Selection and sequencing are separate concerns, handled in separate steps or prompts.
- `course_admin_id` is the identifier throughout. Titles are only used for display.
- The curriculum skeleton is always provided to the selection step as scaffolding context.
- Unfilled module slots are dropped cleanly; the Mentor does not hallucinate courses.
- All intermediate outputs (skeleton, module assignments, final sequence) are logged for
  failure attribution.

---

## Tunable Parameters

| Stage | Parameter | Options |
|---|---|---|
| Skeleton generation | Model | claude-sonnet, gpt-4o, gemini-flash, etc. |
| Skeleton generation | Prompt template | persona, constraints, output format |
| Skeleton generation | Number of modules | 3-8 |
| Skeleton generation | Module description richness | title only / +description / +objectives |
| Skeleton generation | Few-shot examples | none / 1-3 from golden dataset |
| Course selection | Model | claude-sonnet, gpt-4o, etc. |
| Course selection | Course context provided | description only / TOC / TOC_verbose |
| Course selection | Prompt template | framing, constraints |
| Course selection | Selection granularity | per-module / holistic over full pool |
| Sequencing | Deterministic vs. LLM | follow skeleton order / LLM reorder |

---

## Eval Approach

**Stage-isolated eval:**
Input: known-good course pool (ground truth courses from existing learning paths)
Output: sequence
Metric: Kendall's tau against ground truth order + LLM-as-judge rubric

**Mentor robustness eval:**
Input: pool with known contaminants (one wrong course, one redundant course, wrong level mix)
Output: sequence
Metric: does the Mentor correctly exclude/deprioritize contaminants?

**LLM judge rubric (3 dimensions):**
1. Progression coherence - does the sequence scaffold from foundational to advanced?
2. Topical coverage - does the sequence cover the key sub-topics for this training need?
3. Conciseness - are there redundant or off-topic courses included?

---

## Dependencies on Curator

The Mentor eval can be run with ground-truth pools (bypassing the Curator entirely). Once
Curator is tuned, end-to-end eval runs the full pipeline. Mentor parameter optimization
should happen after Curator precision is acceptable, so Mentor eval is not contaminated
by bad upstream inputs.

---

## Status

Parked. Curator is the current focus. Return here once Curator eval pipeline is established
and a golden config is selected.
