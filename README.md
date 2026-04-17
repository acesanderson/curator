Curator-new is a specialized retrieval and ranking system designed for LinkedIn Learning course discovery. It implements a two-stage retrieval architecture—semantic vector search followed by cross-encoder reranking—to map natural language training needs to specific course recommendations. The system is designed to facilitate iterative experimentation with different embedding models, document synthesis strategies, and reranking parameters.

The codebase is partitioned into three functional domains: an offline indexing pipeline, an online retrieval pipeline, and an evaluation framework. The indexing pipeline transforms raw course metadata from MongoDB into searchable documents, generates embeddings via the Headwater API, and persists them in a Postgres database equipped with pgvector. The online pipeline executes query-time retrieval, pulling a broad candidate pool from the vector store before narrowing the selection through a reranking stage. The evaluation framework automates quality assessment using an LLM-as-judge model (Gemini 3) and provides a CLI-based human-in-the-loop annotation tool for calibration.

### Architecture and Data Flow

The system relies on three primary data stores and services:
1.  **MongoDB:** Serves as the source of truth for course metadata, including descriptions, titles, and Tables of Contents (TOC).
2.  **Postgres (pgvector):** Stores document embeddings and original text. It uses a composite primary key consisting of the `course_admin_id`, `document_content` type, and `embedding_model` to allow multiple index variants to coexist.
3.  **Headwater API:** An internal service used for both generating embeddings and performing cross-encoder reranking.

#### Indexing Pipeline
The `IndexingPipeline` generates synthetic documents based on the `CuratorConfig`. It supports multiple document content strategies: `description` only or `description_toc`. Document generation is batch-processed to minimize API overhead. Upserts to the `course_embeddings` table are idempotent, keyed by the course ID and configuration parameters, allowing for safe re-indexing of the catalog if metadata changes.

#### Retrieval Pipeline
The `CuratorPipeline` follows a standard Bi-Encoder/Cross-Encoder pattern. 
1.  **Retrieval:** The query is embedded using the model specified in the config. A cosine similarity search (using the `<=>` operator) is performed in Postgres to retrieve the top `n_results`.
2.  **Reranking:** The retrieved candidates are passed to the Headwater reranker. The system implements a "fast path" for reranking documents: if the requested reranking field matches the indexed document text, it is pulled directly from the Postgres row, avoiding a secondary round-trip to MongoDB.
3.  **Validation:** The pipeline performs strict consistency checks. If a course ID exists in the vector index but is missing from MongoDB, the system raises a `ValueError` rather than returning a partial or corrupted result.

### Implementation Details

**Configuration Management**
The `CuratorConfig` uses Pydantic's `frozen` mode to ensure immutability. A unique `config_id` is automatically derived using an 8-character MD5 hash of the sorted parameter set. This allows the evaluation framework to track results across different experimental runs without manual labeling, ensuring that any change to a parameter (e.g., changing the reranker model) is treated as a distinct experimental unit.

**Concurrency Model**
The system is built on `asyncio`. It utilizes `asyncio.gather` for I/O-bound tasks, specifically when fetching course objects from MongoDB and communicating with the Headwater and Conduit APIs. For database operations, it uses `asyncpg` pools to manage connections to the Postgres instance.

**Evaluation Framework (LLM-as-Judge)**
`EvalCap` implements a multi-dimensional rubric for automated scoring. It evaluates results across four dimensions: Relevance, Level Appropriateness, Topical Coverage, and Conciseness.
*   **Weighted Scoring:** Relevance is weighted double in the final `total_score` calculation, reflecting the system's primary goal of precision.
*   **Judge Model:** It uses `gemini3` via the `Conduit` abstraction. The judge is provided with the full TOC and description of the returned courses to provide reasoning strings alongside numerical scores.

**Human Annotation Loop**
The `scorer.py` module provides a terminal-based interface for blind manual annotation. Annotators score results without seeing the LLM-judge output. Upon submission, the LLM scores are revealed, and agreement/disagreement metrics are calculated and persisted. This is used to calculate the reliability of the automated evaluator.

### Technical Constraints and Limitations

*   **Document Generation:** The `llm_summary` content strategy is defined in the models but not yet implemented, pending integration with the prompt registry.
*   **Index Dependency:** `CuratorPipeline` will raise a `CuratorIndexError` at instantiation if it detects that no records exist in Postgres for the specific `embedding_model` and `document_content` variant requested in the config.
*   **Database Consistency:** The system assumes MongoDB and Postgres are in sync. If a course is deleted from MongoDB but remains in the Postgres index, retrieval will fail.
*   **Vector Indexing:** The current implementation uses an `ivfflat` index with `vector_cosine_ops`. While sufficient for current catalog sizes, very large datasets may require switching to `HNSW` for better recall-latency trade-offs.
*   **Write-Once Runs:** The `RunHarness` enforces unique `run_id` constraints. If a directory for a specific `run_id` already exists, execution will abort to prevent overwriting experimental data.
