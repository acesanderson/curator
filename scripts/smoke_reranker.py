"""
Smoke test for the headwater-server reranking service.

Calls GET /reranker/models to discover registered models, then fires
POST /reranker/rerank against each one with a small fixed payload.
Runs models sequentially to avoid GPU contention during active indexing.

Usage:
    uv run python scripts/smoke_reranker.py [--normalize]
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
import argparse
import logging
from pathlib import Path

# Suppress noisy transport logs
logging.basicConfig(level=logging.WARNING)

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from headwater_client.client.headwater_client_async import HeadwaterAsyncClient
from headwater_api.classes import RerankRequest


QUERY = "leadership and management skills for senior managers"

DOCUMENTS = [
    "This course covers strategic leadership for executives and C-suite professionals.",
    "Learn Python programming from scratch with hands-on projects.",
    "Develop your coaching and feedback skills to lead high-performing teams.",
    "Advanced Excel for data analysis: pivot tables, VLOOKUP, and macros.",
    "Managing conflict and difficult conversations in the workplace.",
    "Introduction to machine learning with scikit-learn.",
    "Building accountability and driving results as a people manager.",
    "Adobe Photoshop for beginners: layers, masks, and photo editing.",
    "Emotional intelligence for leaders: self-awareness and empathy.",
    "SQL fundamentals: querying relational databases.",
]

# Models that need API keys — skip if env var not set
_API_KEY_DEPS: dict[str, str] = {
    "jina-reranker-v2-base-multilingual": "JINA_API_KEY",
    "cohere": "COHERE_API_KEY",
    "rankllm": "OPENAI_API_KEY",
}


def _check_api_key(model_name: str) -> tuple[bool, str | None]:
    env_var = _API_KEY_DEPS.get(model_name)
    if env_var is None:
        return True, None
    if os.environ.get(env_var):
        return True, None
    return False, env_var


async def smoke_test(normalize: bool) -> None:
    async with HeadwaterAsyncClient() as client:
        print(f"Connected to: {client._transport.base_url}\n")

        # 1. List registered models
        print("=== GET /reranker/models ===")
        try:
            models = await client.reranker.list_reranker_models()
        except Exception as exc:
            print(f"  FAILED: {exc}")
            return

        print(f"  {len(models)} model(s) registered:")
        for m in models:
            print(f"    {m.name!r:50s}  output_type={m.output_type}")
        print()

        # 2. Rerank with each model
        print(f"=== POST /reranker/rerank  (k=5, normalize={normalize}) ===")
        print(f"Query: {QUERY!r}")
        print(f"Documents: {len(DOCUMENTS)}\n")

        model_names = [m.name for m in models]

        for model_name in model_names:
            ok, missing_var = _check_api_key(model_name)
            if not ok:
                print(f"  [{model_name}]  SKIPPED — {missing_var} not set")
                continue

            request = RerankRequest(
                query=QUERY,
                documents=DOCUMENTS,
                model_name=model_name,
                k=5,
                normalize_scores=normalize,
            )

            t0 = time.monotonic()
            try:
                response = await client.reranker.rerank(request)
                elapsed = (time.monotonic() - t0) * 1000
                print(f"  [{model_name}]  OK  {elapsed:.0f}ms")
                for r in response.results:
                    score_str = f"{r.score:.4f}"
                    doc_preview = r.document.text[:60].replace("\n", " ")
                    print(f"    #{r.index:2d}  score={score_str}  {doc_preview!r}")
            except Exception as exc:
                elapsed = (time.monotonic() - t0) * 1000
                print(f"  [{model_name}]  FAILED  {elapsed:.0f}ms  {exc}")

            print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test headwater reranker")
    parser.add_argument("--normalize", action="store_true", help="Apply sigmoid normalization to scores")
    args = parser.parse_args()
    asyncio.run(smoke_test(args.normalize))


if __name__ == "__main__":
    main()
