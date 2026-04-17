"""
Probe each of the 9 headwater embedding models with a single dummy text.
Reports which succeed (with vector dim) and which fail (with error context).
"""
from __future__ import annotations

import asyncio
import traceback

from headwater_client.client.headwater_client_async import HeadwaterAsyncClient
from headwater_api.classes import QuickEmbeddingRequest

MODELS = [
    "BAAI/bge-m3",
    "BAAI/bge-base-en-v1.5",
    "Snowflake/snowflake-arctic-embed-l",
    "Alibaba-NLP/gte-large-en-v1.5",
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/all-MiniLM-L6-v2",
    "nomic-ai/nomic-embed-text-v1.5",
    "intfloat/e5-large-v2",
    "google/embeddinggemma-300m",
]

DUMMY_TEXT = "Introduction to machine learning for software engineers"


async def probe_model(client: HeadwaterAsyncClient, model: str) -> dict:
    try:
        response = await client.embeddings.quick_embedding(
            QuickEmbeddingRequest(query=DUMMY_TEXT, model=model)
        )
        vec = response.embedding
        return {"model": model, "status": "ok", "dim": len(vec)}
    except Exception:
        tb = traceback.format_exc()
        # Extract last 3 lines for concise context
        lines = [l for l in tb.strip().splitlines() if l.strip()]
        summary = "\n".join(lines[-4:])
        return {"model": model, "status": "error", "error": summary}


async def main() -> None:
    results = []
    async with HeadwaterAsyncClient() as client:
        for model in MODELS:
            print(f"  probing {model} ...", flush=True)
            result = await probe_model(client, model)
            results.append(result)

    print("\n" + "=" * 70)
    print("EMBEDDING MODEL PROBE REPORT")
    print("=" * 70)

    ok = [r for r in results if r["status"] == "ok"]
    err = [r for r in results if r["status"] == "error"]

    print(f"\nPASSED ({len(ok)}/{len(MODELS)})")
    for r in ok:
        print(f"  [OK]  {r['model']}  ->  dim={r['dim']}")

    if err:
        print(f"\nFAILED ({len(err)}/{len(MODELS)})")
        for r in err:
            print(f"\n  [FAIL] {r['model']}")
            for line in r["error"].splitlines():
                print(f"         {line}")

    print()


asyncio.run(main())
