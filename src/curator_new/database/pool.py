from __future__ import annotations

from typing import TYPE_CHECKING

from dbclients.clients.postgres import get_async_pool as _create_pool

if TYPE_CHECKING:
    import asyncpg

_pools: dict[str, asyncpg.Pool] = {}


async def get_pool(dbname: str = "curator") -> asyncpg.Pool:
    """
    Return a cached asyncpg pool for the given database.
    Creates the pool on first call; reuses it on subsequent calls within the same process.
    """
    if dbname not in _pools:
        _pools[dbname] = await _create_pool(dbname=dbname)
    return _pools[dbname]
