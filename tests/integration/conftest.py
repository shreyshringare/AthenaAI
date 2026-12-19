"""Shared fixtures for integration tests requiring PostgreSQL or Redis."""

from __future__ import annotations

import os

import asyncpg
import pytest
import redis.asyncio as redis

TEST_DB_DSN = os.environ.get(
    "ATHENA_TEST_DB_DSN",
    # Matches the postgres service in docker-compose.yml (host port 5433).
    "postgresql://athena:athena@localhost:5433/athena",
)

TEST_REDIS_URL = os.environ.get(
    "ATHENA_TEST_REDIS_URL",
    "redis://127.0.0.1:6380/0",
)


@pytest.fixture
async def db_pool():
    """Function-scoped asyncpg connection pool — one per test, avoids loop mismatch."""
    pool = await asyncpg.create_pool(TEST_DB_DSN, min_size=1, max_size=5)
    yield pool
    await pool.close()


@pytest.fixture
async def redis_client():
    """Function-scoped redis client, flushed before and after each test so
    tests never see another test's keys."""
    client = redis.from_url(TEST_REDIS_URL)
    await client.flushdb()
    yield client
    await client.flushdb()
    await client.aclose()


@pytest.fixture(autouse=True)
async def clean_tables(db_pool: asyncpg.Pool):
    """Clean test tables after each test."""
    yield
    async with db_pool.acquire() as conn:
        await conn.execute(
            """
            DO $$
            BEGIN
                IF EXISTS (SELECT FROM pg_tables WHERE tablename = 'conversation_messages') THEN
                    TRUNCATE TABLE conversation_messages;
                END IF;
                IF EXISTS (SELECT FROM pg_tables WHERE tablename = 'semantic_memories') THEN
                    TRUNCATE TABLE semantic_memories;
                END IF;
                IF EXISTS (SELECT FROM pg_tables WHERE tablename = 'chunks') THEN
                    TRUNCATE TABLE chunks;
                END IF;
            END $$;
            """
        )
