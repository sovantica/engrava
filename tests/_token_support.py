"""Builders, seams and spies shared by the caller-held token tests.

Not a test module. The seams wrap a store's own coroutine methods in place, the
way ``tests/test_partial_field_updates.py`` does, so a competing write can be
made to land at one exact point of a call: after the early read, before the
guarded ``UPDATE``, or before a delegated call.
"""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING

import aiosqlite

from engrava import (
    LifecycleStatus,
    Priority,
    RevisionToken,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

EPOCH_KEY = "restore_epoch"
METHODS = ["update_thought", "restore_thought", "invalidate_thought", "upsert_by_hash"]
#: Stands for "leave the ``expected_revision`` keyword out of the call altogether".
OMITTED = object()


def thought(thought_id: str = "t-1", **overrides: object) -> ThoughtRecord:
    """Build an ACTIVE observation; ``overrides`` replace any field."""
    params: dict[str, object] = {
        "thought_id": thought_id,
        "thought_type": ThoughtType.OBSERVATION,
        "essence": f"essence of {thought_id}",
        "content": f"content of {thought_id}",
        "priority": Priority.P3,
        "lifecycle_status": LifecycleStatus.ACTIVE,
        "source": "test",
    }
    params.update(overrides)
    return ThoughtRecord(**params)  # type: ignore[arg-type]


async def connect(path: str = ":memory:", *, wal: bool = False) -> aiosqlite.Connection:
    """Open a connection set up the way the stores' own tests set one up."""
    conn = await aiosqlite.connect(path)
    conn.row_factory = aiosqlite.Row
    if wal:
        await conn.execute("PRAGMA journal_mode = WAL")
        await conn.execute("PRAGMA busy_timeout = 5000")
    await conn.execute("PRAGMA foreign_keys = ON")
    return conn


async def row_of(db: aiosqlite.Connection, thought_id: str = "t-1") -> dict[str, object] | None:
    """The whole stored row as a dict, or ``None``; every column, ``revision`` included."""
    cursor = await db.execute("SELECT * FROM thought WHERE thought_id = ?", (thought_id,))
    row = await cursor.fetchone()
    return None if row is None else dict(row)


async def revision_of(db: aiosqlite.Connection, thought_id: str = "t-1") -> int:
    row = await row_of(db, thought_id)
    assert row is not None, thought_id
    revision = row["revision"]
    assert isinstance(revision, int)
    return revision


async def count(db: aiosqlite.Connection, table: str) -> int:
    cursor = await db.execute(f"SELECT COUNT(*) FROM {table}")  # noqa: S608 -- a test literal
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def set_epoch(db: aiosqlite.Connection, value: object) -> None:
    """Store the restore epoch as ``value`` (any SQLite value, ``None`` included) and commit."""
    await db.execute("DELETE FROM _metadata WHERE key = ?", (EPOCH_KEY,))
    await db.execute("INSERT INTO _metadata (key, value) VALUES (?, ?)", (EPOCH_KEY, value))
    await db.commit()


async def forget_the_revision_floor(db: aiosqlite.Connection) -> None:
    """Put the database-wide revision floor back to its seed, ``-1``, and commit.

    A delete raises the floor to the revision of the row it removed, and a restore then puts a
    row that is at or below the floor one above it. The restore tests that must see the epoch
    alone refuse a token need the row back at exactly the token's revision, so they put the floor
    back first. That is a raw edit of ``_metadata``, which the floor does not guard against.
    Each of those tests has a case beside it, ``floor-lifts-the-row``, that restores without the
    edit: ``tests/test_conditional_delete.py``, ``tests/test_expected_revision_epoch.py``,
    ``tests/test_expected_revision_edges_actions_epoch.py`` and
    ``tests/test_revision_token_matrix.py``. ``tests/test_revision_floor_restore.py`` holds the
    restore rule itself.
    """
    await db.execute("UPDATE _metadata SET value = '-1' WHERE key = 'revision_floor'")
    await db.commit()


def forge_token(payload: object, *, prefix: str = "rv1.") -> str:
    """Build a token string around any JSON payload, bypassing the encoder."""
    text = payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))
    body = base64.urlsafe_b64encode(text.encode("utf-8")).rstrip(b"=").decode("ascii")
    return f"{prefix}{body}"


def intrude_after(
    target: object,
    method_name: str,
    intruder: Callable[[], Awaitable[object]],
) -> list[int]:
    """Run ``intruder`` once, right after ``target.method_name`` first returns.

    Returns a list that gains one entry when the intruder has run, so a test can
    assert the seam really fired.
    """
    original = getattr(target, method_name)
    fired: list[int] = []

    async def wrapper(*args: object, **kwargs: object) -> object:
        result = await original(*args, **kwargs)
        if not fired:
            fired.append(1)
            await intruder()
        return result

    setattr(target, method_name, wrapper)
    return fired


def intrude_before(
    target: object,
    method_name: str,
    intruder: Callable[[], Awaitable[object]],
) -> list[int]:
    """Run ``intruder`` once, right before ``target.method_name`` first runs."""
    original = getattr(target, method_name)
    fired: list[int] = []

    async def wrapper(*args: object, **kwargs: object) -> object:
        if not fired:
            fired.append(1)
            await intruder()
        return await original(*args, **kwargs)

    setattr(target, method_name, wrapper)
    return fired


def spy_on(target: object, method_name: str) -> list[tuple[tuple[object, ...], dict[str, object]]]:
    """Record every call to the coroutine method ``target.method_name`` and pass it through."""
    original = getattr(target, method_name)
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    async def wrapper(*args: object, **kwargs: object) -> object:
        calls.append((args, kwargs))
        return await original(*args, **kwargs)

    setattr(target, method_name, wrapper)
    return calls


async def seed(store: SqliteEngravaCore, method: str) -> None:
    """Store ``t-1`` in a state ``method`` can act on."""
    await store.create_thought(thought("t-1"))
    if method == "restore_thought":
        await store.update_thought("t-1", lifecycle_status=LifecycleStatus.ARCHIVED)


async def call(store: SqliteEngravaCore, method: str, token: object) -> ThoughtRecord:
    """Run ``method`` on ``t-1`` with ``token`` as ``expected_revision``.

    ``OMITTED`` leaves the keyword out of the call altogether.
    """
    extra: dict[str, object] = {} if token is OMITTED else {"expected_revision": token}
    if method == "update_thought":
        return await store.update_thought("t-1", essence="written with a token", **extra)  # type: ignore[arg-type]
    if method == "restore_thought":
        return await store.restore_thought("t-1", **extra)  # type: ignore[arg-type]
    if method == "invalidate_thought":
        return await store.invalidate_thought("t-1", "2030-01-01T00:00:00Z", **extra)  # type: ignore[arg-type]
    candidate = thought("candidate", content="content of t-1", essence="written with a token")
    return await store.upsert_by_hash(candidate, **extra)  # type: ignore[arg-type]


async def token_for(store: SqliteEngravaCore, thought_id: str = "t-1") -> RevisionToken:
    """The token a versioned read of ``thought_id`` returns."""
    versioned = await store.get_thought_versioned(thought_id)
    assert versioned is not None
    return versioned.token


async def move_the_row(store: SqliteEngravaCore) -> None:
    """A plain write that bumps ``t-1``'s revision, as another writer would."""
    await store.update_thought("t-1", priority=Priority.P1)
