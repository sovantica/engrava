"""Triggers, spies and builders shared by the vetoed-insert tests.

Not a test module. A ``BEFORE INSERT`` trigger on ``thought`` that ends in ``RAISE(IGNORE)``
skips the row without an error. The triggers here veto a row whose content holds ``VETOME``,
so a test picks what is vetoed by the text it stores; the audited variant first writes an
``audit_log`` row, which a correct unwind must remove along with everything else.
"""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING

from engrava import (
    DefaultEngravaHooks,
    DerivedRecord,
    DeriveGates,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from tests._token_support import connect, thought

if TYPE_CHECKING:
    from collections.abc import Sequence

    import aiosqlite

    from engrava import DeriveContext

MARKER = "VETOME"

_PLAIN_TRIGGER = (
    "CREATE TRIGGER veto_thought_insert BEFORE INSERT ON thought "
    "WHEN NEW.content LIKE '%VETOME%' BEGIN SELECT RAISE(IGNORE); END"
)
_AUDITED_TRIGGER = (
    "CREATE TRIGGER veto_thought_insert BEFORE INSERT ON thought "
    "WHEN NEW.content LIKE '%VETOME%' BEGIN "
    "INSERT INTO audit_log (note) VALUES (NEW.thought_id); SELECT RAISE(IGNORE); END"
)
_AUDIT_TABLE = "CREATE TABLE IF NOT EXISTS audit_log (note TEXT)"
#: An ``AFTER INSERT`` audit, so an accepted insert also moves ``total_changes``.
_ACCEPTED_AUDIT_TRIGGER = (
    "CREATE TRIGGER audit_accepted_insert AFTER INSERT ON thought BEGIN "
    "INSERT INTO audit_log (note) VALUES ('accepted ' || NEW.thought_id); END"
)


def vetoed(thought_id: str = "veto-1", **overrides: object) -> ThoughtRecord:
    """A thought the veto trigger skips."""
    params: dict[str, object] = {"content": f"{MARKER} content of {thought_id}"}
    params.update(overrides)
    return thought(thought_id, **params)


def install_veto_trigger_sync(path: str, *, audited: bool) -> None:
    """Install the veto trigger in a database file, for tests that open it themselves."""
    conn = sqlite3.connect(path)
    try:
        conn.execute(_AUDIT_TABLE)
        conn.execute(_AUDITED_TRIGGER if audited else _PLAIN_TRIGGER)
        conn.commit()
    finally:
        conn.close()


async def install_veto_trigger(db: aiosqlite.Connection, *, audited: bool) -> None:
    """Install the veto trigger (and the audit table) and commit."""
    await db.execute(_AUDIT_TABLE)
    await db.execute(_AUDITED_TRIGGER if audited else _PLAIN_TRIGGER)
    await db.commit()


async def install_accepted_audit(db: aiosqlite.Connection) -> None:
    """Install an ``AFTER INSERT`` audit trigger, so an accepted insert writes an audit row."""
    await db.execute(_AUDIT_TABLE)
    await db.execute(_ACCEPTED_AUDIT_TRIGGER)
    await db.commit()


async def scalar(db: aiosqlite.Connection, sql: str, *params: object) -> int:
    """The first column of the first row of *sql*, as an int."""
    cursor = await db.execute(sql, params)
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def thought_count(db: aiosqlite.Connection) -> int:
    return await scalar(db, "SELECT COUNT(*) FROM thought")


async def journal_count(db: aiosqlite.Connection, target_id: str | None = None) -> int:
    if target_id is None:
        return await scalar(db, "SELECT COUNT(*) FROM journal_entry")
    return await scalar(db, "SELECT COUNT(*) FROM journal_entry WHERE target_id = ?", target_id)


async def audit_count(db: aiosqlite.Connection) -> int:
    return await scalar(db, "SELECT COUNT(*) FROM audit_log")


class SpyProvider:
    """A deterministic embedding provider that records both entry points."""

    model_name = "spy-model"
    dimension = 3

    def __init__(self) -> None:
        self.single_calls: list[str] = []
        self.batch_calls: list[list[str]] = []

    async def embed(self, text: str) -> list[float]:
        self.single_calls.append(text)
        return [float(len(text) % 7) + 1.0, 0.5, 0.25]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.batch_calls.append(list(texts))
        return [[float(len(text) % 7) + 1.0, 0.5, 0.25] for text in texts]

    @property
    def calls(self) -> int:
        return len(self.single_calls) + len(self.batch_calls)


class RecordingHooks(DefaultEngravaHooks):
    """Counts ``on_store`` calls; an optional callback runs inside each one."""

    def __init__(self) -> None:
        self.stored: list[str] = []
        self.inside: object = None

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.stored.append(thought.thought_id)
        if callable(self.inside):
            await self.inside(thought)
        return thought


class ProducingHooks(RecordingHooks):
    """A real derived-records producer: one child per source, and a record of its calls."""

    def __init__(self) -> None:
        super().__init__()
        self.produced_for: list[str] = []

    async def derive_records(
        self, thought: ThoughtRecord, ctx: DeriveContext
    ) -> Sequence[DerivedRecord]:
        self.produced_for.append(thought.thought_id)
        return [
            DerivedRecord(
                content=f"derived from {thought.thought_id}",
                thought_type=ThoughtType.OBSERVATION,
                priority=Priority.P3,
            )
        ]


def producing_gates() -> DeriveGates:
    """The gates that switch the automatic derivation on."""
    return DeriveGates(enabled=True)


async def build_store(
    path: str = ":memory:",
    *,
    audited: bool = False,
    journal: bool = True,
    embed: bool = True,
    hooks: DefaultEngravaHooks | None = None,
    derive_gates: DeriveGates | None = None,
    wal: bool = False,
) -> tuple[aiosqlite.Connection, SqliteEngravaCore, SpyProvider]:
    """A store with the veto trigger installed; journaling and auto-embed on by default."""
    conn = await connect(path, wal=wal)
    provider = SpyProvider()
    store = SqliteEngravaCore(
        conn,
        hooks=hooks,
        journal_enabled=journal,
        embedding_provider=provider if embed else None,
        auto_embed=embed,
        derive_gates=derive_gates,
    )
    await store.ensure_schema()
    await conn.commit()
    await install_veto_trigger(conn, audited=audited)
    return conn, store, provider
