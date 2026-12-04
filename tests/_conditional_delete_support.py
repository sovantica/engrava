"""Targets, seams and spies shared by the conditional delete tests.

Not a test module. A ``Target`` hides which delete a case runs, so the same
case can be run against ``delete_thought`` and ``delete_edge``:

* ``ThoughtTarget`` seeds a thought with an edge, an embedding row and an
  action, and holds its token from the public versioned read;
* ``EdgeTarget`` seeds two edges between two thoughts and holds its token from
  ``get_edge_versioned``.

The seams wrap the connection's ``execute`` in place, so a competing write can
be made to land on the same connection at one exact statement of the call:
immediately before the guarded ``DELETE`` (a second connection is locked out by
the call's own ``BEGIN IMMEDIATE``).
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from click.testing import CliRunner

from engrava import (
    ActionRecord,
    ActionStatus,
    ActionType,
    EdgeRecord,
    EdgeType,
    KnowledgeSource,
    Priority,
    RevisionToken,
    SqliteEngravaCore,
    VerificationStatus,
)
from engrava.cli.main import cli
from tests._token_support import EPOCH_KEY, count, thought, token_for

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import aiosqlite

#: The statements a conditional delete runs its guard in.
DELETE_PREFIXES = {
    "thought": "DELETE FROM thought WHERE thought_id",
    "edge": "DELETE FROM edge WHERE edge_id",
}
SIDE_EFFECT_TABLE = "veto_side_effects"


def action(action_id: str = "a-1", source: str = "t-1") -> ActionRecord:
    """A planned action: non-terminal, so it never recomputes the thought's score."""
    return ActionRecord(
        action_id=action_id,
        source_thought_id=source,
        action_type=ActionType.CLI_OUTPUT,
        intent=f"intent-{action_id}",
        status=ActionStatus.PLANNED,
        verification_status=VerificationStatus.PENDING,
    )


def edge(edge_id: str = "e-1", source: str = "t-1", target: str = "t-2") -> EdgeRecord:
    return EdgeRecord(
        edge_id=edge_id,
        from_thought_id=source,
        to_thought_id=target,
        edge_type=EdgeType.ASSOCIATED,
        weight=0.5,
        created_cycle=1,
        source=KnowledgeSource.EXPERIENCE,
    )


class Target:
    """One delete, seen through the same handful of operations."""

    name: str
    table: str
    entity_id: str
    stale_name: str
    journal_type: str

    def __init__(self, store: SqliteEngravaCore, db: aiosqlite.Connection) -> None:
        self.store = store
        self.db = db

    @property
    def delete_prefix(self) -> str:
        return DELETE_PREFIXES[self.name]

    async def seed(self) -> None:
        raise NotImplementedError

    async def token(self) -> RevisionToken:
        raise NotImplementedError

    async def other_token(self) -> RevisionToken:
        """A token of the same entity type for another row, at the same revision."""
        raise NotImplementedError

    async def delete(self, **keywords: object) -> bool:
        raise NotImplementedError

    async def move(self) -> None:
        """A plain write that bumps the row's revision, as another writer would."""
        raise NotImplementedError

    async def children(self) -> dict[str, int]:
        return {}

    async def bystanders(self) -> list[dict[str, object] | None]:
        """Rows next to the target that no delete of the target may touch."""
        raise NotImplementedError

    async def row(self) -> dict[str, object] | None:
        cursor = await self.db.execute(
            f"SELECT * FROM {self.table} WHERE {self.id_column} = ?",  # noqa: S608 -- a test literal
            (self.entity_id,),
        )
        found = await cursor.fetchone()
        return None if found is None else dict(found)

    @property
    def id_column(self) -> str:
        return f"{self.name}_id"

    async def journal_rows(self) -> int:
        cursor = await self.db.execute(
            "SELECT COUNT(*) FROM journal_entry WHERE mutation_type = ?", (self.journal_type,)
        )
        found = await cursor.fetchone()
        assert found is not None
        return int(found[0])

    async def state(self) -> tuple[object, ...]:
        """Everything a refused delete must leave as it was."""
        return (
            await self.row(),
            await self.children(),
            await self.bystanders(),
            await count(self.db, "journal_entry"),
            await count(self.db, SIDE_EFFECT_TABLE) if await self._has_side_effects() else None,
        )

    async def _has_side_effects(self) -> bool:
        cursor = await self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE name = ?", (SIDE_EFFECT_TABLE,)
        )
        return await cursor.fetchone() is not None

    async def install_veto_trigger(self) -> None:
        """A BEFORE DELETE trigger that writes a side-effect row, then vetoes the delete."""
        await self.db.execute(f"CREATE TABLE {SIDE_EFFECT_TABLE} (note TEXT)")
        await self.db.execute(
            f"CREATE TRIGGER veto_{self.table} BEFORE DELETE ON {self.table} "  # noqa: S608 -- a test literal
            f"BEGIN INSERT INTO {SIDE_EFFECT_TABLE} VALUES ('vetoed'); SELECT RAISE(IGNORE); END"
        )
        await self.db.commit()


class ThoughtTarget(Target):
    name = "thought"
    table = "thought"
    entity_id = "t-1"
    stale_name = "ThoughtRecord"
    journal_type = "DELETE_THOUGHT"

    async def seed(self) -> None:
        await self.store.create_thought(thought("t-1"))
        await self.store.create_thought(thought("t-2"))
        await self.store.create_edge(edge("e-1", "t-1", "t-2"))
        await self.db.execute(
            "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, dimension, "
            "vector_blob, created_at) VALUES ('m-1', 'THOUGHT', 't-1', 'test', 2, "
            "x'0000000000000000', '2026-01-01T00:00:00Z')"
        )
        await self.store.create_action(action("a-1", "t-1"))
        await self.db.commit()

    async def token(self) -> RevisionToken:
        return await token_for(self.store, "t-1")

    async def other_token(self) -> RevisionToken:
        return await token_for(self.store, "t-2")

    async def delete(self, **keywords: object) -> bool:
        return await self.store.delete_thought("t-1", **keywords)  # type: ignore[arg-type]

    async def move(self) -> None:
        await self.store.update_thought("t-1", priority=Priority.P1)

    async def bystanders(self) -> list[dict[str, object] | None]:
        cursor = await self.db.execute("SELECT * FROM thought WHERE thought_id = 't-2'")
        found = await cursor.fetchone()
        return [None if found is None else dict(found)]

    async def children(self) -> dict[str, int]:
        cursor = await self.db.execute(
            "SELECT (SELECT COUNT(*) FROM edge"
            " WHERE from_thought_id = 't-1' OR to_thought_id = 't-1'),"
            " (SELECT COUNT(*) FROM embedding WHERE owner_id = 't-1'),"
            " (SELECT COUNT(*) FROM action WHERE source_thought_id = 't-1')"
        )
        found = await cursor.fetchone()
        assert found is not None
        return {"edges": found[0], "embeddings": found[1], "actions": found[2]}


class EdgeTarget(Target):
    name = "edge"
    table = "edge"
    entity_id = "e-1"
    stale_name = "EdgeRecord"
    journal_type = "DELETE_EDGE"

    async def seed(self) -> None:
        await self.store.create_thought(thought("t-1"))
        await self.store.create_thought(thought("t-2"))
        await self.store.create_edge(edge("e-1", "t-1", "t-2"))
        await self.store.create_edge(edge("e-2", "t-2", "t-1"))
        await self.db.commit()

    async def token(self) -> RevisionToken:
        return await self._token_for("e-1")

    async def other_token(self) -> RevisionToken:
        return await self._token_for("e-2")

    async def _token_for(self, edge_id: str) -> RevisionToken:
        versioned = await self.store.get_edge_versioned(edge_id)
        assert versioned is not None
        return versioned.token

    async def delete(self, **keywords: object) -> bool:
        return await self.store.delete_edge("e-1", **keywords)  # type: ignore[arg-type]

    async def move(self) -> None:
        await self.store.update_edge("e-1", weight=0.9)

    async def bystanders(self) -> list[dict[str, object] | None]:
        cursor = await self.db.execute("SELECT * FROM thought ORDER BY thought_id")
        thoughts = [dict(found) for found in await cursor.fetchall()]
        return [await row_of_edge(self.db, "e-2"), *thoughts]


async def row_of_edge(db: aiosqlite.Connection, edge_id: str) -> dict[str, object] | None:
    cursor = await db.execute("SELECT * FROM edge WHERE edge_id = ?", (edge_id,))
    found = await cursor.fetchone()
    return None if found is None else dict(found)


TARGETS: dict[str, type[Target]] = {"thought": ThoughtTarget, "edge": EdgeTarget}


def statement_log(store: SqliteEngravaCore) -> list[str]:
    """Record every SQL string the store's connection is given and pass it through."""
    original = store._db.execute
    statements: list[str] = []

    async def spy(sql: str, parameters: object = None) -> object:
        statements.append(sql)
        return await original(sql, parameters)

    store._db.execute = spy  # type: ignore[method-assign,assignment]
    return statements


def seam_before_delete(
    store: SqliteEngravaCore,
    prefix: str,
    intruder: Callable[[Callable[..., Awaitable[object]]], Awaitable[object]],
) -> list[int]:
    """Run ``intruder`` once on this connection, right before the statement starting ``prefix``.

    ``intruder`` is handed the connection's real ``execute`` so its own writes
    do not pass through the seam again. The returned list gains one entry when
    the seam fired.
    """
    original = store._db.execute
    fired: list[int] = []

    async def wrapper(sql: str, parameters: object = None) -> object:
        if not fired and isinstance(sql, str) and sql.startswith(prefix):
            fired.append(1)
            await intruder(original)
        return await original(sql, parameters)

    store._db.execute = wrapper  # type: ignore[method-assign,assignment]
    return fired


def bump_revision(
    target: Target,
) -> Callable[[Callable[..., Awaitable[object]]], Awaitable[object]]:
    async def intruder(execute: Callable[..., Awaitable[object]]) -> object:
        return await execute(
            f"UPDATE {target.table} SET revision = revision + 1 WHERE {target.id_column} = ?",  # noqa: S608 -- a test literal
            (target.entity_id,),
        )

    return intruder


def change_epoch(value: str) -> Callable[[Callable[..., Awaitable[object]]], Awaitable[object]]:
    async def intruder(execute: Callable[..., Awaitable[object]]) -> object:
        return await execute("UPDATE _metadata SET value = ? WHERE key = ?", (value, EPOCH_KEY))

    return intruder


def count_rollbacks(db: aiosqlite.Connection) -> list[int]:
    """Record every ``rollback()`` the connection receives and pass it through."""
    original = db.rollback
    seen: list[int] = []

    async def rollback() -> None:
        seen.append(1)
        await original()

    db.rollback = rollback  # type: ignore[method-assign]
    return seen


def _run_cli(db_path: str, *args: str) -> None:
    result = CliRunner().invoke(cli, ["--db", db_path, *args])
    assert result.exit_code == 0, result.output


async def run_cli(db: aiosqlite.Connection, *args: str) -> None:
    """Run the CLI against the connection's own file, off the running loop."""
    cursor = await db.execute("PRAGMA database_list")
    rows = list(await cursor.fetchall())
    await asyncio.to_thread(_run_cli, str(rows[0]["file"]), *args)


__all__ = [
    "SIDE_EFFECT_TABLE",
    "TARGETS",
    "EdgeTarget",
    "Target",
    "ThoughtTarget",
    "action",
    "bump_revision",
    "change_epoch",
    "count_rollbacks",
    "edge",
    "run_cli",
    "seam_before_delete",
    "statement_log",
]
