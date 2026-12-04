"""Builders shared by the revision-floor tests.

Not a test module. ``Subject`` drives a thought, an edge or an action through the same calls, so a
case written once runs on the three tables: create the row, change it, delete it the way the store
deletes it, read its token, and make a guarded write. ``floor_of`` reads the database-wide floor.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from engrava import ActionStatus, EdgeType, RevisionToken, SqliteEngravaCore, StaleDataError
from tests._token_entity_support import action, edge, entity_row
from tests._token_support import thought

if TYPE_CHECKING:
    import aiosqlite


async def floor_of(db: aiosqlite.Connection) -> str | None:
    """The stored ``revision_floor`` text, or ``None`` when the key is absent."""
    cursor = await db.execute("SELECT value FROM _metadata WHERE key = 'revision_floor'")
    row = await cursor.fetchone()
    return None if row is None else str(row[0])


class Subject:
    """One of the three entities, driven through the same calls.

    ``t-1`` is the thought, ``e-1`` the edge and ``a-1`` the action the tests delete and create
    again; ``deleted`` removes it the way the entity is removed in the store (an action goes with
    its thought). The sibling is a second row of the same table that is created before the
    delete and never touched.
    """

    table: str
    key: str
    row_id: str
    sibling_id: str

    def __init__(self, store: SqliteEngravaCore, db: aiosqlite.Connection) -> None:
        self.store = store
        self.db = db
        self.writes = 0

    async def seed(self) -> None:
        """Create what the rows of this entity hang on, which stays for the whole test."""

    async def ensure_thought(self, thought_id: str) -> None:
        """Create a thought a row hangs on, unless it is there."""
        if await entity_row(self.db, "thought", thought_id) is None:
            await self.store.create_thought(thought(thought_id))

    async def create(self) -> None:
        raise NotImplementedError

    async def create_sibling(self) -> None:
        raise NotImplementedError

    async def update(self, row_id: str | None = None) -> None:
        """One real change, unguarded: the revision goes up by one."""
        raise NotImplementedError

    async def delete(self, row_id: str | None = None) -> None:
        raise NotImplementedError

    async def token(self, row_id: str | None = None) -> RevisionToken:
        raise NotImplementedError

    async def guarded(self, token: RevisionToken, row_id: str | None = None) -> None:
        """One real change with ``token`` as ``expected_revision``."""
        raise NotImplementedError

    async def row(self, row_id: str | None = None) -> dict[str, object] | None:
        return await entity_row(self.db, self.table, row_id or self.row_id)

    async def revision(self, row_id: str | None = None) -> int:
        row = await self.row(row_id)
        assert row is not None, row_id or self.row_id
        revision = row["revision"]
        assert isinstance(revision, int)
        return revision

    async def bring_to(self, revision: int, row_id: str | None = None) -> None:
        """Write until the row is at ``revision``, as a caller would to reach an old one."""
        while await self.revision(row_id) < revision:
            await self.update(row_id)

    async def reach(self, revision: int) -> RevisionToken:
        """Create the row, bring it to ``revision`` and return its token."""
        await self.create()
        await self.bring_to(revision)
        token = await self.token()
        assert await self.revision() == revision
        return token

    async def refuse(self, token: RevisionToken) -> None:
        """Assert that a guarded write with ``token`` is refused and leaves the row as it was."""
        before = await self.row()
        with pytest.raises(StaleDataError):
            await self.guarded(token)
        assert await self.row() == before


class ThoughtSubject(Subject):
    table = "thought"
    key = "thought_id"
    row_id = "t-1"
    sibling_id = "t-s"

    async def create(self) -> None:
        await self.store.create_thought(thought("t-1"))

    async def create_sibling(self) -> None:
        await self.store.create_thought(thought("t-s"))

    async def update(self, row_id: str | None = None) -> None:
        self.writes += 1
        await self.store.update_thought(row_id or "t-1", content=f"changed {self.writes}")

    async def delete(self, row_id: str | None = None) -> None:
        await self.store.delete_thought(row_id or "t-1")

    async def token(self, row_id: str | None = None) -> RevisionToken:
        versioned = await self.store.get_thought_versioned(row_id or "t-1")
        assert versioned is not None
        return versioned.token

    async def guarded(self, token: RevisionToken, row_id: str | None = None) -> None:
        self.writes += 1
        await self.store.update_thought(
            row_id or "t-1", expected_revision=token, content=f"guarded {self.writes}"
        )


class EdgeSubject(Subject):
    table = "edge"
    key = "edge_id"
    row_id = "e-1"
    sibling_id = "e-s"

    async def seed(self) -> None:
        await self.store.create_thought(thought("t-1"))
        await self.store.create_thought(thought("t-2"))

    async def create(self) -> None:
        await self.ensure_thought("t-1")
        await self.ensure_thought("t-2")
        await self.store.create_edge(edge())

    async def create_sibling(self) -> None:
        await self.store.create_edge(edge(edge_id="e-s", edge_type=EdgeType.DEPENDS_ON))

    async def update(self, row_id: str | None = None) -> None:
        self.writes += 1
        await self.store.update_edge(row_id or "e-1", weight=0.1 + 0.001 * self.writes)

    async def delete(self, row_id: str | None = None) -> None:
        await self.store.delete_edge(row_id or "e-1")

    async def token(self, row_id: str | None = None) -> RevisionToken:
        versioned = await self.store.get_edge_versioned(row_id or "e-1")
        assert versioned is not None
        return versioned.token

    async def guarded(self, token: RevisionToken, row_id: str | None = None) -> None:
        self.writes += 1
        await self.store.update_edge(
            row_id or "e-1", expected_revision=token, weight=0.2 + 0.001 * self.writes
        )


#: The thought each of the two actions is on, and so what deletes it.
_PARENT_THOUGHT = {"a-1": "t-1", "a-s": "t-keep"}


class ActionSubject(Subject):
    """An action is removed through its thought, whose foreign key cascades to it."""

    table = "action"
    key = "action_id"
    row_id = "a-1"
    sibling_id = "a-s"

    async def seed(self) -> None:
        await self.store.create_thought(thought("t-keep"))

    async def create(self) -> None:
        await self.ensure_thought("t-1")
        await self.store.create_action(action())

    async def create_sibling(self) -> None:
        await self.store.create_action(action(action_id="a-s", source_thought_id="t-keep"))

    async def _next_status(self, row_id: str) -> ActionStatus:
        row = await self.row(row_id)
        assert row is not None
        # PLANNED and BLOCKED lead to each other, so a change is always a legal one.
        if row["status"] == ActionStatus.PLANNED:
            return ActionStatus.BLOCKED
        return ActionStatus.PLANNED

    async def update(self, row_id: str | None = None) -> None:
        target = row_id or "a-1"
        await self.store.update_action(target, status=await self._next_status(target))

    async def delete(self, row_id: str | None = None) -> None:
        """Delete the thought the action is on, which takes the action with it."""
        await self.store.delete_thought(_PARENT_THOUGHT[row_id or "a-1"])

    async def token(self, row_id: str | None = None) -> RevisionToken:
        versioned = await self.store.get_action_versioned(row_id or "a-1")
        assert versioned is not None
        return versioned.token

    async def guarded(self, token: RevisionToken, row_id: str | None = None) -> None:
        target = row_id or "a-1"
        await self.store.update_action(
            target, expected_revision=token, status=await self._next_status(target)
        )


SUBJECTS = [ThoughtSubject, EdgeSubject, ActionSubject]
