"""Builders and path drivers shared by the tests of the hard-delete REFLECTION retirement.

Not a test module. A ``World`` seeds one store with a member that the chosen
delete path removes, a second live member of the same scope, and one ACTIVE
REFLECTION consolidated from both, and exposes ``delete()`` so a single case
runs against every hard-delete path:

* ``delete_thought`` -- an explicit delete of the member;
* ``ttl_delete`` -- the TTL ``delete`` strategy over a member whose TTL passed;
* ``hygiene_gc`` -- the hygiene garbage-collection stage over an archived member;
* ``engrava_gc`` -- the ``engrava gc`` command over an archived member.

``delete()`` returns one number per path, the one that path reports about the
member: ``1``/``0`` for ``delete_thought``, ``expired_count`` for the TTL
strategy, ``gc_count`` for hygiene, and the exit code for ``engrava gc``.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import aiosqlite
from click.testing import CliRunner, Result

from engrava import (
    EdgeRecord,
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.cli.main import cli
from engrava.config import HygienePolicyConfig

if TYPE_CHECKING:
    from pathlib import Path

DELETE_PATHS = ("delete_thought", "ttl_delete", "hygiene_gc", "engrava_gc")
#: What each path reports for a member it did delete / one it kept
#: because a trigger refused the retirement of a REFLECTION it fed.
REPORTED_WHEN_DELETED = {"delete_thought": 1, "ttl_delete": 1, "hygiene_gc": 1, "engrava_gc": 0}
REPORTED_WHEN_KEPT = {"delete_thought": 0, "ttl_delete": 1, "hygiene_gc": 0, "engrava_gc": 1}
PAST = "2000-01-01T00:00:00+00:00"


def member_thought(thought_id: str, **overrides: object) -> ThoughtRecord:
    """Build an ACTIVE OBSERVATION; ``overrides`` replace any field."""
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


def reflection_thought(
    thought_id: str, *, scope: str | None = None, **overrides: object
) -> ThoughtRecord:
    """Build an ACTIVE dreaming-created REFLECTION, in ``scope`` when one is named."""
    params: dict[str, object] = {
        "thought_type": ThoughtType.REFLECTION,
        "source": "dreaming:test",
        "source_type": KnowledgeSource.DREAMING,
        "content": json.dumps({"summary": f"summary of {thought_id}"}),
    }
    if scope is not None:
        params["metadata"] = {"scope": scope}
    params.update(overrides)
    return member_thought(thought_id, **params)


@dataclass
class World:
    """One store, its database file, and the path that deletes the target member."""

    path: str
    db_path: Path
    config_path: Path
    store: SqliteEngravaCore
    policy: HygienePolicyConfig
    target: str = "m-gone"
    live: str = "m-live"
    reflection: str = "r1"
    #: The last journal sequence number written while seeding.
    seeded_through: int = 0

    async def add_reflection(
        self,
        reflection_id: str,
        members: tuple[str, ...] | None = None,
        **overrides: object,
    ) -> None:
        """Create a REFLECTION and a ``CONSOLIDATED_FROM`` edge to each of ``members``.

        By default it is fed by the target and the live member.
        """
        await self.store.create_thought(reflection_thought(reflection_id, **overrides))
        for member in members if members is not None else (self.target, self.live):
            await self.link(reflection_id, member)

    async def link(self, reflection_id: str, member_id: str) -> None:
        """Create a ``CONSOLIDATED_FROM`` edge from a REFLECTION to a member."""
        await self.store.create_edge(
            EdgeRecord(
                edge_id=f"e-{reflection_id}-{member_id}",
                from_thought_id=reflection_id,
                to_thought_id=member_id,
                edge_type=EdgeType.CONSOLIDATED_FROM,
                weight=1.0,
                created_cycle=0,
                source=KnowledgeSource.DREAMING,
            )
        )

    async def sql(self, statement: str, params: tuple[object, ...] = ()) -> None:
        """Run a raw statement (a trigger, a pin) on the store's connection and commit it."""
        await self.store._db.execute(statement, params)
        await self.store._db.commit()

    async def delete(self) -> int:
        """Run this world's delete path over the target; see the module docstring."""
        if self.path == "delete_thought":
            return int(await self.store.delete_thought(self.target))
        if self.path == "ttl_delete":
            return (await self.store.cleanup_expired()).expired_count
        if self.path == "hygiene_gc":
            return (await self.store.run_hygiene(current_cycle=1000)).gc_count
        return (await self.run_gc()).exit_code

    def use_the_delete_strategy(self) -> None:
        """Make the command's config choose ``ttl.strategy: delete``."""
        text = self.config_path.read_text(encoding="utf-8")
        self.config_path.write_text(text + "ttl:\n  strategy: delete\n", encoding="utf-8")

    async def run_gc(self, *options: str) -> Result:
        """Invoke ``engrava gc`` (with ``options``) on the database file."""
        args = ["--db", str(self.db_path), "--config", str(self.config_path), "gc", *options]
        # A thread of its own: the command runs its own event loop.
        return await asyncio.to_thread(CliRunner().invoke, cli, args)

    async def status(self, thought_id: str) -> str | None:
        """The stored ``lifecycle_status`` of a thought, or ``None`` when it has no row."""
        cursor = await self.store._db.execute(
            "SELECT lifecycle_status FROM thought WHERE thought_id = ?", (thought_id,)
        )
        row = await cursor.fetchone()
        return None if row is None else str(row[0])

    async def row(self, thought_id: str) -> aiosqlite.Row | None:
        """The raw ``thought`` row."""
        cursor = await self.store._db.execute(
            "SELECT * FROM thought WHERE thought_id = ?", (thought_id,)
        )
        return await cursor.fetchone()

    async def journal(self) -> list[tuple[str, str | None, dict[str, object]]]:
        """Every journal entry written after the seeding: ``(mutation_type, target_id, delta)``."""
        cursor = await self.store._db.execute(
            "SELECT mutation_type, target_id, delta FROM journal_entry "
            "WHERE sequence_number > ? ORDER BY sequence_number",
            (self.seeded_through,),
        )
        return [(r[0], r[1], json.loads(r[2])) for r in await cursor.fetchall()]

    async def retired_in_the_journal(self) -> set[str | None]:
        """The targets of the ``UPDATE_THOUGHT`` entries written after the seeding."""
        return {target for kind, target, _ in await self.journal() if kind == "UPDATE_THOUGHT"}

    async def close(self) -> None:
        """Close the store's connection."""
        await self.store._db.close()


async def make_world(
    path: str,
    tmp_path: Path,
    *,
    journal: bool = False,
    protected_priorities: tuple[str, ...] | None = None,
    store_cls: type[SqliteEngravaCore] = SqliteEngravaCore,
) -> World:
    """Seed the target member, a live member and one REFLECTION fed by both for ``path``."""
    db_path = tmp_path / "world.db"
    policy_kwargs: dict[str, object] = {
        "enabled": True,
        "eviction_threshold": 0.0,
        "min_inactivity_age_seconds": 0,
        "auto_gc_enabled": True,
        "gc_min_archive_age_cycles": 0,
        "gc_restore_window_seconds": 0,
    }
    if protected_priorities is not None:
        policy_kwargs["protected_priorities"] = protected_priorities
    policy = HygienePolicyConfig(**policy_kwargs)  # type: ignore[arg-type]
    config_path = tmp_path / "engrava.yaml"
    lines = [f"database:\n  path: {db_path}\n"]
    if journal:
        lines.append("journal:\n  enabled: true\n")
    if protected_priorities is not None:
        listing = ", ".join(protected_priorities)
        lines.append(f"hygiene_policy:\n  protected_priorities: [{listing}]\n")
    config_path.write_text("".join(lines), encoding="utf-8")

    conn = await aiosqlite.connect(str(db_path))
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    store = store_cls(conn, journal_enabled=journal, ttl_strategy="delete", hygiene_policy=policy)
    await store.ensure_schema()
    world = World(path, db_path, config_path, store, policy)

    target: dict[str, object] = {}
    if path == "ttl_delete":
        target["expires_at"] = PAST
    elif path == "hygiene_gc":
        target.update(lifecycle_status=LifecycleStatus.ARCHIVED, archived_at_cycle=0)
    elif path == "engrava_gc":
        target["lifecycle_status"] = LifecycleStatus.ARCHIVED
    await store.create_thought(member_thought(world.target, **target))
    await store.create_thought(member_thought(world.live))
    await world.add_reflection(world.reflection)
    cursor = await conn.execute("SELECT COALESCE(MAX(sequence_number), 0) FROM journal_entry")
    world.seeded_through = (await cursor.fetchone())[0]
    return world
