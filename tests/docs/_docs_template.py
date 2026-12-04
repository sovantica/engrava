"""The fixture template the documented blocks start from, and the seeding helpers.

A session fixture builds the template once, through the library in process. Each block's
sandbox then starts from a copy. The template holds, under ``files/``:

* the databases the blocks name, each with three thoughts (two ``ACTIVE``, one
  ``ARCHIVED``) and an empty journal;
* ``root/data/`` (what the documented ``/data/`` maps to) with ``engrava.db`` and
  ``tenant_a.db``, and ``services/`` with ``tenant_a.db``;
* an ``engrava.yaml`` whose database is ``engrava.db``, and a variant with a ``services``
  section whose ``data_dir`` is ``services``;
* ``corrupt.sqlite``, which is not a database, and ``old.db``, at core schema version 11.

Under ``variants/`` it holds the databases a few blocks start from instead (a journaled
``engrava.db``, a version-11 ``engrava.db`` with an orphan ``embedding`` row), and under
``snapshots/`` the two snapshot files the blocks that restore from one read as input.
Restore targets a page creates (``fresh.db``) and files it says are missing
(``missing.db``) are never in it.
"""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import sqlite3
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

import aiosqlite

from engrava import (
    EdgeRecord,
    EdgeType,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.domain.models.action import ActionRecord
from tests.docs._docs_sandbox import (
    Sandbox,
    build_environment,
    make_sandbox,
    run_process,
    write_launchers,
)
from tests.test_migration_upgrade_chains import _bootstrap_core_at_version

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

#: The databases of the template's top level, each holding the three template thoughts.
STANDARD_DATABASES = (
    "engrava.db",
    "my.db",
    "mydata.db",
    "my-data.db",
    "my_thoughts.db",
    "memory.db",
    "other.db",
)

#: Databases under the mapped ``/data/`` and the ``services/`` directory.
MAPPED_DATABASES = ("root/data/engrava.db", "root/data/tenant_a.db", "services/tenant_a.db")

#: ``(thought_id, thought_type, lifecycle_status, content)`` of the three template thoughts.
TEMPLATE_THOUGHTS = (
    ("seed-alpha", ThoughtType.OBSERVATION, LifecycleStatus.ACTIVE, "seed alpha note"),
    ("seed-beta", ThoughtType.REFLECTION, LifecycleStatus.ACTIVE, "seed beta reflection"),
    ("seed-archived", ThoughtType.OBSERVATION, LifecycleStatus.ARCHIVED, "seed archived note"),
)
ACTIVE_IDS = ("seed-alpha", "seed-beta")
ARCHIVED_ID = "seed-archived"

#: The version the pre-migration fixtures are stamped at.
OLD_SCHEMA_VERSION = 11

PLAIN_CONFIG = "database:\n  path: engrava.db\n"
SERVICES_CONFIG = "database:\n  path: engrava.db\nservices:\n  data_dir: services\n"


@dataclass(frozen=True)
class Seed:
    """One extra record a block's page treats as existing and that no earlier block creates.

    Attributes:
        database: The database file, relative to the sandbox.
        thought_id: The caller-chosen id.
        content: What the thought says.
        status: Its lifecycle status.
        thought_type: Its type.
        metadata: Its metadata.

    """

    database: str
    thought_id: str
    content: str
    status: LifecycleStatus = LifecycleStatus.ACTIVE
    thought_type: ThoughtType = ThoughtType.OBSERVATION
    metadata: tuple[tuple[str, str], ...] = ()


def make_thought(
    thought_id: str,
    content: str,
    *,
    status: LifecycleStatus = LifecycleStatus.ACTIVE,
    thought_type: ThoughtType = ThoughtType.OBSERVATION,
    cycle: int = 1,
    metadata: dict[str, str] | None = None,
) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        essence=content,
        content=content,
        thought_type=thought_type,
        source="documentation-run-tests",
        lifecycle_status=status,
        priority=Priority.P2,
        created_cycle=cycle,
        updated_cycle=cycle,
        metadata=dict(metadata or {}),
    )


async def _write_store(
    path: Path,
    thoughts: Iterable[ThoughtRecord],
    *,
    journal: bool = False,
    edges: Iterable[EdgeRecord] = (),
    actions: Iterable[ActionRecord] = (),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(str(path)) as conn:
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(conn, journal_enabled=journal)
        await store.ensure_schema()
        for thought in thoughts:
            await store.create_thought(thought)
        for edge in edges:
            await store.create_edge(edge)
        for action in actions:
            await store.create_action(action)
        await conn.commit()


def write_store(
    path: Path,
    thoughts: Iterable[ThoughtRecord],
    *,
    journal: bool = False,
    edges: Iterable[EdgeRecord] = (),
    actions: Iterable[ActionRecord] = (),
) -> None:
    """Create a file-backed store through the library and close it.

    Args:
        path: The database file.
        thoughts: The thoughts to create, in order.
        journal: Whether the store journals what it writes.
        edges: Edges to create after the thoughts.
        actions: Actions to create after the thoughts.

    """
    asyncio.run(_write_store(path, thoughts, journal=journal, edges=edges, actions=actions))


def template_thoughts() -> list[ThoughtRecord]:
    """Return the three thoughts every standard template database holds."""
    return [
        make_thought(thought_id, content, status=status, thought_type=kind, cycle=position)
        for position, (thought_id, kind, status, content) in enumerate(TEMPLATE_THOUGHTS, 1)
    ]


def link_thoughts(
    edge_id: str,
    source: str,
    target: str,
    *,
    weight: float = 0.8,
    edge_type: EdgeType = EdgeType.ASSOCIATED,
) -> EdgeRecord:
    """Return an edge between two thoughts; ``ASSOCIATED`` of weight 0.8 by default."""
    return EdgeRecord(
        edge_id=edge_id,
        from_thought_id=source,
        to_thought_id=target,
        edge_type=edge_type,
        weight=weight,
        created_cycle=1,
    )


def planned_action(action_id: str, source: str) -> ActionRecord:
    """Return a ``PLANNED`` action of the CLI-output kind."""
    from engrava.domain.enums import ActionStatus, ActionType, VerificationStatus

    return ActionRecord(
        action_id=action_id,
        source_thought_id=source,
        action_type=ActionType.CLI_OUTPUT,
        intent="documented example action",
        status=ActionStatus.PLANNED,
        verification_status=VerificationStatus.PENDING,
    )


def seed_records(
    sandbox: Sandbox,
    seeds: Iterable[Seed],
    edges: Iterable[tuple[str, EdgeRecord]] = (),
) -> None:
    """Add extra thoughts, and edges between them, to databases of a sandbox.

    Args:
        sandbox: The sandbox.
        seeds: The extra thoughts, as a block's registry row lists them.
        edges: ``(database, edge)`` pairs, added after the thoughts.

    """
    by_database: dict[str, list[ThoughtRecord]] = {}
    for seed in seeds:
        by_database.setdefault(seed.database, []).append(
            make_thought(
                seed.thought_id,
                seed.content,
                status=seed.status,
                thought_type=seed.thought_type,
                cycle=50,
                metadata=dict(seed.metadata),
            )
        )

    edges = list(edges)

    async def _add() -> None:
        for database, thoughts in by_database.items():
            async with aiosqlite.connect(str(sandbox.path / database)) as conn:
                conn.row_factory = aiosqlite.Row
                store = SqliteEngravaCore(conn)
                for thought in thoughts:
                    await store.create_thought(thought)
                for edge_database, edge in edges:
                    if edge_database == database:
                        await store.create_edge(edge)
                await conn.commit()

    asyncio.run(_add())


async def _write_old_store(path: Path, *, orphan: bool) -> None:
    """Stamp a real-shape store at the old version, with an archived thought and a live one."""
    async with aiosqlite.connect(str(path)) as conn:
        conn.row_factory = aiosqlite.Row
        await _bootstrap_core_at_version(conn, OLD_SCHEMA_VERSION)
        for thought_id, _kind, status, content in TEMPLATE_THOUGHTS:
            await conn.execute(
                "INSERT INTO thought (thought_id, thought_type, essence, content, priority, "
                "lifecycle_status) VALUES (?, 'OBSERVATION', ?, ?, 'P2', ?)",
                (thought_id, content, content, status.value),
            )
        if orphan:
            await conn.execute(
                "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, "
                "dimension, vector_blob, created_at) "
                "VALUES ('emb-orphan', 'THOUGHT', 'no-such-thought', 'probe-model', 3, ?, "
                "'2026-01-01T00:00:00+00:00')",
                (struct.pack("3f", 0.1, 0.2, 0.3),),
            )
        await conn.commit()


def write_old_store(path: Path, *, orphan: bool = False) -> None:
    """Create a store at core schema version 11, optionally with an orphan ``embedding`` row."""
    asyncio.run(_write_old_store(path, orphan=orphan))


def write_head_store_with_orphan(path: Path) -> None:
    """Create a store at the head version that keeps an ``embedding`` row owned by nothing."""
    write_store(path, template_thoughts())
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, "
            "dimension, vector_blob, created_at) "
            "VALUES ('emb-orphan', 'THOUGHT', 'no-such-thought', 'probe-model', 3, ?, "
            "'2026-01-01T00:00:00+00:00')",
            (struct.pack("3f", 0.1, 0.2, 0.3),),
        )


def build_template(directory: Path, observe: Callable[[], None] | None = None) -> Path:
    """Build the template under ``directory`` and return it.

    Args:
        directory: A new, empty directory.
        observe: Called at the start, after the stores are written and at the end, so a test
            can see what the process looked like while the template was being built.

    Returns:
        ``directory``, holding ``files/``, ``variants/`` and ``snapshots/``.

    """
    notice = observe if observe is not None else (lambda: None)
    notice()
    files = directory / "files"
    for name in (*STANDARD_DATABASES, *MAPPED_DATABASES):
        write_store(files / name, template_thoughts())
    (files / "engrava.yaml").write_text(PLAIN_CONFIG, encoding="utf-8")
    (files / "corrupt.sqlite").write_bytes(b"this is not a database" * 100)
    write_old_store(files / "old.db")
    variants = directory / "variants"
    write_store(variants / "journaled.db", template_thoughts(), journal=True)
    write_old_store(variants / "v11-orphan.db", orphan=True)
    snapshots = directory / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    notice()
    build_sandbox = make_sandbox(directory / "_build")
    write_launchers(build_sandbox)
    shutil.copytree(files, build_sandbox.path, dirs_exist_ok=True)
    for database, snapshot in (
        ("engrava.db", "backup.jsonl"),
        ("my-data.db", "backup.snapshot.jsonl"),
    ):
        result = run_process(
            [str(build_sandbox.bin_dir / "engrava"), "--db", database, "snapshot", "-o", snapshot],
            cwd=build_sandbox.path,
            env=build_environment(build_sandbox),
        )
        assert result.returncode == 0, result.output
        shutil.copyfile(build_sandbox.path / snapshot, snapshots / snapshot)
    shutil.rmtree(build_sandbox.path)
    notice()
    return directory


def populate_sandbox(
    template: Path,
    sandbox: Sandbox,
    *,
    snapshots: bool = False,
    variants: dict[str, str] | None = None,
    services_config: bool = False,
) -> None:
    """Copy the template into a sandbox, applying a block's start-state choices.

    Args:
        template: The built template.
        sandbox: The empty sandbox.
        snapshots: Also supply the prebuilt snapshot files (a block that reads one as input).
        variants: Variant file to put in place of a standard database, by destination name.
        services_config: Use the ``engrava.yaml`` that has a ``services`` section.

    """
    shutil.copytree(template / "files", sandbox.path, dirs_exist_ok=True)
    if snapshots:
        shutil.copytree(template / "snapshots", sandbox.path, dirs_exist_ok=True)
    for destination, variant in (variants or {}).items():
        shutil.copyfile(template / "variants" / variant, sandbox.path / destination)
    if services_config:
        (sandbox.path / "engrava.yaml").write_text(SERVICES_CONFIG, encoding="utf-8")
