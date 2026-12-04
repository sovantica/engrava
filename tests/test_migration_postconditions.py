"""Every core migration step names every effect it has, and a removed statement is noticed.

A migration that quietly skips one object, or one row rewrite, leaves a database
that differs from a fresh one, and nothing says so until a query fails. The end
state is already compared with a fresh head in ``test_migration_upgrade_chains``;
this module closes the other half, the step itself:

* **Effects.** For each step ``n`` the step runs alone, through the real upgrade
  loop, on several databases built at version ``n - 1``. The schema and the rows
  before and after are compared, and every difference (an object created, a column
  added, a foreign key added, a table rebuilt, a row copied, purged or rewritten)
  is an *effect*. The test asserts that each effect is named by a postcondition
  check the step ran: a ``_require_*`` call or a data check, recorded by a spy.
* **Mutations.** For each step, every DDL or data statement it executes (and every
  one in the helpers it calls) is removed in turn. A removal that changes the end
  state on any of the databases must make the step raise its own check
  (``CoreMigrationError`` for that version), not a SQLite error from a later
  statement that needed the removed one: the check has to run before any statement
  that depends on the effect. A removal that changes nothing anywhere is listed in
  ``_EQUIVALENT`` with the reason the statement is redundant, and the list is held
  exact in both directions.

The ``v21 -> v22`` step also vouches, by its stamp, that ``edge.edge_type`` can hold
``SUPERSEDES``; the check it runs for that has to refuse a database the stamp would
misdescribe, and the tests at the end of this module hold it to that.

The databases (``_Fixture``) are chosen so every conditional effect fires: rows in
every table a step copies, backfills or rebuilds, the partial states a step is
written to resume from, and the orphan rows a purge exists for.
"""

from __future__ import annotations
import __future__

import ast
import datetime
import inspect
import re
import sqlite3
import textwrap
import types
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.domain.exceptions import CoreMigrationError
from engrava.infrastructure.sqlite.core import migrator as migrator_module
from engrava.infrastructure.sqlite.core.migrator import CoreSchemaMigrator
from engrava.infrastructure.sqlite.core.schema_constants import (
    _CANONICAL_TIMESTAMP_COLUMNS,
    CORE_SCHEMA_HEAD_VERSION,
)
from tests.test_migration_upgrade_chains import (
    _action_table,
    _bootstrap_core_at_version,
    _edge_table,
    _embedding_table,
    _norm_sql,
    _seed_legacy_rows,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

Effect = tuple[str, ...]

#: Every step of the ladder, read from the registry so a new step is picked up.
_REGISTRY: dict[int, str] = {
    target: step.__name__
    for target, step in CoreSchemaMigrator.__new__(CoreSchemaMigrator)._core_migration_steps()
}
_STEPS = sorted(_REGISTRY)

#: Rows the ``v20 -> v21`` rewrite reads per page. Small, so the one column the fixture
#: plants five values in makes it page past the first page, as a large store does.
_PAGE_SIZE = 3

#: The clock the ``v3 -> v4`` backfill reads, frozen so two runs write equal rows.
_NOW = datetime.datetime(2026, 1, 1, 12, 0, tzinfo=datetime.UTC)
_CANONICAL = "2026-01-02T03:04:05+00:00"


# ---------------------------------------------------------------------------
# Databases built at version n - 1
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Fixture:
    """A named way to build the database a step starts from."""

    name: str
    build: Callable[[aiosqlite.Connection, int], Awaitable[None]]


async def _empty(db: aiosqlite.Connection, step: int) -> None:
    """The real-shape schema at ``step - 1`` and no rows."""
    await _bootstrap_core_at_version(db, step - 1)


async def _populated(db: aiosqlite.Connection, step: int) -> None:
    """The schema at ``step - 1`` with a thought pair, an edge, an embedding and an action."""
    await _bootstrap_core_at_version(db, step - 1)
    await _seed_legacy_rows(db)
    await db.execute(
        "INSERT INTO action (action_id, source_thought_id, action_type, intent) "
        "VALUES ('a-1', 't-1', 'probe', 'probe intent')"
    )
    await db.commit()


async def _thought_only(db: aiosqlite.Connection, step: int) -> None:
    """A partial bootstrap: the thought table only, as a step with a table guard handles."""
    await _populated(db, step)
    for table in ("edge", "embedding", "action"):
        await db.execute(f"DROP TABLE {table}")
    await db.commit()


async def _reapplied(db: aiosqlite.Connection, step: int) -> None:
    """A retry: the step already ran, but the version was never stamped."""
    await _populated(db, step)
    error, _checks = await _apply_step(db, step)
    assert error is None, f"v{step} did not complete on the database it is retried from: {error}"
    await db.execute(f"PRAGMA user_version = {step - 1}")
    await db.commit()


async def _timestamps_partly_backfilled(db: aiosqlite.Connection, step: int) -> None:
    """``v4`` resumed: the columns exist, one row has ``created_at`` only, one has neither."""
    await _populated(db, step)
    for column, declaration in (
        ("access_count", "INTEGER NOT NULL DEFAULT 0"),
        ("last_accessed_at", "TEXT"),
        ("created_at", "TEXT"),
        ("updated_at", "TEXT"),
    ):
        await db.execute(f"ALTER TABLE thought ADD COLUMN {column} {declaration}")
    await db.execute("UPDATE thought SET created_at = ? WHERE thought_id = 't-1'", (_CANONICAL,))
    await db.execute(
        "INSERT INTO thought (thought_id, thought_type, essence, content, priority, "
        "created_at, updated_at) VALUES ('t-3', 'OBSERVATION', 'third', 'third', 'P2', ?, ?)",
        (_CANONICAL, _CANONICAL),
    )
    await db.commit()


async def _orphans(db: aiosqlite.Connection, step: int) -> None:
    """``v12``: children whose parent thought is gone, one in each child table."""
    await _populated(db, step)
    await db.execute(
        "INSERT INTO edge (edge_id, from_thought_id, to_thought_id, edge_type) VALUES "
        "('e-orphan-from', 'gone', 't-2', 'ASSOCIATED'), ('e-orphan-to', 't-1', 'gone', 'CAUSED')"
    )
    # A lower-case owner type: the purge must not depend on it.
    await db.execute(
        "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, dimension, "
        "vector_blob, created_at) VALUES ('emb-orphan', 'thought', 'gone', 'm', 1, x'00', ?)",
        (_CANONICAL,),
    )
    await db.execute(
        "INSERT INTO action (action_id, source_thought_id, action_type, intent) "
        "VALUES ('a-orphan', 'gone', 'probe', 'probe intent')"
    )
    await db.commit()


async def _swap_in_foreign_key_table(
    db: aiosqlite.Connection, table: str, create: str, *, index: str | None
) -> None:
    """Replace ``table`` by the same table declared with its foreign key, rows kept."""
    await db.execute(create.replace(f"CREATE TABLE {table}", f"CREATE TABLE {table}_new", 1))
    await db.execute(f"INSERT INTO {table}_new SELECT * FROM {table}")  # noqa: S608
    await db.execute(f"DROP TABLE {table}")
    await db.execute(f"ALTER TABLE {table}_new RENAME TO {table}")
    if index is not None:
        await db.execute(index)


async def _edge_already_rebuilt(db: aiosqlite.Connection, step: int) -> None:
    """``v12`` resumed: ``edge`` has its foreign key and index, the other two do not."""
    await _populated(db, step)
    await _swap_in_foreign_key_table(
        db,
        "edge",
        _edge_table(12),
        index="CREATE INDEX idx_edge_type_from ON edge(edge_type, from_thought_id)",
    )
    await db.commit()


async def _edge_rebuilt_without_its_index(db: aiosqlite.Connection, step: int) -> None:
    """``v12`` resumed after the index was lost: ``edge`` has its foreign key but no index."""
    await _populated(db, step)
    await _swap_in_foreign_key_table(db, "edge", _edge_table(12), index=None)
    await db.commit()


async def _children_already_rebuilt(db: aiosqlite.Connection, step: int) -> None:
    """``v12`` resumed: ``embedding`` and ``action`` have their foreign key, ``edge`` does not."""
    await _populated(db, step)
    await _swap_in_foreign_key_table(db, "embedding", _embedding_table(12), index=None)
    await _swap_in_foreign_key_table(db, "action", _action_table(12), index=None)
    await db.commit()


async def _edge_without_the_other_children(db: aiosqlite.Connection, step: int) -> None:
    """``v12``: a partial bootstrap with ``edge`` (no foreign key yet) but no other child table."""
    await _populated(db, step)
    await db.execute("DROP TABLE embedding")
    await db.execute("DROP TABLE action")
    await db.commit()


async def _children_without_edge(db: aiosqlite.Connection, step: int) -> None:
    """``v12``: a partial bootstrap with ``embedding`` and ``action`` but no ``edge``."""
    await _populated(db, step)
    await db.execute("DROP TABLE edge")
    await db.commit()


async def _dated_thoughts(db: aiosqlite.Connection, step: int) -> None:
    """``v13``: one thought with a ``created_at`` and one legacy thought without."""
    await _populated(db, step)
    await db.execute("UPDATE thought SET created_at = ? WHERE thought_id = 't-1'", (_CANONICAL,))
    await db.commit()


async def _valid_time_partly_backfilled(db: aiosqlite.Connection, step: int) -> None:
    """``v13`` resumed: the columns exist; one thought needs its lower bound, one has it."""
    await _populated(db, step)
    for table in ("thought", "edge"):
        for column in ("valid_from", "valid_until"):
            await db.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")
    # t-1 has no created_at and keeps no lower bound; t-2 is dated and needs one.
    await db.execute("UPDATE thought SET created_at = ? WHERE thought_id = 't-2'", (_CANONICAL,))
    # t-3 already carries a lower bound of its own, which the step must leave alone.
    await db.execute(
        "INSERT INTO thought (thought_id, thought_type, essence, content, priority, created_at, "
        "valid_from) VALUES ('t-3', 'OBSERVATION', 'third', 'third', 'P2', ?, ?)",
        (_CANONICAL, "2020-01-01T00:00:00+00:00"),
    )
    await db.commit()


async def _legacy_thought_columns(db: aiosqlite.Connection, step: int) -> None:
    """``v14``: a hand-rolled thought table that has not grown two of the indexed columns."""
    await _populated(db, step)
    await db.execute("ALTER TABLE thought DROP COLUMN updated_cycle")
    await db.execute("ALTER TABLE thought DROP COLUMN thought_type")
    await db.commit()


#: Values the ``v20 -> v21`` step can read as an instant but that lack the canonical shape.
_READABLE_NON_CANONICAL = (
    "2026-01-02 03:04:05",  # space separator
    "20260102T030405",  # basic format
    "2026-W01-5",  # week date
    "2026-01-02T03:04:05",  # naive
    "2026-01-02",  # date only
    "2026-01-02T03:04:05+02:00",  # other offset
    "2026-01-02T03:04:05.5+00:00",  # short fraction
)


async def _non_canonical_timestamps(db: aiosqlite.Connection, step: int) -> None:
    """``v21``: every rewritten column holds a readable, non-canonical value somewhere.

    ``t-1`` and ``e-2`` carry one in each column of their table, ``e-1`` one value the
    rewrite must leave alone (it is no instant), and ``t-2`` is canonical but for one
    such value.
    """
    await _populated(db, step)
    await db.execute(
        "INSERT INTO edge (edge_id, from_thought_id, to_thought_id, edge_type) "
        "VALUES ('e-2', 't-2', 't-1', 'ASSOCIATED')"
    )
    for table, row_id_column, row_id, offset in (
        ("thought", "thought_id", "t-1", 0),
        ("edge", "edge_id", "e-2", 3),
    ):
        columns = dict(_CANONICAL_TIMESTAMP_COLUMNS)[table]
        for number, column in enumerate(columns):
            value = _READABLE_NON_CANONICAL[(number + offset) % len(_READABLE_NON_CANONICAL)]
            await db.execute(
                f"UPDATE {table} SET {column} = ? WHERE {row_id_column} = ?",  # noqa: S608
                (value, row_id),
            )
    # Already canonical, and a value that cannot be read as an instant at all.
    await db.execute(
        "UPDATE thought SET created_at = ?, expires_at = 'not a date' WHERE thought_id = 't-2'",
        (_CANONICAL,),
    )
    await db.execute(
        "UPDATE edge SET valid_from = '2026-01-02 03:04:05', valid_until = 'forever' "
        "WHERE edge_id = 'e-1'"
    )
    # More values in one column than a page holds.
    for number in range(3):
        await db.execute(
            "INSERT INTO thought (thought_id, thought_type, essence, content, priority, "
            "expires_at) VALUES (?, 'OBSERVATION', 'extra', 'extra', 'P2', '2026-01-02 03:04:05')",
            (f"t-extra-{number}",),
        )
    await db.commit()


def _with_check(create: str, expression: str) -> str:
    """``create`` (a ``CREATE TABLE`` ending in a newline and a bracket) plus one constraint."""
    assert create.endswith("\n)")
    return f"{create[:-2]},\n  CHECK ({expression})\n)"


#: What a table that pins the seven edge types of an older build would declare.
_OLD_EDGE_TYPES = (
    "edge_type IN ('ASSOCIATED', 'DEPENDS_ON', 'DERIVED_FROM', 'MESSAGE_OF', "
    "'BRIDGE', 'CONSOLIDATED_FROM', 'CONTESTED_BY')"
)


async def _edge_with_a_check(db: aiosqlite.Connection, step: int, expression: str) -> None:
    """``v22``: the ``edge`` table declares one more constraint, rows kept."""
    await _populated(db, step)
    await _swap_in_foreign_key_table(
        db, "edge", _with_check(_edge_table(step - 1), expression), index=None
    )
    await db.commit()


async def _edge_with_an_unrelated_check(db: aiosqlite.Connection, step: int) -> None:
    """``v22``: a ``CHECK`` on another column, which a ``SUPERSEDES`` edge does not meet."""
    await _edge_with_a_check(db, step, "weight BETWEEN 0 AND 1")


async def _edge_type_restricted(db: aiosqlite.Connection, step: int) -> None:
    """``v22``: a ``CHECK`` that lists only the other edge types, so ``SUPERSEDES`` is refused."""
    await _edge_with_a_check(db, step, _OLD_EDGE_TYPES)


_GENERIC = (
    _Fixture("empty", _empty),
    _Fixture("populated", _populated),
    _Fixture("thought_only", _thought_only),
    _Fixture("reapplied", _reapplied),
)

_SPECIFIC: dict[int, tuple[_Fixture, ...]] = {
    4: (_Fixture("timestamps_partly_backfilled", _timestamps_partly_backfilled),),
    12: (
        _Fixture("orphans", _orphans),
        _Fixture("edge_already_rebuilt", _edge_already_rebuilt),
        _Fixture("edge_rebuilt_without_its_index", _edge_rebuilt_without_its_index),
        _Fixture("children_already_rebuilt", _children_already_rebuilt),
        _Fixture("edge_without_the_other_children", _edge_without_the_other_children),
        _Fixture("children_without_edge", _children_without_edge),
    ),
    13: (
        _Fixture("dated_thoughts", _dated_thoughts),
        _Fixture("valid_time_partly_backfilled", _valid_time_partly_backfilled),
    ),
    14: (_Fixture("legacy_thought_columns", _legacy_thought_columns),),
    21: (_Fixture("non_canonical_timestamps", _non_canonical_timestamps),),
    22: (_Fixture("edge_with_an_unrelated_check", _edge_with_an_unrelated_check),),
}


def _fixtures_for(step: int) -> tuple[_Fixture, ...]:
    """The generic databases plus the ones written for ``step``."""
    return (*_GENERIC, *_SPECIFIC.get(step, ()))


# ---------------------------------------------------------------------------
# What a step did: the schema and rows before and after, as a set of effects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Table:
    """One table as a step sees it: declaration, columns, foreign keys and rows."""

    sql: str
    columns: tuple[tuple[str, str, int, str | None, int], ...]
    defaults: dict[str, object]
    foreign_keys: frozenset[tuple[str, str, str, str]]
    row_count: int
    rows: dict[tuple[object, ...], dict[str, object]]


@dataclass(frozen=True)
class _State:
    """Everything a step can change that the tests compare."""

    tables: dict[str, _Table]
    objects: dict[tuple[str, str], str]
    fts_documents: tuple[tuple[object, object], ...]
    user_version: int


async def _snapshot(db: aiosqlite.Connection) -> _State:
    """Read the declared schema, every row and the stamped version of ``db``."""
    listed = await (await db.execute("PRAGMA table_list")).fetchall()
    kinds = {
        str(row["name"]): str(row["type"])
        for row in listed
        if str(row["schema"]) == "main" and not str(row["name"]).startswith("sqlite_")
    }
    tables: dict[str, _Table] = {}
    for name, kind in sorted(kinds.items()):
        if kind == "shadow":
            continue
        sql_row = await (
            await db.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
            )
        ).fetchone()
        assert sql_row is not None
        info = await (await db.execute(f"PRAGMA table_info({name})")).fetchall()
        columns = tuple(
            (
                str(row["name"]),
                str(row["type"]),
                int(row["notnull"]),
                None if row["dflt_value"] is None else str(row["dflt_value"]),
                int(row["pk"]),
            )
            for row in info
        )
        defaults: dict[str, object] = {}
        for column in columns:
            if column[3] is None:
                defaults[column[0]] = None
            else:  # the stored default is SQL text, evaluated by SQLite itself
                defaults[column[0]] = (await (await db.execute(f"SELECT {column[3]}")).fetchone())[
                    0
                ]
        fks = await (await db.execute(f"PRAGMA foreign_key_list({name})")).fetchall()
        rows: dict[tuple[object, ...], dict[str, object]] = {}
        if kind == "table":
            key_columns = [c[0] for c in sorted(columns, key=lambda c: c[4]) if c[4]]
            for row in await (await db.execute(f"SELECT * FROM {name}")).fetchall():  # noqa: S608
                record = {key: row[key] for key in row.keys()}  # noqa: SIM118
                rows[tuple(record[key] for key in key_columns)] = record
        count_row = await (await db.execute(f"SELECT COUNT(*) FROM {name}")).fetchone()  # noqa: S608
        assert count_row is not None
        tables[name] = _Table(
            sql=_norm_sql(str(sql_row["sql"])),
            columns=columns,
            defaults=defaults,
            foreign_keys=frozenset(
                (str(r["from"]), str(r["table"]), str(r["to"]), str(r["on_delete"])) for r in fks
            ),
            row_count=int(count_row[0]),
            rows=rows,
        )
    objects = {
        (str(row["type"]), str(row["name"])): _norm_sql(str(row["sql"]))
        for row in await (
            await db.execute(
                "SELECT type, name, sql FROM sqlite_master "
                "WHERE type IN ('index', 'trigger') AND sql IS NOT NULL"
            )
        ).fetchall()
    }
    documents: tuple[tuple[object, object], ...] = ()
    if "thought_fts_docsize" in kinds:
        cursor = await db.execute("SELECT id, sz FROM thought_fts_docsize ORDER BY id")
        documents = tuple((row[0], row[1]) for row in await cursor.fetchall())
    version = await (await db.execute("PRAGMA user_version")).fetchone()
    assert version is not None
    return _State(tables, objects, documents, int(version[0]))


def _effects(before: _State, after: _State) -> set[Effect]:  # noqa: C901, PLR0912
    """Every difference a step made, named the way a postcondition check names it.

    ``("table", T)`` / ``("index", I)`` / ``("trigger", Tr)`` are created objects,
    ``("column", T, C)`` an added column, ``("fk", T, C)`` an added foreign key,
    ``("redefined", ...)`` a changed declaration, ``("data", T)`` rows copied,
    purged or added and ``("data", T, C)`` a column whose values were rewritten or
    backfilled. ``("dropped", ...)`` is anything that disappeared; no check can
    name that, so a step that drops something fails the coverage test by design.
    """
    found: set[Effect] = set()
    for name in after.tables.keys() - before.tables.keys():
        found.add(("table", name))
    for name in before.tables.keys() - after.tables.keys():
        found.add(("dropped", "table", name))
    for name in before.tables.keys() & after.tables.keys():
        old, new = before.tables[name], after.tables[name]
        old_columns = {c[0]: c for c in old.columns}
        new_columns = {c[0]: c for c in new.columns}
        added = [c for c in new_columns if c not in old_columns]
        for column in added:
            found.add(("column", name, column))
        for column in old_columns.keys() - new_columns.keys():
            found.add(("dropped", "column", name, column))
        for column in old_columns.keys() & new_columns.keys():
            if old_columns[column] != new_columns[column]:
                found.add(("redefined", "column", name, column))
        added_keys = new.foreign_keys - old.foreign_keys
        for key in added_keys:
            found.add(("fk", name, key[0]))
        for key in old.foreign_keys - new.foreign_keys:
            found.add(("dropped", "fk", name, key[0]))
        if not added and old_columns.keys() == new_columns.keys() and old.sql != new.sql:
            if not added_keys:
                found.add(("redefined", "table", name))
            if old.row_count:
                found.add(("data", name))
        for key, old_row in old.rows.items():
            new_row = new.rows.get(key)
            if new_row is None:
                found.add(("data", name))
                continue
            for column, value in old_row.items():
                if column in new_row and new_row[column] != value:
                    found.add(("data", name, column))
            for column in added:
                if new_row[column] != new.defaults[column]:
                    found.add(("data", name, column))
        if new.rows.keys() - old.rows.keys():
            found.add(("data", name))
    for kind, name in after.objects.keys() - before.objects.keys():
        found.add((kind, name))
    for kind, name in before.objects.keys() - after.objects.keys():
        found.add(("dropped", kind, name))
    for key in before.objects.keys() & after.objects.keys():
        if before.objects[key] != after.objects[key]:
            found.add(("redefined", *key))
    return found


# ---------------------------------------------------------------------------
# Running one step alone, with its checks recorded
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Check:
    """A postcondition check a step ran: the version it was given and what it names."""

    version: int
    names: Effect


@contextmanager
def _patched(**attributes: object) -> Iterator[None]:
    """Replace attributes of ``CoreSchemaMigrator``; put the originals back afterwards."""
    originals = {name: CoreSchemaMigrator.__dict__[name] for name in attributes}
    try:
        for name, value in attributes.items():
            setattr(CoreSchemaMigrator, name, value)
        yield
    finally:
        for name, value in originals.items():
            setattr(CoreSchemaMigrator, name, value)


def _recording(
    name: str, names_of: Callable[..., Effect], sink: list[_Check]
) -> Callable[..., Any]:
    """Wrap one ``_require_*`` coroutine so each call is recorded before it runs."""
    original = CoreSchemaMigrator.__dict__[name]

    async def spy(self: CoreSchemaMigrator, version: int, *args: object, **kwargs: object) -> None:
        sink.append(_Check(version, names_of(*args, **kwargs)))
        await original(self, version, *args, **kwargs)

    return spy


def _spies(sink: list[_Check]) -> dict[str, object]:
    """The patches that record every postcondition check a step runs.

    A check the migrator does not define is simply not spied: a step that then
    leaves an effect unnamed fails the coverage test, which is the point.
    """
    named: dict[str, Callable[..., Effect]] = {
        "_require_table": lambda table: ("table", table),
        "_require_table_dropped": lambda table: ("dropped", "table", table),
        "_require_column": lambda table, column: ("column", table, column),
        "_require_index": lambda index: ("index", index),
        "_require_trigger": lambda name: ("trigger", name),
        "_require_fk": lambda table, column: ("fk", table, column),
        "_require_fts_tokenizer": lambda: ("redefined", "table", "thought_fts"),
        "_require_edge_type_unrestricted": lambda: ("unrestricted", "edge", "edge_type"),
    }
    patches: dict[str, object] = {
        name: _recording(name, names_of, sink)
        for name, names_of in named.items()
        if name in CoreSchemaMigrator.__dict__
    }
    if "_require_data" in CoreSchemaMigrator.__dict__:
        original_data = CoreSchemaMigrator.__dict__["_require_data"].__func__

        def data_spy(version: int, label: str, **kwargs: Any) -> None:  # noqa: ANN401
            sink.append(_Check(version, ("data", *label.split("."))))
            original_data(version, label, **kwargs)

        patches["_require_data"] = staticmethod(data_spy)
    return patches


class _FrozenDatetime(datetime.datetime):
    """``datetime.datetime`` whose ``now()`` is :data:`_NOW`."""

    @classmethod
    def now(cls, tz: datetime.tzinfo | None = None) -> _FrozenDatetime:
        return cls.fromtimestamp(_NOW.timestamp(), tz or datetime.UTC)


_FROZEN_CLOCK = types.SimpleNamespace(datetime=_FrozenDatetime, UTC=datetime.UTC)


@dataclass(frozen=True)
class _Mutant:
    """A migrator method to replace, and the body to replace it with."""

    method: str
    function: Callable[..., Any]


async def _apply_step(
    db: aiosqlite.Connection, step: int, mutant: _Mutant | None = None
) -> tuple[Exception | None, list[_Check]]:
    """Run ``step`` and no other through the real upgrade loop on ``db``.

    Returns the exception the step raised (``None`` when it completed) and every
    postcondition check it ran. The registry is cut down to the one step, so the
    loop's own transaction handling, version stamp and commit are what run.
    """
    checks: list[_Check] = []
    name = _REGISTRY[step]
    patches: dict[str, object] = {
        **_spies(checks),
        "_core_migration_steps": lambda self: ((step, getattr(self, name)),),
    }
    if mutant is not None:
        patches[mutant.method] = mutant.function
    store = SqliteEngravaCore(db)
    original_datetime = migrator_module.datetime
    original_page_size = migrator_module._TIMESTAMP_NORMALISATION_BATCH_SIZE
    migrator_module.datetime = _FROZEN_CLOCK  # type: ignore[assignment]
    migrator_module._TIMESTAMP_NORMALISATION_BATCH_SIZE = _PAGE_SIZE  # type: ignore[misc]
    try:
        with _patched(**patches):
            await store._migrator.ensure_core()
    except Exception as exc:  # noqa: BLE001 - the caller classifies it
        return exc, checks
    finally:
        migrator_module.datetime = original_datetime
        migrator_module._TIMESTAMP_NORMALISATION_BATCH_SIZE = original_page_size  # type: ignore[misc]
    return None, checks


@dataclass
class _Run:
    """One step applied to one database."""

    error: Exception | None
    before: _State
    after: _State
    checks: list[_Check] = field(default_factory=list)

    @property
    def effects(self) -> set[Effect]:
        return _effects(self.before, self.after)


async def _run(step: int, fixture: _Fixture, mutant: _Mutant | None = None) -> _Run:
    """Build ``fixture`` at ``step - 1`` and apply ``step`` to it, as an upgrade would."""
    db = await aiosqlite.connect(":memory:")
    db.row_factory = aiosqlite.Row
    try:
        await fixture.build(db, step)
        # Real opens enforce foreign keys from the start (``from_config`` sets it).
        await db.execute("PRAGMA foreign_keys=ON")
        before = await _snapshot(db)
        assert before.user_version == step - 1, f"{fixture.name} is not at v{step - 1}"
        error, checks = await _apply_step(db, step, mutant)
        return _Run(error, before, await _snapshot(db), checks)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# Removing a statement: find every DDL or data statement a step executes
# ---------------------------------------------------------------------------

#: Methods a step calls that check or probe instead of changing anything.
_NOT_EFFECTFUL_PREFIXES = ("_require", "_count")
_NOT_EFFECTFUL = frozenset(
    {
        "_table_exists",
        "_index_exists",
        "_trigger_exists",
        "_embedding_counter_tables_exist",
        "_column_exists",
        "_fk_present",
        "_restore_after_successful_recreate",
    }
)

#: SQL that opens, ends or tunes a transaction rather than changing the schema or
#: the rows. The foreign-key recreate step is the one that toggles ``PRAGMA
#: foreign_keys`` and brackets its swap in a savepoint; restoring enforcement and
#: rolling back are covered by ``test_referential_integrity``.
_CONTROL_SQL = ("PRAGMA", "SAVEPOINT", "ROLLBACK", "RELEASE", "BEGIN", "COMMIT")


def _method_tree(name: str) -> ast.AsyncFunctionDef:
    """Parse one ``CoreSchemaMigrator`` method into a fresh tree."""
    source = textwrap.dedent(inspect.getsource(CoreSchemaMigrator.__dict__[name]))
    tree = ast.parse(source).body[0]
    assert isinstance(tree, ast.AsyncFunctionDef)
    return tree


def _self_call(node: ast.AST) -> str | None:
    """Return ``name`` when ``node`` is ``await self.name(...)``, else ``None``."""
    if (
        isinstance(node, ast.Await)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and isinstance(node.value.func.value, ast.Name)
        and node.value.func.value.id == "self"
    ):
        return node.value.func.attr
    return None


def _is_effectful(name: str) -> bool:
    """Whether ``name`` is a migrator method that changes the database."""
    return (
        name in CoreSchemaMigrator.__dict__
        and name not in _NOT_EFFECTFUL
        and not name.startswith(_NOT_EFFECTFUL_PREFIXES)
    )


def _sql_call(node: ast.AST) -> ast.Call | None:
    """Return the call when ``node`` is ``await <connection>.execute|executemany(...)``."""
    if (
        isinstance(node, ast.Await)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr in {"execute", "executemany"}
        and ast.unparse(node.value.func.value) == "self._core._db"
    ):
        return node.value
    return None


def _sql_text(call: ast.Call) -> tuple[str, str]:
    """The leading text of the statement ``call`` executes, and how to show it.

    The leading text is the first string literal in the statement (empty when it
    is a variable); the display text is the whole literal, or the source of an
    f-string or a name.
    """
    argument = call.args[0]
    leading = ""
    for node in ast.walk(argument):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            leading = " ".join(node.value.split())
            break
    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
        return leading, textwrap.shorten(leading, width=100, placeholder=" ...")
    return leading, textwrap.shorten(ast.unparse(argument), width=100, placeholder=" ...")


def _describe(node: ast.stmt) -> str | None:
    """A stable name for a removable statement, or ``None`` when it is not one."""
    if isinstance(node, ast.Expr):
        call = _sql_call(node.value)
        if call is not None:
            leading, shown = _sql_text(call)
            if leading.upper().startswith(_CONTROL_SQL):
                return None
            return f"{call.func.attr}: {shown}"  # type: ignore[attr-defined]
        helper = _self_call(node.value)
        if helper is not None and _is_effectful(helper):
            return f"call {helper}"
    if isinstance(node, ast.Assign):
        helper = _self_call(node.value)
        if helper is not None and _is_effectful(helper):
            return f"call {helper}"
    return None


class _Statements(ast.NodeTransformer):
    """List the removable statements of a method, or replace the n-th one."""

    def __init__(self, replace: int | None = None) -> None:
        self.replace = replace
        self.found: list[str] = []

    def _visit_statement(self, node: ast.stmt) -> ast.AST:
        description = _describe(node)
        if description is None:
            return node
        index = len(self.found)
        self.found.append(description)
        if index != self.replace:
            return node
        if isinstance(node, ast.Assign):  # keep the name bound: the call's result is a count
            return ast.copy_location(ast.Assign(targets=node.targets, value=ast.Constant(0)), node)
        return ast.copy_location(ast.Pass(), node)

    visit_Expr = _visit_statement  # noqa: N815
    visit_Assign = _visit_statement  # noqa: N815


def _methods_of_step(step: int) -> list[str]:
    """The step method and every effectful helper it calls, directly or not, in call order."""
    pending = [_REGISTRY[step]]
    seen: list[str] = []
    while pending:
        name = pending.pop(0)
        if name in seen:
            continue
        seen.append(name)
        for node in ast.walk(_method_tree(name)):
            called = _self_call(node)
            if called is not None and _is_effectful(called):
                pending.append(called)
    return seen


@dataclass(frozen=True)
class _Mutation:
    """Removal of one statement of one method of a step."""

    step: int
    method: str
    index: int
    description: str

    @property
    def key(self) -> str:
        return f"{self.method}: {self.description}"


def _mutations_of_step(step: int) -> list[_Mutation]:
    """Every removable statement of ``step``, with a repeated description numbered."""
    mutations: list[_Mutation] = []
    for method in _methods_of_step(step):
        statements = _Statements()
        statements.visit(_method_tree(method))
        counts: dict[str, int] = {}
        for index, description in enumerate(statements.found):
            counts[description] = counts.get(description, 0) + 1
            suffix = f" #{counts[description]}" if statements.found.count(description) > 1 else ""
            mutations.append(_Mutation(step, method, index, description + suffix))
    return mutations


def _mutant(mutation: _Mutation) -> _Mutant:
    """``mutation.method`` rebuilt from its source with one statement removed."""
    tree = _method_tree(mutation.method)
    _Statements(replace=mutation.index).visit(tree)
    ast.fix_missing_locations(tree)
    code = compile(
        ast.Module(body=[tree], type_ignores=[]),
        filename=f"<{mutation.method} without {mutation.description}>",
        mode="exec",
        flags=__future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    namespace = {
        **vars(migrator_module),
        "datetime": _FROZEN_CLOCK,
        "_TIMESTAMP_NORMALISATION_BATCH_SIZE": _PAGE_SIZE,
    }
    exec(code, namespace)  # noqa: S102 - the migrator's own source, one statement short
    return _Mutant(mutation.method, namespace[mutation.method])


# ---------------------------------------------------------------------------
# Every effect of a step is named by a check the step ran
# ---------------------------------------------------------------------------

#: Per step, effects the fixtures must between them produce. A step whose data
#: effect no fixture fires would pass the coverage test without ever being
#: tested, so a fixture that stops firing is reported here.
#: Every column the ``v20 -> v21`` step rewrites, read from the step's own constant, so
#: a column added there is required to fire here too.
_REWRITTEN_COLUMNS = tuple(
    (table, column) for table, columns in _CANONICAL_TIMESTAMP_COLUMNS for column in columns
)
_REQUIRED_EFFECTS: dict[int, frozenset[Effect]] = {
    3: frozenset({("redefined", "table", "thought_fts"), ("data", "thought_fts")}),
    4: frozenset({("data", "thought", "created_at"), ("data", "thought", "updated_at")}),
    12: frozenset(
        {
            ("fk", "edge", "from_thought_id"),
            ("fk", "edge", "to_thought_id"),
            ("fk", "embedding", "owner_id"),
            ("fk", "action", "source_thought_id"),
            ("data", "edge"),
            ("data", "embedding"),
            ("data", "action"),
        }
    ),
    13: frozenset({("data", "thought", "valid_from")}),
    21: frozenset(("data", table, column) for table, column in _REWRITTEN_COLUMNS),
    22: frozenset(
        {
            ("index", "idx_thought_cycle_id"),
            ("index", "idx_thought_type_cycle_id"),
            ("index", "idx_thought_type_id"),
            ("trigger", "embedding_generation_insert"),
            ("trigger", "embedding_generation_update"),
            ("trigger", "embedding_generation_delete"),
            ("trigger", "thought_revision_floor_delete"),
            ("trigger", "thought_revision_floor_insert"),
            ("trigger", "edge_revision_floor_delete"),
            ("trigger", "edge_revision_floor_insert"),
            ("trigger", "action_revision_floor_delete"),
            ("trigger", "action_revision_floor_insert"),
            ("data", "_metadata"),
        }
    ),
}

#: The check the ``v21 -> v22`` step runs on a database that has an ``edge`` table. It names
#: no effect: the step changes no ``edge`` row or column, and the check is what keeps its
#: stamp honest.
_EDGE_CHECK: Effect = ("unrestricted", "edge", "edge_type")

_STEP_FIXTURES = [
    pytest.param(step, fixture, id=f"v{step}-{fixture.name}")
    for step in _STEPS
    for fixture in _fixtures_for(step)
]


def test_the_ladder_is_contiguous_and_reaches_the_head() -> None:
    """The steps tested are exactly the ones the loop runs, up to the head version."""
    assert list(range(3, CORE_SCHEMA_HEAD_VERSION + 1)) == _STEPS


@pytest.mark.parametrize(("step", "fixture"), _STEP_FIXTURES)
async def test_every_effect_of_a_step_is_named_by_a_check_it_ran(
    step: int, fixture: _Fixture
) -> None:
    """Whatever the step created, added, rebuilt, copied or rewrote, one of its checks names."""
    run = await _run(step, fixture)

    assert run.error is None, f"v{step} failed on {fixture.name}: {run.error!r}"
    assert run.after.user_version == step
    assert {check.version for check in run.checks} <= {step}, (
        "a check carries another step's version"
    )
    named = {check.names for check in run.checks}
    unnamed = sorted(effect for effect in run.effects if effect not in named)
    assert not unnamed, (
        f"v{step} on {fixture.name} makes effects that no check of it names: {unnamed}"
    )


@pytest.mark.parametrize("step", _STEPS)
async def test_the_fixtures_between_them_fire_every_effect_the_step_is_written_for(
    step: int,
) -> None:
    """Each step has an effect somewhere, and the data effects it is known for all fire."""
    produced: set[Effect] = set()
    for fixture in _fixtures_for(step):
        produced |= (await _run(step, fixture)).effects

    assert produced, f"v{step} changes nothing on any fixture"
    missing = _REQUIRED_EFFECTS.get(step, frozenset()) - produced
    assert not missing, f"no fixture makes these effects of v{step}: {sorted(missing)}"


# ---------------------------------------------------------------------------
# Removing each statement: the step must notice, or the statement must be redundant
# ---------------------------------------------------------------------------


_TRIGGER_REDUNDANT = (
    "The three sync triggers sit on thought, not on the FTS table, and their text has not "
    "changed since schema_core.sql was first written, so a v2 database carries the ones the "
    "CREATE TRIGGER IF NOT EXISTS below would make: with or without the DROP the result is the "
    "same trigger. The DROP only matters for a database whose triggers differ from every "
    "shipped version."
)

_NARROW_INDEX_REDUNDANT = (
    "The step drops the narrow type index and creates it again with the same definition, "
    "so the schema is the same with or without the DROP. What differs is the order the "
    "indexes were created in, which SQLite uses only to choose between two that cost the "
    "same. The composite indexes are wider, so the narrow one costs less whatever the order "
    "on SQLite 3.46 and 3.53, and no plan test can see the DROP; it is kept for a build whose "
    "estimate ties."
)

#: Statements whose removal changes nothing on any fixture, with the reason. The list is
#: held exact: a statement that is not redundant, or a justification for one that a
#: fixture does notice, fails the mutation test.
_EQUIVALENT: dict[tuple[int, str], str] = {
    (
        3,
        "_rebuild_fts_index: execute: DROP TRIGGER IF EXISTS thought_fts_insert",
    ): _TRIGGER_REDUNDANT,
    (
        3,
        "_rebuild_fts_index: execute: DROP TRIGGER IF EXISTS thought_fts_delete",
    ): _TRIGGER_REDUNDANT,
    (
        3,
        "_rebuild_fts_index: execute: DROP TRIGGER IF EXISTS thought_fts_update",
    ): _TRIGGER_REDUNDANT,
    (
        22,
        "_migrate_core_v21_to_v22: execute: DROP INDEX IF EXISTS idx_thought_type",
    ): _NARROW_INDEX_REDUNDANT,
    (
        12,
        (
            "_recreate_edge_with_fk: execute: "
            "CREATE INDEX IF NOT EXISTS idx_edge_type_from ON edge(edge_type, from_thought_id)"
        ),
    ): (
        "The v11 -> v12 step creates the same index (IF NOT EXISTS) unconditionally, whenever edge "
        "exists, right after the recreate returns, and the recreate has no other caller. The end "
        "state is the same; only the savepoint's reach differs, because the index would then be "
        "created after the swap commits, where the step's own repair statement and a retry "
        "converge."
    ),
}


@dataclass(frozen=True)
class _Outcome:
    """What removing one statement did, fixture by fixture, and the verdict."""

    mutation: _Mutation
    per_fixture: dict[str, str]

    @property
    def verdict(self) -> str:
        """How the removal fared: ``broken``, ``escaped``, ``error``, ``check`` or ``survivor``.

        ``error`` is a SQLite error from a later statement on some fixture, raised before
        the step's own check could run there.
        """
        kinds = set(self.per_fixture.values())
        if "broken" in kinds:
            return "broken"
        if "escaped" in kinds:
            return "escaped"
        if "error" in kinds:
            return "error"
        if "check" in kinds:
            return "check"
        return "survivor"


_OUTCOMES: dict[int, list[_Outcome]] = {}


async def _outcomes_of_step(step: int) -> list[_Outcome]:
    """Remove every statement of ``step`` in turn and run it on every fixture.

    Deterministic, so the result is kept for the targeted tests below that read it.
    """
    if step not in _OUTCOMES:
        _OUTCOMES[step] = await _compute_outcomes_of_step(step)
    return _OUTCOMES[step]


async def _compute_outcomes_of_step(step: int) -> list[_Outcome]:
    fixtures = _fixtures_for(step)
    reference = {fixture.name: await _run(step, fixture) for fixture in fixtures}
    for name, run in reference.items():
        assert run.error is None, f"v{step} fails unmutated on {name}: {run.error!r}"
    outcomes: list[_Outcome] = []
    for mutation in _mutations_of_step(step):
        mutant = _mutant(mutation)
        per_fixture: dict[str, str] = {}
        for fixture in fixtures:
            run = await _run(step, fixture, mutant)
            if run.error is None:
                same = run.after == reference[fixture.name].after
                per_fixture[fixture.name] = "same" if same else "escaped"
            elif isinstance(run.error, CoreMigrationError) and run.error.target_version == step:
                per_fixture[fixture.name] = "check"
            elif isinstance(run.error, sqlite3.Error):
                per_fixture[fixture.name] = "error"  # failed before any check could run
            else:
                per_fixture[fixture.name] = "broken"  # the mutant itself is wrong
        outcomes.append(_Outcome(mutation, per_fixture))
    return outcomes


@pytest.mark.parametrize("step", _STEPS)
async def test_removing_any_statement_of_a_step_is_noticed_unless_it_is_redundant(
    step: int,
) -> None:
    """Every removal that changes an end state fails the step; the rest are justified."""
    outcomes = await _outcomes_of_step(step)
    assert outcomes, f"v{step} has no statement to remove"

    broken = [o.mutation.key for o in outcomes if o.verdict == "broken"]
    assert not broken, f"mutants that fail for a reason other than the removal: {broken}"
    unchecked = {
        outcome.mutation.key: [
            name for name, kind in outcome.per_fixture.items() if kind == "error"
        ]
        for outcome in outcomes
        if outcome.verdict == "error"
    }
    assert not unchecked, (
        f"removals that fail in SQLite before a check of the step runs: {unchecked}"
    )
    escaped = {
        outcome.mutation.key: [
            name for name, kind in outcome.per_fixture.items() if kind == "escaped"
        ]
        for outcome in outcomes
        if outcome.verdict == "escaped"
    }
    assert not escaped, (
        f"removed statements that changed an end state without failing the step: {escaped}"
    )

    survivors = {outcome.mutation.key for outcome in outcomes if outcome.verdict == "survivor"}
    justified = {key for (version, key) in _EQUIVALENT if version == step}
    assert survivors - justified == set(), "survivors with no justification in _EQUIVALENT"
    assert justified - survivors == set(), "_EQUIVALENT lists a statement whose removal is noticed"


# ---------------------------------------------------------------------------
# The cases the ladder cares about most, one by one
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kinds", "verdict"),
    [
        (["same", "same"], "survivor"),
        (["same", "check"], "check"),
        (["check", "error"], "error"),  # a failure before the check ran is not a pass
        (["check", "escaped"], "escaped"),
        (["error", "broken"], "broken"),
    ],
)
def test_a_removal_is_judged_by_its_worst_outcome(kinds: list[str], verdict: str) -> None:
    """One database where the step fails in SQLite first, or fails to fail, decides the verdict."""
    mutation = _Mutation(0, "method", 0, "statement")
    outcome = _Outcome(mutation, {f"fixture_{n}": kind for n, kind in enumerate(kinds)})

    assert outcome.verdict == verdict


def _only(outcomes: list[_Outcome], method: str, fragment: str) -> _Outcome:
    """The one removal in ``method`` whose description contains ``fragment``."""
    matching = [
        outcome
        for outcome in outcomes
        if outcome.mutation.method == method and fragment in outcome.mutation.description
    ]
    assert len(matching) == 1, f"{method} / {fragment!r} matches {len(matching)} statements"
    return matching[0]


def _noticed_on(outcome: _Outcome) -> set[str]:
    """The fixtures on which the removal made the step fail its own check."""
    return {name for name, kind in outcome.per_fixture.items() if kind == "check"}


async def test_deleting_the_second_timestamp_update_is_noticed_on_the_partly_backfilled_state() -> (
    None
):
    """``v4``'s second update only matters where ``created_at`` is set and ``updated_at`` is not.

    Without that fixture the statement would look redundant, because the first update
    already stamps both columns of every row that has no ``created_at``.
    """
    outcomes = await _outcomes_of_step(4)

    second = _only(
        outcomes, "_migrate_core_v3_to_v4", "SET updated_at = ? WHERE updated_at IS NULL"
    )
    assert _noticed_on(second) == {"timestamps_partly_backfilled"}
    assert second.per_fixture["timestamps_partly_backfilled"] == "check"
    first = _only(outcomes, "_migrate_core_v3_to_v4", "SET created_at = ?, updated_at = ?")
    assert first.per_fixture["populated"] == "check"


@pytest.mark.parametrize(
    ("method", "fragment"),
    [
        ("_recreate_child_tables_with_fk_atomically", "call _purge_orphan_children"),
        ("_purge_orphan_children", "DELETE FROM edge"),
        ("_purge_orphan_children", "DELETE FROM embedding"),
        ("_purge_orphan_children", "DELETE FROM action"),
    ],
)
async def test_deleting_the_orphan_purge_is_noticed_on_the_orphan_database(
    method: str, fragment: str
) -> None:
    """Without orphan rows the purge is invisible; with them, removing it fails ``v12``."""
    purge = _only(await _outcomes_of_step(12), method, fragment)

    assert _noticed_on(purge) == {"orphans"}
    assert purge.per_fixture["orphans"] == "check"


@dataclass(frozen=True)
class _Removal:
    """A statement to remove, the database to remove it on, and the message that follows."""

    step: int
    method: str
    fragment: str
    fixture: str
    message: str


_DATA_REMOVALS = [
    _Removal(3, "_rebuild_fts_index", "INSERT OR IGNORE INTO thought_fts", "populated",
             r"thought_fts index holds 0 of 2 thoughts"),
    _Removal(4, "_migrate_core_v3_to_v4", "SET created_at = ?, updated_at = ?", "populated",
             r"thought\.created_at is still NULL on 2 rows"),
    _Removal(4, "_migrate_core_v3_to_v4", "SET updated_at = ? WHERE updated_at IS NULL",
             "timestamps_partly_backfilled", r"thought\.updated_at is still NULL on 1 rows"),
    _Removal(12, "_recreate_edge_with_fk", "INSERT INTO edge_new", "populated",
             r"edge copied 0 of 1 rows"),
    _Removal(12, "_recreate_embedding_with_fk", "INSERT INTO embedding_new", "populated",
             r"embedding copied 0 of 1 rows"),
    _Removal(12, "_recreate_action_with_fk", "INSERT INTO action_new", "populated",
             r"action copied 0 of 1 rows"),
    _Removal(12, "_purge_orphan_children", "DELETE FROM edge", "orphans",
             r"edge still holds 2 rows whose parent thought is gone"),
    _Removal(12, "_purge_orphan_children", "DELETE FROM embedding", "orphans",
             r"embedding still holds 1 rows whose parent thought is gone"),
    _Removal(12, "_purge_orphan_children", "DELETE FROM action", "orphans",
             r"action still holds 1 rows whose parent thought is gone"),
    _Removal(13, "_migrate_core_v12_to_v13", "UPDATE thought SET valid_from", "dated_thoughts",
             r"thought\.valid_from is still NULL on 1 rows"),
    _Removal(21, "_normalise_timestamp_column", "executemany", "non_canonical_timestamps",
             r"thought\.created_at still holds values without the canonical shape"),
    _Removal(21, "_migrate_core_v20_to_v21", "call _normalise_stored_timestamps",
             "non_canonical_timestamps",
             r"thought\.created_at still holds 1 values that can be read as an instant"),
]  # fmt: skip


@pytest.mark.parametrize(
    "removal", _DATA_REMOVALS, ids=lambda r: f"v{r.step}-{r.fixture}-{r.fragment}"
)
async def test_removing_a_rewrite_fails_the_steps_data_check(removal: _Removal) -> None:
    """A data postcondition names its table or column and fails at the step's own version."""
    mutations = [
        m
        for m in _mutations_of_step(removal.step)
        if m.method == removal.method and removal.fragment in m.description
    ]
    assert len(mutations) == 1, f"{removal.fragment!r} matches {len(mutations)} statements"
    fixture = next(f for f in _fixtures_for(removal.step) if f.name == removal.fixture)

    run = await _run(removal.step, fixture, _mutant(mutations[0]))

    assert isinstance(run.error, CoreMigrationError), repr(run.error)
    assert run.error.target_version == removal.step
    assert re.search(removal.message, str(run.error)), str(run.error)
    assert run.after.user_version == removal.step - 1, "the failed step must not be stamped"


async def test_v21_leaves_a_value_that_is_no_instant_as_written() -> None:
    """The rewrite keeps its allowance: a value that is no instant stays exactly as written."""
    fixture = next(f for f in _fixtures_for(21) if f.name == "non_canonical_timestamps")

    run = await _run(21, fixture)

    assert run.error is None, repr(run.error)
    assert run.after.user_version == 21
    thoughts = run.after.tables["thought"].rows
    assert thoughts[("t-2",)]["expires_at"] == "not a date"
    assert run.after.tables["edge"].rows[("e-1",)]["valid_until"] == "forever"
    rewritten = {"thought": thoughts[("t-1",)], "edge": run.after.tables["edge"].rows[("e-2",)]}
    for table, column in _REWRITTEN_COLUMNS:
        value = rewritten[table][column]
        assert isinstance(value, str)
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{6})?\+00:00", value), (
            table,
            column,
            value,
        )


# ---------------------------------------------------------------------------
# v22 changes no edge row or column: the stamp is honest because its check can refuse
# ---------------------------------------------------------------------------


async def test_v22_runs_its_edge_check_exactly_where_the_table_exists() -> None:
    """The check is recorded on every database with an ``edge`` table, and on no other."""
    for fixture in _fixtures_for(22):
        run = await _run(22, fixture)

        assert run.error is None, f"v22 failed on {fixture.name}: {run.error!r}"
        recorded = _EDGE_CHECK in {check.names for check in run.checks}
        assert recorded == ("edge" in run.before.tables), fixture.name
        assert run.after.user_version == 22


async def test_v22_refuses_an_edge_table_that_pins_the_old_edge_types() -> None:
    """A ``CHECK`` listing the seven old types would refuse a ``SUPERSEDES`` edge: no stamp."""
    run = await _run(22, _Fixture("edge_type_restricted", _edge_type_restricted))

    assert isinstance(run.error, CoreMigrationError), repr(run.error)
    assert run.error.target_version == 22
    assert re.search(r"edge\.edge_type is restricted by a CHECK constraint", str(run.error))
    assert run.after == run.before, "a refused step leaves the database as it found it"
    assert run.after.user_version == 21


async def test_v22_refusal_comes_from_its_own_check_and_from_nothing_else() -> None:
    """Without the check the same database is stamped, so the check is what refuses it."""

    async def no_check(self: CoreSchemaMigrator, target_version: int) -> None:
        del self, target_version

    with _patched(_require_edge_type_unrestricted=no_check):
        run = await _run(22, _Fixture("edge_type_restricted", _edge_type_restricted))

    assert run.error is None, repr(run.error)
    assert run.after.user_version == 22


@pytest.mark.parametrize(
    ("declaration", "expected"),
    [
        ("CREATE TABLE t (a INTEGER, b TEXT UNIQUE)", []),
        (
            "CREATE TABLE t (a INTEGER CHECK (a > 0), b TEXT, CHECK(b IN ('x', 'y')))",
            ["a > 0", "b IN ('x', 'y')"],
        ),
        ("CREATE TABLE t (a INTEGER, check\n  (length(a) < (2 + 3)))", ["length(a) < (2 + 3)"]),
        ("CREATE TABLE t (a INTEGER, -- CHECK (a > 0)\n b TEXT /* CHECK (b = 'x') */)", []),
        ("CREATE TABLE t (precheck (1), checked INTEGER)", []),
    ],
    ids=["none", "two", "case-and-nesting", "in-comments", "inside-a-word"],
)
def test_check_constraints_reads_the_constraints_a_declaration_makes(
    declaration: str, expected: list[str]
) -> None:
    """Brackets are matched by counting; comments and longer words are not constraints."""
    assert migrator_module._check_constraints(declaration) == expected
