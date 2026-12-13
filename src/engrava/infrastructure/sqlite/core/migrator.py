"""CoreSchemaMigrator -- schema bootstrap and the ordered core-migration ladder.

Creates the core schema on a fresh database, upgrades an existing one through
the ordered migration registry, and holds every postcondition check and DDL
helper those steps use. The migrator makes no outbound call into the rest of
the facade beyond reading ``core._db`` and the open's contention budget
(``core._open_budget``).

Unlike every other collaborator, it keeps its own DDL transactions rather
than going through the facade's write-lock machinery -- schema creation and
migration run once, before the store is handed to any other caller, so there
is no concurrent guarded write for a transaction rule to protect against (see
``SqliteEngravaCore.ensure_schema``'s own docstring for the write-lock
classification this depends on). The seven methods that hold transaction
control SQL, trigger DDL or a commit/rollback/executescript reference are
named in ``tests/core_split/test_collaborator_architecture.py``'s allow-list;
the write transactions themselves are taken and ended by
:class:`~engrava.infrastructure.sqlite.contention.ContentionBudget`.
"""

from __future__ import annotations

import datetime
import logging
import re
from functools import partial
from importlib import resources
from typing import TYPE_CHECKING

import aiosqlite

from engrava.domain.exceptions import CoreMigrationError, SchemaVersionError
from engrava.domain.models._temporal import canonical_timestamp_or_none
from engrava.infrastructure.sqlite.aiosqlite_connect import connect
from engrava.infrastructure.sqlite.contention import SCHEMA_SETUP_STEP, ContentionBudget
from engrava.infrastructure.sqlite.core._cleanup import _run_cleanup_step_quietly
from engrava.infrastructure.sqlite.core._logging import CORE_LOGGER_NAME
from engrava.infrastructure.sqlite.core.schema_constants import (
    _CANONICAL_FRACTION_GLOB,
    _CANONICAL_TIMESTAMP_COLUMNS,
    _CANONICAL_WHOLE_SECOND_GLOB,
    _CORE_SCHEMA_BOOTSTRAP_FLOOR,
    _CORE_TABLE_NAMES,
    _FK_RECREATE_TARGET_VERSION,
    _TIMESTAMP_NORMALISATION_BATCH_SIZE,
    _ZERO_FRACTION_GLOB,
    CORE_SCHEMA_HEAD_VERSION,
)
from engrava.infrastructure.sqlite.extension_migrations import _split_sql_statements

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore

logger = logging.getLogger(CORE_LOGGER_NAME)

#: Names the fresh-bootstrap transaction in the typed error raised when the
#: contention budget runs out.
_BOOTSTRAP_STEP = "core schema bootstrap"


def _step_name(target_version: int) -> str:
    """Return the name of the core migration step that reaches ``target_version``."""
    return f"core migration to schema version {target_version}"


def _not_canonical_condition(column: str) -> str:
    """Return the SQL condition selecting a value in ``column`` without the canonical shape.

    Takes three ``?`` parameters, in order: the whole-second, fraction and
    zero-fraction ``GLOB`` patterns from :mod:`schema_constants`.
    """
    return (
        f"{column} IS NOT NULL AND NOT ({column} GLOB ? "
        f"OR ({column} GLOB ? AND {column} NOT GLOB ?))"
    )


#: SQL comments, which a stored table declaration keeps inside its text.
_SQL_COMMENT = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)

#: The start of a ``CHECK`` constraint in a table declaration.
_CHECK_OPEN = re.compile(r"\bCHECK\s*\(", re.IGNORECASE)

#: The triggers that count every change to ``embedding``, with the event each one
#: fires on. Core-22 creates them; ``schema_core.sql`` declares the same three.
_EMBEDDING_GENERATION_TRIGGERS = (
    ("embedding_generation_insert", "INSERT"),
    ("embedding_generation_update", "UPDATE"),
    ("embedding_generation_delete", "DELETE"),
)

#: The two ``_metadata`` counters the triggers and the sqlite-vec backend keep,
#: with the value each is seeded with: the change count starts at zero, and the
#: mirrored count at -1, which no count equals, so an index that exists is not
#: taken for a current one until it has been filled.
_EMBEDDING_GENERATION_SEEDS = (
    ("embedding_generation", "0"),
    ("vector_index_generation", "-1"),
)

#: The tables whose deletes raise the revision floor and whose inserts honour it,
#: each with the primary key column the insert trigger finds its row by. Core-22
#: creates two triggers on each, ``<table>_revision_floor_delete`` and
#: ``<table>_revision_floor_insert``; ``schema_core.sql`` declares the same six.
_REVISION_FLOOR_TABLES = (
    ("thought", "thought_id"),
    ("edge", "edge_id"),
    ("action", "action_id"),
)

#: The ``_metadata`` key that holds the revision floor, and the value it is seeded
#: with: -1 means that no delete has been recorded, so an insert at revision 0
#: or above is left as it is.
_REVISION_FLOOR_KEY = "revision_floor"
_REVISION_FLOOR_SEED = "-1"


def _check_constraints(declaration: str) -> list[str]:
    """Return the text inside the brackets of every ``CHECK`` in a table declaration.

    Comments are dropped first. The brackets are matched by counting, so a
    bracket inside a quoted literal in the constraint ends it early; that is
    the one case this does not read, and for the declarations engrava has ever
    shipped (which hold no ``CHECK`` at all) it cannot arise.

    Args:
        declaration: The ``CREATE TABLE`` text stored in ``sqlite_master``.

    Returns:
        One string per constraint, in order of appearance.

    """
    text = _SQL_COMMENT.sub(" ", declaration)
    constraints: list[str] = []
    for opening in _CHECK_OPEN.finditer(text):
        depth = 1
        end = opening.end()
        while end < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        constraints.append(text[opening.end() : end - 1])
    return constraints


class CoreSchemaMigrator:
    """Creates and upgrades the core schema for ``SqliteEngravaCore``.

    Holds only the facade reference (read live at the moment of use, never
    copied) exactly like every other collaborator. It owns its own DDL
    transactions end to end (the bootstrap script, each per-step migration,
    the FK recreate, the FTS rebuild): a schema step is not a guarded runtime
    write, so it never goes through the facade's write-lock or savepoint
    machinery (see the module docstring).
    """

    def __init__(self, core: SqliteEngravaCore) -> None:
        self._core = core
        # The version a step found when it ran under the write lock, set by
        # ``_apply_core_step`` and read by the loop once that step has committed.
        self._step_found_version: int | None = None
        # The ``(found, target)`` pair of every step this migrator ran and committed
        # in its last ``ensure_core`` call, in order. A step a peer applied is not
        # in it.
        self._committed_steps: list[tuple[int, int]] = []

    @property
    def upgraded_ranges(self) -> tuple[tuple[int, int], ...]:
        """The version ranges the last ``ensure_core`` call itself committed.

        Each pair is ``(from, to)``; steps that follow one another are one range,
        and a step a peer committed in between ends the range. Empty when the call
        applied nothing (the database was at head, a peer upgraded it first, or it
        was bootstrapped fresh).
        """
        ranges: list[tuple[int, int]] = []
        for found, target in self._committed_steps:
            if ranges and ranges[-1][1] == found:
                ranges[-1] = (ranges[-1][0], target)
            else:
                ranges.append((found, target))
        return tuple(ranges)

    async def ensure_core(self) -> None:
        """Create the core schema on a fresh database, or upgrade an existing one.

        The version-dispatch half of ``SqliteEngravaCore.ensure_schema``: read the
        stamped ``user_version``, bootstrap a
        sub-floor database from ``schema_core.sql`` (refusing a populated one
        or one whose existing tables predate this build's shape), refuse a
        database stamped newer than this build's head version, or otherwise
        run every pending step in :meth:`_run_pending_core_migrations`.
        ``ensure_schema`` itself runs this first, then re-enables foreign-key
        enforcement, probes for ``thought_fts`` and applies any pending
        extension migrations -- none of which touches the core schema this
        method is responsible for.

        The version read here is taken outside any transaction and is only a
        hint of which path to take. The bootstrap
        (:meth:`_bootstrap_fresh_database`) and every migration step
        (:meth:`_run_pending_core_migrations`) take the write lock first and
        decide from a version read after it, so two processes that open the
        same older database at once both succeed, and every step runs once.
        Waiting for a peer's lock is bounded by the open's contention budget.

        Raises:
            SchemaVersionError: When the database is a sub-floor schema with a
                populated core table this build cannot bootstrap, is a
                sub-floor schema whose zero-row core tables already exist
                under an older shape the bootstrap script would leave
                untouched, or is stamped newer than this build's head
                version.
            WriteContentionError: When a peer holds the lock past the open's
                contention budget; the open holds no transaction then.

        """
        self._committed_steps = []
        open_budget = self._core._open_budget
        if open_budget is not None:
            await self._ensure_core_under(open_budget)
            return
        # Driven outside an open: this call has a budget of its own, and puts the
        # connection's busy timeout back when it ends.
        budget = ContentionBudget()
        try:
            await self._ensure_core_under(budget)
        finally:
            await budget.restore()

    async def _ensure_core_under(self, budget: ContentionBudget) -> None:
        """Run :meth:`ensure_core` under *budget*; see there for the contract."""
        # A read outside any transaction. It only tells this open which path to
        # take: the bootstrap and every step re-read the version under the write
        # lock before they run anything, so a peer that got there first is
        # found there.
        current_version = await budget.run(
            SCHEMA_SETUP_STEP, self._read_user_version, db=self._core._db
        )

        if current_version < _CORE_SCHEMA_BOOTSTRAP_FLOOR:
            current_version = await self._bootstrap_fresh_database(budget)
        if current_version > CORE_SCHEMA_HEAD_VERSION:
            # The migration registry has no step targeting a version this high
            # -- the incremental loop would simply skip every entry and leave
            # ``user_version`` untouched, opening a file written by a newer
            # engrava as though it were current and understood.
            raise SchemaVersionError.newer_than_head(current_version, CORE_SCHEMA_HEAD_VERSION)
        await self._run_pending_core_migrations(current_version, budget)

    async def _bootstrap_fresh_database(self, budget: ContentionBudget) -> int:
        """Bootstrap a sub-floor database from ``schema_core.sql`` in one write transaction.

        The decision to bootstrap is made under the write lock, from a version
        read after the lock was taken (:meth:`_bootstrap_under_lock`), and the
        whole script runs in that one transaction. ``executescript`` cannot be
        used for this: it commits implicitly before it runs, so it cannot join
        a transaction the caller already holds. The script is therefore split
        into its statements, each executed in turn, with its own trailing
        ``PRAGMA user_version`` stamp last.

        **The bootstrap is atomic.** A failure anywhere in the script, or a
        cancellation, rolls everything back: the file is left empty at version
        0, where an interrupted ``executescript`` left the statements that ran
        before the failure behind, at version 0. A retry then starts clean.

        Args:
            budget: The open's contention budget.

        Returns:
            The version the database is at once the bootstrap is done: the
            head version when this call bootstrapped it, or the higher version
            a peer stamped first.

        Raises:
            SchemaVersionError: As :meth:`_bootstrap_under_lock`.
            WriteContentionError: When the budget is spent waiting for a peer.

        """
        schema_sql = (
            resources.files("engrava.infrastructure.sqlite")
            .joinpath("schema_core.sql")
            .read_text(encoding="utf-8")
        )
        return await budget.write_unit(
            self._core._db,
            _BOOTSTRAP_STEP,
            partial(self._bootstrap_under_lock, schema_sql),
        )

    async def _bootstrap_under_lock(self, schema_sql: str) -> int:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Decide and run the fresh bootstrap, inside the write transaction.

        Called with the write lock held. The version is read again here, after
        the lock was taken, and every check that decides whether the bootstrap
        is safe runs from that state: a peer that bootstrapped (and may already
        have written rows) since this open first read version 0 is found, and
        this open then continues incrementally from the version the peer
        stamped instead of refusing a populated file or bootstrapping again.

        A sub-floor database is only safe to bootstrap when it is truly empty.
        The bootstrap script is built entirely of ``CREATE ... IF NOT EXISTS``
        statements ending in an unconditional ``PRAGMA user_version`` stamp --
        run against a file that already carries a core table (written by
        something older than this migration ladder's public history), it would
        leave whatever that file actually contains silently mislabelled as a
        fresh, fully-migrated schema.

        Args:
            schema_sql: The ``schema_core.sql`` text.

        Returns:
            The version the database is at once this call is done.

        Raises:
            SchemaVersionError: When the database is a sub-floor schema with a
                populated core table, or whose existing zero-row core tables
                are in an older shape than the script would leave untouched.
                Nothing was written, so there is nothing to undo.

        """
        found = await self._read_user_version()
        if found >= _CORE_SCHEMA_BOOTSTRAP_FLOOR:
            return found
        if await self._has_any_core_table():
            raise SchemaVersionError.populated_sub_floor(found, _CORE_SCHEMA_BOOTSTRAP_FLOOR)
        if not await self._existing_core_tables_match_bootstrap_shape(schema_sql):
            # A core table already exists here (with zero rows, or
            # ``_has_any_core_table`` above would already have refused), but
            # not under this script's own shape -- it predates this build.
            raise SchemaVersionError.stale_shape_sub_floor(found, _CORE_SCHEMA_BOOTSTRAP_FLOOR)
        for statement in _split_sql_statements(schema_sql):
            await self._core._db.execute(statement)
        return await self._read_user_version()

    async def _read_user_version(self) -> int:
        """Return the stamped ``user_version`` (0 when none was ever set)."""
        cursor = await self._core._db.execute("PRAGMA user_version")
        row = await cursor.fetchone()
        return int(row[0]) if row else 0

    def _core_migration_steps(
        self,
    ) -> tuple[tuple[int, Callable[[], Awaitable[None]]], ...]:
        """Return the ordered core-schema migration registry.

        This is the **single source of truth** for the core upgrade order:
        each entry maps the ``user_version`` a step reaches to the coroutine
        that applies it. :meth:`_run_pending_core_migrations` walks it from the
        database's current version, so adding a migration is one new entry
        here plus its ``_migrate_core_*`` method, never an edit to every
        upgrade path.

        The registry is rebuilt per call from bound method references so a
        monkeypatched migration (used by the schema-drift regression test)
        resolves to the patched attribute.

        Returns:
            Entries ordered by ascending target version, contiguous from the
            first post-bootstrap step (``v2 -> v3`` rebuilds the FTS index) up
            to the head version (``v21 -> v22``).

        """
        return (
            (3, self._rebuild_fts_index),
            (4, self._migrate_core_v3_to_v4),
            (5, self.migrate_core_v4_to_v5),
            (6, self._migrate_core_v5_to_v6),
            (7, self._migrate_core_v6_to_v7),
            (8, self._migrate_core_v7_to_v8),
            (9, self._migrate_core_v8_to_v9),
            (10, self._migrate_core_v9_to_v10),
            (11, self._migrate_core_v10_to_v11),
            (12, self._migrate_core_v11_to_v12),
            (13, self._migrate_core_v12_to_v13),
            (14, self._migrate_core_v13_to_v14),
            (15, self._migrate_core_v14_to_v15),
            (16, self._migrate_core_v15_to_v16),
            (17, self._migrate_core_v16_to_v17),
            (18, self._migrate_core_v17_to_v18),
            (19, self._migrate_core_v18_to_v19),
            (20, self._migrate_core_v19_to_v20),
            (21, self._migrate_core_v20_to_v21),
            (22, self._migrate_core_v21_to_v22),
        )

    async def _run_pending_core_migrations(
        self, current_version: int, budget: ContentionBudget
    ) -> None:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Apply every pending core migration in registry order.

        Walks the ordered registry from :meth:`_core_migration_steps` and runs
        only the steps whose target version exceeds the version the database is
        at. Each step is idempotent and **verifies its own postcondition**,
        raising :class:`CoreMigrationError` (or the underlying SQLite error)
        before it returns if the migrated structure is absent.

        **Each step decides under the write lock.** ``current_version`` is a
        read taken outside any transaction, so another process may have
        migrated since. A step therefore takes the write lock with
        ``BEGIN IMMEDIATE`` first and re-reads ``user_version`` inside it
        (:meth:`_apply_core_step`): at or above the step's target, another
        process applied it and nothing runs; below it, the step runs and
        stamps its target, which is above the version it found. Two processes
        that upgrade one database at once therefore run every step body
        exactly once between them, and the loop carries on from the version
        it found rather than from the one it first read.

        **Atomicity.** A step runs its DDL/DML, the ``PRAGMA user_version``
        stamp and the ``COMMIT`` inside one transaction: SQLite's
        schema-modifying statements (``ALTER TABLE``, ``CREATE
        TABLE|INDEX|TRIGGER``, ``DROP``, the FTS5 rebuild) are fully
        transactional, so a step that fails partway rolls back to exactly the
        database state before it began, and the version is never stamped over
        a partial change. This covers a ``COMMIT`` that fails too, and a
        cancellation delivered mid-step: the transaction is rolled back, so
        no transaction is left open on the connection and a retried
        ``ensure_schema`` on it re-reads the durable version. A rollback that
        itself fails is logged and the original failure still propagates; the
        connection's state is then unknown and it should not be reused.

        **Contention.** ``BEGIN IMMEDIATE`` and ``COMMIT`` that meet
        ``SQLITE_BUSY`` after SQLite's own busy wait are issued again under
        the open's :class:`ContentionBudget`; a ``COMMIT`` is retried on the
        same transaction, never by running the step again. When the budget is
        spent the transaction is rolled back and ``WriteContentionError``
        names the step.

        The foreign-key recreate step (``_FK_RECREATE_TARGET_VERSION`` /
        :meth:`_migrate_core_v11_to_v12`) is the one step that cannot start
        inside a transaction, because it must toggle ``PRAGMA foreign_keys``,
        a documented no-op while a transaction is open. It is run by
        :meth:`_run_foreign_key_step`, which turns enforcement off outside any
        transaction and then runs it through the same decide-under-the-lock
        path, so it too runs once and is atomic as a whole.

        **Why the per-step transaction opens with ``BEGIN IMMEDIATE``.** Most
        steps' first statement is a postcondition-style presence check
        (:meth:`_table_exists`, :meth:`_column_exists` via
        :meth:`_add_column_if_absent`, :meth:`_index_exists`) before their
        first DDL/DML — a read, inside the transaction, ahead of the write.
        Under a deferred ``BEGIN`` that read takes a WAL snapshot the later
        write then has to upgrade; if another connection holds the write
        lock, SQLite refuses the upgrade with ``SQLITE_BUSY`` and never
        invokes the busy handler, so a contending migration would fail at
        once instead of waiting out ``PRAGMA busy_timeout`` like every other
        write unit in this module. ``BEGIN IMMEDIATE`` takes the write lock
        up front, through the busy handler, before any step gets to read.

        Args:
            current_version: The database's ``user_version`` as first read. It
                is at or above the bootstrap floor and not above head; the
                fresh-bootstrap path is handled by :meth:`ensure_core` before
                this method is called.
            budget: The open's contention budget.

        Raises:
            SchemaVersionError: When a re-read under the lock finds the
                database stamped newer than this build's head version.
            WriteContentionError: When the budget is spent waiting for a peer.

        """
        for target_version, migrate in self._core_migration_steps():
            if target_version <= current_version:
                continue
            self._step_found_version = None
            if target_version == _FK_RECREATE_TARGET_VERSION:
                found = await self._run_foreign_key_step(target_version, migrate, budget)
            else:
                found = await budget.write_unit(
                    self._core._db,
                    _step_name(target_version),
                    partial(self._apply_core_step, target_version, migrate),
                )
            # The step committed. Whether this call ran it was decided under the write
            # lock, from the version found there, not from the one read before it.
            if self._step_found_version is not None:
                self._committed_steps.append((self._step_found_version, target_version))
            current_version = max(current_version, found)

    async def _apply_core_step(
        self, target_version: int, migrate: Callable[[], Awaitable[None]]
    ) -> int:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Run one core step under the write lock, unless a peer already applied it.

        Called inside the transaction :meth:`_run_pending_core_migrations`
        opened with ``BEGIN IMMEDIATE``. The version is re-read here, after the
        lock was taken, because nothing read before it can be trusted: a peer
        may have applied this step, or every step after it, in between.

        Args:
            target_version: The ``user_version`` the step reaches.
            migrate: The step's body.

        Returns:
            The version the database is at once this call is done: the step's
            target when it ran, otherwise the higher version it found. A step
            never stamps below the version it found.

        Raises:
            SchemaVersionError: When the database is stamped newer than this
                build's head version.

        """
        found = await self._read_user_version()
        if found > CORE_SCHEMA_HEAD_VERSION:
            raise SchemaVersionError.newer_than_head(found, CORE_SCHEMA_HEAD_VERSION)
        if found >= target_version:
            return found
        await migrate()
        await self._core._db.execute(f"PRAGMA user_version = {target_version}")
        self._step_found_version = found
        return target_version

    async def _has_any_core_table(self) -> bool:
        """Return whether the database already carries user data in a core table.

        Used by :meth:`SqliteEngravaCore.ensure_schema` to tell a genuinely empty file (safe to
        bootstrap) apart from a **populated** sub-floor database (refused —
        see :class:`SchemaVersionError`). Checked as row presence, not mere
        table existence. This build's bootstrap runs in one write transaction
        with the version stamp last, so a failure leaves nothing behind; its
        script is not pure DDL either, since it seeds the two vector index
        counters in ``_metadata``. The row check still matters for a file an
        **older** build left behind: that build's bootstrap committed as it went,
        so one interrupted partway through kept empty table / index / trigger
        definitions without ever writing a row, and a retry has to be able to
        re-run the idempotent ``CREATE ... IF NOT EXISTS`` script against that
        data-free state rather than being told it looks like a real legacy
        database (see ``TestBootstrapAtomicity`` in
        ``test_referential_integrity.py``). A database that was actually used, by
        contrast, carries at least one row somewhere — that is what
        "populated" means here.

        The ``sqlite_master.name`` lookup is matched ``COLLATE NOCASE``:
        SQLite itself resolves table identifiers case-insensitively (a
        ``CREATE TABLE IF NOT EXISTS thought`` matches an existing ``THOUGHT``
        just as ``SELECT ... FROM thought`` reads from it), so a plain
        case-sensitive string comparison against the stored name could miss a
        core table written under a different case and report an empty file
        that is not one.

        Returns:
            ``True`` if any table in :data:`_CORE_TABLE_NAMES` exists **and**
            holds at least one row.

        """
        for table in _CORE_TABLE_NAMES:
            cursor = await self._core._db.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? COLLATE NOCASE",
                (table,),
            )
            if await cursor.fetchone() is None:
                continue
            # `table` is drawn only from the fixed _CORE_TABLE_NAMES tuple
            # above, never from caller input, so this interpolation cannot
            # carry anything the allow-list did not already name.
            row_cursor = await self._core._db.execute(f"SELECT 1 FROM {table} LIMIT 1")  # noqa: S608
            if await row_cursor.fetchone() is not None:
                return True
        return False

    async def _existing_core_tables_match_bootstrap_shape(self, schema_sql: str) -> bool:
        """Return whether every already-existing core table matches ``schema_sql``.

        Checked **before** ``schema_sql`` is run, not after: the script is
        idempotent (``CREATE ... IF NOT EXISTS``, ``INSERT OR IGNORE``), so it
        can only skip an existing table under an older shape, never fix it,
        while still stamping ``user_version`` current at its own trailing
        statement regardless.
        Checking first means a mismatch is refused with nothing yet written:
        no stamp has landed, so there is nothing to undo and no window
        between a stamp and an undo for a crash to split apart.

        A table that does not exist yet is not a mismatch — it is exactly
        what the script is about to create, whether this is a genuinely
        fresh file or a retry of *this build's own* bootstrap interrupted
        partway through. ``CREATE TABLE`` is atomic, so any table an earlier,
        interrupted run of this exact script already finished already carries
        the full head shape and matches; tables it had not reached yet are
        simply absent here and the now-completing script creates them fresh.

        A genuinely fresh file — no core table exists at all — skips the
        comparison entirely rather than opening a disposable reference
        connection it would never need: that keeps the common case (every
        brand-new database) free of that extra connection.

        When at least one core table does already exist, this bootstraps a
        disposable, provably-fresh reference database from ``schema_sql``
        itself — rather than naming one column the current head happens to
        add last, which would stop being a witness the moment a *future*
        migration adds another — and compares each such table's column set
        against it. The comparison is self-updating: whatever the script
        declares next release, the reference picks it up automatically, with
        no separate constant for a future column to fall out of sync with.

        **What this does not check.** The comparison is column *names* only —
        it says nothing about types, defaults, constraints, collations,
        column order, or generated/hidden columns (some of which
        ``PRAGMA table_info`` does not even surface). A hand-built table
        carrying the right column names under a different type or a hostile
        constraint would pass. No build this project has ever shipped
        produces such a table, which is why this is a documented limit of
        the check rather than something it is fixed to catch — it
        establishes equal column names across the core tables, nothing more.

        **What this does not serialize.** This is a single connection's own
        pre-check, not a cross-process lock. Two different engrava builds
        bootstrapping the same fresh file at the same time can still
        interleave: each can pass this check while no core table yet exists,
        then each runs its own ``schema_core.sql`` and stamps its own head
        version, and whichever runs last wins. Detecting or preventing that
        race is outside what this method — or any check confined to a single
        connection — can do.

        Args:
            schema_sql: The ``schema_core.sql`` text about to be run, if this
                check passes.

        Returns:
            ``True`` if every core table already present on ``self._db`` has
            exactly the column set a fresh bootstrap of ``schema_sql`` gives
            it. Vacuously ``True`` when no core table exists yet.

        """
        existing_tables = [table for table in _CORE_TABLE_NAMES if await self._table_exists(table)]
        if not existing_tables:
            return True
        # Not `async with`: the connection returned here is already awaited
        # (connected), and `Connection.__aenter__` awaits it again, which tries
        # to start its worker thread a second time and raises.
        reference = await connect(":memory:")
        try:
            await reference.executescript(schema_sql)
            for table in existing_tables:
                actual = await self._table_column_names(self._core._db, table)
                expected = await self._table_column_names(reference, table)
                if actual != expected:
                    return False
        finally:
            await reference.close()
        return True

    @staticmethod
    async def _table_column_names(conn: aiosqlite.Connection, table: str) -> frozenset[str]:
        """Return the set of column names ``table`` carries on ``conn``.

        Reads each ``PRAGMA table_info`` row **by position**
        (``cid, name, type, notnull, dflt_value, pk`` — ``name`` is index 1),
        never by key. ``conn`` here is not always a connection this class
        configured itself: the disposable reference database this is also
        called against is plain ``aiosqlite.connect(...)`` with no
        ``row_factory`` set, and a caller could hand this a connection with
        any row factory at all. Indexing by key only works when the row
        factory happens to be ``aiosqlite.Row`` (or another mapping); reading
        by position works whether the row comes back as that or as a plain
        tuple, so this makes no assumption about the connection it is given.

        Args:
            conn: Open connection to inspect.
            table: The table name. Always drawn from the fixed
                :data:`_CORE_TABLE_NAMES` tuple, never caller input, so the
                f-string interpolation below cannot carry anything the
                allow-list did not already name.

        Returns:
            The table's column names, order-independent. Empty if the table
            does not exist on ``conn``.

        """
        cursor = await conn.execute(f"PRAGMA table_info({table})")
        rows = await cursor.fetchall()
        return frozenset(row[1] for row in rows)

    async def _rebuild_fts_index(self) -> None:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Rebuild the FTS5 index with the hyphen-aware tokenizer.

        This upgrade path is used for existing core schema version 2
        databases whose original FTS5 configuration treated ``-`` as an
        operator, breaking prefix searches for identifier-like terms.
        """
        await self._core._db.execute("DROP TRIGGER IF EXISTS thought_fts_insert")
        await self._core._db.execute("DROP TRIGGER IF EXISTS thought_fts_delete")
        await self._core._db.execute("DROP TRIGGER IF EXISTS thought_fts_update")
        await self._core._db.execute("DROP TABLE IF EXISTS thought_fts")
        await self._core._db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS thought_fts USING fts5("
            "  essence, content,"
            "  tokenize = \"unicode61 tokenchars '-_'\","
            "  content='thought', content_rowid='rowid'"
            ")"
        )
        # Postcondition, checked before the statements that need the table: it
        # exists, and it carries the new tokenizer rather than an old declaration
        # that ``IF NOT EXISTS`` left in place.
        await self._require_table(3, "thought_fts")
        await self._require_fts_tokenizer(3)
        await self._core._db.execute(
            "CREATE TRIGGER IF NOT EXISTS thought_fts_insert "
            "AFTER INSERT ON thought BEGIN "
            "  INSERT INTO thought_fts(rowid, essence, content) "
            "  VALUES (new.rowid, new.essence, new.content); "
            "END"
        )
        await self._core._db.execute(
            "CREATE TRIGGER IF NOT EXISTS thought_fts_delete "
            "AFTER DELETE ON thought BEGIN "
            "  INSERT INTO thought_fts(thought_fts, rowid, essence, content) "
            "  VALUES ('delete', old.rowid, old.essence, old.content); "
            "END"
        )
        await self._core._db.execute(
            "CREATE TRIGGER IF NOT EXISTS thought_fts_update "
            "AFTER UPDATE OF essence, content ON thought BEGIN "
            "  INSERT INTO thought_fts(thought_fts, rowid, essence, content) "
            "  VALUES ('delete', old.rowid, old.essence, old.content); "
            "  INSERT INTO thought_fts(rowid, essence, content) "
            "  VALUES (new.rowid, new.essence, new.content); "
            "END"
        )
        await self._core._db.execute(
            "INSERT OR IGNORE INTO thought_fts(rowid, essence, content) "
            "SELECT rowid, essence, content FROM thought"
        )
        # Postcondition: the rebuilt FTS table's three sync triggers must all exist
        # before the loop bumps the version, so a v3 database always carries a
        # fully wired, queryable index (not a table without triggers).
        for trigger in (
            "thought_fts_insert",
            "thought_fts_delete",
            "thought_fts_update",
        ):
            await self._require_trigger(3, trigger)
        # Data postcondition: the rebuilt index holds every thought. An external
        # content table reports the content table's rows for ``COUNT(*)``, so the
        # index's own per-document size table is what counts what was indexed.
        indexed = await self._count("SELECT COUNT(*) FROM thought_fts_docsize")
        thoughts = await self._count("SELECT COUNT(*) FROM thought")
        self._require_data(
            3,
            "thought_fts",
            holds=indexed == thoughts,
            message=f"index holds {indexed} of {thoughts} thoughts after the rebuild",
        )

    async def _migrate_core_v3_to_v4(self) -> None:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Add access tracking and datetime timestamp columns (core-4).

        Idempotent — safe to run on a database that already has the columns.
        Backfills ``created_at`` and ``updated_at`` with the current UTC
        time for existing rows that lack timestamps.
        """
        new_columns = (
            ("access_count", "INTEGER NOT NULL DEFAULT 0"),
            ("last_accessed_at", "TEXT"),
            ("created_at", "TEXT"),
            ("updated_at", "TEXT"),
        )
        for column, column_type in new_columns:
            await self._add_column_if_absent("thought", column, column_type)
        # Postcondition, checked before the backfill reads the columns: all four
        # must exist. ``access_count`` / ``last_accessed_at`` are not read by the
        # backfill below, so a silently-swallowed ``ALTER`` would otherwise be
        # recorded as migrated.
        for column in ("access_count", "last_accessed_at", "created_at", "updated_at"):
            await self._require_column(4, "thought", column)

        now = datetime.datetime.now(datetime.UTC).isoformat()
        await self._core._db.execute(
            "UPDATE thought SET created_at = ?, updated_at = ? WHERE created_at IS NULL",
            (now, now),
        )
        await self._core._db.execute(
            "UPDATE thought SET updated_at = ? WHERE updated_at IS NULL",
            (now,),
        )
        # Data postcondition: the backfill left no row without a timestamp.
        for column in ("created_at", "updated_at"):
            missing = await self._count(
                f"SELECT COUNT(*) FROM thought WHERE {column} IS NULL"  # noqa: S608 - fixed names
            )
            self._require_data(
                4,
                f"thought.{column}",
                holds=missing == 0,
                message=f"is still NULL on {missing} rows after the backfill",
            )

    async def migrate_core_v4_to_v5(self) -> None:
        """Add the ``_metadata`` key/value table (core-5).

        Idempotent — uses ``CREATE TABLE IF NOT EXISTS``.
        """
        await self._core._db.execute(
            "CREATE TABLE IF NOT EXISTS _metadata (key TEXT PRIMARY KEY, value TEXT)"
        )
        await self._require_table(5, "_metadata")

    async def _migrate_core_v5_to_v6(self) -> None:
        """Add the ``journal_entry`` table and indexes (core-6).

        Idempotent — uses ``CREATE TABLE IF NOT EXISTS`` and
        ``CREATE INDEX IF NOT EXISTS``.
        """
        await self._core._db.execute(
            "CREATE TABLE IF NOT EXISTS journal_entry ("
            "  entry_id         TEXT PRIMARY KEY,"
            "  sequence_number  INTEGER NOT NULL UNIQUE,"
            "  mutation_type    TEXT NOT NULL,"
            "  target_id        TEXT,"
            "  delta            TEXT NOT NULL,"
            "  parent_hash      TEXT,"
            "  entry_hash       TEXT NOT NULL,"
            "  created_at       TEXT NOT NULL"
            ")"
        )
        await self._require_table(6, "journal_entry")
        await self._core._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_journal_target "
            "ON journal_entry(target_id, sequence_number)"
        )
        await self._core._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_journal_type ON journal_entry(mutation_type)"
        )
        await self._core._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_journal_seq ON journal_entry(sequence_number)"
        )
        for index_name in ("idx_journal_target", "idx_journal_type", "idx_journal_seq"):
            await self._require_index(6, index_name)

    async def _migrate_core_v6_to_v7(self) -> None:
        """Add ``expires_at`` column and partial index (core-7).

        Idempotent — the ``ADD COLUMN`` is guarded so a database already
        carrying the column is left unchanged, and any non-duplicate DDL error
        propagates rather than being swallowed.
        """
        await self._add_column_if_absent("thought", "expires_at", "TEXT")
        await self._require_column(7, "thought", "expires_at")
        await self._core._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_thought_expires "
            "ON thought(expires_at) WHERE expires_at IS NOT NULL"
        )
        await self._require_index(7, "idx_thought_expires")

    async def _migrate_core_v7_to_v8(self) -> None:
        """Add composite edge index for candidate expansion queries (core-8).

        Supports ``_expand_via_consolidated_from`` which queries::

            SELECT ... FROM edge
            WHERE edge_type = 'CONSOLIDATED_FROM'
            AND from_thought_id IN (...)

        Without this index SQLite performs a full table scan on the edge
        table, which breaks the p95 < 50 ms latency requirement at scale.
        The same index also accelerates the existing ``_load_graph_signal``
        COUNT query backing the giant-cluster guard.

        Idempotent — uses ``CREATE INDEX IF NOT EXISTS``. The ``edge`` table may
        be absent in a partial bootstrap (it is created lazily / by the fresh
        DDL), so the create is guarded by ``_table_exists`` exactly as the later
        edge-touching migrations guard theirs — a thought-only database has no
        edge index to build, and the fresh DDL already carries it. Any *other*
        DDL failure propagates rather than being swallowed, so an isolated
        index-creation error cannot be recorded as a completed migration.
        A postcondition assertion confirms the index is present (when the
        ``edge`` table exists) before the loop bumps the version.
        """
        if await self._table_exists("edge"):
            await self._core._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_edge_type_from ON edge(edge_type, from_thought_id)"
            )
            # Postcondition: the index must exist before the loop bumps the
            # version, so a v8 database that carries the ``edge`` table is never
            # marked current without the candidate-expansion index.
            await self._require_index(8, "idx_edge_type_from")

    async def _migrate_core_v8_to_v9(self) -> None:
        """Add extension_schema_versions table (core-9).

        Tracks which SQL migration files have been applied for each
        installed extension.  The table is created with
        ``CREATE TABLE IF NOT EXISTS``, so this migration is fully
        idempotent.
        """
        await self._core._db.execute(
            """
            CREATE TABLE IF NOT EXISTS extension_schema_versions (
                extension_name    TEXT PRIMARY KEY,
                version           INTEGER NOT NULL DEFAULT 0,
                applied_at        REAL NOT NULL,
                migration_file    TEXT,
                extension_version TEXT
            )
            """
        )
        await self._require_table(9, "extension_schema_versions")

    async def _migrate_core_v9_to_v10(self) -> None:
        """Add ``content_hash`` column + index to ``thought`` table (core-10).

        Adds a nullable ``content_hash TEXT`` column and the
        ``idx_thought_content_hash`` index used by opt-in ingest
        deduplication (``create_thought(..., deduplicate=True)``).

        Idempotent: ``ALTER TABLE ADD COLUMN`` is wrapped in
        duplicate-column tolerance and ``CREATE INDEX`` uses
        ``IF NOT EXISTS``, so re-running the migration after a partial
        crash converges on the fully-applied state.

        Existing rows are left with ``content_hash = NULL`` until the
        bundled backfill utility populates them; new ``create_thought``
        calls compute the hash at insert time regardless of the
        ``deduplicate`` flag.
        """
        await self._add_column_if_absent("thought", "content_hash", "TEXT")
        await self._require_column(10, "thought", "content_hash")
        await self._core._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_thought_content_hash ON thought(content_hash)"
        )
        await self._require_index(10, "idx_thought_content_hash")

    async def _migrate_core_v10_to_v11(self) -> None:
        """Add ``metadata_json`` column to ``thought`` table (core-11).

        Adds a NOT NULL ``metadata_json TEXT`` column with default
        ``'{}'`` to support structured metadata (role, lang,
        content_type, session_id, ...).  Existing rows get the
        empty-dict default — no data migration required.

        Idempotent: the guarded ``ADD COLUMN`` tolerates only a duplicate
        column (matches ``_migrate_core_v9_to_v10`` precedent), so re-running
        the migration after a partial crash converges on the fully-applied
        state.
        """
        await self._add_column_if_absent("thought", "metadata_json", "TEXT NOT NULL DEFAULT '{}'")
        await self._require_column(11, "thought", "metadata_json")

    async def _run_foreign_key_step(
        self,
        target_version: int,
        migrate: Callable[[], Awaitable[None]],
        budget: ContentionBudget,
    ) -> int:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Run the foreign-key recreate step in one write transaction, with enforcement off.

        :meth:`_run_pending_core_migrations` runs every other step inside a
        ``BEGIN IMMEDIATE`` transaction and excludes this one
        (``_FK_RECREATE_TARGET_VERSION``): ``PRAGMA foreign_keys`` is silently
        ignored inside an open transaction, so enforcement has to be turned
        off *before* the transaction begins and back on *after* it ends.

        The order is: commit anything a caller left open, turn enforcement
        off, take the write lock, run the step through
        :meth:`_apply_core_step` (which re-reads ``user_version`` under the
        lock, and :meth:`_migrate_core_v11_to_v12` re-checks which child
        tables still lack their foreign key under that same lock), commit, and
        restore enforcement. The decision therefore never rests on a read taken
        before a peer migrated, and the step stamps v12 only if it found the
        database below it.

        **The whole step is one transaction.** The table swaps, the trailing
        edge-index repair, the postcondition checks and the version stamp
        commit together or not at all: a failure anywhere in the step rolls the
        swaps back too and leaves the database at the version it was found at,
        so a retry starts clean. Nothing in the window between taking the lock
        and the commit commits on its own.

        **Enforcement is restored on every path.** The pragma is restored by
        the ``except`` branch (failure or cancellation) and by the ``else``
        branch (success) alike -- a plain ``finally`` cannot draw the
        distinction, and the two need different treatment of a cleanup failure.
        On the ``except`` path, a failure rolling back or restoring the pragma
        must not replace the exception (or cancellation) already propagating:
        an ordinary failure in either step is logged underneath instead, via
        ``_run_cleanup_step_quietly``, and both steps are attempted even if the
        first one fails; a cancellation delivered to the cleanup itself
        outranks the original exception, chained from it, and so does a
        ``KeyboardInterrupt``, ``SystemExit`` or other ``BaseException`` a step
        raises. On the ``else`` path
        there is no original exception to protect, so a cleanup failure is the
        error and propagates; see :meth:`_restore_after_successful_recreate`
        for exactly which of the two exceptions is raised in each case.

        This is a strong best effort, not an absolute postcondition: if the
        cleanup ``rollback()`` itself fails while leaving a transaction active,
        the following pragma is ignored. A cancellation that arrives during the
        restore does not cut it short: the cleanup helper waits through every
        further cancellation until the restore has finished, and the
        cancellation then propagates, so a restore that never finishes holds
        the caller with it. A caller that swallows a
        migration failure and keeps using the connection cannot assume
        enforcement is back on -- re-asserting ``PRAGMA foreign_keys=ON`` is
        not sufficient either, since it is ignored while a transaction is still
        open. The only reliable boundary after an uncertain cleanup is to
        discard (close) the connection.

        Args:
            target_version: The ``user_version`` the step reaches.
            migrate: The step's body, :meth:`_migrate_core_v11_to_v12`.
            budget: The open's contention budget.

        Returns:
            The version the database is at once the step is done; see
            :meth:`_apply_core_step`.

        """
        # Close any transaction left open by the caller so that
        # PRAGMA foreign_keys=OFF takes effect (it is ignored inside a txn).
        await self._core._db.commit()
        try:
            # Inside the try: a failure (or cancellation) delivered on this await
            # may still leave the pragma applied on the connection, so the
            # ``except``/``else`` below must already cover it.
            await self._core._db.execute("PRAGMA foreign_keys=OFF")
            found = await budget.write_unit(
                self._core._db,
                _step_name(target_version),
                partial(self._apply_core_step, target_version, migrate),
            )
        except BaseException as exc:
            # The step above (or its own unwind) raised, or was cancelled --
            # that is what the caller needs to see. Rolling back and restoring
            # the pragma are real cleanup, but a failure in either one must not
            # replace it -- logged underneath instead, via
            # ``_run_cleanup_step_quietly``, exactly as ``_close_quietly``'s
            # docstring states for a connection close. Both steps are attempted
            # even if the first one fails, since leaving the pragma unrestored
            # would silently disable FK enforcement for the whole session.
            # ``PRAGMA foreign_keys`` is ignored inside a transaction, so the
            # rollback runs first. A cancellation delivered to *this* cleanup,
            # though, is a fresh control-flow signal, not an ordinary failure:
            # it wins over whatever was propagating before it -- the same
            # precedence ``_close_quietly`` gives a cancellation over the error
            # it is cleaning up after -- but ``from exc`` still records what
            # that error was, rather than discarding it, since it is exactly the
            # information a caller who catches the cancellation would want to see.
            rollback_cancelled = await _run_cleanup_step_quietly(
                self._core._db.rollback,
                "rolling back the migration transaction",
            )
            pragma_cancelled = await _run_cleanup_step_quietly(
                lambda: self._core._db.execute("PRAGMA foreign_keys=ON"),
                "restoring PRAGMA foreign_keys",
            )
            if pragma_cancelled is not None:
                raise pragma_cancelled from exc
            if rollback_cancelled is not None:
                raise rollback_cancelled from exc
            raise
        else:
            # Clean path: the rollback is usually a no-op (nothing is left
            # open to undo), but it is still a real await against a real
            # connection and can itself fail -- e.g. against a connection
            # that has already gone away. There is no original exception to
            # protect here, so unlike the ``except`` branch above, a failure
            # in either cleanup step must reach the caller rather than being
            # logged and swallowed -- see
            # :meth:`_restore_after_successful_recreate` for the shape.
            await self._restore_after_successful_recreate()
        return found

    async def _recreate_child_tables_with_fk_atomically(
        self,
        *,
        edge_needs: bool,
        embedding_needs: bool,
        action_needs: bool,
    ) -> None:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Recreate the child tables that still lack their FK, atomically.

        Runs inside the write transaction :meth:`_run_foreign_key_step` opened
        and with foreign-key enforcement already off, and commits nothing
        itself: the purge, the three swaps and everything
        :meth:`_migrate_core_v11_to_v12` does after them commit together with
        the version stamp, or are all rolled back together.

        All three recreations run inside ONE explicit SAVEPOINT, nested in that
        transaction, so a failure in the swap is undone statement by statement
        (``ROLLBACK TO``) before the error reaches the transaction's own
        rollback: a ``DROP`` that ran before the failure is undone, and no
        ``*_new`` table is left for a retry to inherit. The savepoint's
        ``RELEASE`` commits nothing, because it is not the outermost
        transaction.

        Args:
            edge_needs: Whether ``edge`` must be recreated with its FK.
            embedding_needs: Whether ``embedding`` must be recreated with its FK.
            action_needs: Whether ``action`` must be recreated with its FK.

        """
        await self._core._db.execute("SAVEPOINT recreate_fk")
        try:
            await self._purge_orphan_children()
            await self._require_no_orphan_children()
            if edge_needs:
                await self._recreate_edge_with_fk()
            if embedding_needs:
                await self._recreate_embedding_with_fk()
            if action_needs:
                await self._recreate_action_with_fk()
        # ``except BaseException`` (not ``Exception``) so a cancellation
        # during recreate also rolls the swap back before it propagates.
        except BaseException:
            # Undo every statement back to the savepoint, then release it. If one
            # of these control statements itself fails, it propagates and the
            # enclosing transaction's rollback discards everything -- the safe
            # outcome.
            await self._core._db.execute("ROLLBACK TO recreate_fk")
            await self._core._db.execute("RELEASE recreate_fk")
            raise
        await self._core._db.execute("RELEASE recreate_fk")

    async def _restore_after_successful_recreate(self) -> None:
        """Roll back the (normally no-op) transaction and restore the pragma.

        The cleanup half of the ``else`` (success) branch of
        :meth:`_run_foreign_key_step`, kept separate to hold that method's
        branch count down. Issued UNCONDITIONALLY: the caller
        does not gate this on ``in_transaction``, since that flag is read
        straight off the connection and can be stale relative to a statement
        still queued in aiosqlite's worker, which could skip a rollback that
        is in fact still needed.

        Unlike that method's ``except`` branch, there is no original
        exception to protect here, so a failure in either step below is not
        merely logged -- it IS an error and must reach the caller, exactly
        as ``_close_quietly``'s docstring states for a close on the success
        path. But losing the pragma restore because the rollback ahead of it
        raised would silently leave FK enforcement off for the rest of the
        connection's life, so the pragma restore is wrapped in a plain
        ``finally`` under the rollback, rather than relying only on
        ``_run_cleanup_step_quietly``'s own
        return-a-``CancelledError``-instead-of-raising convention. That helper
        logs a ``CancelledError`` the step raised itself (here reported through
        ``log_failure``, so it is captured like any other failure of the step)
        and returns only the caller's own cancellation, but it lets a
        ``SystemExit``, a ``KeyboardInterrupt`` or a custom ``BaseException``
        raised by the rollback propagate. The ``except BaseException`` below
        exists to catch exactly those (as well as anything else that could in
        principle escape the helper) so the ``finally`` beneath it still runs
        either way.

        Both steps are attempted whatever either one raises: the ``finally``
        above does not depend on ``_run_cleanup_step_quietly``'s own
        convention. What
        happens to the two exceptions differs by case, and not every case
        gets the same treatment:

        * Neither step fails: nothing is raised.
        * Exactly one step fails: that exception is re-raised bare, with no
          ``from`` -- genuinely unchanged, including its own
          ``__cause__``/``__context__``, whatever they already were.
        * Both fail: the pragma restore's exception is the one actually
          raised (its loss is the silent, lasting one -- FK enforcement left
          off) -- via ``raise ... from`` the rollback's, so the rollback's is
          not discarded, but it is then visible only as that exception's
          ``__cause__`` in the traceback, not as the exception a caller's
          ``except SomeType:`` would itself catch.

        A cancellation is not special-cased against an ordinary exception in
        the "both fail" case above: whichever of the two steps failed
        *last* (the pragma restore, always, since it runs second) is the one
        raised, cancellation or not. That differs from the ``except``
        branch's own cleanup, where an ordinary cleanup-step failure is
        always only logged and never propagates at all, and what can still
        outrank the original body exception's plain ``raise`` is a cancellation
        of the cleanup itself, or a ``KeyboardInterrupt``, ``SystemExit`` or
        other ``BaseException`` a cleanup step raises, which propagates. There is no original body
        exception here for a cancellation to need to outrank, and an
        ordinary cleanup failure is not merely logged here -- it is the
        error, so it propagates rather than being swallowed.
        """
        rollback_error: BaseException | None = None
        pragma_error: BaseException | None = None

        def _capture_rollback_exc(exc: BaseException) -> None:
            nonlocal rollback_error
            rollback_error = exc

        def _capture_pragma_exc(exc: BaseException) -> None:
            nonlocal pragma_error
            pragma_error = exc

        try:
            rollback_cancelled = await _run_cleanup_step_quietly(
                self._core._db.rollback,
                "rolling back the (normally no-op) migration transaction",
                log_failure=_capture_rollback_exc,
            )
            if rollback_cancelled is not None:
                rollback_error = rollback_cancelled
        except BaseException as exc:  # noqa: BLE001 -- see docstring above
            rollback_error = exc
        finally:
            # Attempted no matter what happened above -- an ordinary
            # exception captured into ``rollback_error``, a cancellation
            # returned as one, or a raw ``BaseException`` caught just above.
            try:
                pragma_cancelled = await _run_cleanup_step_quietly(
                    lambda: self._core._db.execute("PRAGMA foreign_keys=ON"),
                    "restoring PRAGMA foreign_keys",
                    log_failure=_capture_pragma_exc,
                )
                if pragma_cancelled is not None:
                    pragma_error = pragma_cancelled
            except BaseException as exc:  # noqa: BLE001 -- see docstring above
                pragma_error = exc

        # Both steps have now been attempted, whatever either one raised.
        # Exactly which of the two propagates, and how, differs by case --
        # see the docstring above for the three cases this covers and the
        # two it does not.
        if pragma_error is not None:
            if rollback_error is not None:
                raise pragma_error from rollback_error
            raise pragma_error
        if rollback_error is not None:
            raise rollback_error

    async def _migrate_core_v11_to_v12(self) -> None:
        """Add referential integrity (FK + ON DELETE CASCADE) to child tables.

        SQLite does not support ``ALTER TABLE ADD CONSTRAINT`` so the
        FK clauses on ``edge``, ``embedding`` and ``action`` are
        introduced via the recreate-table pattern: build a new table
        with the FK declaration, copy rows over, drop the old table,
        rename the new one, and rebuild any indexes that the schema
        declared on it.

        ``PRAGMA foreign_keys=OFF`` is a documented no-op while a
        transaction is open, so :meth:`_run_foreign_key_step` turns
        enforcement off *before* it takes the write lock, runs this method
        inside that one transaction (the presence checks below are therefore
        made under the lock, from the state a peer may just have left), commits
        it together with the version stamp, and only then re-enables
        enforcement. With enforcement left on, the recreated tables would fail
        their first ``INSERT ... SELECT *`` if any unpurged orphan remained.

        Pre-existing orphan rows in any of the three child tables are
        purged before the constraint is enabled. Orphans are already
        invalid against the documented invariant (``ON DELETE CASCADE``
        on the parent) and the documented contract on
        ``delete_thought`` — keeping them would block enabling the FK.
        The purge is unconditional on the FK column (no
        ``owner_type='THOUGHT'`` gate on the embedding side) because
        the FK does not look at ``owner_type``; a stray lowercase or
        non-THOUGHT owner that does not resolve to a thought would
        otherwise survive the purge and break the recreate.

        Idempotent: the helper detects whether each table already
        carries the FK declaration via ``PRAGMA foreign_key_list`` and
        skips the recreation when the constraint is already present.
        Re-running ``ensure_schema`` on a freshly migrated database is
        therefore a no-op for this step. A partial earlier run that
        upgraded some tables and not others resumes per-table on the
        next call.
        """
        edge_exists = await self._table_exists("edge")
        embedding_exists = await self._table_exists("embedding")
        action_exists = await self._table_exists("action")
        edge_done = (
            edge_exists
            and await self._fk_present("edge", "from_thought_id")
            and await self._fk_present("edge", "to_thought_id")
        )
        embedding_done = embedding_exists and await self._fk_present("embedding", "owner_id")
        action_done = action_exists and await self._fk_present("action", "source_thought_id")
        # Tables absent from a partial bootstrap (only `thought` present) are
        # treated as "nothing to migrate" — fresh installs receive the FK
        # directly from ``schema_core.sql``.
        migration_needed = not (
            (edge_done or not edge_exists)
            and (embedding_done or not embedding_exists)
            and (action_done or not action_exists)
        )

        if migration_needed:
            await self._recreate_child_tables_with_fk_atomically(
                edge_needs=edge_exists and not edge_done,
                embedding_needs=embedding_exists and not embedding_done,
                action_needs=action_exists and not action_done,
            )

        # The edge recreation drops its indexes. Ensure the required v8 index
        # also when the FK was already present, so a partial legacy schema is
        # repaired rather than failing the same postcondition on every retry.
        if edge_exists:
            await self._core._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_edge_type_from ON edge(edge_type, from_thought_id)"
            )

        # Postcondition: every child table that EXISTED AT ENTRY must still
        # exist and now carry its FK, and the edge recreate re-created
        # ``idx_edge_type_from`` (dropped with the old table). Keying off the
        # entry-time ``*_exists`` flags — not a fresh existence probe — means a
        # table present at entry but vanished mid-migration fails ``_require_table``
        # here rather than being silently skipped and stamped v12 without
        # referential integrity. A table absent at entry (partial bootstrap with
        # only ``thought``) has nothing to migrate and is not required.
        for existed_at_entry, table, column in (
            (edge_exists, "edge", "from_thought_id"),
            (edge_exists, "edge", "to_thought_id"),
            (embedding_exists, "embedding", "owner_id"),
            (action_exists, "action", "source_thought_id"),
        ):
            if not existed_at_entry:
                continue
            await self._require_table(12, table)
            await self._require_fk(12, table, column)
        if edge_exists:
            await self._require_index(12, "idx_edge_type_from")

        # Retry model: the per-step registry resumes a failed upgrade at the
        # failed step. The table swaps are atomic within the
        # SAVEPOINT above and rolled back to it on failure, so a mid-recreate
        # drop never persists; a legacy state that already carries the exact FK
        # is skipped and the required edge index is recreated independently, so
        # a resumed upgrade is convergent.

    async def _migrate_core_v12_to_v13(self) -> None:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Add nullable valid-time columns + indexes to thought and edge (core-13).

        Introduces a second time axis ("valid time") alongside the
        existing transaction time. ``created_at`` records *when a fact was
        stored*; ``valid_from`` / ``valid_until`` record *when a fact is
        true in the world*. Both new columns are nullable ISO-8601 TEXT.

        Backfill is intentionally asymmetric:

        * ``thought.valid_from`` is seeded from ``created_at`` for rows
          that have a transaction timestamp, giving existing thoughts a
          sensible default lower bound. ``valid_until`` is left ``NULL``
          (open upper bound). Rows whose ``created_at`` is ``NULL``
          (pre-timestamp legacy rows) keep ``valid_from = NULL`` — no
          date is fabricated.
        * ``edge`` rows are **not** backfilled. The edge table has no
          ``created_at`` column; its only temporal field is
          ``created_cycle``, which is an internal cognitive-cycle counter,
          not a calendar timestamp. Synthesising a valid-time date from a
          cycle number would invent information, so edges keep both
          valid-time fields ``NULL`` (an open lower bound).

        Idempotent: each ``ALTER TABLE ... ADD COLUMN`` is guarded so a re-run
        after the column already exists is a no-op and any non-duplicate DDL
        error propagates, and every index uses ``CREATE INDEX IF NOT EXISTS``.
        Re-running the migration leaves the schema unchanged.
        """
        # Only touch tables that exist. A partial bootstrap may carry just
        # ``thought`` (the ``edge`` table is created lazily); operating on an
        # absent ``edge`` would raise ``no such table``. ``thought`` is always
        # present at this point. This mirrors the table-existence guards used
        # by the earlier edge-touching migrations and ``_purge_orphan_children``.
        tables = ["thought"]
        if await self._table_exists("edge"):
            tables.append("edge")

        for table in tables:
            for column in ("valid_from", "valid_until"):
                await self._add_column_if_absent(table, column, "TEXT")
        # Postcondition, checked before the backfill and the indexes read them:
        # every touched table carries both valid-time columns.
        for table in tables:
            for column in ("valid_from", "valid_until"):
                await self._require_column(13, table, column)

        # Asymmetric backfill — thought only, sourced from transaction time.
        # Rows with NULL created_at (legacy, pre-timestamp) keep NULL
        # valid_from; no calendar date is fabricated for them.
        await self._core._db.execute(
            "UPDATE thought SET valid_from = created_at "
            "WHERE created_at IS NOT NULL AND valid_from IS NULL"
        )
        # Edge has no created_at; created_cycle is internal cognitive time,
        # not calendar time, so edges are deliberately left with NULL
        # valid_from / valid_until (an open lower bound).

        for table in tables:
            await self._core._db.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table}_valid_from ON {table}(valid_from)"
            )
            await self._core._db.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table}_valid_until ON {table}(valid_until)\n"
                "    WHERE valid_until IS NOT NULL"
            )
            await self._core._db.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table}_valid_range "
                f"ON {table}(valid_from, valid_until)"
            )
        # Postcondition: every touched table (``thought`` always, ``edge`` when
        # present) must carry its three valid-time indexes before the loop bumps
        # the version.
        for table in tables:
            for suffix in ("valid_from", "valid_until", "valid_range"):
                await self._require_index(13, f"idx_{table}_{suffix}")
        # Data postcondition: every thought that has a transaction time also has
        # the valid-time lower bound seeded from it.
        unseeded = await self._count(
            "SELECT COUNT(*) FROM thought WHERE created_at IS NOT NULL AND valid_from IS NULL"
        )
        self._require_data(
            13,
            "thought.valid_from",
            holds=unseeded == 0,
            message=f"is still NULL on {unseeded} rows that have a created_at",
        )

    async def _migrate_core_v13_to_v14(self) -> None:
        """Add hot-path indexes for the core read queries (core-14).

        Purely additive: creates four indexes that back the equality
        filters and the sort column hit on every common read, without
        touching any row or column. The targets were chosen from the
        actual ``WHERE`` / ``ORDER BY`` clauses in this module:

        * ``idx_edge_to_thought`` on ``edge(to_thought_id)`` — ``get_edges``
          (the inbound and both-direction modes) and the
          reflection-consolidation scan filter the edge table on
          ``to_thought_id``.
        * ``idx_embedding_owner`` on ``embedding(owner_id)`` —
          ``get_embedding`` looks an embedding up by its owner thought;
          without this index the lookup is a full table scan, and it runs
          inside three dreaming loops.
        * ``idx_thought_updated_cycle`` on ``thought(updated_cycle)`` —
          ``list_thoughts`` orders by ``updated_cycle`` on every call.
        * ``idx_thought_type`` on ``thought(thought_type)`` —
          ``thought_type`` equality is used by the reflection-id scan on
          every search and by ``list_thoughts`` filtering.

        Idempotent: every statement uses ``CREATE INDEX IF NOT EXISTS``, so
        re-running the migration leaves the schema unchanged. The ``edge``
        and ``embedding`` tables may be absent in a partial bootstrap (they
        are created lazily), so each is guarded by ``_table_exists`` exactly
        as ``_migrate_core_v12_to_v13`` guards ``edge``. The ``thought``
        table is always present, but each indexed column is additionally
        guarded by ``_column_exists`` so a minimal or hand-rolled legacy
        schema that has not yet grown a column (for example a very old
        database whose ``thought`` table predates ``updated_cycle``) skips
        that single index instead of raising ``no such column``.
        """
        # ``thought`` is always present, but a minimal legacy schema may lack
        # an indexed column; index only the columns that exist.
        if await self._column_exists("thought", "updated_cycle"):
            await self._core._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_thought_updated_cycle ON thought(updated_cycle)"
            )
        if await self._column_exists("thought", "thought_type"):
            await self._core._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_thought_type ON thought(thought_type)"
            )
        # ``edge`` / ``embedding`` may be absent in a partial bootstrap;
        # creating an index on a missing table would raise ``no such table``.
        if await self._table_exists("edge"):
            await self._core._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_edge_to_thought ON edge(to_thought_id)"
            )
        if await self._table_exists("embedding"):
            await self._core._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_embedding_owner ON embedding(owner_id)"
            )
        # Postcondition: every hot-path index whose guarded target is present
        # must exist before the loop bumps the version.
        expected_indexes = (
            (await self._column_exists("thought", "updated_cycle"), "idx_thought_updated_cycle"),
            (await self._column_exists("thought", "thought_type"), "idx_thought_type"),
            (await self._table_exists("edge"), "idx_edge_to_thought"),
            (await self._table_exists("embedding"), "idx_embedding_owner"),
        )
        for guarded_present, index_name in expected_indexes:
            if guarded_present:
                await self._require_index(14, index_name)

    async def _migrate_core_v14_to_v15(self) -> None:
        """Add the ``(edge_type, to_thought_id)`` composite edge index (core-15).

        Purely additive. The inbound edge-type lookups
        (``WHERE to_thought_id = ? AND edge_type = ?`` — the
        ``CONSOLIDATED_FROM`` source-resolution scan) can only use the
        single-column ``idx_edge_to_thought`` from core-14 to seek
        ``to_thought_id`` and must then test ``edge_type`` as a residual per
        matched row. This composite index mirrors ``idx_edge_type_from`` on the
        destination side so both predicates are satisfied by one index seek —
        ``EXPLAIN QUERY PLAN`` reports ``idx_edge_type_to (edge_type=? AND
        to_thought_id=?)`` rather than a residual filter. No row, column, or
        query changes; results are unaffected.

        Idempotent — uses ``CREATE INDEX IF NOT EXISTS``. The ``edge`` table may
        be absent in a partial bootstrap (it is created lazily), so the create
        is guarded by ``_table_exists`` exactly as ``_migrate_core_v13_to_v14``
        guards its ``edge`` index.
        """
        if await self._table_exists("edge"):
            await self._core._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_edge_type_to ON edge(edge_type, to_thought_id)"
            )
            await self._require_index(15, "idx_edge_type_to")

    async def _migrate_core_v15_to_v16(self) -> None:
        """Add the action-outcome aggregate column and its seek index (core-16).

        Purely additive. Two independent changes back the action-outcome
        feedback loop:

        * ``thought.action_outcome_score`` (nullable ``REAL``) — the
          denormalised mean outcome value over a thought's terminal linked
          actions, or ``NULL`` when it has none. Added via
          ``ALTER TABLE ... ADD COLUMN``; an ``OperationalError`` naming a
          duplicate column is swallowed so a database already carrying the
          column (a partial or re-run migration) is left unchanged.
        * ``idx_action_source_thought`` on ``action(source_thought_id)`` — the
          recompute resolves a thought's actions with
          ``WHERE source_thought_id = ?``; without this index that lookup is a
          full scan of the ``action`` table, and it runs on every
          outcome-affecting write. ``EXPLAIN QUERY PLAN`` then reports
          ``SEARCH action USING INDEX idx_action_source_thought
          (source_thought_id=?)`` rather than a full scan.

        Idempotent. The column add is guarded against the duplicate-column
        error exactly as ``_migrate_core_v9_to_v10`` guards its own
        ``ADD COLUMN``; the index create uses ``CREATE INDEX IF NOT EXISTS``.
        The ``action`` table may be absent in a partial bootstrap (it is
        created by the fresh DDL), so the index create is guarded by
        ``_table_exists`` exactly as ``_migrate_core_v14_to_v15`` guards its
        ``edge`` index.
        """
        await self._add_column_if_absent("thought", "action_outcome_score", "REAL")
        if await self._table_exists("action"):
            await self._core._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_action_source_thought ON action(source_thought_id)"
            )
            await self._require_index(16, "idx_action_source_thought")
        await self._require_column(16, "thought", "action_outcome_score")

    async def _migrate_core_v16_to_v17(self) -> None:
        """Add the opt-in provenance column and its identity indexes (core-17).

        Purely additive. Backs write-time provenance capture:

        * ``thought.provenance`` (nullable ``TEXT``) — a JSON document holding
          the opt-in :class:`~engrava.domain.models.provenance.ProvenanceContext`
          sub-model, or ``NULL`` when a thought carries no provenance. Added via
          the guarded ``ADD COLUMN`` helper, which tolerates only a duplicate
          column so a database already carrying it (a partial or re-run
          migration) is left unchanged.
        * ``idx_thought_prov_session`` / ``idx_thought_prov_actor`` — JSON
          expression indexes on the two identity fields
          (``json_extract(provenance, '$.session_id')`` and ``'$.actor_id'``).
          These make first-class session / actor lookup efficient: a
          ``WHERE json_extract(provenance,'$.session_id')=?`` query then reports
          ``SEARCH thought USING INDEX idx_thought_prov_session (<expr>=?)``
          rather than a full scan. The descriptive provenance fields
          (``retrieval_query`` / ``instruction_context`` /
          ``retrieval_context_ids``) are queryable through the same
          ``json_extract`` filter machinery but are deliberately not indexed.

        Provenance is captured and made queryable only — it feeds no ranking,
        dreaming / consolidation, or edge-creation path, and is an untrusted
        hint that the engine grants zero authority (see
        :class:`~engrava.domain.models.provenance.ProvenanceContext`).

        Idempotent. The column add is guarded against the duplicate-column error
        exactly as ``_migrate_core_v15_to_v16`` guards its own ``ADD COLUMN``;
        the index creates use ``CREATE INDEX IF NOT EXISTS``. The ``thought``
        table is always present by this point (it is the first table created by
        the fresh DDL and by every earlier migration path), so the expression
        indexes need no table-existence guard — the column guard above ensures
        the indexed expression resolves.
        """
        await self._add_column_if_absent("thought", "provenance", "TEXT")
        await self._require_column(17, "thought", "provenance")
        await self._core._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_thought_prov_session\n"
            "    ON thought(json_extract(provenance, '$.session_id'))"
        )
        await self._core._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_thought_prov_actor\n"
            "    ON thought(json_extract(provenance, '$.actor_id'))"
        )
        for index_name in ("idx_thought_prov_session", "idx_thought_prov_actor"):
            await self._require_index(17, index_name)

    async def _migrate_core_v17_to_v18(self) -> None:
        """Add the Memory Hygiene forgetting-loop columns (core-18).

        Purely additive. Two nullable/defaulted columns back the deterministic
        forgetting loop:

        * ``thought.pinned`` (``INTEGER NOT NULL DEFAULT 0``) — the durable
          never-forget marker. A pinned thought is never auto-archived or
          auto-GC'd by the hygiene loop. The ``DEFAULT 0`` means every existing
          row reads back as ``pinned=False`` unchanged.
        * ``thought.archived_at_cycle`` (nullable ``INTEGER``) — the cycle at
          which the hygiene loop archived a thought, or ``NULL`` when it was not
          archived by hygiene (a restore clears it back to ``NULL``). It backs
          the GC restore window; a thought archived by any other path
          (TTL / manual) keeps ``NULL`` and is never reaped by hygiene GC.

        Both adds are guarded against the duplicate-column error exactly as
        ``_migrate_core_v16_to_v17`` guards its own ``ADD COLUMN``, so a database
        already carrying a column (a partial or re-run migration) is left
        unchanged. No index is added — the hygiene loop scans the
        already-indexed ``lifecycle_status`` / ``updated_cycle`` candidate set
        and filters ``archived_at_cycle`` in Python, so no new expression index
        is warranted. While hygiene stays disabled these columns are never read
        on any existing path, so this is "no behavioural change while disabled",
        not literally byte-identical bytes on disk.
        """
        await self._add_column_if_absent("thought", "pinned", "INTEGER NOT NULL DEFAULT 0")
        await self._add_column_if_absent("thought", "archived_at_cycle", "INTEGER")
        # Postcondition: both hygiene columns must exist before the loop bumps
        # the version.
        for column in ("pinned", "archived_at_cycle"):
            await self._require_column(18, "thought", column)

    async def _migrate_core_v18_to_v19(self) -> None:
        """Add the generic ``metadata_json`` column to the ``edge`` table (core-19).

        Purely additive. Mirrors the thought-side ``metadata_json`` column
        (core-11): a NOT NULL ``TEXT`` column defaulting to ``'{}'`` so every
        existing edge reads back an empty metadata mapping with no backfill. The
        column gives edges the same generic structured-attribute carrier that
        thoughts already have; keys carry no reserved meaning, and no secondary
        index is added (parity with thought metadata — filtering is a full
        ``json_extract`` scan). Appended last, matching the fresh ``edge`` DDL
        column order (``ALTER ... ADD COLUMN`` can only append).

        The add is guarded against the duplicate-column error exactly as
        ``_migrate_core_v17_to_v18`` guards its own ``ADD COLUMN``, so a database
        already carrying the column (a partial or re-run migration) is left
        unchanged — this makes the "column added but ``user_version`` not yet
        bumped" state re-entrant.

        The ``ALTER`` is followed by a postcondition assertion that the column
        is present before the function returns. The migration loop bumps
        ``user_version`` only *after* this function returns, so for any database
        that **carries the** ``edge`` **table** the version can never be trusted
        while the column is absent: a migrated ``edge`` table at
        ``user_version = 19`` therefore has ``edge.metadata_json`` by
        construction, closing the "version bumped without the column" hole an
        interrupt could otherwise open.

        The one shape the assertion cannot speak to is a partial bootstrap with
        **no** ``edge`` table at all (a thought-only database): the early return
        below lets the loop stamp v19 without touching a table that does not
        exist — exactly as every earlier edge migration guards its edge work
        with ``_table_exists`` and still advances the version. This is not a
        hole, because the ``edge`` table is only ever created from nothing by the
        base DDL (``schema_core.sql``), which at v19 already carries
        ``metadata_json``; any ``edge`` table that later comes into existence is
        therefore self-healing. No database can reach a state with an ``edge``
        table that lacks ``metadata_json``.
        """
        # The ``edge`` table may be absent in a partial bootstrap (it is created
        # lazily / by the fresh DDL), so guard exactly as the earlier
        # edge-touching migrations (``_migrate_core_v12_to_v13`` /
        # ``_migrate_core_v13_to_v14``) do: a thought-only database has no edge
        # column to add, and the fresh DDL already carries the column.
        if not await self._table_exists("edge"):
            return
        await self._add_column_if_absent("edge", "metadata_json", "TEXT NOT NULL DEFAULT '{}'")
        # Postcondition: the column must exist before the loop bumps the
        # version, closing the "version bumped without the column" hole.
        await self._require_column(19, "edge", "metadata_json")

    async def _migrate_core_v19_to_v20(self) -> None:
        """Add the wall-clock archival-instant column ``thought.archived_at`` (core-20).

        Purely additive. A single nullable ``TEXT`` column holding the
        UTC-normalised ISO-8601 instant at which the Memory Hygiene loop archived
        a thought, or ``NULL`` when it was not archived by hygiene (a restore
        clears it back to ``NULL``, exactly like ``archived_at_cycle``). It backs
        the wall-clock restore window: while ``gc_restore_window_seconds`` is
        greater than zero, the irreversible GC stage also requires
        ``archived_at`` to be at least that many seconds old, in addition to
        the cycle window (``archived_at_cycle``).

        The add is guarded against the duplicate-column error exactly as
        ``_migrate_core_v17_to_v18`` guards its own ``ADD COLUMN``, so a database
        already carrying the column (a partial or re-run migration) is left
        unchanged. No index is added — the GC stage scans the already-narrow
        hygiene-archived candidate set and filters ``archived_at`` with a
        lexicographic ISO-8601 comparison, so no expression index is warranted.
        A row archived by hygiene **before** this column existed reads back
        ``archived_at IS NULL``: it has no real-time stamp and is therefore never
        GC-eligible while the wall-clock window is active — the irreversible stage
        fails closed rather than delete a row it cannot time.

        The ``thought`` table is always present by this point (it is the first
        table created by the fresh DDL and by every earlier migration path), so
        the ``ALTER`` needs no table-existence guard. A postcondition assertion
        confirms the column is present before the migration loop bumps
        ``user_version``, closing the "version bumped without the column" hole an
        interrupt could otherwise open.
        """
        await self._add_column_if_absent("thought", "archived_at", "TEXT")
        # Postcondition: the column must exist before the loop bumps the
        # version, closing the "version bumped without the column" hole.
        await self._require_column(20, "thought", "archived_at")

    async def _migrate_core_v20_to_v21(self) -> None:
        """Add the row-version guard column and canonicalise stored timestamps (core-21).

        Two parts, run in the one transaction the migration loop opens for the
        step. First, ``thought``, ``edge`` and ``action`` each gain
        ``revision INTEGER NOT NULL DEFAULT 0``. Not ``embedding`` — it is a
        carrier owned by its thought, not an independently updatable entity.
        Second, the stored values in the timestamp columns the shared validator
        covers that are not already in the canonical shape are read once, and
        each one that can be read as an instant is rewritten into the canonical
        UTC form that validator returns -- see
        :meth:`_normalise_stored_timestamps`. That second part
        changes row values only, never a table's shape, so it does not need a
        schema version of its own.

        ``NOT NULL DEFAULT 0`` makes a separate backfill step unnecessary: every
        pre-existing row reads back ``revision = 0`` the instant the column
        exists, identically to a freshly bootstrapped row that has never been
        written. There is no NULL state for a write-time guard to special-case.

        This column is the enforcement primitive the guarded ``UPDATE``
        statements on ``update_thought`` / ``restore_thought`` / ``update_edge``
        / ``update_action`` check and assign ``revision + 1`` in one statement
        (``revision = revision + 1 WHERE id = ? AND revision = ?``) — it replaces
        ``updated_cycle`` as the guard column, since ``updated_cycle`` is a
        cognitive-recency signal nothing in this store advances on its own and
        is not safe to overload as a write counter.

        The add is guarded against the duplicate-column error exactly as every
        earlier ``ADD COLUMN`` rung guards its own, so a database already
        carrying the column (a partial or re-run migration) is left unchanged.
        A postcondition assertion per table confirms each added column is
        present before the migration loop bumps ``user_version``, closing the
        "version bumped without the column" hole an interrupt could otherwise
        open — the same pattern every prior rung in this ladder uses.

        ``thought`` is always present by this point (the first table created
        by the fresh DDL and by every earlier migration path), so its
        ``ALTER`` needs no table-existence guard, exactly as
        ``_migrate_core_v19_to_v20`` reasons about the same table. ``edge``
        and ``action`` may each be absent in a partial bootstrap (a
        thought-only database) — guarded by ``_table_exists`` exactly as
        ``_migrate_core_v18_to_v19`` guards its own ``edge`` work and
        ``_migrate_core_v15_to_v16`` guards its own ``action`` work. Either
        table is only ever created from nothing by the base DDL, which at v21
        already carries ``revision``, so a table that later comes into
        existence is self-healing — no database can reach a state with an
        ``edge`` or ``action`` table that lacks ``revision``.
        """
        await self._add_column_if_absent("thought", "revision", "INTEGER NOT NULL DEFAULT 0")
        # Postcondition: the column must exist before the loop bumps the
        # version, closing the "version bumped without the column" hole.
        await self._require_column(21, "thought", "revision")

        if await self._table_exists("edge"):
            await self._add_column_if_absent("edge", "revision", "INTEGER NOT NULL DEFAULT 0")
            await self._require_column(21, "edge", "revision")

        if await self._table_exists("action"):
            await self._add_column_if_absent("action", "revision", "INTEGER NOT NULL DEFAULT 0")
            await self._require_column(21, "action", "revision")

        await self._normalise_stored_timestamps()
        await self._require_timestamps_canonical(21)

    async def _migrate_core_v21_to_v22(self) -> None:
        """Add three thought indexes, admit ``SUPERSEDES`` and count embedding changes (core-22).

        **Thought indexes.** ``list_thoughts`` ends every order with
        ``thought_id`` descending, and the order of a ``FIND`` includes the id column,
        so the single-column ``idx_thought_updated_cycle`` and
        ``idx_thought_type`` left that last key to a sort. A store whose thoughts
        share one cycle, or a type filter on a type that most thoughts have,
        then read and sorted every matching row before a page was cut. This step
        adds the indexes that carry the whole order:

        * ``idx_thought_cycle_id`` on
          ``thought(updated_cycle DESC, thought_id DESC, lifecycle_status, expires_at)``;
        * ``idx_thought_type_cycle_id`` on
          ``thought(thought_type, updated_cycle DESC, thought_id DESC, lifecycle_status,
          expires_at)``;
        * ``idx_thought_type_id`` on
          ``thought(thought_type, thought_id DESC, lifecycle_status, expires_at)``.

        The keys up to the id are declared descending, so a forward scan yields
        ids in the direction of the tiebreak and a backward scan serves the
        ascending orders. ``lifecycle_status`` and ``expires_at`` follow the id:
        a listing applies the expiry predicate by default and often a status, and
        SQLite can test both on the index entry, so a row it rejects costs no lookup
        in the table. The two single-column indexes stay: a count over a
        cycle range, the type metrics and the scan for a source within a type read
        them, narrower and in row order, where the wider composite indexes are not
        (a count over a type is covered by a composite index and reads no table
        row at all). ``idx_thought_type`` is dropped and
        created again after the composite ones as a safeguard: SQLite takes the
        index created last when two cost the same, and the scan of a source within
        a type reads the table in id order through a composite index. The composite
        indexes are wider, so the narrow one costs less whatever the order on the
        builds tested, and the order covers a build whose estimate ties. A migrated
        database then plans like a fresh one, whose schema creates it last. The
        statements run in the step's transaction with the version stamp, so a
        failure leaves version 21 and no new index. Building the four reads the
        whole table once each, so the step takes time and the file grows with the
        number of thoughts. Each index is created only when every column it names
        exists, as step 14 guards its two: a legacy ``thought`` table that lacks
        one skips the indexes that need it instead of raising ``no such column``,
        and the postcondition requires exactly the ones that were created.

        **Edge type.** Changes no table or row. ``edge.edge_type`` is free text
        with no list of values in the schema, so a database written at core-21
        already stores ``SUPERSEDES`` edges; the version is what vouches for it. It
        exists for the older builds: a 0.7.x build reads an edge's type as one of
        the seven members it knows and fails on the first edge it reads with
        another, so stamping 22 makes such a build refuse the database up front
        (``SchemaVersionError``, reason ``newer_than_head``) instead.

        What the stamp vouches for is that this database can store ``SUPERSEDES``,
        so the postcondition checks the one thing in a declaration that could
        stop it: a ``CHECK`` constraint on ``edge_type``. No build has shipped
        one. A database that carries one is refused, with the version left at
        21, rather than stamped over a table a ``SUPERSEDES`` write could not use.

        An ``edge`` table absent in a partial bootstrap (a thought-only
        database) is skipped, as every earlier edge step skips it: the base DDL
        is the only thing that creates it from nothing, and that DDL declares
        no constraint on ``edge_type``.

        **Embedding change counters.** Creates the three triggers on
        ``embedding`` that add one to the ``embedding_generation`` value in
        ``_metadata`` for every insert, update and delete, before the change is
        made (so an attempt that another trigger then vetoes or alters is counted
        too), and seeds that value
        with 0 and ``vector_index_generation`` with -1 when either key is
        absent. The second counts the changes the sqlite-vec backend mirrored
        into ``embedding_vec``; the index is current only while the two are
        equal, so a migrated database starts as not current and its first
        read-write sqlite-vec open rebuilds the index once. A database without
        an ``embedding`` or a ``_metadata`` table (a partial bootstrap) is
        skipped.

        **Revision floor.** Creates the two triggers on each of ``thought``,
        ``edge`` and ``action`` that keep a row with a non-NULL id created again under the
        id of a deleted one above the highest revision the delete triggers recorded, while
        the floor's history and arithmetic stay within the signed 64-bit range, and seeds the
        ``revision_floor`` value in ``_metadata`` with -1 when it is absent. A
        table that is missing gets no triggers, so a thought-only partial
        bootstrap gets the ``thought`` pair and the seed; a database without
        ``_metadata`` gets neither. Deletes made before the step are not
        recorded.

        Raises:
            CoreMigrationError: If a new index or trigger is missing after the
                statements ran, if a counter key or the floor is missing, or if
                ``edge_type`` carries a ``CHECK`` constraint.

        """
        if await self._table_exists("thought"):
            # A minimal or hand-rolled legacy ``thought`` table may lack a column
            # an index carries (step 14 guards its two the same way): create each
            # index only when every column it names exists, and require exactly
            # the ones that were created.
            has = {
                column: await self._column_exists("thought", column)
                for column in ("thought_type", "updated_cycle", "lifecycle_status", "expires_at")
            }
            has_status_and_expiry = has["lifecycle_status"] and has["expires_at"]
            can_cycle_id = has["updated_cycle"] and has_status_and_expiry
            can_type_cycle_id = has["thought_type"] and can_cycle_id
            can_type_id = has["thought_type"] and has_status_and_expiry
            if can_cycle_id:
                await self._core._db.execute(
                    "CREATE INDEX IF NOT EXISTS idx_thought_cycle_id\n"
                    "    ON thought(updated_cycle DESC, thought_id DESC, "
                    "lifecycle_status, expires_at)"
                )
            if can_type_cycle_id:
                await self._core._db.execute(
                    "CREATE INDEX IF NOT EXISTS idx_thought_type_cycle_id\n"
                    "    ON thought(thought_type, updated_cycle DESC, thought_id DESC, "
                    "lifecycle_status, expires_at)"
                )
            if can_type_id:
                await self._core._db.execute(
                    "CREATE INDEX IF NOT EXISTS idx_thought_type_id\n"
                    "    ON thought(thought_type, thought_id DESC, lifecycle_status, expires_at)"
                )
            if has["thought_type"]:
                await self._core._db.execute("DROP INDEX IF EXISTS idx_thought_type")
                await self._core._db.execute(
                    "CREATE INDEX IF NOT EXISTS idx_thought_type ON thought(thought_type)"
                )
            for created, index_name in (
                (can_cycle_id, "idx_thought_cycle_id"),
                (can_type_cycle_id, "idx_thought_type_cycle_id"),
                (can_type_id, "idx_thought_type_id"),
                (has["thought_type"], "idx_thought_type"),
            ):
                if created:
                    await self._require_index(22, index_name)
        await self._add_embedding_generation_counters()
        await self._require_embedding_counters(22)
        await self._add_revision_floor()
        await self._require_revision_floor(22)
        if not await self._table_exists("edge"):
            return
        await self._require_edge_type_unrestricted(22)

    async def _embedding_counter_tables_exist(self) -> bool:
        """Return whether the tables the embedding counters live in and count are there.

        A partial bootstrap (a thought-only database) has neither, and the counters
        have nothing to count in it.

        Returns:
            ``True`` when both ``embedding`` and ``_metadata`` exist.

        """
        return await self._table_exists("embedding") and await self._table_exists("_metadata")

    async def _add_embedding_generation_counters(self) -> None:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Create the triggers that count ``embedding`` changes and seed their counters.

        The statements of the ``embedding`` part of :meth:`_migrate_core_v21_to_v22`,
        run in that step's transaction. Idempotent: each trigger is created with
        ``IF NOT EXISTS`` and a key that already exists keeps its value. A database
        without an ``embedding`` or a ``_metadata`` table is left alone.
        """
        if not await self._embedding_counter_tables_exist():
            return
        for name, event in _EMBEDDING_GENERATION_TRIGGERS:
            await self._core._db.execute(
                f"CREATE TRIGGER IF NOT EXISTS {name}\n"  # noqa: S608 - fixed names
                f"BEFORE {event} ON embedding BEGIN\n"
                "    UPDATE _metadata SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)\n"
                "    WHERE key = 'embedding_generation';\n"
                "END"
            )
        for key, value in _EMBEDDING_GENERATION_SEEDS:
            await self._core._db.execute(
                "INSERT OR IGNORE INTO _metadata (key, value) VALUES (?, ?)", (key, value)
            )

    async def _require_embedding_counters(self, target_version: int) -> None:
        """Raise :class:`CoreMigrationError` unless the triggers and both counters are there.

        Skipped for a database without an ``embedding`` or a ``_metadata`` table.

        Args:
            target_version: The core schema version the calling step targets.

        Raises:
            CoreMigrationError: If a trigger is missing, or either counter key is.

        """
        if not await self._embedding_counter_tables_exist():
            return
        for name, _ in _EMBEDDING_GENERATION_TRIGGERS:
            await self._require_trigger(target_version, name)
        keys = [key for key, _ in _EMBEDDING_GENERATION_SEEDS]
        present = await self._count(
            f"SELECT COUNT(*) FROM _metadata WHERE key IN ({','.join('?' * len(keys))})",  # noqa: S608 - placeholders only
            tuple(keys),
        )
        self._require_data(
            target_version,
            "_metadata",
            holds=present == len(keys),
            message=f"holds {present} of the {len(keys)} embedding counters",
        )

    async def _add_revision_floor(self) -> None:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Create the revision-floor triggers on each core table that exists and seed the floor.

        The statements of the revision-floor part of :meth:`_migrate_core_v21_to_v22`,
        run in that step's transaction. Idempotent: each trigger is created with
        ``IF NOT EXISTS`` and a floor already there keeps its value. A database
        without a ``_metadata`` table is left alone. A table that is absent gets
        neither of its triggers: the base DDL is the only thing that creates it
        from nothing, and it declares both.

        The delete trigger raises the floor to the revision of the row it
        removes, when that is higher. The insert trigger runs when the new row's
        revision is at or below the floor, and sets it to one above the floor
        (within the signed 64-bit range), keyed by the primary key (a row whose key is
        NULL is not found, so it is left as it is), so the one ``UPDATE`` it runs names
        ``revision`` alone.
        """
        if not await self._table_exists("_metadata"):
            return
        await self._core._db.execute(
            "INSERT OR IGNORE INTO _metadata (key, value) VALUES (?, ?)",
            (_REVISION_FLOOR_KEY, _REVISION_FLOOR_SEED),
        )
        for table, key_column in _REVISION_FLOOR_TABLES:
            if not await self._table_exists(table):
                continue
            await self._core._db.execute(
                "CREATE TRIGGER IF NOT EXISTS "  # noqa: S608 - fixed names
                f"{table}_revision_floor_delete\n"
                f"AFTER DELETE ON {table} BEGIN\n"
                "    UPDATE _metadata SET value = CAST(OLD.revision AS TEXT)\n"
                "    WHERE key = 'revision_floor' AND CAST(value AS INTEGER) < OLD.revision;\n"
                "END"
            )
            await self._core._db.execute(
                "CREATE TRIGGER IF NOT EXISTS "  # noqa: S608 - fixed names
                f"{table}_revision_floor_insert\n"
                f"AFTER INSERT ON {table}\n"
                "WHEN NEW.revision <= "
                "(SELECT CAST(value AS INTEGER) FROM _metadata WHERE key = 'revision_floor')\n"
                "BEGIN\n"
                f"    UPDATE {table}\n"
                "    SET revision = "
                "(SELECT CAST(value AS INTEGER) + 1 FROM _metadata WHERE key = 'revision_floor')\n"
                f"    WHERE {key_column} = NEW.{key_column};\n"
                "END"
            )

    async def _require_revision_floor(self, target_version: int) -> None:
        """Raise :class:`CoreMigrationError` unless the floor and each table's triggers are there.

        Skipped for a database without a ``_metadata`` table. The two triggers
        of a table are required only when that table exists, as
        :meth:`_add_revision_floor` creates them.

        Args:
            target_version: The core schema version the calling step targets.

        Raises:
            CoreMigrationError: If the floor key is missing, or a trigger of a
                table that exists is.

        """
        if not await self._table_exists("_metadata"):
            return
        present = await self._count(
            "SELECT COUNT(*) FROM _metadata WHERE key = ?", (_REVISION_FLOOR_KEY,)
        )
        self._require_data(
            target_version,
            "_metadata",
            holds=present == 1,
            message=f"holds no {_REVISION_FLOOR_KEY} value",
        )
        for table, _ in _REVISION_FLOOR_TABLES:
            if not await self._table_exists(table):
                continue
            await self._require_trigger(target_version, f"{table}_revision_floor_delete")
            await self._require_trigger(target_version, f"{table}_revision_floor_insert")

    async def _normalise_stored_timestamps(self) -> None:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Rewrite stored timestamps without the canonical shape into the canonical UTC form.

        A v20 database can hold naive timestamps as the caller wrote them, such as
        ``2026-01-02 03:04:05``, ``20260102T030405`` or ``2026-W01-5``, in a
        column the store compares as TEXT — against
        ``datetime.now(UTC).isoformat()`` for expiry, against MindQL literals for
        valid time. Such a value sorts in the wrong place: a space separator
        makes a still-live row read as expired, basic format or a week date
        makes an expired one read as live. This rewrites each of them that can
        be read as an instant into the form the validator returns (a naive
        value is read as UTC), so it orders by its instant.

        Covers the columns in :data:`_CANONICAL_TIMESTAMP_COLUMNS`. Only rows
        whose value does not already have the canonical shape are read back
        (selected in SQL with ``GLOB``), a page at a time, so a large store that
        is already canonical is scanned but not rewritten. A value that already
        has the canonical shape is not re-read, even if it names an impossible
        date. The rewrite changes no instant and is not an edit: ``revision`` is
        not bumped, ``updated_at`` is not re-stamped (its own value is only put
        into canonical form, like every covered column), and no journal entry is
        written — the journal keeps its own copies of what was written, so its
        hash chain still verifies. Of the values read back, one that cannot be
        read as an ISO-8601 instant is left untouched; the count of such values
        is logged, never the values themselves.

        An ``edge`` table absent in a partial bootstrap (a thought-only
        database) is skipped, as the ``revision`` part of this step skips it.

        Raises:
            CoreMigrationError: If a rewritten column still holds a value
                without the canonical shape that is not one of the values left
                untouched.

        """
        left_untouched: dict[str, int] = {}
        for table, columns in _CANONICAL_TIMESTAMP_COLUMNS:
            if not await self._table_exists(table):
                continue
            for column in columns:
                untouched = await self._normalise_timestamp_column(table, column)
                if untouched:
                    left_untouched[f"{table}.{column}"] = untouched
        if left_untouched:
            logger.warning(
                "Upgrading the core schema to version 21 left %d stored timestamp "
                "value(s) unchanged because they cannot be read as an ISO-8601 "
                "instant (%s)",
                sum(left_untouched.values()),
                ", ".join(f"{name}: {count}" for name, count in left_untouched.items()),
            )

    async def _normalise_timestamp_column(self, table: str, column: str) -> int:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Rewrite one column's values that lack the canonical shape.

        See :meth:`_normalise_stored_timestamps` for what is rewritten and why.

        Pages through the rows whose value lacks the canonical shape by
        ``rowid`` (keyset pagination), so a value left untouched is never read
        twice and a rewritten one never comes back: after its rewrite it matches
        the canonical ``GLOB`` and is no longer selected. The ``SELECT`` of each
        page is fully read before that page's ``UPDATE`` runs, so no statement
        reads a table another one on this connection is changing. Then checks
        its own postcondition.

        Args:
            table: A table from :data:`_CANONICAL_TIMESTAMP_COLUMNS`.
            column: One of that table's columns there. Both are drawn from that
                fixed constant, never caller input, so the f-string
                interpolation below cannot carry anything it did not name.

        Returns:
            How many of the values read back (those without the canonical
            shape) were left untouched because they cannot be read as an
            ISO-8601 instant. A value with the canonical shape is never read, so
            it is never counted.

        Raises:
            CoreMigrationError: If, after the rewrite, the number of values
                without the canonical shape is not exactly the number left
                untouched.

        """
        not_canonical = _not_canonical_condition(column)
        globs = (_CANONICAL_WHOLE_SECOND_GLOB, _CANONICAL_FRACTION_GLOB, _ZERO_FRACTION_GLOB)
        first_page = (
            f"SELECT rowid, {column} FROM {table} "  # noqa: S608 - fixed identifiers, see Args
            f"WHERE {not_canonical} ORDER BY rowid LIMIT ?"
        )
        next_page = (
            f"SELECT rowid, {column} FROM {table} "  # noqa: S608 - fixed identifiers, see Args
            f"WHERE rowid > ? AND {not_canonical} ORDER BY rowid LIMIT ?"
        )
        rewrite = f"UPDATE {table} SET {column} = ? WHERE rowid = ?"  # noqa: S608 - fixed identifiers

        untouched = 0
        cursor = await self._core._db.execute(
            first_page, (*globs, _TIMESTAMP_NORMALISATION_BATCH_SIZE)
        )
        while True:
            rows = list(await cursor.fetchall())
            rewrites: list[tuple[str, int]] = []
            for row in rows:
                canonical = canonical_timestamp_or_none(row[1])
                if canonical is None:
                    untouched += 1
                else:
                    rewrites.append((canonical, int(row[0])))
            if rewrites:
                await self._core._db.executemany(rewrite, rewrites)
            if len(rows) < _TIMESTAMP_NORMALISATION_BATCH_SIZE:
                break
            cursor = await self._core._db.execute(
                next_page, (int(rows[-1][0]), *globs, _TIMESTAMP_NORMALISATION_BATCH_SIZE)
            )

        # Postcondition: only the values left untouched may still lack the
        # canonical shape.
        cursor = await self._core._db.execute(
            f"SELECT COUNT(*) FROM {table} WHERE {not_canonical}",  # noqa: S608 - fixed identifiers
            globs,
        )
        remaining = await cursor.fetchone()
        if remaining is None or int(remaining[0]) != untouched:
            raise CoreMigrationError(
                21,
                f"{table}.{column} still holds values without the canonical shape "
                "after the rewrite",
            )
        return untouched

    async def _fk_present(self, table: str, column: str) -> bool:
        """Return whether ``column`` has the required thought-cascade foreign key.

        Args:
            table: Child table to inspect.
            column: Child column that must reference ``thought.thought_id``.

        Returns:
            ``True`` only for the core contract's exact reference and
            ``ON DELETE CASCADE`` action.

        """
        cursor = await self._core._db.execute(f"PRAGMA foreign_key_list({table})")
        rows = await cursor.fetchall()
        return any(
            row["from"] == column
            and row["table"] == "thought"
            and row["to"] == "thought_id"
            and str(row["on_delete"]).upper() == "CASCADE"
            for row in rows
        )

    async def _require_fk(self, target_version: int, table: str, column: str) -> None:
        """Raise :class:`CoreMigrationError` when a required FK is absent.

        Args:
            target_version: The core schema version the calling step targets.
            table: Child table expected to carry the foreign key.
            column: Child column expected to reference ``thought.thought_id``
                with ``ON DELETE CASCADE``.

        Raises:
            CoreMigrationError: If the exact foreign-key contract is absent.

        """
        if not await self._fk_present(table, column):
            raise CoreMigrationError(
                target_version,
                f"{table}.{column} missing thought FK with ON DELETE CASCADE",
            )

    async def _table_exists(self, table: str) -> bool:
        """Return ``True`` when ``table`` is registered in ``sqlite_master``.

        Matched ``COLLATE NOCASE``, the same as :meth:`_has_any_core_table`:
        SQLite resolves table identifiers case-insensitively, so a
        case-sensitive comparison here could report a table absent when it
        exists under a different case and every real DDL/DML statement
        against it already resolves fine.
        """
        cursor = await self._core._db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? COLLATE NOCASE",
            (table,),
        )
        return await cursor.fetchone() is not None

    async def _index_exists(self, index: str) -> bool:
        """Return ``True`` when ``index`` is registered in ``sqlite_master``.

        Presence (registration by name) is the right granularity for a
        migration postcondition: the migrations own these index names and
        create each from a fixed ``CREATE INDEX`` statement, so a registered
        name means our DDL took effect. The exact index *definition* (columns,
        predicate, expression) is pinned separately by the fresh-vs-migrated
        schema-parity test suite, which compares normalised index DDL.

        Args:
            index: The index name to look for.

        Returns:
            ``True`` if an ``index``-typed entry with that name exists.

        """
        cursor = await self._core._db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?",
            (index,),
        )
        return await cursor.fetchone() is not None

    async def _require_index(self, target_version: int, index: str) -> None:
        """Raise :class:`CoreMigrationError` when ``index`` is not registered.

        A postcondition helper (see :meth:`_require_table` for the shared
        existence-based-gate contract these ``_require_*`` helpers implement)
        confirming a step's index was created before the migration loop stamps
        the version.

        Args:
            target_version: The core schema version the calling step targets.
            index: The index name that must be present.

        Raises:
            CoreMigrationError: If no index with that name is registered.

        """
        if not await self._index_exists(index):
            raise CoreMigrationError(target_version, f"{index} missing after create")

    async def _trigger_exists(self, trigger: str) -> bool:
        """Return ``True`` when ``trigger`` is registered in ``sqlite_master``.

        Args:
            trigger: The trigger name to look for.

        Returns:
            ``True`` if a ``trigger``-typed entry with that name exists.

        """
        cursor = await self._core._db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'trigger' AND name = ?",
            (trigger,),
        )
        return await cursor.fetchone() is not None

    async def _require_trigger(self, target_version: int, trigger: str) -> None:
        """Raise :class:`CoreMigrationError` when ``trigger`` is not registered.

        A postcondition helper (see :meth:`_require_table` for the shared
        existence-based-gate contract) confirming a step's trigger was created
        before the migration loop stamps the version.

        Args:
            target_version: The core schema version the calling step targets.
            trigger: The trigger name that must be present.

        Raises:
            CoreMigrationError: If no trigger with that name is registered.

        """
        if not await self._trigger_exists(trigger):
            raise CoreMigrationError(target_version, f"{trigger} missing after create")

    async def _column_exists(self, table: str, column: str) -> bool:
        """Return ``True`` when ``table`` has a column named ``column``.

        Args:
            table: The table to inspect. Must already exist.
            column: The column name to look for.

        Returns:
            ``True`` if the column is present in ``PRAGMA table_info``.

        """
        cursor = await self._core._db.execute(f"PRAGMA table_info({table})")
        rows = await cursor.fetchall()
        return any(row["name"] == column for row in rows)

    async def _require_table(self, target_version: int, table: str) -> None:
        """Raise :class:`CoreMigrationError` when ``table`` is not registered.

        Shared contract of the ``_require_*`` postcondition helpers
        (:meth:`_require_column`, :meth:`_require_index`, :meth:`_require_trigger`
        and this one): the runtime gate is **existence-based**. It detects a
        *failed or absent* migration — its object was not created — and raises so
        the migration loop leaves ``user_version`` retryable rather than stamping
        it over a partial schema. It deliberately does **not** re-verify object
        *definitions* (index/trigger bodies, column types): those are pinned
        by the fresh-vs-migrated schema-parity test suite in dev/CI. Foreign keys
        are an exception: :meth:`_require_fk` verifies the referenced table,
        referenced column, and delete action because all three are available via
        ``PRAGMA foreign_key_list``. So is the FTS tokenizer
        (:meth:`_require_fts_tokenizer`), because ``CREATE VIRTUAL TABLE IF NOT
        EXISTS`` would otherwise leave the old declaration in place unnoticed.
        The rows a step copies, backfills or rewrites are checked separately, by
        :meth:`_require_data`. A name collision with a pre-existing object
        of the wrong definition is a corruption/tampering case that the parity
        suite catches, outside this gate's scope (the migrations own these names
        and create each from a fixed statement).

        Args:
            target_version: The core schema version the calling step targets.
            table: The table name that must be present.

        Raises:
            CoreMigrationError: If no table with that name is registered.

        """
        if not await self._table_exists(table):
            raise CoreMigrationError(target_version, f"{table} table missing after create")

    async def _require_table_dropped(self, target_version: int, table: str) -> None:
        """Raise :class:`CoreMigrationError` while ``table`` is still registered.

        The counterpart of :meth:`_require_table` for a table a step drops on
        purpose, such as the original in a table swap. Run straight after the
        ``DROP``, so a swap whose drop was skipped stops before the rename that
        needs the name free.

        Args:
            target_version: The core schema version the calling step targets.
            table: The table name that must be absent.

        Raises:
            CoreMigrationError: If a table with that name is still registered.

        """
        if await self._table_exists(table):
            raise CoreMigrationError(target_version, f"{table} table still present after drop")

    async def _require_column(self, target_version: int, table: str, column: str) -> None:
        """Raise :class:`CoreMigrationError` when ``table.column`` is absent.

        A postcondition helper (see :meth:`_require_table` for the shared
        existence-based-gate contract) confirming a step's column was added
        before the migration loop stamps the version.

        Args:
            target_version: The core schema version the calling step targets.
            table: The table expected to carry the column.
            column: The column name that must be present.

        Raises:
            CoreMigrationError: If the column is not present on the table.

        """
        if not await self._column_exists(table, column):
            raise CoreMigrationError(target_version, f"{table}.{column} missing after migration")

    async def _require_fts_tokenizer(self, target_version: int) -> None:
        """Raise :class:`CoreMigrationError` unless ``thought_fts`` is hyphen-aware.

        The one definition check besides :meth:`_require_fk`: ``CREATE VIRTUAL
        TABLE IF NOT EXISTS`` leaves a table of the old declaration in place,
        so for the ``v2 -> v3`` rebuild the table existing says nothing about
        whether the tokenizer was replaced.

        Args:
            target_version: The core schema version the calling step targets.

        Raises:
            CoreMigrationError: If the stored declaration lacks the
                ``tokenchars '-_'`` option.

        """
        cursor = await self._core._db.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'thought_fts'"
        )
        row = await cursor.fetchone()
        if row is None or "tokenchars '-_'" not in str(row[0]):
            raise CoreMigrationError(
                target_version, "thought_fts is not declared with the hyphen-aware tokenizer"
            )

    async def _require_edge_type_unrestricted(self, target_version: int) -> None:
        """Raise :class:`CoreMigrationError` while a ``CHECK`` constrains ``edge.edge_type``.

        Reads the stored declaration of ``edge`` and looks at every ``CHECK``
        in it: one that names ``edge_type`` could refuse a ``SUPERSEDES`` edge
        when the verb writes it, so the step does not stamp the version over it.
        The table's ``UNIQUE`` clause names the column too but is not a
        ``CHECK``, so it does not count.

        Args:
            target_version: The core schema version the calling step targets.

        Raises:
            CoreMigrationError: If a ``CHECK`` constraint on ``edge`` names
                ``edge_type``.

        """
        cursor = await self._core._db.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'edge'"
        )
        row = await cursor.fetchone()
        declaration = str(row[0]) if row is not None and row[0] is not None else ""
        if any(
            re.search(r"\bedge_type\b", constraint, re.IGNORECASE)
            for constraint in _check_constraints(declaration)
        ):
            raise CoreMigrationError(
                target_version,
                "edge.edge_type is restricted by a CHECK constraint, "
                "so an edge of the type SUPERSEDES could not be stored",
            )

    async def _count(self, sql: str, params: tuple[object, ...] = ()) -> int:
        """Return the number ``sql`` selects, for the data postconditions.

        Args:
            sql: A ``SELECT COUNT(*)`` statement; the first column of its one
                row is read.
            params: The statement's parameters.

        Returns:
            The count, or ``0`` if the statement returned no row.

        """
        cursor = await self._core._db.execute(sql, params)
        row = await cursor.fetchone()
        return int(row[0]) if row else 0

    @staticmethod
    def _require_data(target_version: int, label: str, *, holds: bool, message: str) -> None:
        """Raise :class:`CoreMigrationError` when a data postcondition does not hold.

        The shared form of every check on rows rather than on the schema: the
        caller computes whether the postcondition ``holds`` and this raises, so
        a step's data checks all fail the same way and can be told apart by
        ``label``.

        Args:
            target_version: The core schema version the calling step targets.
            label: What the check proves: a table name for the rows of a table,
                ``table.column`` for the values of a column.
            holds: Whether the postcondition is met.
            message: What is wrong, appended to ``label`` in the error.

        Raises:
            CoreMigrationError: If ``holds`` is false.

        """
        if not holds:
            raise CoreMigrationError(target_version, f"{label} {message}")

    async def _require_no_orphan_children(self) -> None:
        """Raise :class:`CoreMigrationError` while a child table holds an orphan row.

        Run after :meth:`_purge_orphan_children`, with the same predicates, so a
        purge that did not run (or did not reach a table) cannot hand the
        constraint-less rows to a recreated table that now declares one.

        Raises:
            CoreMigrationError: If ``edge``, ``embedding`` or ``action`` still
                holds a row whose parent thought does not exist.

        """
        for table, predicate in (
            (
                "edge",
                (
                    "from_thought_id NOT IN (SELECT thought_id FROM thought) "
                    "OR to_thought_id NOT IN (SELECT thought_id FROM thought)"
                ),
            ),
            ("embedding", "owner_id NOT IN (SELECT thought_id FROM thought)"),
            ("action", "source_thought_id NOT IN (SELECT thought_id FROM thought)"),
        ):
            if not await self._table_exists(table):
                continue
            orphans = await self._count(
                f"SELECT COUNT(*) FROM {table} WHERE {predicate}"  # noqa: S608 - fixed names
            )
            self._require_data(
                _FK_RECREATE_TARGET_VERSION,
                table,
                holds=orphans == 0,
                message=f"still holds {orphans} rows whose parent thought is gone",
            )

    async def _require_rows_copied(self, table: str, copy: str, expected: int) -> None:
        """Raise :class:`CoreMigrationError` unless ``copy`` holds ``expected`` rows.

        Args:
            table: The table being recreated; it names the check.
            copy: The table the rows were copied into.
            expected: How many rows ``table`` held before the copy.

        Raises:
            CoreMigrationError: If the copy holds a different number of rows.

        """
        copied = await self._count(f"SELECT COUNT(*) FROM {copy}")  # noqa: S608 - fixed names
        self._require_data(
            _FK_RECREATE_TARGET_VERSION,
            table,
            holds=copied == expected,
            message=f"copied {copied} of {expected} rows into the recreated table",
        )

    async def _require_timestamps_canonical(self, target_version: int) -> None:
        """Raise :class:`CoreMigrationError` while a covered value could still be rewritten.

        Reads the values still without the canonical shape straight from the
        columns, independently of :meth:`_normalise_timestamp_column`'s own
        bookkeeping, so it also holds when the rewrite never ran. A value that
        cannot be read as an ISO-8601 instant stays accepted: the step leaves it
        untouched on purpose.

        Args:
            target_version: The core schema version the calling step targets.

        Raises:
            CoreMigrationError: If a covered column still holds a value that
                can be read as an instant but lacks the canonical shape.

        """
        globs = (_CANONICAL_WHOLE_SECOND_GLOB, _CANONICAL_FRACTION_GLOB, _ZERO_FRACTION_GLOB)
        for table, columns in _CANONICAL_TIMESTAMP_COLUMNS:
            if not await self._table_exists(table):
                continue
            for column in columns:
                cursor = await self._core._db.execute(
                    f"SELECT {column} FROM {table} "  # noqa: S608 - fixed identifiers
                    f"WHERE {_not_canonical_condition(column)}",
                    globs,
                )
                readable = 0
                while rows := await cursor.fetchmany(_TIMESTAMP_NORMALISATION_BATCH_SIZE):
                    readable += sum(
                        1 for row in rows if canonical_timestamp_or_none(row[0]) is not None
                    )
                self._require_data(
                    target_version,
                    f"{table}.{column}",
                    holds=readable == 0,
                    message=f"still holds {readable} values that can be read as an instant",
                )

    async def _add_column_if_absent(self, table: str, column: str, column_type: str) -> None:
        """Idempotently add ``column`` to ``table`` when it is not already present.

        Guards on current presence and tolerates only the duplicate-column error
        (the idempotent re-run signal); any other DDL failure propagates so a
        genuine failure is never silently recorded as a completed migration.

        Args:
            table: The table to alter. Must already exist.
            column: The column name to add.
            column_type: The SQLite column type and constraints, e.g. ``"TEXT"``
                or ``"INTEGER NOT NULL DEFAULT 0"``.

        """
        if await self._column_exists(table, column):
            return
        try:
            await self._core._db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")
        except aiosqlite.OperationalError as exc:
            # Tolerate ONLY the exact "duplicate column name: <column>" signal for
            # THIS column (a concurrent add after the presence guard passed). The
            # SQLite message ends with the column name, so an exact (whole-message)
            # match avoids a prefix collision — a duplicate-column error for a
            # different column (e.g. ``<column>_extra``) is NOT a substring match
            # and propagates, so a genuine DDL failure is never silently recorded
            # as a completed migration.
            expected = f"duplicate column name: {column}".lower()
            if str(exc).strip().lower() != expected:
                raise

    async def _purge_orphan_children(self) -> None:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Delete orphan rows whose parent thought no longer exists.

        Runs before FK enablement so the constraint can be added
        without rejecting existing-but-invalid data. Counts of removed
        rows are intentionally not surfaced: orphans are bugs by
        definition and the migration runs once. Tables
        absent from a partial bootstrap are skipped.
        """
        if await self._table_exists("edge"):
            await self._core._db.execute(
                "DELETE FROM edge "
                "WHERE from_thought_id NOT IN (SELECT thought_id FROM thought) "
                "   OR to_thought_id   NOT IN (SELECT thought_id FROM thought)",
            )
        if await self._table_exists("embedding"):
            # Unconditional on owner_id: the FK does not branch on
            # owner_type, so any owner_id that fails to resolve to a
            # thought is an orphan against the new constraint
            # regardless of the (case-variant) owner_type value.
            await self._core._db.execute(
                "DELETE FROM embedding WHERE owner_id NOT IN (SELECT thought_id FROM thought)",
            )
        if await self._table_exists("action"):
            await self._core._db.execute(
                "DELETE FROM action "
                "WHERE source_thought_id NOT IN (SELECT thought_id FROM thought)",
            )

    async def _recreate_edge_with_fk(self) -> None:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Recreate ``edge`` with FK + CASCADE on both endpoints."""
        expected = await self._count("SELECT COUNT(*) FROM edge")
        await self._core._db.execute(
            "CREATE TABLE edge_new ("
            "  edge_id           TEXT PRIMARY KEY,"
            "  from_thought_id   TEXT NOT NULL,"
            "  to_thought_id     TEXT NOT NULL,"
            "  edge_type         TEXT NOT NULL,"
            "  weight            REAL NOT NULL DEFAULT 0.5,"
            "  created_cycle     INTEGER NOT NULL DEFAULT 0,"
            "  source            TEXT NOT NULL DEFAULT 'EXPERIENCE',"
            "  decay_multiplier  REAL NOT NULL DEFAULT 1.0,"
            "  UNIQUE(from_thought_id, to_thought_id, edge_type),"
            "  FOREIGN KEY (from_thought_id) REFERENCES thought(thought_id) ON DELETE CASCADE,"
            "  FOREIGN KEY (to_thought_id)   REFERENCES thought(thought_id) ON DELETE CASCADE"
            ")",
        )
        await self._require_table(_FK_RECREATE_TARGET_VERSION, "edge_new")
        await self._core._db.execute(
            "INSERT INTO edge_new SELECT "
            "  edge_id, from_thought_id, to_thought_id, edge_type, weight, "
            "  created_cycle, source, decay_multiplier "
            "FROM edge",
        )
        await self._require_rows_copied("edge", "edge_new", expected)
        await self._core._db.execute("DROP TABLE edge")
        await self._require_table_dropped(_FK_RECREATE_TARGET_VERSION, "edge")
        await self._core._db.execute("ALTER TABLE edge_new RENAME TO edge")
        await self._require_table(_FK_RECREATE_TARGET_VERSION, "edge")
        await self._core._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_edge_type_from ON edge(edge_type, from_thought_id)",
        )

    async def _recreate_embedding_with_fk(self) -> None:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Recreate ``embedding`` with FK + CASCADE on ``owner_id``.

        The polymorphic ``owner_type`` column is preserved for forward
        compatibility, but every persisted embedding currently uses
        ``owner_type='THOUGHT'`` so the FK targets ``thought`` directly.
        """
        expected = await self._count("SELECT COUNT(*) FROM embedding")
        await self._core._db.execute(
            "CREATE TABLE embedding_new ("
            "  embedding_id TEXT PRIMARY KEY,"
            "  owner_type   TEXT    NOT NULL,"
            "  owner_id     TEXT    NOT NULL,"
            "  model_name   TEXT    NOT NULL,"
            "  dimension    INTEGER NOT NULL,"
            "  vector_blob  BLOB    NOT NULL,"
            "  created_at   TEXT    NOT NULL,"
            "  FOREIGN KEY (owner_id) REFERENCES thought(thought_id) ON DELETE CASCADE"
            ")",
        )
        await self._require_table(_FK_RECREATE_TARGET_VERSION, "embedding_new")
        await self._core._db.execute("INSERT INTO embedding_new SELECT * FROM embedding")
        await self._require_rows_copied("embedding", "embedding_new", expected)
        await self._core._db.execute("DROP TABLE embedding")
        await self._require_table_dropped(_FK_RECREATE_TARGET_VERSION, "embedding")
        await self._core._db.execute("ALTER TABLE embedding_new RENAME TO embedding")
        await self._require_table(_FK_RECREATE_TARGET_VERSION, "embedding")

    async def _recreate_action_with_fk(self) -> None:
        # Write-lock classification: bucket 2 (schema bootstrap) -- see ensure_schema.
        """Recreate ``action`` with FK + CASCADE on ``source_thought_id``."""
        expected = await self._count("SELECT COUNT(*) FROM action")
        await self._core._db.execute(
            "CREATE TABLE action_new ("
            "  action_id           TEXT PRIMARY KEY,"
            "  source_thought_id   TEXT NOT NULL,"
            "  action_type         TEXT NOT NULL,"
            "  intent              TEXT NOT NULL,"
            "  status              TEXT NOT NULL DEFAULT 'PLANNED',"
            "  verification_status TEXT NOT NULL DEFAULT 'PENDING',"
            "  raw_metrics_json    TEXT,"
            "  FOREIGN KEY (source_thought_id) REFERENCES thought(thought_id) ON DELETE CASCADE"
            ")",
        )
        await self._require_table(_FK_RECREATE_TARGET_VERSION, "action_new")
        await self._core._db.execute("INSERT INTO action_new SELECT * FROM action")
        await self._require_rows_copied("action", "action_new", expected)
        await self._core._db.execute("DROP TABLE action")
        await self._require_table_dropped(_FK_RECREATE_TARGET_VERSION, "action")
        await self._core._db.execute("ALTER TABLE action_new RENAME TO action")
        await self._require_table(_FK_RECREATE_TARGET_VERSION, "action")
