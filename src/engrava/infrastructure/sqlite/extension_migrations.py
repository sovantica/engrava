"""Extension schema migration runner.

Applies SQL migration scripts declared in ``ExtensionManifest.schema_migrations``.

Every applied migration is recorded in the append-only
``extension_schema_migrations`` history table, keyed by extension name and
1-based ordinal index, storing the migration filename together with a content
checksum.  Pending work is derived from that history, and the recorded
filename/checksum of every already-applied migration is re-verified against the
current manifest on each run so that a renamed, reordered, inserted, or edited
earlier migration is rejected as historical drift *before* any migration runs.

The single-row-per-extension ``extension_schema_versions`` summary table is kept
up to date as a convenience lookup for the latest applied migration.

Several processes can open one database at once. With no transaction open on the
connection, every decision the runner makes (the bookkeeping setup, the history,
the summary, drift, downgrade and each pending migration) is taken under the write
lock, and each migration commits on its own; see
:meth:`ExtensionMigrationRunner.apply_pending`.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib.resources
import sqlite3
import time
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    import aiosqlite

    from engrava.domain.manifest import ExtensionManifest

from engrava.domain.exceptions import CorruptRecordError, ExtensionMigrationError
from engrava.infrastructure.exception_text import _exception_text
from engrava.infrastructure.sqlite.contention import ContentionBudget

_CHECKSUM_ALGORITHM = "sha256"


def _stored_text(value: object, storage_class: object, *, extension_name: str, column: str) -> str:
    """Return a bookkeeping value that must have been stored as TEXT, as ``str``.

    The reader selects ``typeof()`` beside each value. Anything stored in another class
    (a BLOB holding the right ASCII bytes, say) is corrupt history and is refused, as
    it was refused when such a value could never equal the text it stood for. TEXT that a
    ``bytes`` text factory returned as bytes is decoded strictly: invalid UTF-8 is an
    error, never a replacement character that could match a manifest's name.

    Args:
        value: The value as the connection returned it.
        storage_class: ``typeof(value)`` as SQLite reports it.
        extension_name: The extension whose history is read, for the error.
        column: The column, for the error.

    Returns:
        The text.

    Raises:
        ExtensionMigrationError: If the value is not TEXT, or is not valid UTF-8.

    """
    if isinstance(storage_class, bytes):
        storage_class = storage_class.decode("ascii")
    if storage_class != "text":
        msg = (
            f"Corrupt migration bookkeeping: {column} is stored as {storage_class}, not TEXT.  "
            f"The bookkeeping is corrupt; refusing to proceed."
        )
        raise ExtensionMigrationError(extension_name, msg)
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError as exc:
            msg = (
                f"Corrupt migration bookkeeping: {column} is not valid UTF-8.  Refusing to proceed."
            )
            raise ExtensionMigrationError(extension_name, msg) from exc
    return str(value)


# Leading keywords of statements that manage transaction or savepoint state.
# Extension migrations are pure schema/data changes; the runner owns the
# transaction, so a migration that opens/commits one would subvert the
# per-migration savepoint that guarantees atomic application.  These are
# rejected during preparation, before any statement runs.
_TRANSACTION_CONTROL_KEYWORDS = frozenset(
    {"BEGIN", "COMMIT", "END", "ROLLBACK", "SAVEPOINT", "RELEASE"}
)


def _checksum(sql: str) -> str:
    """Return a stable content checksum for a migration file's SQL text.

    The digest is taken over the *decoded* SQL string returned by
    :func:`_read_migration_sql` (UTF-8 with any leading BOM stripped), not over
    the raw file bytes.  This is deliberately a **semantic-content** fingerprint,
    not a byte-exact file identity: a BOM toggle or a CRLF/LF/CR line-ending
    change does not alter the checksum.  That tolerates cosmetic cross-platform
    differences (for example a Windows checkout with ``core.autocrlf``) while
    still detecting any change to the SQL content itself.

    Args:
        sql: The full decoded SQL text of a migration file.

    Returns:
        An algorithm-prefixed hex digest (``"sha256:<hex>"``) usable for exact
        string comparison against a previously recorded checksum.

    """
    digest = hashlib.sha256(sql.encode("utf-8")).hexdigest()
    return f"{_CHECKSUM_ALGORITHM}:{digest}"


class _UnsupportedMigrationSQLError(ValueError):
    """Raised when a migration file cannot be split into terminated statements.

    Signals a structurally unsupported migration shape (an unclosed
    ``BEGIN...END`` block, an unterminated string literal, an unclosed block
    comment, or a final statement missing its terminating semicolon).  The
    runner translates this into a typed :class:`ExtensionMigrationError` before
    any statement of the offending file is applied.
    """


def _consume_quoted(sql: str, start: int, quote: str) -> tuple[int, bool]:
    """Return the index just past a quoted string or identifier.

    SQLite escapes a closing quote by doubling it (``''``, ``""`` or backticks);
    backslashes are *not* escape characters.  An unterminated quote consumes to
    the end of the input.

    Args:
        sql: Full SQL text being scanned.
        start: Index of the opening quote character in *sql*.
        quote: The quote character (``'``, ``"`` or a backtick).

    Returns:
        ``(next_index, terminated)`` where ``next_index`` is the index
        immediately after the closing quote (or ``len(sql)`` when the quote is
        never closed) and ``terminated`` is ``True`` only when a closing quote
        was found.

    """
    n = len(sql)
    i = start + 1
    while i < n:
        if sql[i] == quote:
            if i + 1 < n and sql[i + 1] == quote:
                i += 2  # doubled quote — an escaped literal quote, not a close
                continue
            return (i + 1, True)
        i += 1
    return (n, False)


def _scan_non_statement_region(sql: str, i: int) -> tuple[int, bool, bool] | None:
    """Scan a comment or quoted region starting at *i*, if one begins there.

    Recognises ``--`` line comments, ``/* */`` block comments, single-quoted
    strings, double-quoted / backtick identifiers and ``[...]`` bracket
    identifiers — the regions whose contents (including any semicolons) must not
    be treated as statement text or boundaries.

    Args:
        sql: Full SQL text being scanned.
        i: Current scan index into *sql*.

    Returns:
        ``(next_index, is_content, terminated)`` when a region begins at *i* —
        where ``next_index`` is the first index past the region, ``is_content``
        is ``True`` for quoted literals/identifiers (real statement content) and
        ``False`` for comments, and ``terminated`` is ``True`` unless the region
        runs to end-of-input without its closing delimiter.  A ``--`` line
        comment is always terminated (end-of-input closes it).  ``None`` when no
        such region begins at *i*.

    """
    n = len(sql)
    ch = sql[i]
    if ch == "-" and i + 1 < n and sql[i + 1] == "-":  # line comment
        newline = sql.find("\n", i + 2)
        return (n, False, True) if newline == -1 else (newline + 1, False, True)
    if ch == "/" and i + 1 < n and sql[i + 1] == "*":  # block comment
        close = sql.find("*/", i + 2)
        return (n, False, False) if close == -1 else (close + 2, False, True)
    if ch in ("'", '"', "`"):  # string literal or quoted identifier
        next_index, terminated = _consume_quoted(sql, i, ch)
        return (next_index, True, terminated)
    if ch == "[":  # bracket-quoted identifier (no nesting/escape in SQLite)
        close = sql.find("]", i + 1)
        return (n, True, False) if close == -1 else (close + 1, True, True)
    return None


def _leading_keyword(statement: str) -> str:
    """Return the uppercased leading SQL keyword of *statement*.

    Leading whitespace and comments are skipped so the first executable token is
    returned.  An empty string is returned when the statement begins with a
    non-keyword token (for example a quoted identifier).

    Args:
        statement: A single SQL statement, possibly comment-prefixed.

    Returns:
        The first keyword token uppercased, or ``""`` when none is present.

    """
    n = len(statement)
    i = 0
    while i < n:
        ch = statement[i]
        if ch.isspace() or ch == "\ufeff":  # whitespace or a stray BOM
            i += 1
            continue
        region = _scan_non_statement_region(statement, i)
        if region is not None and not region[1]:  # a comment region — skip it
            i = region[0]
            continue
        break
    end = i
    while end < n and (statement[end].isalpha() or statement[end] == "_"):
        end += 1
    return statement[i:end].upper()


def _split_sql_statements(sql: str) -> list[str]:
    """Split *sql* into individual, complete SQLite statements.

    The splitter is SQLite-aware: it skips semicolons inside single-quoted
    strings, double-quoted / backtick / bracket identifiers, ``--`` line
    comments and ``/* */`` block comments, and treats a compound
    ``BEGIN ... END`` trigger body as a single statement (its internal
    semicolons are not statement terminators).  Statement boundaries are
    confirmed with :func:`sqlite3.complete_statement` so that trigger bodies are
    handled exactly as SQLite parses them.

    Every statement must be terminated by a semicolon.  Any trailing content
    that is not so terminated — an unclosed ``BEGIN...END`` block, an
    unterminated string literal, an unclosed block comment mid-statement, or a
    final statement missing its ``;`` — is an unsupported shape and is rejected
    before any statement is returned.

    Args:
        sql: SQL text that may contain multiple ``';'``-separated statements.

    Returns:
        Non-empty list of individual SQL statement strings (each including its
        terminating semicolon).  Whitespace- and comment-only fragments are
        discarded.

    Raises:
        _UnsupportedMigrationSQLError: If the text ends with an unterminated or
            otherwise unsupported statement.

    """
    statements: list[str] = []
    stmt_start = 0
    content_since_emit = False
    i = 0
    n = len(sql)

    while i < n:
        region = _scan_non_statement_region(sql, i)
        if region is not None:
            next_index, is_content, terminated = region
            if not terminated:
                kind = "string literal or quoted identifier" if is_content else "block comment"
                msg = f"unsupported migration SQL: unterminated {kind}."
                raise _UnsupportedMigrationSQLError(msg)
            content_since_emit = content_since_emit or is_content
            i = next_index
            continue

        ch = sql[i]
        if ch == ";":
            candidate = sql[stmt_start : i + 1]
            if sqlite3.complete_statement(candidate):
                if content_since_emit:
                    statements.append(candidate.strip())
                stmt_start = i + 1
                content_since_emit = False
            # Otherwise the semicolon closes a statement inside a compound
            # ``BEGIN...END`` body — keep scanning for the real boundary.
            i += 1
            continue

        if not ch.isspace():
            content_since_emit = True
        i += 1

    if content_since_emit:
        remainder = sql[stmt_start:].strip()
        msg = (
            "unsupported migration SQL: the file ends with a statement that is "
            "not terminated by a semicolon (an unclosed 'BEGIN...END' block or a "
            f"missing ';'): {remainder[:120]!r}"
        )
        raise _UnsupportedMigrationSQLError(msg)

    return statements


#: The two bookkeeping tables the runner keeps.
_BOOKKEEPING_TABLES = frozenset({"extension_schema_migrations", "extension_schema_versions"})

_SQL_ENSURE_VERSIONS_TABLE = """\
CREATE TABLE IF NOT EXISTS extension_schema_versions (
    extension_name    TEXT PRIMARY KEY,
    version           INTEGER NOT NULL DEFAULT 0,
    applied_at        REAL NOT NULL,
    migration_file    TEXT,
    extension_version TEXT
)"""

_SQL_ENSURE_HISTORY_TABLE = """\
CREATE TABLE IF NOT EXISTS extension_schema_migrations (
    extension_name    TEXT NOT NULL,
    migration_index   INTEGER NOT NULL,
    migration_file    TEXT NOT NULL,
    checksum          TEXT NOT NULL,
    applied_at        REAL NOT NULL,
    extension_version TEXT,
    PRIMARY KEY (extension_name, migration_index)
)"""

_SQL_UPSERT_VERSION = """\
INSERT INTO extension_schema_versions
    (extension_name, version, applied_at, migration_file, extension_version)
VALUES (?, ?, ?, ?, ?)
ON CONFLICT(extension_name) DO UPDATE SET
    version           = excluded.version,
    applied_at        = excluded.applied_at,
    migration_file    = excluded.migration_file,
    extension_version = excluded.extension_version"""

_SQL_INSERT_HISTORY = """\
INSERT INTO extension_schema_migrations
    (extension_name, migration_index, migration_file, checksum, applied_at, extension_version)
VALUES (?, ?, ?, ?, ?, ?)"""


@dataclass(frozen=True)
class _AppliedMigration:
    """A single recorded entry from the append-only migration history.

    Attributes:
        index: 1-based ordinal position of the migration in filename-sort order.
        migration_file: Basename recorded when the migration was applied.
        checksum: Algorithm-prefixed content checksum recorded at apply time.

    """

    index: int
    migration_file: str
    checksum: str


@dataclass(frozen=True)
class _PreparedMigration:
    """A pending migration whose SQL has been read, checksummed and split.

    Attributes:
        index: 1-based ordinal position assigned to this migration.
        basename: Basename of the migration file.
        checksum: Content checksum to record on successful application.
        statements: Individual, terminated SQL statements to execute in order.

    """

    index: int
    basename: str
    checksum: str
    statements: list[str]


@dataclass(frozen=True)
class _LegacyAdoption:
    """The history a legacy summary row would be adopted as, read and checksummed.

    Attributes:
        baseline: One entry per migration the legacy summary records as applied.
        applied_at: The legacy row's ``applied_at``.
        extension_version: The legacy row's ``extension_version``, if it has one.

    """

    baseline: list[_AppliedMigration]
    applied_at: float
    extension_version: str | None


@dataclass(frozen=True)
class MigrationStatus:
    """What a set of manifests still has to apply to a database, read without writing.

    Attributes:
        pending: Basenames of the migration files that ``apply_pending`` would
            apply, in manifest order and then file order.
        adoption_pending: Whether a legacy summary row would be adopted as
            history (its migrations are recorded as applied but no history row
            exists yet). Adopting writes the history, so a read leaves it to the
            next write.

    """

    pending: tuple[str, ...]
    adoption_pending: bool


def _read_migration_sql(manifest: ExtensionManifest, path: Path) -> str:
    """Resolve *path* and return its SQL content.

    Resolution order:

    1. Absolute path → used as-is (developer / CI escape hatch).
    2. ``manifest.package_root`` is set → joined with ``package_root``.
    3. Default → resolved via ``importlib.resources.files`` for the
       top-level package that contains ``manifest.hooks_class``.

    Args:
        manifest: Extension manifest that declares the migration.
        path: Path to the migration SQL file (may be relative).

    The file is decoded as UTF-8 with a leading byte-order mark stripped
    (``utf-8-sig``), so a BOM cannot prefix — and thereby hide the leading
    keyword of — the first statement.

    Returns:
        SQL text content of the migration file.

    Raises:
        ExtensionMigrationError: If the path cannot be resolved (hooks class
            lives in a non-installable module), the file cannot be read, or its
            content is not valid UTF-8.

    """
    if path.is_absolute():
        try:
            return path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            msg = f"Cannot read migration file {str(path)!r}: {exc}"
            raise ExtensionMigrationError(manifest.name, msg, migration_file=path.name) from exc

    if manifest.package_root is not None:
        resolved = manifest.package_root / path
        try:
            return resolved.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            msg = f"Cannot read migration file {str(resolved)!r}: {exc}"
            raise ExtensionMigrationError(manifest.name, msg, migration_file=path.name) from exc

    top_level = manifest.hooks_class.__module__.partition(".")[0]
    if top_level in ("__main__", "", "builtins"):
        msg = (
            f"Cannot resolve relative migration path {str(path)!r}: "
            f"manifest for {manifest.name!r} has hooks_class in module "
            f"{manifest.hooks_class.__module__!r}, which is not an installable "
            f"package.  Provide an absolute Path or set manifest.package_root "
            f"to the directory that contains your migration files."
        )
        raise ExtensionMigrationError(manifest.name, msg, migration_file=path.name)

    try:
        traversable = importlib.resources.files(top_level).joinpath(str(path))
        return traversable.read_text(encoding="utf-8-sig")
    except CorruptRecordError:
        # Locating a package imports it, which runs extension code.
        raise
    except Exception as exc:
        msg = (
            f"Cannot read migration file {str(path)!r} from package {top_level!r}: "
            f"{_exception_text(exc)}"
        )
        raise ExtensionMigrationError(manifest.name, msg, migration_file=path.name) from exc


def _setup_step(manifest: ExtensionManifest) -> str:
    """Name the bookkeeping and history checks of *manifest*, for a lock-timeout error."""
    return f"extension migration setup for {manifest.name!r}"


async def _read(
    db: aiosqlite.Connection,
    sql: str,
    params: tuple[object, ...] | None = None,
    *,
    budget: ContentionBudget | None = None,
    step: str = "",
) -> aiosqlite.Cursor:
    """Execute one read statement, as a budgeted attempt of its own when given a budget.

    Every statement outside a transaction is bounded and accounted for by itself:
    a helper that reads several must not share one attempt between them, because
    each statement would then keep the busy timeout cut before the first.

    Args:
        db: Open connection.
        sql: The statement.
        params: Its parameters, or ``None`` for a statement without any.
        budget: The open's contention budget, or ``None`` to run the statement
            once with the connection's own busy timeout (inside a locked unit,
            where the lock is already held).
        step: Names the work, for the error raised when the budget is spent.

    Returns:
        The statement's cursor.

    """
    if budget is None:
        return await (db.execute(sql) if params is None else db.execute(sql, params))
    return await budget.run(
        step,
        lambda: db.execute(sql) if params is None else db.execute(sql, params),
        db=db,
    )


@dataclass
class _WorkerOutcome:
    """Whether one statement succeeded on a connection's worker thread, recorded there."""

    succeeded: bool = False


def _settle(finished: asyncio.Future[None]) -> None:
    """Mark *finished* done, on its loop; nothing else ever completes it."""
    if not finished.done():
        finished.set_result(None)


async def _run_to_completion(
    db: aiosqlite.Connection, sql: str
) -> tuple[bool, asyncio.CancelledError | None]:
    """Run one statement on *db*'s worker thread and wait until it has run, however cancelled.

    The statement is queued before this coroutine first suspends, so once it is called the
    statement runs. Whether it succeeded is recorded on the worker thread itself, and its end
    is announced on a future only this function holds, so neither a cancelled task nor a
    cancelled statement future (``asyncio.run`` cancels both at shutdown) can lose it.

    Args:
        db: Open connection.
        sql: The statement.

    Returns:
        Whether the statement succeeded, and the last cancellation that reached this task
        while it waited, or ``None``.

    Raises:
        sqlite3.Error: The statement's failure, when no cancellation reached the task.
        ValueError: If *db* is closed; nothing was queued then.

    """
    loop = asyncio.get_running_loop()
    finished: asyncio.Future[None] = loop.create_future()
    outcome = _WorkerOutcome()

    def run_and_record() -> None:
        try:
            db._conn.execute(sql)  # noqa: SLF001 -- on the worker thread that owns it
            outcome.succeeded = True
        finally:
            # A loop that is already closed has no one left waiting.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_settle, finished)

    cancellation: asyncio.CancelledError | None = None
    try:
        # aiosqlite's private _execute is untyped; it queues the callable on the worker. A
        # failure it raises comes after the worker settled ``finished``.
        await db._execute(run_and_record)  # type: ignore[no-untyped-call]  # noqa: SLF001
    except asyncio.CancelledError as exc:
        cancellation = exc
    while not finished.done():
        try:
            await asyncio.shield(finished)
        except asyncio.CancelledError as exc:
            cancellation = exc
    return outcome.succeeded, cancellation


@contextlib.asynccontextmanager
async def read_transaction(db: aiosqlite.Connection) -> AsyncIterator[None]:
    """Hold a deferred transaction on *db* for the body, and end it before leaving.

    The one owner of the read transaction the status check and the configured read's
    preflight open. Whether ``BEGIN`` started a transaction is the outcome recorded on
    the connection's worker thread, never the state of an asyncio task, so it holds when
    the task, or the statement's own future, is cancelled while ``BEGIN`` is queued or
    running, and at event-loop shutdown. A transaction this call started is rolled back
    on every way out: normal completion, an error in the body, and a cancellation at any
    point, including during the final ``ROLLBACK``. The rollback is awaited to the end
    however often the task is cancelled meanwhile, and the cancellation is raised after
    it, so the next call on *db* always finds no transaction of this one open.

    A ``BEGIN`` that fails (a transaction is already open, or one queued ahead of this
    ``BEGIN`` started first) started nothing: that transaction is not this call's, and it
    is never rolled back.

    The waits for ``BEGIN`` and ``ROLLBACK`` are bounded only by the statements
    themselves: SQLite's busy timeout bounds a wait for a lock, and nothing here adds a
    deadline of its own.

    Args:
        db: Open connection, used by nothing else while the call runs.

    Yields:
        Nothing; the body runs inside the transaction.

    Raises:
        sqlite3.Error: If ``BEGIN`` fails (nothing is rolled back then), or if the
            closing ``ROLLBACK`` fails after a body that succeeded.
        asyncio.CancelledError: A cancellation that reached the call, once the
            transaction it started is ended.

    """
    began, cancellation = await _run_to_completion(db, "BEGIN")
    if cancellation is not None:
        if began:
            await _end_read_transaction(db, body_failed=True)
        raise cancellation
    try:
        yield
    except BaseException:
        await _end_read_transaction(db, body_failed=True)
        raise
    await _end_read_transaction(db, body_failed=False)


async def _end_read_transaction(db: aiosqlite.Connection, *, body_failed: bool) -> None:
    """Roll back the transaction :func:`read_transaction` started, and wait until it is ended.

    Args:
        db: The connection the transaction is open on.
        body_failed: Whether the body raised, or the call was cancelled before it ran.
            A rollback that fails then is not reported, so the error already on its
            way is the one to see.

    Raises:
        asyncio.CancelledError: A cancellation that arrived while the rollback ran,
            once it has run.
        sqlite3.Error: The rollback's failure after a body that succeeded.

    """
    cancellation: asyncio.CancelledError | None = None
    try:
        _ended, cancellation = await _run_to_completion(db, "ROLLBACK")
    except sqlite3.Error:
        if not body_failed:
            raise
    if cancellation is not None:
        raise cancellation


class ExtensionMigrationRunner:
    """Applies pending SQL migration files declared in an ``ExtensionManifest``.

    Migrations are executed in filename-sort order (convention:
    ``NNN_slug.sql``, e.g. ``001_initial.sql``, ``002_add_tags.sql``).

    Each successfully applied migration is appended to the append-only
    ``extension_schema_migrations`` history table (extension name, 1-based
    ordinal index, filename, content checksum).  Pending work is the suffix of
    the manifest's migration list beyond the recorded history.  Before applying
    anything, the runner re-verifies that every already-applied migration still
    matches its recorded filename and checksum, rejecting historical drift with
    a typed :class:`ExtensionMigrationError`.

    A database written by an older engrava build tracks only the
    ``extension_schema_versions`` summary row.  On first run under this build the
    runner adopts that recorded version as the history baseline, computing the
    current checksums of the already-applied files (no prior checksum exists to
    verify against — drift on those files becomes detectable only from this
    point forward).

    Both the history table and the summary table are created on first use if
    absent (idempotent DDL), so the bookkeeping schema upgrade is self-applying
    and safe to re-run.

    Typical usage::

        runner = ExtensionMigrationRunner()
        await runner.apply_pending(manifest, db)

    Args:
        budget: The contention budget of the open this runner belongs to, so
            that waiting for a peer's write lock is bounded across every
            manifest of one open. ``None`` gives each ``apply_pending`` call a
            budget of its own.

    """

    def __init__(self, budget: ContentionBudget | None = None) -> None:
        self._budget = budget

    async def apply_pending(
        self,
        manifest: ExtensionManifest,
        db: aiosqlite.Connection,
    ) -> None:
        """Apply any pending migrations for *manifest* against *db*.

        **With no transaction open on *db* (the normal open)** an open that has
        nothing to do takes no write lock: reads outside any transaction (each
        retried under the open's contention budget while it is busy) find the
        history complete and matching the manifest, and the call returns. Any
        other finding, or a read that cannot decide, falls through to the locked
        path. There every decision is made under the write lock, so two
        processes that open one database with the same pending migrations both
        succeed and every migration runs once. Each of these takes
        ``BEGIN IMMEDIATE`` through the open's contention budget, reads inside
        it and commits on its own:

        * the bookkeeping setup, which commits on its own so the tables stay
          whatever a later check or migration does;
        * the preflight: the history load, the summary cross-check (or the
          legacy adoption), the downgrade check and the drift check;
        * each pending migration, which re-validates all of that against the
          state it finds under its own lock, skips the migration if a peer
          already applied it, and otherwise applies it and appends its history
          row and summary row.

        A migration commits as it is applied, so the prefix that succeeded
        stays durable when a later migration fails or is cancelled; no
        transaction or lock is left on the connection then. A lock held by a
        peer past the contention budget raises ``WriteContentionError`` naming
        the migration, with nothing left open.

        **With a transaction already open on *db*** the migrations run inside
        it, each in its own savepoint, and each commits the caller's
        transaction as it completes. Normal opens pass none.

        Args:
            manifest: Extension manifest with ``schema_migrations`` paths.
            db: An open aiosqlite connection (core schema already applied).

        Raises:
            ExtensionMigrationError: On historical drift (a recorded migration's
                filename or checksum no longer matches the manifest), corrupt or
                duplicate migration filenames, a summary/history bookkeeping
                mismatch, downgrade detection, an unsupported/unterminated or
                transaction-control migration SQL shape, SQL execution failure
                (the migration is rolled back so the database is left unchanged),
                or an unresolvable relative path.
            WriteContentionError: When a peer holds the write lock past the
                open's contention budget.
            asyncio.CancelledError: If cancelled while a migration step is
                running. The step is rolled back first, exactly as for a SQL
                execution failure, and the cancellation then propagates
                unwrapped so the caller's own cancellation handling still runs.

        """
        if self._budget is not None:
            await self._apply_pending(manifest, db, self._budget)
            return
        # No open to share a budget with: this call has one of its own, and puts
        # the connection's busy timeout back when it ends.
        budget = ContentionBudget()
        try:
            await self._apply_pending(manifest, db, budget)
        finally:
            await budget.restore()

    async def _apply_pending(
        self,
        manifest: ExtensionManifest,
        db: aiosqlite.Connection,
        budget: ContentionBudget,
    ) -> None:
        """Run :meth:`apply_pending` under *budget*; see there for the contract."""
        in_caller_transaction = db.in_transaction
        if not manifest.schema_migrations:
            # An extension that ships no migrations manages nothing here — but a
            # database that already recorded applied migrations for it is a
            # downgrade (every migration file removed) that must not pass
            # silently.  Never create bookkeeping tables just to no-op.
            if in_caller_transaction:
                recorded = await self._recorded_migration_count(db, manifest.name)
            else:
                recorded = await self._recorded_migration_count(
                    db, manifest.name, budget=budget, step=_setup_step(manifest)
                )
            if recorded > 0:
                raise ExtensionMigrationError(manifest.name, _downgrade_message(recorded, 0))
            return

        sorted_files = sorted(manifest.schema_migrations, key=lambda p: p.name)
        total = len(sorted_files)
        self._reject_duplicate_filenames(manifest, sorted_files)

        if in_caller_transaction:
            await self._ensure_bookkeeping(db)
            applied = await self._read_state(
                db, manifest, sorted_files, total, commit_adoption=True
            )
            for step in self._prepare_pending(manifest, sorted_files, len(applied)):
                await self._apply_step(db, manifest, step)
                await db.commit()
            return

        # Nothing to do: reads outside any transaction (each a budgeted attempt of
        # its own) find every migration recorded, and no write lock is taken. A
        # read that finds anything else falls through to the locked units, which
        # read the state again.
        if await self._is_up_to_date(db, manifest, sorted_files, total, budget):
            return

        # The bookkeeping setup commits on its own, ahead of the checks: the
        # tables stay when a later check, an adoption or a migration fails.
        await budget.write_unit(db, _setup_step(manifest), partial(self._ensure_bookkeeping, db))
        applied = await budget.write_unit(
            db,
            _setup_step(manifest),
            partial(self._read_state, db, manifest, sorted_files, total, commit_adoption=False),
        )
        for step in self._prepare_pending(manifest, sorted_files, len(applied)):
            await budget.write_unit(
                db,
                f"extension migration {step.basename!r} of {manifest.name!r}",
                partial(self._apply_step_under_lock, db, manifest, sorted_files, total, step),
            )

    async def status(
        self,
        db: aiosqlite.Connection,
        manifests: Sequence[ExtensionManifest],
    ) -> MigrationStatus:
        """Report what :meth:`apply_pending` would do for *manifests*, writing nothing.

        Needs exclusive use of *db* for the duration of the call: another task issuing
        statements on the same connection meanwhile can end or replace its transaction.

        Runs inside the caller's read transaction when *db* has one open, and
        otherwise inside a deferred read transaction of its own
        (:func:`read_transaction`), which is ended before the call returns on every
        way out, a cancellation during ``BEGIN`` or the final ``ROLLBACK`` and
        event-loop shutdown included. It runs the same reads and validation
        :meth:`apply_pending` runs before its first write: discovery of the
        declared files, duplicate filenames, the history and summary cross-check,
        legacy adoption detection, downgrade and drift detection, and the
        validation of every pending file (readable, valid UTF-8, terminated
        statements, no transaction control).

        Manifests that share an extension name are checked in order, each against
        the state the writer would leave after the earlier ones: the history an
        earlier manifest would adopt or append is carried in memory into the
        check of the next, so two manifests that pass alone but conflict together
        raise the error ``apply_pending`` raises for them, and identical
        declarations pass.

        These guarantees hold for a connection whose ``text_factory`` is the default
        ``str`` or ``bytes``. A callable factory that transforms text (normalisation,
        replacement) is not covered: with one, this check and the writer can disagree,
        and damaged bookkeeping can pass both.

        Args:
            db: Open connection.
            manifests: The manifests in the order the store applies them.

        Returns:
            The pending migration files and whether a legacy adoption is pending.

        Raises:
            ExtensionMigrationError: For anything ``apply_pending`` rejects before
                it writes (a corrupt or inconsistent bookkeeping, a downgrade,
                drift, an unreadable or unsupported pending file).

        """
        if db.in_transaction:
            return await self._status(db, manifests)
        async with read_transaction(db):
            return await self._status(db, manifests)

    async def _status(
        self,
        db: aiosqlite.Connection,
        manifests: Sequence[ExtensionManifest],
    ) -> MigrationStatus:
        """Run :meth:`status` inside the transaction already open on *db*."""
        # SQLite resolves the writer's table references without regard to case, so presence
        # is probed the same way, and by count so that no text decoding is involved.
        tables = {name for name in sorted(_BOOKKEEPING_TABLES) if await self._has_table(db, name)}
        # The history each extension name would hold after the manifests checked so far.
        carried: dict[str, list[_AppliedMigration]] = {}
        pending: list[str] = []
        adoption_pending = False
        for manifest in manifests:
            if not manifest.schema_migrations:
                if manifest.name in carried:
                    recorded = len(carried[manifest.name])
                else:
                    recorded = await self._recorded_migration_count(db, manifest.name)
                if recorded > 0:
                    raise ExtensionMigrationError(manifest.name, _downgrade_message(recorded, 0))
                continue
            sorted_files = sorted(manifest.schema_migrations, key=lambda p: p.name)
            total = len(sorted_files)
            self._reject_duplicate_filenames(manifest, sorted_files)
            if manifest.name in carried:
                applied = carried[manifest.name]
                self._check_applied(manifest, sorted_files, total, applied)
            else:
                applied, adopted = await self._read_state_without_writing(
                    db, manifest, sorted_files, total, tables
                )
                adoption_pending = adoption_pending or adopted
            steps = self._prepare_pending(manifest, sorted_files, len(applied))
            pending.extend(step.basename for step in steps)
            carried[manifest.name] = [
                *applied,
                *(
                    _AppliedMigration(
                        index=step.index, migration_file=step.basename, checksum=step.checksum
                    )
                    for step in steps
                ),
            ]
        return MigrationStatus(pending=tuple(pending), adoption_pending=adoption_pending)

    @staticmethod
    async def _has_table(db: aiosqlite.Connection, name: str) -> bool:
        """Whether a table or view called *name* exists, by SQLite's rule for identifiers.

        The writer reads these relations by name, so a view that stands in for the
        history table is read as it would be there, and case does not matter.
        """
        cursor = await db.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type IN ('table', 'view') "
            "AND name = ? COLLATE NOCASE",
            (name,),
        )
        row = await cursor.fetchone()
        return bool(row and row[0])

    async def _read_state_without_writing(
        self,
        db: aiosqlite.Connection,
        manifest: ExtensionManifest,
        sorted_files: list[Path],
        total: int,
        tables: set[str],
    ) -> tuple[list[_AppliedMigration], bool]:
        """Read and check what is recorded for *manifest*, as :meth:`_read_state` does.

        The same reads and checks, for a database whose bookkeeping tables may
        not exist yet and which must not be written: an absent table reads as an
        empty one, and a legacy summary row is planned as an adoption, never
        recorded.

        Args:
            db: Open connection.
            manifest: Extension manifest under migration.
            sorted_files: Migration paths in filename-sort order.
            total: Number of migration files the manifest declares.
            tables: The bookkeeping tables the database holds.

        Returns:
            The history the writer would hold after its checks, and whether it
            would have to adopt a legacy summary row to get it.

        Raises:
            ExtensionMigrationError: On a bookkeeping mismatch, a downgrade or
                historical drift.

        """
        applied, plan = await self._decide_state(
            db,
            manifest,
            sorted_files,
            total,
            has_history="extension_schema_migrations" in tables,
            has_summary="extension_schema_versions" in tables,
        )
        if plan is not None:
            applied = plan.baseline
        self._check_applied(manifest, sorted_files, total, applied)
        return applied, plan is not None

    async def _is_up_to_date(
        self,
        db: aiosqlite.Connection,
        manifest: ExtensionManifest,
        sorted_files: list[Path],
        total: int,
        budget: ContentionBudget,
    ) -> bool:
        """Whether every migration of *manifest* is already recorded, read without a lock.

        Reads outside any transaction, so it takes no write lock: in WAL mode it
        does not wait for a writer, and under a rollback-journal writer that holds
        the file exclusively a read can still wait, under *budget*. Each of its
        three statements is a budgeted attempt of its own, so that the waits
        SQLite absorbs inside them add up against the budget instead of each one
        keeping the timeout cut before the first. It is a fast path, never a
        decision to apply anything:
        ``True`` means there is nothing to do, and any other finding (the
        bookkeeping tables absent, no history so a legacy summary may need
        adopting, a summary that disagrees with the history, a migration still
        pending) is ``False``, which sends the caller to the locked units that
        read everything again.

        **Why a read outside a transaction can return ``True``.** Recorded
        migrations are never removed, so what is read here can only be behind
        the database, never ahead of it. A history that is complete when read is
        complete for good, and a recorded filename or checksum that disagrees
        with the manifest disagrees for good. The summary is read in a separate
        statement and may lag a peer that has just committed, so a disagreement
        there is not conclusive and is left to the locked path.

        Args:
            db: Open connection with no transaction open.
            manifest: Extension manifest under migration.
            sorted_files: Migration paths in filename-sort order.
            total: Number of migration files the manifest declares.
            budget: The open's contention budget.

        Returns:
            ``True`` when the history covers every migration and matches the
            manifest; ``False`` when the locked path has to decide.

        Raises:
            ExtensionMigrationError: On a downgrade or on historical drift, the
                same errors the locked path raises for them.
            WriteContentionError: When the budget is spent waiting for a peer.

        """
        step = _setup_step(manifest)
        cursor = await _read(
            db,
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN (?, ?)",
            tuple(_BOOKKEEPING_TABLES),
            budget=budget,
            step=step,
        )
        if {str(row[0]) for row in await cursor.fetchall()} != _BOOKKEEPING_TABLES:
            return False
        applied = await self._load_history(db, manifest.name, budget=budget, step=step)
        if not applied:
            return False
        try:
            await self._verify_summary_matches_history(
                db, manifest, len(applied), budget=budget, step=step
            )
        except ExtensionMigrationError:
            return False
        self._check_applied(manifest, sorted_files, total, applied)
        return len(applied) == total

    def _check_applied(
        self,
        manifest: ExtensionManifest,
        sorted_files: list[Path],
        total: int,
        applied: list[_AppliedMigration],
    ) -> None:
        """Reject a downgrade and historical drift in the recorded history.

        Args:
            manifest: Extension manifest under migration.
            sorted_files: Migration paths in filename-sort order.
            total: Number of migration files the manifest declares.
            applied: The recorded history, ordered by ascending index.

        Raises:
            ExtensionMigrationError: If the history is longer than the manifest
                (a downgrade), or on historical drift.

        """
        if len(applied) > total:
            raise ExtensionMigrationError(manifest.name, _downgrade_message(len(applied), total))
        self._verify_no_drift(manifest, sorted_files, applied)

    @staticmethod
    async def _ensure_bookkeeping(db: aiosqlite.Connection) -> None:
        """Create the two bookkeeping tables if they are absent (idempotent DDL).

        Args:
            db: Open connection.

        """
        await db.execute(_SQL_ENSURE_VERSIONS_TABLE)
        await db.execute(_SQL_ENSURE_HISTORY_TABLE)

    async def _read_state(
        self,
        db: aiosqlite.Connection,
        manifest: ExtensionManifest,
        sorted_files: list[Path],
        total: int,
        *,
        commit_adoption: bool,
    ) -> list[_AppliedMigration]:
        """Read and check what is recorded for *manifest*.

        Loads the history, cross-checks the summary against it (or adopts a
        legacy summary row as the baseline), and rejects a downgrade and
        historical drift. The bookkeeping tables must exist
        (:meth:`_ensure_bookkeeping`). With the write lock held, all of it is
        read from one state no peer can change until the transaction ends.

        Args:
            db: Open connection.
            manifest: Extension manifest under migration.
            sorted_files: Migration paths in filename-sort order.
            total: Number of migration files the manifest declares.
            commit_adoption: Whether a legacy adoption commits on its own. ``False``
                under the write lock, where the unit commits.

        Returns:
            The recorded history, ordered by ascending index.

        Raises:
            ExtensionMigrationError: On a bookkeeping mismatch, a downgrade or
                historical drift.

        """
        applied, plan = await self._decide_state(db, manifest, sorted_files, total)
        if plan is not None:
            applied = await self._adopt_legacy_history(
                db, manifest, sorted_files, total, commit=commit_adoption, plan=plan
            )

        self._check_applied(manifest, sorted_files, total, applied)
        return applied

    async def _decide_state(
        self,
        db: aiosqlite.Connection,
        manifest: ExtensionManifest,
        sorted_files: list[Path],
        total: int,
        *,
        has_history: bool = True,
        has_summary: bool = True,
    ) -> tuple[list[_AppliedMigration], _LegacyAdoption | None]:
        """Read what is recorded for *manifest* and decide whether a legacy adoption is due.

        The one decision the writer (:meth:`_read_state`) and the read-only status check
        share, so the two cannot disagree: the history is loaded, the summary is
        cross-checked against it, and with no history the legacy summary row is planned
        as an adoption. Nothing is written.

        Args:
            db: Open connection.
            manifest: Extension manifest under migration.
            sorted_files: Migration paths in filename-sort order.
            total: Number of migration files the manifest declares.
            has_history: ``False`` when the history table does not exist (a read that
                must not create it), which reads as an empty history.
            has_summary: ``False`` when the summary table does not exist, which reads
                as no summary row.

        Returns:
            The recorded history, and the adoption to record when there is none.

        Raises:
            ExtensionMigrationError: On a summary that disagrees with the history or a
                legacy version that exceeds the declared files.

        """
        applied = await self._load_history(db, manifest.name) if has_history else []
        if applied:
            await self._verify_summary_matches_history(
                db, manifest, len(applied), has_summary_table=has_summary
            )
            return applied, None
        plan = await self._plan_legacy_adoption(
            db, manifest, sorted_files, total, has_summary_table=has_summary
        )
        return [], plan

    async def _apply_step_under_lock(
        self,
        db: aiosqlite.Connection,
        manifest: ExtensionManifest,
        sorted_files: list[Path],
        total: int,
        step: _PreparedMigration,
    ) -> None:
        """Apply one pending migration, unless a peer already applied it.

        Called with the write lock held. Everything the decision rests on is
        read again here, so a peer that applied this migration (or several)
        since the preflight is found, and the recorded filename and checksum of
        what it applied are checked against the manifest by the drift check.

        Args:
            db: Open connection, inside the unit's transaction.
            manifest: Extension manifest under migration.
            sorted_files: Migration paths in filename-sort order.
            total: Number of migration files the manifest declares.
            step: The migration to apply.

        Raises:
            ExtensionMigrationError: On a bookkeeping mismatch, a downgrade,
                historical drift, a history that is shorter than the migration
                before this one, or a failure of the migration's own SQL.

        """
        applied = await self._read_state(db, manifest, sorted_files, total, commit_adoption=False)
        if len(applied) >= step.index:
            return
        if len(applied) != step.index - 1:
            msg = (
                f"Inconsistent migration bookkeeping: migration #{step.index} is next "
                f"to apply but the history holds {len(applied)} migration(s); the "
                f"history changed underneath this open.  Refusing to proceed."
            )
            raise ExtensionMigrationError(manifest.name, msg, migration_file=step.basename)
        await self._apply_step(db, manifest, step)

    async def _apply_step(
        self,
        db: aiosqlite.Connection,
        manifest: ExtensionManifest,
        step: _PreparedMigration,
    ) -> None:
        """Run one migration in its own savepoint and record it.

        The savepoint keeps the migration SQL, the history append and the
        summary upsert atomic.  SQLite DDL is transactional, so a ROLLBACK undoes
        CREATE TABLE / ALTER TABLE statements too.  The caller ends the
        enclosing transaction.

        Args:
            db: Open connection.
            manifest: Extension manifest under migration.
            step: The migration to apply.

        Raises:
            ExtensionMigrationError: If the migration's SQL fails; the savepoint
                is rolled back first.
            asyncio.CancelledError: If cancelled mid-migration; the savepoint is
                rolled back first and the cancellation propagates unwrapped.

        """
        savepoint = self._savepoint_name(manifest.name, str(step.index))
        applied_at = time.time()

        try:
            await db.execute(f"SAVEPOINT {savepoint}")
        except asyncio.CancelledError:
            # aiosqlite runs each statement on a worker thread through a
            # FIFO queue; a cancellation delivered while this await is
            # in flight does not stop that thread, so the SAVEPOINT may
            # already have been opened even though this call never
            # returns normally.  Unwind it the same way a failed step
            # would, then let the cancellation propagate unwrapped.
            await self._unwind_savepoint(db, savepoint)
            raise
        try:
            for stmt in step.statements:
                await db.execute(stmt)
            await db.execute(
                _SQL_INSERT_HISTORY,
                (
                    manifest.name,
                    step.index,
                    step.basename,
                    step.checksum,
                    applied_at,
                    manifest.version,
                ),
            )
            await db.execute(
                _SQL_UPSERT_VERSION,
                (manifest.name, step.index, applied_at, step.basename, manifest.version),
            )
            await db.execute(f"RELEASE SAVEPOINT {savepoint}")
        except (Exception, asyncio.CancelledError) as exc:
            # Roll the failed step back; suppress any secondary cleanup error
            # so the typed migration error (or, for a cancellation, the
            # cancellation itself) is what surfaces to the caller.
            # ``asyncio.CancelledError`` is a ``BaseException`` subclass
            # (not ``Exception``, since Python 3.8), so it is named
            # explicitly here rather than relying on a bare ``except:`` --
            # that would also swallow ``SystemExit``/``KeyboardInterrupt``,
            # which must keep propagating unimpeded.
            await self._unwind_savepoint(db, savepoint)
            if isinstance(exc, asyncio.CancelledError):
                # Not a migration failure -- the savepoint is unwound the
                # same way, but the cancellation itself propagates
                # unwrapped so the caller's own cancellation handling
                # still runs.
                raise
            msg = f"SQL execution failed: {exc}"
            raise ExtensionMigrationError(manifest.name, msg, migration_file=step.basename) from exc

    @staticmethod
    def _savepoint_name(extension_name: str, suffix: str) -> str:
        """Build a safe savepoint identifier scoped to an extension and step.

        Every character of *extension_name* outside ASCII ``[A-Za-z0-9_]`` is
        replaced with ``_`` so an unusual extension name cannot produce invalid
        or injectable savepoint SQL.  The savepoint is scoped to a single
        ``apply_pending`` call and released before returning, so the lossy
        mapping cannot collide with another extension's live savepoint.

        Args:
            extension_name: Name of the extension being migrated.
            suffix: Step discriminator (the ordinal index or an operation tag).

        Returns:
            A savepoint identifier composed only of safe identifier characters.

        """
        safe = "".join(
            c if c == "_" or (c.isascii() and c.isalnum()) else "_" for c in extension_name
        )
        return f"ext_mig_{safe}_{suffix}"

    @staticmethod
    async def _unwind_savepoint(db: aiosqlite.Connection, savepoint: str) -> None:
        """Roll back and release *savepoint*, suppressing any secondary error.

        Shared by every point that must undo a savepoint's effect: a failed
        migration step or legacy-history backfill, and a cancellation landing
        anywhere in that work, including while the ``SAVEPOINT`` statement's
        own execution is still in flight.  aiosqlite runs each statement on a
        worker thread through a FIFO queue, so this ``ROLLBACK TO`` /
        ``RELEASE`` is enqueued behind the interrupted statement and only
        runs once it has completed.  Any secondary error the unwind itself
        raises is suppressed so the original failure or cancellation is what
        surfaces to the caller.

        Args:
            db: Connection the savepoint was opened on.
            savepoint: Identifier previously returned by ``_savepoint_name``.

        """
        with contextlib.suppress(Exception):
            await db.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
            await db.execute(f"RELEASE SAVEPOINT {savepoint}")

    @staticmethod
    def _reject_duplicate_filenames(
        manifest: ExtensionManifest,
        sorted_files: list[Path],
    ) -> None:
        """Reject a manifest that declares two migrations with the same basename.

        Migration identity and ordering are keyed by filename; duplicate
        basenames (from different directories) would make identity ambiguous.

        Args:
            manifest: Extension manifest under migration.
            sorted_files: Migration paths in filename-sort order.

        Raises:
            ExtensionMigrationError: If any basename occurs more than once.

        """
        seen: set[str] = set()
        for path in sorted_files:
            if path.name in seen:
                msg = (
                    f"Duplicate migration filename {path.name!r}: migration "
                    f"identity is keyed by filename, so basenames must be unique."
                )
                raise ExtensionMigrationError(manifest.name, msg, migration_file=path.name)
            seen.add(path.name)

    @staticmethod
    async def _recorded_migration_count(
        db: aiosqlite.Connection,
        extension_name: str,
        *,
        budget: ContentionBudget | None = None,
        step: str = "",
    ) -> int:
        """Return the count of migrations already recorded for an extension.

        Reads whichever bookkeeping tables exist — the append-only history and
        the legacy summary — and returns the larger recorded count so that a
        downgrade is detectable regardless of which bookkeeping generation wrote
        the database.

        Args:
            db: Open connection (bookkeeping tables may or may not exist).
            extension_name: Name of the extension to inspect.
            budget: When given, each of the (up to three) statements is a
                budgeted attempt of its own; see :func:`_read`.
            step: Names the work, for the error raised when the budget is spent.

        Returns:
            The highest recorded applied-migration count, or ``0`` when nothing
            has been recorded for the extension.

        """
        count = 0
        cursor = await _read(
            db,
            "SELECT COALESCE(SUM(name = 'extension_schema_migrations' COLLATE NOCASE), 0), "
            "COALESCE(SUM(name = 'extension_schema_versions' COLLATE NOCASE), 0) "
            "FROM sqlite_master WHERE type IN ('table', 'view')",
            budget=budget,
            step=step,
        )
        flags = await cursor.fetchone()
        has_history, has_summary = (bool(flags[0]), bool(flags[1])) if flags else (False, False)

        if has_history:
            cursor = await _read(
                db,
                "SELECT COUNT(*) FROM extension_schema_migrations WHERE extension_name = ?",
                (extension_name,),
                budget=budget,
                step=step,
            )
            row = await cursor.fetchone()
            count = max(count, int(row[0]) if row else 0)

        if has_summary:
            cursor = await _read(
                db,
                "SELECT version FROM extension_schema_versions WHERE extension_name = ?",
                (extension_name,),
                budget=budget,
                step=step,
            )
            row = await cursor.fetchone()
            count = max(count, int(row[0]) if row else 0)

        return count

    async def _load_history(
        self,
        db: aiosqlite.Connection,
        extension_name: str,
        *,
        budget: ContentionBudget | None = None,
        step: str = "",
    ) -> list[_AppliedMigration]:
        """Load the append-only applied-migration history for an extension.

        Args:
            db: Open connection with the bookkeeping tables present.
            extension_name: Name of the extension whose history to load.
            budget: When given, the statement is a budgeted attempt; see :func:`_read`.
            step: Names the work, for the error raised when the budget is spent.

        Returns:
            Recorded migrations ordered by ascending ordinal index.

        """
        cursor = await _read(
            db,
            "SELECT migration_index, migration_file, checksum, "
            "typeof(migration_file), typeof(checksum) "
            "FROM extension_schema_migrations "
            "WHERE extension_name = ? ORDER BY migration_index",
            (extension_name,),
            budget=budget,
            step=step,
        )
        rows = await cursor.fetchall()
        return [
            _AppliedMigration(
                index=int(row[0]),
                migration_file=_stored_text(
                    row[1], row[3], extension_name=extension_name, column="migration_file"
                ),
                checksum=_stored_text(
                    row[2], row[4], extension_name=extension_name, column="checksum"
                ),
            )
            for row in rows
        ]

    async def _verify_summary_matches_history(
        self,
        db: aiosqlite.Connection,
        manifest: ExtensionManifest,
        history_length: int,
        *,
        budget: ContentionBudget | None = None,
        step: str = "",
        has_summary_table: bool = True,
    ) -> None:
        """Cross-check the legacy summary version against the history length.

        The runner writes the append-only history row and the single-row summary
        together in one savepoint, so the summary version must equal the number
        of recorded history rows.  A mismatch means the bookkeeping is corrupt —
        a lost or truncated history tail row while the summary still claims a
        higher version would otherwise let the missing migration silently become
        "pending" and be reapplied (and an edited copy of that file would evade
        checksum comparison).  Fail closed rather than trust the shorter history.

        Args:
            db: Open connection with the bookkeeping tables present.
            manifest: Extension manifest under migration.
            history_length: Number of contiguous rows in the applied history.
            budget: When given, the statement is a budgeted attempt; see :func:`_read`.
            step: Names the work, for the error raised when the budget is spent.
            has_summary_table: ``False`` when the summary table does not exist (a
                read that must not create it), which reads as no summary row.

        Raises:
            ExtensionMigrationError: If the summary version (``0`` when no summary
                row exists) does not equal *history_length*, or the stored summary
                value is not an integer.

        """
        row = None
        if has_summary_table:
            cursor = await _read(
                db,
                "SELECT version FROM extension_schema_versions WHERE extension_name = ?",
                (manifest.name,),
                budget=budget,
                step=step,
            )
            row = await cursor.fetchone()
        stored = row[0] if row is not None else 0
        # Fail closed on a non-integer summary. ``extension_schema_versions`` is a
        # non-STRICT ``INTEGER`` column, so a corrupted/tampered bookkeeping row can
        # hold a ``REAL`` or text value; ``int(stored)`` would silently truncate
        # ``1.5`` to ``1`` (masking a mismatch) or raise an untyped error. ``bool``
        # is rejected explicitly since it is an ``int`` subclass.
        if isinstance(stored, bool) or not isinstance(stored, int):
            msg = (
                f"Inconsistent migration bookkeeping: the summary version {stored!r} "
                f"is not an integer.  The bookkeeping is corrupt; refusing to proceed."
            )
            raise ExtensionMigrationError(manifest.name, msg)
        summary_version = stored
        if summary_version != history_length:
            msg = (
                f"Inconsistent migration bookkeeping: the summary records "
                f"{summary_version} applied migration(s) but the append-only history "
                f"holds {history_length}.  The bookkeeping is corrupt; refusing to "
                f"proceed so a missing migration is not silently reapplied."
            )
            raise ExtensionMigrationError(manifest.name, msg)

    async def _plan_legacy_adoption(
        self,
        db: aiosqlite.Connection,
        manifest: ExtensionManifest,
        sorted_files: list[Path],
        total: int,
        *,
        has_summary_table: bool = True,
    ) -> _LegacyAdoption | None:
        """Read the legacy summary row and the baseline it would be adopted as.

        Everything :meth:`_adopt_legacy_history` decides before it writes: the
        summary row, the downgrade check and the read and checksum of every
        baseline file. Nothing is written.

        Args:
            db: Open connection.
            manifest: Extension manifest under migration.
            sorted_files: Migration paths in filename-sort order.
            total: Number of migration files the manifest declares.
            has_summary_table: ``False`` when the summary table does not exist
                (a read that must not create it), which reads as no summary row.

        Returns:
            The planned adoption, or ``None`` when there is no legacy summary row
            to adopt.

        Raises:
            ExtensionMigrationError: If the recorded legacy version exceeds the
                number of declared migration files (downgrade), or a baseline
                file cannot be read.

        """
        if not has_summary_table:
            return None
        cursor = await db.execute(
            "SELECT version, applied_at, extension_version, typeof(extension_version) "
            "FROM extension_schema_versions WHERE extension_name = ?",
            (manifest.name,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        legacy_version = int(row[0])
        if legacy_version <= 0:
            return None
        if legacy_version > total:
            raise ExtensionMigrationError(manifest.name, _downgrade_message(legacy_version, total))

        legacy_applied_at = float(row[1])
        legacy_extension_version = (
            None
            if row[2] is None
            else _stored_text(
                row[2], row[3], extension_name=manifest.name, column="extension_version"
            )
        )

        # Read + checksum every baseline file first; a read failure raises before
        # any write, keeping the backfill atomic.
        baseline = [
            _AppliedMigration(
                index=index,
                migration_file=sorted_files[index - 1].name,
                checksum=_checksum(_read_migration_sql(manifest, sorted_files[index - 1])),
            )
            for index in range(1, legacy_version + 1)
        ]
        return _LegacyAdoption(baseline, legacy_applied_at, legacy_extension_version)

    async def _adopt_legacy_history(
        self,
        db: aiosqlite.Connection,
        manifest: ExtensionManifest,
        sorted_files: list[Path],
        total: int,
        *,
        commit: bool = True,
        plan: _LegacyAdoption | None = None,
    ) -> list[_AppliedMigration]:
        """Backfill history from a pre-checksum ``extension_schema_versions`` row.

        A database written before checksum history existed records only a latest
        version number.  This adopts the first ``version`` migration files as the
        immutable baseline, recording their *current* checksums (there is no
        prior checksum to verify against).

        Trust boundary — this is an explicit, understood limitation, not a silent
        gap: the already-applied files are **trusted** at adoption because no
        historical checksum exists to retro-verify them against.  Drift detection
        for those already-applied migrations is therefore **prospective** -- it
        catches any change made *after* this upgrade point, but cannot detect an
        edit that predates the adoption.  Migrations applied under this build
        (and every later one) are checksum-verified from the moment they run.

        Args:
            db: Open connection with the bookkeeping tables present.
            manifest: Extension manifest under migration.
            sorted_files: Migration paths in filename-sort order.
            total: Number of migration files the manifest declares.
            commit: Whether the adoption commits on its own. ``False`` when the
                caller holds a write transaction of its own, which then ends it.
            plan: The adoption :meth:`_decide_state` already planned, if any; ``None``
                plans it here.

        Returns:
            The adopted baseline as history entries, or an empty list when there
            is no legacy summary row to adopt.

        Raises:
            ExtensionMigrationError: If the recorded legacy version exceeds the
                number of declared migration files (downgrade), or a baseline
                file cannot be read.
            asyncio.CancelledError: If cancelled while the backfill's savepoint
                is open. The savepoint is rolled back first, exactly as for a
                backfill failure, and the cancellation then propagates
                unwrapped so the caller's own cancellation handling still runs.

        """
        if plan is None:
            plan = await self._plan_legacy_adoption(db, manifest, sorted_files, total)
        if plan is None:
            return []
        baseline = plan.baseline
        legacy_applied_at = plan.applied_at
        legacy_extension_version = plan.extension_version

        savepoint = self._savepoint_name(manifest.name, "adopt")
        try:
            await db.execute(f"SAVEPOINT {savepoint}")
        except asyncio.CancelledError:
            # See ``apply_pending``: aiosqlite may already have applied the
            # SAVEPOINT on its worker thread even though this await never
            # returns normally.  Unwind it the same way a failed backfill
            # would, then let the cancellation propagate unwrapped.
            await self._unwind_savepoint(db, savepoint)
            raise
        try:
            for entry in baseline:
                await db.execute(
                    _SQL_INSERT_HISTORY,
                    (
                        manifest.name,
                        entry.index,
                        entry.migration_file,
                        entry.checksum,
                        legacy_applied_at,
                        legacy_extension_version,
                    ),
                )
            await db.execute(f"RELEASE SAVEPOINT {savepoint}")
        except (Exception, asyncio.CancelledError) as exc:
            # Roll the failed backfill back; suppress any secondary cleanup
            # error so the typed migration error (or, for a cancellation, the
            # cancellation itself) is what surfaces to the caller.
            # ``asyncio.CancelledError`` is a ``BaseException`` subclass (not
            # ``Exception``, since Python 3.8), so it is named explicitly here
            # rather than relying on a bare ``except:`` -- that would also
            # swallow ``SystemExit``/``KeyboardInterrupt``, which must keep
            # propagating unimpeded.
            await self._unwind_savepoint(db, savepoint)
            if isinstance(exc, asyncio.CancelledError):
                # Not a backfill failure -- the savepoint is unwound the same
                # way, but the cancellation itself propagates unwrapped so the
                # caller's own cancellation handling still runs.
                raise
            msg = f"Failed to adopt legacy migration history: {exc}"
            raise ExtensionMigrationError(manifest.name, msg) from exc
        if commit:
            await db.commit()
        return baseline

    def _verify_no_drift(
        self,
        manifest: ExtensionManifest,
        sorted_files: list[Path],
        applied: list[_AppliedMigration],
    ) -> None:
        """Reject historical drift before any pending migration is applied.

        Confirms the recorded history is a contiguous ``1..N`` prefix and that
        each already-applied migration still matches the manifest file at its
        ordinal position by both filename and content checksum.

        Args:
            manifest: Extension manifest under migration.
            sorted_files: Migration paths in filename-sort order.
            applied: Recorded history (already known to satisfy ``len <= total``).

        Raises:
            ExtensionMigrationError: On non-contiguous history, a filename
                mismatch (a reordered/renamed/inserted earlier migration), or a
                content checksum mismatch (an edited earlier migration).

        """
        for position, entry in enumerate(applied, start=1):
            if entry.index != position:
                msg = (
                    f"Corrupt migration history: expected contiguous indices but "
                    f"found index {entry.index} at position {position}."
                )
                raise ExtensionMigrationError(manifest.name, msg)

            current_path = sorted_files[entry.index - 1]
            if current_path.name != entry.migration_file:
                msg = (
                    f"Historical migration drift: migration #{entry.index} was "
                    f"applied as {entry.migration_file!r} but the manifest now "
                    f"provides {current_path.name!r} at that position.  Applied "
                    f"migrations are immutable; do not rename, reorder, or insert "
                    f"earlier migration files."
                )
                raise ExtensionMigrationError(
                    manifest.name, msg, migration_file=entry.migration_file
                )

            current_checksum = _checksum(_read_migration_sql(manifest, current_path))
            if current_checksum != entry.checksum:
                msg = (
                    f"Historical migration drift: migration #{entry.index} "
                    f"({entry.migration_file!r}) content changed since it was "
                    f"applied (checksum mismatch).  Applied migrations are "
                    f"immutable; add a new migration file instead of editing an "
                    f"applied one."
                )
                raise ExtensionMigrationError(
                    manifest.name, msg, migration_file=entry.migration_file
                )

    def _prepare_pending(
        self,
        manifest: ExtensionManifest,
        sorted_files: list[Path],
        current_version: int,
    ) -> list[_PreparedMigration]:
        """Read, checksum, split and validate every pending migration up front.

        Splitting and validating each pending file before any is applied
        guarantees that an unsupported SQL shape fails before a single statement
        runs.  Transaction-control statements are rejected here because they
        would subvert the per-migration savepoint that provides atomicity.

        Args:
            manifest: Extension manifest under migration.
            sorted_files: Migration paths in filename-sort order.
            current_version: Count of already-applied migrations.

        Returns:
            Prepared pending migrations in application order.

        Raises:
            ExtensionMigrationError: If a pending file cannot be read, contains
                an unsupported/unterminated statement shape, or contains a
                transaction-control statement.

        """
        prepared: list[_PreparedMigration] = []
        for index, path in enumerate(sorted_files[current_version:], start=current_version + 1):
            sql = _read_migration_sql(manifest, path)
            try:
                statements = _split_sql_statements(sql)
            except _UnsupportedMigrationSQLError as exc:
                raise ExtensionMigrationError(
                    manifest.name, str(exc), migration_file=path.name
                ) from exc
            self._reject_transaction_control(manifest, path.name, statements)
            prepared.append(
                _PreparedMigration(
                    index=index,
                    basename=path.name,
                    checksum=_checksum(sql),
                    statements=statements,
                )
            )
        return prepared

    @staticmethod
    def _reject_transaction_control(
        manifest: ExtensionManifest,
        basename: str,
        statements: list[str],
    ) -> None:
        """Reject transaction- or savepoint-control statements in a migration.

        The runner wraps each migration in a savepoint, so a statement that
        opens or ends a transaction/savepoint would break atomic application.

        Args:
            manifest: Extension manifest under migration.
            basename: Basename of the migration file being validated.
            statements: Split statements of the migration.

        Raises:
            ExtensionMigrationError: If any statement's leading keyword is a
                transaction- or savepoint-control verb.

        """
        for statement in statements:
            keyword = _leading_keyword(statement)
            if keyword in _TRANSACTION_CONTROL_KEYWORDS:
                msg = (
                    f"unsupported migration SQL: transaction-control statement "
                    f"{keyword!r} is not permitted in an extension migration; the "
                    f"runner manages the transaction."
                )
                raise ExtensionMigrationError(manifest.name, msg, migration_file=basename)


def _downgrade_message(current_version: int, total: int) -> str:
    """Build the downgrade-detection error message.

    Args:
        current_version: Number of migrations recorded as applied.
        total: Number of migration files the manifest declares.

    Returns:
        A human-readable explanation with recovery guidance.

    """
    return (
        f"Extension downgrade detected: the database records {current_version} "
        f"applied migration(s) but the manifest declares only {total} migration "
        f"file(s).  Revert to an extension release that provides at least "
        f"{current_version} migration file(s), or clear the recorded history for "
        f"this extension."
    )
