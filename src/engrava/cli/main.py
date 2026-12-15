"""``engrava`` — CLI entry point for engrava.

Provides sub-commands: info, verify, query, snapshot, restore, gc,
migrate, export.

Usage::

    engrava --db ./my.db info
    engrava --db ./my.db verify
    engrava query "SELECT * FROM thought WHERE lifecycle_status = 'ACTIVE'"
    engrava snapshot -o backup.jsonl
    engrava restore -i backup.jsonl
    engrava gc
    engrava migrate
    engrava export -o thoughts.json
"""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
import secrets
import sqlite3
import sys
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, replace
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn

import click

from engrava.cli.config import EngravaCLIConfig
from engrava.cli.exception_reporting import (
    _describe_exception,
    _describe_for_log,
    _exception_text,
    _frame_only_stack,
    _terminal_exception_text,
)
from engrava.cli.snapshot_records import (
    CoreTable,
    MetadataRecord,
    TableRecord,
    parse_snapshot_record,
)
from engrava.cli.store_resolution import resolve_store_target
from engrava.config import (
    EmbeddingConfig,
    EngravaConfig,
    ServicesConfig,
    resolve_embedding_provider,
)
from engrava.config_validation import ConfigError, own_str
from engrava.domain.dreaming import CENTROID_MODEL_NAME
from engrava.domain.exceptions import (
    CorruptRecordError,
    EmbeddingProviderContractError,
    InvalidRevisionTokenError,
    ThoughtNotFoundError,
    VectorDimensionMismatchError,
)
from engrava.domain.protocols.hooks import MindQLExtension
from engrava.infrastructure.sqlite.contention import CONNECTION_SETUP_STEP, ContentionBudget
from engrava.infrastructure.sqlite.core._cleanup import (
    _close_provider_quietly,
)
from engrava.infrastructure.sqlite.core._cleanup import (
    _close_quietly as _close_connection_quietly,
)
from engrava.infrastructure.sqlite.core.payload_indexes import refuse_unparseable_provenance
from engrava.infrastructure.sqlite.core.restore_epoch import (
    RESTORE_EPOCH_METADATA_KEY,
    MalformedRestoreEpochError,
    read_restore_epoch,
)
from engrava.infrastructure.sqlite.engrava_core import (
    _CLOSE_TIMEOUT_SECONDS,
    _EDGE_METADATA_ADAPTER,
    _THOUGHT_METADATA_ADAPTER,
    CORE_SCHEMA_HEAD_VERSION,
    SqliteEngravaCore,
    _payload_safe_columns,
    _read_payload_codec,
    _read_stored_payloads,
    _refuse_damaged_stored_thoughts,
    _refuse_if_damaged,
    _run_cleanup_step_quietly,
    _stored_text,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine, Iterator, Mapping, Sequence
    from typing import TextIO

    import aiosqlite

    from engrava.cli.store_resolution import ResolvedStore
    from engrava.domain.protocols.embedding_provider import EmbeddingProviderProtocol
    from engrava.infrastructure.sqlite.vector_sqlite_vec import SqliteVecSearchBackend
    from engrava.mindql.parser import MindQLQuery

logger = logging.getLogger(__name__)

# Re-embedding thought IDs are flushed in batches of this size.
_REEMBED_BATCH_SIZE = 128

# sqlite3.IntegrityError.sqlite_errorcode values the journalled-merge collision
# gate (see `_import_records_to_db`) treats as a refused collision, rather than
# an unrelated integrity failure it must let propagate unchanged (a foreign-key
# violation, SQLITE_CONSTRAINT_FOREIGNKEY = 787, is one such unrelated case).
# The exception's *message* is not used to tell these apart: SQLite's own text
# reads "UNIQUE constraint failed" even for a primary-key violation, since a
# ``PRIMARY KEY`` is implemented as a ``UNIQUE`` index internally.
_SQLITE_CONSTRAINT_PRIMARYKEY = 1555
_SQLITE_CONSTRAINT_UNIQUE = 2067
_JOURNAL_GATE_CONSTRAINT_CODES = frozenset(
    {_SQLITE_CONSTRAINT_PRIMARYKEY, _SQLITE_CONSTRAINT_UNIQUE}
)

_DISABLE_EXTENSIONS_META_KEY = "engrava_disable_extensions"
_FALSE_ENV_FLAG_VALUES = frozenset({"", "0", "false", "no", "off"})

# Core tables in dependency order (thought first, dependents after). Typed as
# CoreTable so every table identifier that reaches SQL comes from the enum.
_CORE_TABLES: tuple[CoreTable, ...] = (
    CoreTable.THOUGHT,
    CoreTable.EDGE,
    CoreTable.EMBEDDING,
    CoreTable.ACTION,
)

# Reverse order for safe deletion (dependents first).
_CORE_TABLES_DELETE_ORDER: tuple[CoreTable, ...] = (
    CoreTable.ACTION,
    CoreTable.EMBEDDING,
    CoreTable.EDGE,
    CoreTable.THOUGHT,
)

# The tables whose rows carry a ``revision``, each with its primary-key column.
# ``embedding`` is absent on purpose: an embedding carries no revision. Both the
# table and the column identifier written into SQL come from this mapping, never
# from snapshot data.
_REVISION_KEY_COLUMN: dict[CoreTable, str] = {
    CoreTable.THOUGHT: "thought_id",
    CoreTable.EDGE: "edge_id",
    CoreTable.ACTION: "action_id",
}

# The transaction-local table that holds the per-id revision floor a restore writes
# above (see `_capture_revision_floor`); it is not the database-wide ``revision_floor``
# value in ``_metadata`` that the triggers keep. It lives in the TEMP schema, so it is
# private to the restore's connection and a rollback removes it.
_REVISION_FLOOR_TABLE = "temp._restore_revision_floor"

# The journal is deliberately not a CoreTable member: that enum is the
# allow-list of tables a *snapshot* may contain (see
# ``engrava.cli.snapshot_records.CoreTable``), and a snapshot never carries
# journal rows. But ``restore --clear`` still has to remove ``journal_entry``
# alongside the four core tables above -- leaving it in place would let the
# cleared store's data and its append-only journal describe two different
# histories, and ``verify_journal()`` would keep reporting that mismatched
# chain as valid. It is deleted by its own fixed literal below rather than
# through this enum, since the enum exists to keep every *snapshot-derived*
# SQL identifier off the trust boundary -- a concern that does not apply to a
# name that is never read from snapshot input.

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _log_close_failure(close_exc: Exception) -> None:
    """Log a failed cleanup close as a description and a frame-only stack, under the CLI logger."""
    logger.warning(
        "Error closing connection during cleanup: %s; stack (file:line "
        "in function, not a full exception-chain rendering):\n%s",
        _describe_for_log(close_exc),
        _frame_only_stack(close_exc),
    )


async def _close_quietly(conn: Any) -> None:  # noqa: ANN401
    """Close *conn*, logging rather than raising if the close itself fails.

    Cleanup code that closes a connection while another exception -- or a
    cancellation -- is already propagating must not let a failure in the
    close itself replace what the caller actually needs to see: a close
    failure is real information, but it belongs logged underneath the
    original error, not raised in front of it. Every place in this module
    that closes a connection during cleanup (as opposed to on the ordinary
    success path, where a close failure is the only thing to report) goes
    through this.

    This is a delegate: the shield-and-redraw close, the cancellation
    handling and the post-failure suspension point all live in
    :func:`~engrava.infrastructure.sqlite.core._cleanup._close_quietly`,
    the one implementation the store and the service manager use too. Only
    the log record is the CLI's own, passed in as ``log_failure``, so the
    warning keeps this module's logger. It carries the close exception's
    description and a frame-only stack, never ``exc_info=True`` (see
    :mod:`engrava.infrastructure.exception_text` for why).

    Args:
        conn: The aiosqlite connection to close.

    """
    await _close_connection_quietly(conn, log_failure=_log_close_failure)


def _log_provider_close_failure(close_exc: BaseException) -> None:
    """Log a failed provider close as a description and a frame-only stack, under the CLI logger."""
    logger.warning(
        "Error closing the embedding provider during cleanup: %s; stack (file:line "
        "in function, not a full exception-chain rendering):\n%s",
        _describe_for_log(close_exc),
        _frame_only_stack(close_exc),
    )


async def _close_provider_for_restore(provider: EmbeddingProviderProtocol | None) -> None:
    """Close the embedding provider a ``restore`` resolved for itself, whatever became of it.

    The CLI has no store to close it, so it applies the same bounded, shielded rule the store
    does (:func:`~engrava.infrastructure.sqlite.core._cleanup._close_provider`), with the store's
    default bound, and logs under this module's logger. An ordinary failure of the close is
    logged, not raised, and does not replace the restore's own outcome; so is a damaged-record
    error. A ``KeyboardInterrupt`` or ``SystemExit`` that the close raises before the bound
    propagates and does replace that outcome. A cancellation that arrived while it was awaited
    is raised once the close has run.

    The command is one-shot, so a close still running at the bound is not kept alive: when the
    command returns, ``asyncio.run()`` ends the event loop and cancels it. The cancellation can
    leave its client open, and the exit of the process then releases the connection; a close
    that ends with the cancellation, or with another ordinary failure, is logged, while a
    ``KeyboardInterrupt`` or ``SystemExit`` it raises then propagates unlogged. A provider
    whose ``aclose()`` does not respond to cancellation delays that exit.

    Args:
        provider: The provider the command resolved, or ``None`` when it resolved none.

    """
    cancelled = await _close_provider_quietly(
        provider,
        timeout_seconds=_CLOSE_TIMEOUT_SECONDS,
        log_failure=_log_provider_close_failure,
    )
    if cancelled is not None:
        raise cancelled


async def _rollback_quietly(conn: Any) -> None:  # noqa: ANN401
    """Roll back *conn*'s transaction, logging rather than raising if that fails.

    ``_import_records_to_db`` runs the whole restore in one transaction and
    rolls it back on any validation or insert failure. That rollback runs
    while the failure that triggered it is already propagating, so it must
    follow the same rule :func:`_close_quietly`'s docstring states for a
    connection close: an ordinary cleanup failure, or a ``CancelledError`` the
    rollback raises itself, is real information, but it belongs logged
    underneath the original error, not raised in front of it. A
    ``KeyboardInterrupt``, ``SystemExit`` or other ``BaseException`` the
    rollback raises still propagates, in place of the original error. A bare
    ``await conn.rollback()`` in that cleanup would let a rollback failure
    silently replace the record/insert error the caller actually needs to
    see.

    Delegates the actual shield-then-redraw mechanics to the infrastructure
    layer's :func:`~engrava.infrastructure.sqlite.core._cleanup._run_cleanup_step_quietly`
    rather than re-deriving them here, as :func:`_close_quietly` does with its
    close counterpart. Only the logger is CLI-specific, so the log call is the
    one thing passed in.

    Args:
        conn: The aiosqlite connection whose transaction to roll back.

    """

    def _log_rollback_failure(rollback_exc: BaseException) -> None:
        logger.warning(
            "Error rolling back transaction during cleanup: %s; stack (file:line "
            "in function, not a full exception-chain rendering):\n%s",
            _describe_for_log(rollback_exc),
            _frame_only_stack(rollback_exc),
        )

    cancelled = await _run_cleanup_step_quietly(
        conn.rollback,
        "rolling back the transaction",
        log_failure=_log_rollback_failure,
    )
    if cancelled is not None:
        raise cancelled


async def _open_db(cfg: EngravaCLIConfig, budget: ContentionBudget | None = None) -> Any:  # noqa: ANN401
    """Open an aiosqlite connection with WAL + row_factory.

    ``aiosqlite.connect()`` succeeding only means the background worker
    thread started — a corrupt or truncated file is not discovered until
    the first ``PRAGMA`` actually runs against it, below. If that fails,
    a close of the connection is attempted before the error propagates (the
    close can itself fail): an open connection that is never closed leaves
    aiosqlite's worker thread running. Every command
    reaches this through :func:`_opened_db` rather than calling it directly,
    so this is the one place that has to get the connect-time failure right.

    Args:
        cfg: Resolved CLI config with db_path.
        budget: The contention budget of a command that migrates the database
            (``migrate``). The WAL switch, which reads the file, is retried
            under it while a peer holds the file in rollback-journal mode;
            ``None`` runs it once.

    Returns:
        An open aiosqlite Connection.

    Raises:
        sqlite3.DatabaseError: If the file is not a valid SQLite database
            (connection cleanup is attempted first).
        WriteContentionError: If *budget* runs out waiting for a peer.

    """
    import aiosqlite  # noqa: PLC0415

    from engrava.infrastructure.sqlite.aiosqlite_connect import (  # noqa: PLC0415
        connect,
        read_write_target,
    )

    conn = await connect(read_write_target(cfg.db_path))
    try:
        conn.row_factory = aiosqlite.Row
        if budget is None:
            await conn.execute("PRAGMA journal_mode = WAL")
        else:
            await budget.run(
                CONNECTION_SETUP_STEP,
                lambda: conn.execute("PRAGMA journal_mode = WAL"),
                db=conn,
            )
        await conn.execute("PRAGMA foreign_keys = ON")
    except BaseException:
        await _close_quietly(conn)
        raise
    return conn


@asynccontextmanager
async def _opened_db(
    cfg: EngravaCLIConfig, budget: ContentionBudget | None = None
) -> AsyncIterator[Any]:
    """Open a connection and attempt to close it however the block exits.

    Acquiring the connection and entering the protected block are one
    syntactic step at the call site (``async with _opened_db(cfg) as conn:``),
    so no statement — a store constructor, a schema-version-gate check,
    ``ensure_schema()`` — can sit between a successful open and the
    close that follows it. A hand-written ``try/finally`` at the call
    site cannot do that: it only protects what is written after
    it, and a failure in a statement placed before it (by oversight, or by
    a later edit) leaks the connection exactly as an absent ``finally``
    would. This attempts the close on normal return, on any raised exception — a
    ``sqlite3.DatabaseError`` from a corrupt file, a ``ClickException``, a
    ``SystemExit`` from ``sys.exit()`` — and on cancellation.

    **What a close failure itself does differs by which of those it is.**
    If the command body already raised (or was cancelled), that is what
    the caller needs to see, so the close goes through ``_close_quietly``
    rather than a bare ``await conn.close()``. If the body succeeded, a
    close failure is not secondary to anything — it is the only error
    there is, so it propagates normally. A ``finally`` that always makes
    the same close call cannot draw that distinction: a bare
    ``await conn.close()`` would let a close failure replace the body's own
    error, and ``_close_quietly`` would swallow a close failure on the
    success path, so the command would print success and exit ``0``.

    Args:
        cfg: Resolved CLI config with db_path.
        budget: Forwarded to :func:`_open_db`.

    Yields:
        The open aiosqlite connection from :func:`_open_db`.

    """
    conn = await _open_db(cfg, budget)
    try:
        yield conn
    except BaseException:
        # The command body raised (or was cancelled) -- that is what the
        # caller needs to see, so a close failure here is secondary and
        # goes through ``_close_quietly`` rather than replacing it.
        await _close_quietly(conn)
        raise
    else:
        # The command body succeeded. A close failure here is not secondary
        # to anything -- it is the *only* error there is, so it must
        # propagate normally rather than being logged and swallowed by
        # ``_close_quietly``. An unconditional ``finally: await
        # _close_quietly(conn)`` would silently turn a genuine close
        # failure into a command that prints success and exits 0.
        await conn.close()


# ------------------------------------------------------------------
# Schema-version gate
# ------------------------------------------------------------------
#
# A plain ``_open_db`` connection never learns whether the database it is about
# to act on is even at the version it understands. This gate checks the
# database's stamped ``user_version`` before a command acts on it, and
# classifies the command as destructive or read: a destructive command refuses
# on anything but a head schema, a read command warns and proceeds on a behind
# schema (apart from ``recall`` under ``--config``, which refuses one; see
# ``_opened_full_store``) but still refuses above head, and ``query`` classifies
# by its parsed command rather than by the CLI command name.


async def _read_schema_version(conn: Any) -> int:  # noqa: ANN401
    """Read a connection's stamped ``user_version`` (0 if never set).

    A plain ``PRAGMA`` read — it never migrates the database, which is the
    point: the gate's own check must not itself be the implicit migration no
    command is meant to perform.

    Args:
        conn: An open connection (aiosqlite or the ``sqlite3`` it wraps).

    Returns:
        The stamped ``user_version``.

    """
    cursor = await conn.execute("PRAGMA user_version")
    row = await cursor.fetchone()
    return int(row[0]) if row else 0


def _behind_schema_warning(version: int, *, command: str) -> str:
    """Build the stderr warning for a read-classified command on a behind schema."""
    return (
        f"Warning: database schema is at version {version}, behind this "
        f"engrava build's head version ({CORE_SCHEMA_HEAD_VERSION}). "
        f"'{command}' will run against the schema as stored — run "
        "'engrava migrate' to bring it current."
    )


def _behind_schema_refusal(version: int, *, command: str) -> str:
    """Build the refusal message for a destructive command on a behind schema."""
    return (
        f"Database schema is at version {version}; this engrava build's head "
        f"version is {CORE_SCHEMA_HEAD_VERSION}. Run 'engrava migrate' before "
        f"running '{command}' on it."
    )


def _ahead_schema_refusal(version: int, *, command: str) -> str:
    """Build the refusal message for any command on a newer-than-head schema."""
    return (
        f"Database schema is at version {version}, newer than this engrava "
        f"build's head version ({CORE_SCHEMA_HEAD_VERSION}). Refusing to run "
        f"'{command}' — upgrade engrava before opening this database."
    )


def _apply_read_schema_gate_for_version(version: int, *, command: str) -> None:
    """Apply the schema-version gate for a read-classified built-in command.

    Warns and proceeds on a behind schema (refusing would make a pending
    migration block an ordinary read); refuses unconditionally on a schema
    newer than this build's head, which it cannot understand at all.

    Args:
        version: The database's stamped ``user_version``.
        command: The command name, named in the message.

    """
    if version > CORE_SCHEMA_HEAD_VERSION:
        click.echo(_ahead_schema_refusal(version, command=command), err=True)
        sys.exit(1)
    if version < CORE_SCHEMA_HEAD_VERSION:
        click.echo(_behind_schema_warning(version, command=command), err=True)


def _apply_destructive_schema_gate_for_version(version: int, *, command: str) -> None:
    """Apply the schema-version gate for a destructive built-in command.

    Refuses on any schema that is not exactly head — below head because a
    destructive operation must not delete rows through an engine that does
    not understand the schema it is deleting from, and above head because
    this build cannot understand it either.

    Args:
        version: The database's stamped ``user_version``.
        command: The command name, named in the message.

    """
    if version > CORE_SCHEMA_HEAD_VERSION:
        click.echo(_ahead_schema_refusal(version, command=command), err=True)
        sys.exit(1)
    if version < CORE_SCHEMA_HEAD_VERSION:
        click.echo(_behind_schema_refusal(version, command=command), err=True)
        sys.exit(1)


async def _apply_read_schema_gate(conn: Any, *, command: str) -> None:  # noqa: ANN401
    """Read-then-gate convenience wrapper — see :func:`_apply_read_schema_gate_for_version`."""
    _apply_read_schema_gate_for_version(await _read_schema_version(conn), command=command)


async def _apply_destructive_schema_gate(conn: Any, *, command: str) -> None:  # noqa: ANN401
    """Read-then-gate convenience wrapper.

    See :func:`_apply_destructive_schema_gate_for_version`.
    """
    _apply_destructive_schema_gate_for_version(await _read_schema_version(conn), command=command)


def _run(coro: Any) -> Any:  # noqa: ANN401
    """Run an async coroutine from sync CLI context.

    Shared with ``engrava.cli.memory_commands``, whose three verbs run their
    own coroutine under this exact call but already have their own
    catch-all -- :func:`~engrava.cli.memory_commands._error_boundary` wraps
    the call itself, not just the coroutine -- so this stays a bare
    ``asyncio.run()`` rather than gaining the failure-conversion
    :func:`_run_command` below adds for this module's own eight built-ins.
    Giving this shared, lower-level function that behaviour too would run it
    a second time for every memory-verb failure, replacing
    ``_error_boundary``'s own ``--json``-aware conversion with this module's
    plainer, stderr-only one.

    Args:
        coro: Awaitable to execute.

    Returns:
        The coroutine result.

    """
    return asyncio.run(coro)


#: The error kind a command reports for a stored record it cannot read (exit ``1``).
_CORRUPT_RECORD_KIND = "corrupt_record"


def _report_corrupt_record(
    exc: CorruptRecordError, *, command: str, db_path: Path | None
) -> NoReturn:
    """Report a stored record a command could not read under its own error kind, and exit.

    The text is the error's fixed message (kind, id, columns), never a description built
    from the exception. An error whose own text raises is reported with a fixed placeholder
    (:func:`~engrava.cli.exception_reporting._terminal_exception_text`): nothing is left
    above this function to catch it.

    Args:
        exc: The error.
        command: The command's name.
        db_path: The database the command acted on, if any.

    """
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("%r hit a corrupt record; stack:\n%s", command, _frame_only_stack(exc))
    prefix = command if db_path is None else f"{command}: {db_path}"
    click.echo(f"{prefix}: {_CORRUPT_RECORD_KIND}: {_terminal_exception_text(exc)}", err=True)
    sys.exit(1)


def _run_command(coro: Any, *, command: str, db_path: Path | None) -> Any:  # noqa: ANN401
    """Run one of this module's eight built-in commands, naming its database on failure.

    Every one of them (``info``, ``verify``, ``query``, ``snapshot``,
    ``restore``, ``gc``, ``migrate``, ``export``) ends by calling this once
    with its own async body -- the single choke point their failures funnel
    through. ``query`` also resolves its database through it first, with no
    database to name yet. A failure none of them checks for
    specifically -- a corrupt or truncated ``--db`` file surfacing as
    ``sqlite3.DatabaseError`` from :func:`_open_db`'s first ``PRAGMA``, a
    directory given as ``--db`` surfacing as ``OSError``, a close failure on
    the success path -- is converted here to a message on stderr and
    exit ``1``, naming ``command`` and, when there is one, the database. Left
    to propagate out of ``asyncio.run()``, it would be a raw Python
    traceback, silent about *which* database it happened to, since neither
    the traceback's own frames (they name this module's source file, never
    the caller's database) nor several of these exceptions' own text
    (``sqlite3``'s "file is not a database" and "no such table" carry no path
    at all) say so.

    ``click.ClickException`` and ``click.Abort`` propagate unconverted:
    both are Click's own clean-failure vocabulary -- raised throughout the
    restore/snapshot record-import path with a message already written for
    the operator -- and Click's own top-level dispatcher already gives each
    its documented formatting and exit code. Converting one here would
    replace that with this function's generic, ``unexpected``-prefixed
    shape instead of leaving it alone.

    Mirrors :func:`~engrava.cli.memory_commands._error_boundary`'s generic
    branch (same ``_describe_exception`` / ``_frame_only_stack`` primitives,
    same ``--verbose``-gated ``DEBUG`` stack log), but plainer: this module's
    commands have no ``--json`` error envelope for a failure, so the
    converted message is written straight to stderr.

    Args:
        coro: Awaitable to execute.
        command: This invocation's command name (e.g. ``"info"``), named at
            the front of a converted failure.
        db_path: The single-file database this run acts on, if any -- named
            in a converted failure right after ``command``. ``None`` for the
            ``--service`` branch of ``snapshot`` / ``restore``, which never
            opens ``db_path`` at all (it resolves a per-service path through
            :class:`~engrava.infrastructure.service_manager.EngravaManager`
            instead): naming ``db_path`` there would name a file the failure
            never touched.

    Returns:
        The coroutine result, on success.

    """
    try:
        return asyncio.run(coro)
    except (click.ClickException, click.Abort):
        raise
    except CorruptRecordError as exc:
        _report_corrupt_record(exc, command=command, db_path=db_path)
    except Exception as exc:  # noqa: BLE001 -- deliberate: this module's one catch-all boundary
        try:
            description = _describe_exception(exc)
        except CorruptRecordError as corrupt:
            # The exception's own text read a damaged record: that record is what failed.
            _report_corrupt_record(corrupt, command=command, db_path=db_path)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Unexpected %s in %r; caught exception's stack (file:line in "
                "function, not a full exception-chain rendering):\n%s",
                description,
                command,
                _frame_only_stack(exc),
            )
        if db_path is not None:
            click.echo(f"{command}: {db_path}: unexpected {description}", err=True)
        else:
            click.echo(f"{command}: unexpected {description}", err=True)
        sys.exit(1)


def _format_rows(
    rows: Sequence[Mapping[str, object]],
    fmt: str,
    *,
    columns: list[str] | None = None,
) -> str:
    """Format a list of row-dicts for display.

    Args:
        rows: List of row dictionaries.
        fmt: Output format (json/table/csv).
        columns: Optional column order for table/csv output.

    Returns:
        Formatted string.

    """
    if fmt == "json":
        return json.dumps(rows, indent=2, default=str, ensure_ascii=False)

    if not rows:
        return "(no rows)"

    cols = columns or list(rows[0].keys())

    if fmt == "csv":
        import csv  # noqa: PLC0415
        import io  # noqa: PLC0415

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        return buf.getvalue().rstrip()

    # table format
    col_widths = {c: len(c) for c in cols}
    for row in rows:
        for c in cols:
            val = str(row.get(c, ""))
            col_widths[c] = max(col_widths[c], len(val))

    header = "  ".join(c.ljust(col_widths[c]) for c in cols)
    sep = "  ".join("-" * col_widths[c] for c in cols)
    lines = [header, sep]
    for row in rows:
        line = "  ".join(str(row.get(c, "")).ljust(col_widths[c]) for c in cols)
        lines.append(line)
    return "\n".join(lines)


def _load_mindql_extensions() -> dict[str, MindQLExtension]:
    """Discover MindQL extensions from installed entry points.

    Scans ``engrava.extensions`` entry point group for extension
    manifests that provide MindQL extension commands.

    Returns:
        Mapping of command name to ``MindQLExtension``.

    """
    registry: dict[str, MindQLExtension] = {}
    eps = entry_points(group="engrava.extensions")

    for ep in eps:
        try:
            manifest = ep.load()
            # Manifest may be an ExtensionManifest instance or callable
            if callable(manifest) and not hasattr(manifest, "mindql_extensions"):
                manifest = manifest()
            for ext in getattr(manifest, "mindql_extensions", []):
                registry[ext.command_name] = ext
        except CorruptRecordError:
            # Loading an entry point runs extension code; a damaged stored record it meets
            # is not a failure to load. The command's own boundary reports it.
            raise
        except Exception as exc:  # noqa: BLE001 -- an extension may fail in any way; skip it
            logger.warning(
                "Failed to load extension %s: %s; stack (file:line in function, not a full "
                "exception-chain rendering):\n%s",
                ep.name,
                _describe_for_log(exc),
                _frame_only_stack(exc),
            )

    return registry


def _discover_extension_commands() -> list[click.Command]:
    """Discover CLI commands from installed extension entry points.

    Scans ``engrava.cli`` entry point group for click commands
    or groups registered by extension packages.

    Returns:
        List of click commands to add to the main CLI group.

    """
    commands: list[click.Command] = []
    eps = entry_points(group="engrava.cli")

    for ep in eps:
        try:
            cmd = ep.load()
            if isinstance(cmd, click.Command):
                commands.append(cmd)
            elif callable(cmd):
                result = cmd()
                if isinstance(result, list):
                    commands.extend(item for item in result if isinstance(item, click.Command))
                elif isinstance(result, click.Command):
                    commands.append(result)
        except CorruptRecordError:
            # As for the MindQL extensions above.
            raise
        except Exception as exc:  # noqa: BLE001 -- an extension may fail in any way; skip it
            logger.warning(
                "Failed to load CLI extension %s: %s; stack (file:line in function, not a full "
                "exception-chain rendering):\n%s",
                ep.name,
                _describe_for_log(exc),
                _frame_only_stack(exc),
            )

    return commands


class _ExtensionAwareGroup(click.Group):
    """Click group that discovers extension commands only when needed.

    Built-in commands resolve without importing third-party entry points. Global
    help discovers extensions so they remain visible by default, while the
    ``--no-extensions`` control suppresses discovery and hides commands loaded by
    an earlier in-process invocation.
    """

    _extension_commands_loaded = False
    _extension_discovery_in_progress = False
    _extension_command_names: frozenset[str] = frozenset()

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        """Capture the disable control before eager options such as help run."""
        env_value = os.environ.get("ENGRAVA_DISABLE_EXTENSIONS")
        disabled_by_env = (
            env_value is not None and env_value.strip().lower() not in _FALSE_ENV_FLAG_VALUES
        )
        ctx.meta[_DISABLE_EXTENSIONS_META_KEY] = "--no-extensions" in args or disabled_by_env
        return super().parse_args(ctx, args)

    @staticmethod
    def _extensions_disabled(ctx: click.Context) -> bool:
        """Return whether extension loading is disabled for this invocation."""
        return bool(
            ctx.meta.get(_DISABLE_EXTENSIONS_META_KEY, False)
            or ctx.params.get("disable_extensions", False)
        )

    def _register_extension_commands(self) -> None:
        """Discover and register installed extension commands once.

        A scan that fails publishes nothing and leaves the group not completed, so the
        next lookup or listing scans again. A call made while a scan is running (an
        entry point that lists the group while it loads) returns at once.
        """
        if self._extension_commands_loaded or self._extension_discovery_in_progress:
            return

        self._extension_discovery_in_progress = True
        try:
            staged = self._stage_extension_commands()
            if staged:
                # Publication calls no extension code: the staged names are exact ``str``
                # read once while staging. A name registered while the scan ran keeps its
                # command. The group's own mapping is updated in place, so a mapping the
                # caller supplied, or shares with another group, stays the registry.
                additions = {
                    name: command for name, command in staged.items() if name not in self.commands
                }
                names = frozenset(additions)
                self.commands.update(additions)
                self._extension_command_names = names
            self._extension_commands_loaded = True
        finally:
            self._extension_discovery_in_progress = False

    def _stage_extension_commands(self) -> dict[str, click.Command]:
        """Scan the entry points and return the commands to publish, keyed by their name.

        Nothing is registered here. A built-in name, or a name an earlier extension
        already took, is skipped, so the first claimant keeps it.
        """
        try:
            discovered = _discover_extension_commands()
        except CorruptRecordError as exc:
            # Discovery runs before any command, so no command boundary is there to report
            # a record an extension's entry point could not read: report it here, under
            # the same kind and exit code.
            msg = f"{_CORRUPT_RECORD_KIND}: {_terminal_exception_text(exc)}"
            raise click.ClickException(msg) from None
        staged: dict[str, click.Command] = {}
        # Each command object's name is read once per scan, even when discovery returns the
        # same object more than once. Keyed by identity, so no extension object is hashed or
        # compared; ``discovered`` keeps every object alive, so no identity is reused.
        names_read: dict[int, str | None] = {}
        for command in discovered:
            identity = id(command)
            if identity in names_read:
                command_name = names_read[identity]
            else:
                raw_name = command.name
                command_name = None if raw_name is None else own_str(raw_name)
                names_read[identity] = command_name
            if command_name is None:
                logger.warning("Ignoring unnamed CLI extension command")
                continue
            if command_name in self.commands or command_name in staged:
                logger.warning(
                    "Ignoring CLI extension command %r because the name is already registered",
                    command_name,
                )
                continue
            self._check_extension_not_nested_in_chain(command_name, command)
            staged[command_name] = command
        return staged

    def _check_extension_not_nested_in_chain(self, name: str, command: click.Command) -> None:
        """Refuse a group under a chain-mode group, as Click's ``add_command`` does.

        The check takes the name read once while staging; Click's ``add_command`` would
        read the command's name again when that name is empty.
        """
        if self.chain and isinstance(command, click.Group):
            msg = (
                f"It is not possible to add the group {name!r} to another"
                f" group {self.name!r} that is in chain mode."
            )
            raise RuntimeError(msg)

    def list_commands(self, ctx: click.Context) -> list[str]:
        """List built-ins and, unless disabled, discovered extension commands."""
        disabled = self._extensions_disabled(ctx)
        if not disabled:
            self._register_extension_commands()

        command_names = super().list_commands(ctx)
        if not disabled:
            return command_names
        return [name for name in command_names if name not in self._extension_command_names]

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        """Resolve built-ins first and load entry points only for unknown commands."""
        disabled = self._extensions_disabled(ctx)
        command = super().get_command(ctx, cmd_name)
        if command is not None and (not disabled or cmd_name not in self._extension_command_names):
            return command
        if disabled:
            return None

        self._register_extension_commands()
        return super().get_command(ctx, cmd_name)


def _configure_verbose_logging(ctx: click.Context) -> None:
    """Emit DEBUG logs from Engrava for the lifetime of one CLI invocation.

    Args:
        ctx: Root Click context used to restore logger state on close.

    """
    package_logger = logging.getLogger("engrava")
    previous_level = package_logger.level
    previous_propagate = package_logger.propagate
    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))

    package_logger.addHandler(handler)
    package_logger.setLevel(logging.DEBUG)
    package_logger.propagate = False

    def _restore_logging() -> None:
        package_logger.removeHandler(handler)
        handler.close()
        package_logger.setLevel(previous_level)
        package_logger.propagate = previous_propagate

    ctx.call_on_close(_restore_logging)


# ------------------------------------------------------------------
# CLI group
# ------------------------------------------------------------------

#: Subcommands that read ``ctx.obj["services_config"]`` / ``["default_embeddings"]``
#: / ``["full_config"]`` — see the ``cli()`` group callback below, which loads
#: a ``--config`` file only when the invoked subcommand is one of these two.
_SERVICES_CONFIG_COMMANDS = frozenset({"snapshot", "restore"})


def _reject_option_shaped_value(
    ctx: click.Context, param: click.Parameter, value: str | None
) -> str | None:
    """Refuse a value that looks like another option instead of silently taking it.

    ``--db`` and ``--config`` are plain string options: like ``argparse``,
    Click's parser treats whatever token immediately follows one as its
    value -- even when that token itself starts with ``-`` and spells out
    another known flag. Without this check ``engrava --db --json remember "x"``
    would bind ``--db`` to the literal string ``"--json"``, create a
    database called ``--json`` and store the thought there, with the caller's
    requested ``--json`` output not taking effect --
    a silent write to the wrong place that defeats the very flag meant to
    make the outcome machine-readable.

    This rejects any ``--db`` / ``--config`` value starting with ``-`` -- the
    whole shape of the ambiguity, not just the ``--json`` instance of it -- as a
    Click-level usage error, before either option's value ever reaches a
    memory-verb's own resolution logic. A caller who genuinely needs such a path
    can disambiguate it the usual shell way, by prefixing it (``./--json``).

    Args:
        ctx: The option's Click context, forwarded to ``BadParameter`` for
            its usage-message formatting.
        param: The option being validated (``--db`` or ``--config``).
        value: The parsed value, or ``None`` when the option was omitted.

    Returns:
        ``value`` unchanged, when it does not look like another option.

    Raises:
        click.BadParameter: ``value`` starts with ``-``.

    """
    if value is not None and value.startswith("-"):
        message = (
            f"{value!r} looks like an option, not a path. "
            f"Prefix it (e.g. './{value}') if this is really the intended path."
        )
        raise click.BadParameter(message, ctx=ctx, param=param)
    return value


@click.group(cls=_ExtensionAwareGroup)
@click.option(
    "--db",
    "db_path",
    default=None,
    callback=_reject_option_shaped_value,
    help="Path to SQLite database.",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["json", "table", "csv"]),
    default="table",
    help="Output format.",
)
@click.option("--verbose", is_flag=True, help="Enable verbose output.")
@click.option(
    "--no-extensions",
    "disable_extensions",
    is_flag=True,
    envvar="ENGRAVA_DISABLE_EXTENSIONS",
    help="Disable installed CLI and MindQL extension entry points.",
)
@click.option(
    "--config",
    "config_path",
    default=None,
    callback=_reject_option_shaped_value,
    help="Path to engrava.yaml (also ENGRAVA_CONFIG env).",
)
@click.pass_context
def cli(
    ctx: click.Context,
    db_path: str | None,
    output_format: str,
    *,
    verbose: bool,
    disable_extensions: bool,
    config_path: str | None,
) -> None:
    """Engrava — standalone thought-graph CLI.

    Manage an engrava SQLite database: inspect, query, snapshot,
    restore, garbage-collect, migrate, and export.
    """
    ctx.ensure_object(dict)
    cfg = EngravaCLIConfig.resolve(
        db_path=db_path,
        output_format=output_format,
        verbose=verbose,
        config_path=config_path,
        disable_extensions=disable_extensions,
    )
    ctx.obj["config"] = cfg

    if cfg.verbose:
        _configure_verbose_logging(ctx)
        logger.debug("Verbose logging enabled")

    # Pre-load services config for --service default resolution. Gated on the
    # two commands that actually read ``services_config`` / ``default_embeddings``
    # / ``full_config`` off ``ctx.obj`` (``snapshot`` and ``restore`` — see
    # their own bodies below): every other command, including the memory
    # verbs (they resolve their own database through
    # engrava.cli.store_resolution and never touch any of these values),
    # skips this load — and its failure. A group callback runs before Click
    # even knows which subcommand's options to parse, so an unconditional
    # load would raise on a broken --config before a subcommand's own
    # precedence logic ever ran, whatever --db said.
    services_cfg = None
    default_embeddings = None
    full_config = None
    subcommand = ctx.invoked_subcommand
    if subcommand in _SERVICES_CONFIG_COMMANDS and cfg.config_path is not None:
        from engrava.config import load_config  # noqa: PLC0415

        try:
            ms_config = load_config(cfg.config_path)
        except ConfigError as exc:
            click.echo(f"Error: {_terminal_exception_text(exc)}", err=True)
            sys.exit(1)
        except CorruptRecordError as exc:
            # No command boundary is above this callback: report a damaged record under
            # its own kind and exit code, as every other boundary does.
            _report_corrupt_record(exc, command=subcommand, db_path=cfg.config_path)
        except Exception as exc:  # noqa: BLE001 -- deliberate: this load's one catch-all boundary
            # A directory or a file that is not UTF-8 raises ``OSError`` or
            # ``UnicodeDecodeError`` here, before any command body runs, so no
            # command's own boundary is there to report it: say which command and
            # which path, as ``_run_command`` does for the others.
            try:
                description = _describe_exception(exc)
            except CorruptRecordError as corrupt:
                _report_corrupt_record(corrupt, command=subcommand, db_path=cfg.config_path)
            click.echo(f"{subcommand}: {cfg.config_path}: unexpected {description}", err=True)
            sys.exit(1)
        services_cfg = ms_config.services
        default_embeddings = ms_config.embeddings
        full_config = ms_config
    ctx.obj["services_config"] = services_cfg
    ctx.obj["default_embeddings"] = default_embeddings
    # The full parsed config, passed to EngravaManager as ``base_config`` so
    # a multi-service CLI command gets the same journal / hygiene / TTL /
    # hooks / dreaming wiring a single-database ``from_config`` open gets,
    # instead of only the PRAGMAs and the embedding provider.
    ctx.obj["full_config"] = full_config

    # Whether --db (or ENGRAVA_DB) was actually supplied, as opposed to
    # cfg.db_path holding the CLI's own hardcoded default. EngravaCLIConfig
    # folds "explicit" and "defaulted" into one value once resolved, so the
    # memory verbs' shared store-resolution helper (see
    # engrava.cli.store_resolution) needs this computed the same way here,
    # from the raw option, mirroring EngravaCLIConfig.resolve's own
    # truthiness check rather than re-deriving a different one.
    ctx.obj["db_explicit"] = bool(db_path) or bool(os.environ.get("ENGRAVA_DB"))


# ------------------------------------------------------------------
# info
# ------------------------------------------------------------------


@cli.command()
@click.pass_context
def info(ctx: click.Context) -> None:
    """Show a metrics snapshot for the current database."""
    cfg: EngravaCLIConfig = ctx.obj["config"]

    async def _info() -> None:
        if not cfg.db_path.exists():
            click.echo(f"Database not found: {cfg.db_path}")
            sys.exit(1)

        async with _opened_db(cfg) as conn:
            database_schema_version = await _read_schema_version(conn)
            _apply_read_schema_gate_for_version(database_schema_version, command="info")
            store = SqliteEngravaCore(conn)
            metrics = await store.metrics()
            metrics_fields = asdict(metrics)
            metrics_schema_version = metrics_fields.pop("schema_version")
            stats: dict[str, Any] = {
                "db_path": str(cfg.db_path.resolve()),
                "metrics_schema_version": metrics_schema_version,
                "database_schema_version": database_schema_version,
                **metrics_fields,
            }

            if cfg.output_format == "json":
                click.echo(json.dumps(stats, indent=2))
            else:
                click.echo(f"Database: {stats['db_path']}")
                click.echo(
                    f"Metrics schema version: {stats['metrics_schema_version']} "
                    f"(database schema version: {stats['database_schema_version']})"
                )
                click.echo(
                    f"Thoughts: {stats['thoughts']['total']} ({stats['thoughts']['by_type']})"
                )
                click.echo(f"Edges: {stats['edges']['total']} ({stats['edges']['by_type']})")
                click.echo(f"Storage: {stats['storage']['total_bytes']} bytes")
                embeddings = stats["embeddings"]
                if embeddings is not None:
                    identity = (
                        f" (model: {embeddings['model_name']}, "
                        f"dimension: {embeddings['dimension']})"
                        if embeddings["model_name"] is not None
                        else ""
                    )
                    click.echo(
                        f"Embeddings: {embeddings['embedded']} of {embeddings['eligible']} "
                        f"embedded, {embeddings['missing']} missing{identity}"
                    )
                click.echo(
                    "Search latency: "
                    f"n={stats['search_latency']['sample_count']} "
                    f"p50={stats['search_latency']['p50_ms']:.1f}ms "
                    f"p95={stats['search_latency']['p95_ms']:.1f}ms "
                    f"p99={stats['search_latency']['p99_ms']:.1f}ms"
                )

    _run_command(_info(), command="info", db_path=cfg.db_path)


# ------------------------------------------------------------------
# verify
# ------------------------------------------------------------------

#: Said after a valid chain with no entries: why there is nothing to verify, and how to change it.
_EMPTY_JOURNAL_NOTE = (
    " Journal recording is opt-in: set journal.enabled: true in engrava.yaml to record "
    "thought and edge mutations and action state transitions made through that configuration."
)


@cli.command()
@click.pass_context
def verify(ctx: click.Context) -> None:
    """Verify the audit journal's hash chain for the current database.

    Walks every recorded journal entry in sequence order, recomputes each
    SHA-256 hash, and checks the link to the entry before it. The chain is
    verified whether or not journaling is enabled now, so a journal recorded
    in an earlier session is still auditable.

    Entries written before 0.8.0 use the first hash format and verify as
    before, but their field boundaries, entry_id and created_at are not bound
    by the hash. When there are any, the output names how many
    (legacy_entries in the JSON output). A row that cannot be read (invalid
    text, a BLOB, or a delta that is not JSON) is a failed verification, not
    an error.

    Exits 0 when the chain verifies and 1 when it does not (or when the
    database is missing).

    \f
    The check is ``SqliteEngravaCore.verify_journal()``, run after the
    read-side schema gate (``_apply_read_schema_gate``).
    """  # noqa: D301 -- the form feed is click's cut of the help page
    cfg: EngravaCLIConfig = ctx.obj["config"]

    async def _verify() -> None:
        if not cfg.db_path.exists():
            click.echo(f"Database not found: {cfg.db_path}")
            sys.exit(1)

        async with _opened_db(cfg) as conn:
            await _apply_read_schema_gate(conn, command="verify")
            store = SqliteEngravaCore(conn)
            result = await store.verify_journal()

            if cfg.output_format == "json":
                click.echo(json.dumps(asdict(result), indent=2))
            elif result.valid and not result.legacy_entries:
                summary = f"Journal integrity OK — {result.entries_checked} entries verified."
                if result.entries_checked == 0:
                    summary += _EMPTY_JOURNAL_NOTE
                click.echo(summary)
            elif result.valid:
                click.echo(
                    f"Journal integrity OK - {result.entries_checked} entries verified, "
                    f"{result.legacy_entries} of them in the earlier hash format "
                    "(field boundaries, entry_id and created_at not bound)."
                )
            else:
                earlier = (
                    f", {result.legacy_entries} in the earlier hash format"
                    if result.legacy_entries
                    else ""
                )
                click.echo(
                    f"Journal integrity FAILED at sequence {result.first_invalid_sequence}: "
                    f"{result.error_message} "
                    f"({result.entries_checked} entries checked{earlier})."
                )

            if not result.valid:
                sys.exit(1)

    _run_command(_verify(), command="verify", db_path=cfg.db_path)


# ------------------------------------------------------------------
# query
# ------------------------------------------------------------------


def _resolve_query_target(cfg: EngravaCLIConfig, *, db_explicit: bool) -> ResolvedStore:
    """Resolve the one database a ``query`` invocation means, as the memory verbs do.

    Args:
        cfg: The resolved CLI config.
        db_explicit: Whether ``--db`` (or ``ENGRAVA_DB``) was supplied.

    Returns:
        The target. For the config tier it carries the configuration parsed while
        resolving, so a configured open never loads the file a second time.

    """
    try:
        return resolve_store_target(cfg, db_explicit=db_explicit)
    except ConfigError as exc:
        click.echo(f"Error: {_terminal_exception_text(exc)}", err=True)
        sys.exit(1)


async def _execute_and_print(
    store: SqliteEngravaCore,
    parsed: MindQLQuery,
    extensions: dict[str, MindQLExtension],
    output_format: str,
) -> None:
    """Run a parsed query on *store* and print its rows.

    Args:
        store: The store to execute on.
        parsed: The parsed query.
        extensions: The registered MindQL extension commands.
        output_format: ``json``, ``table`` or ``csv``.

    """
    from engrava.mindql.parser import MindQLParseError  # noqa: PLC0415

    try:
        result = await store.execute_mindql(parsed, extensions=extensions)
    except (MindQLParseError, ThoughtNotFoundError, InvalidRevisionTokenError) as exc:
        click.echo(f"Query error: {_exception_text(exc)}", err=True)
        sys.exit(1)
    click.echo(_format_rows(result.rows, output_format, columns=result.columns))


@cli.command()
@click.argument("mql")
@click.pass_context
def query(ctx: click.Context, mql: str) -> None:
    """Execute a MindQL query and display results.

    Accepts FIND, COUNT, SELECT, registered extension commands, and the four
    mutations CREATE, UPDATE, DELETE and INVALIDATE, each of which names one
    thought, edge or action by id and prints one outcome row. The database is
    chosen as remember and recall choose theirs: a non-empty --db or
    ENGRAVA_DB first, then the database.path of --config, then ./engrava.db.
    A mutation needs a database at the current schema version and, under
    --config, runs through the store that file configures.

    For example:

    \b
        engrava query "FIND thoughts WHERE lifecycle_status = 'ACTIVE'"
        engrava query "COUNT thoughts WHERE priority = 'P1'"
        engrava query "SELECT thought_id, essence FROM thought LIMIT 5"
        engrava query "UPDATE THOUGHT 't1' SET priority = P1 EXPECT REVISION 'rv1.abc'"

    \f
    The target is resolved by ``_resolve_query_target`` and the parsed query
    runs through ``execute_mindql()``.
    """  # noqa: D301 -- the form feed is click's cut of the help page
    cfg: EngravaCLIConfig = ctx.obj["config"]
    db_explicit: bool = bool(ctx.obj.get("db_explicit", False))

    async def _resolve() -> ResolvedStore:
        return _resolve_query_target(cfg, db_explicit=db_explicit)

    # Resolved first, so that a failure opening the database names the one this
    # invocation means. A failure reading --config names no database.
    resolved: ResolvedStore = _run_command(_resolve(), command="query", db_path=None)

    async def _query() -> None:
        target = resolved.db_path
        if not target.exists():
            click.echo(f"Database not found: {target}")
            sys.exit(1)

        from engrava.mindql.parser import (  # noqa: PLC0415
            MUTATION_COMMANDS,
            MindQLCommand,
            MindQLParseError,
            parse,
        )

        target_cfg = cfg if target == cfg.db_path else replace(cfg, db_path=target)
        # A mutation under --config opens the configured store, but only after the
        # write gate has passed on the bare connection below.
        configured: tuple[MindQLQuery, dict[str, MindQLExtension]] | None = None
        async with _opened_db(target_cfg) as conn:
            try:
                # Gather extension commands from loaded extensions
                extensions = _load_mindql_extensions() if cfg.extensions_enabled else {}
                known_names = set(extensions.keys())

                try:
                    parsed = parse(mql, known_extensions=known_names)
                except MindQLParseError as exc:
                    click.echo(f"Parse error: {_exception_text(exc)}", err=True)
                    sys.exit(1)

                # The schema-version gate classifies the *parsed* command, not
                # the CLI command name — FIND/COUNT/SELECT are reads (warn and
                # attempt on a behind schema); EXTENSION is gated as destructive
                # even though a handler runs under a read-only accessor rather
                # than the live connection (see
                # ReadOnlyAccessor in engrava.mindql.executor): a stale schema
                # can still be one a handler's assumptions about column shape
                # do not hold against. A mutation writes, so it takes the
                # destructive gate too. Every classification also refuses a
                # newer-than-head schema outright.
                schema_version = await _read_schema_version(conn)
                is_mutation = parsed.command in MUTATION_COMMANDS
                if parsed.command is MindQLCommand.EXTENSION or is_mutation:
                    _apply_destructive_schema_gate_for_version(schema_version, command="query")
                else:
                    _apply_read_schema_gate_for_version(schema_version, command="query")

                if is_mutation and resolved.config is not None:
                    configured = (parsed, extensions)
                else:
                    await _execute_and_print(
                        SqliteEngravaCore(conn), parsed, extensions, cfg.output_format
                    )
            except MindQLParseError as exc:
                click.echo(f"Query error: {_exception_text(exc)}", err=True)
                sys.exit(1)

        if configured is not None:
            from engrava.infrastructure.opener import open_store  # noqa: PLC0415

            # The configuration parsed at resolution, pinned to the path that was gated:
            # the file is not read again, so it cannot name another database.
            async with open_store(target, config=resolved.config) as store:
                await _execute_and_print(store, *configured, cfg.output_format)

    _run_command(_query(), command="query", db_path=resolved.db_path)


# ------------------------------------------------------------------
# Atomic output writing (shared by snapshot and export)
# ------------------------------------------------------------------
#
# Both writers write to a temporary file in *the target's own directory*
# first, flush and fsync it, and only publish it onto the real path with
# `os.replace` once every read it depends on has completed successfully.
# Opening the `-o` path directly (`open("w")` / `Path.write_text`) would
# truncate whatever was already there before a single byte of the new output
# exists, so a write that fails part-way -- a full disk, a cancelled task, a
# `KeyboardInterrupt` -- would leave the previous good file destroyed and
# replaced by a truncated one.
# `os.replace` is atomic on POSIX when it succeeds, and can fail when the two
# paths are on different filesystems -- a system-wide temp directory cannot
# promise they share one, which is why the temporary file is created next to
# its target instead. A failure before a successful `os.replace` leaves an
# existing target as it was and removes the temporary file (best effort);
# nothing after a successful replace runs except reporting the result.


def _resolve_real_output_path(out: Path) -> Path:
    """Resolve *out* to its real, symlink-followed filesystem path.

    The temporary file and the final publish both target this, not *out*
    itself: ``os.replace`` on a symlink destination replaces the link's own
    directory entry, not the file it points to, so publishing straight onto
    a symlinked ``-o`` would silently sever it and leave the old target file
    it pointed to untouched and orphaned. Resolving first, and then writing
    and replacing the real file underneath the link, is what keeps a
    symlinked ``-o`` path pointing at the (now-updated) real file.

    A plain sync helper — not inlined in the async writers that call it — so
    ``os.path.realpath``'s blocking filesystem lookup happens in one place
    outside their coroutine bodies, matching this module's other blocking
    path helpers (:func:`_refuse_output_onto_live_database`,
    :func:`_open_same_directory_tempfile`).

    Args:
        out: The user-requested output path, not yet resolved.

    Returns:
        The real path *out* resolves to. A hard-linked ``-o`` has no
        distinct "real path" to resolve to beyond itself — replacing it
        necessarily creates a new file under a shared name, leaving any
        other hard link to the old one holding the old content.

    """
    return Path(os.path.realpath(out))


def _refuse_output_onto_live_database(out: Path, db_path: Path) -> None:
    """Exit cleanly if *out* would publish over the live database or its WAL/SHM files.

    The atomic replace below is unconditional -- it does not inspect what it
    is about to overwrite -- so without this guard, pointing ``-o`` at the
    very database being read (directly, through a relative spelling, or
    through a symlink) would silently swap the live database for a
    snapshot/export of itself the moment the replace lands. The database's
    ``-wal`` / ``-shm`` companions are refused the same way: replacing either
    out from under a WAL-mode connection corrupts it exactly as replacing the
    main file would.

    Both paths are resolved (``Path.resolve()``) before comparison, which
    already catches a relative spelling and a symlink to the same file --
    resolving follows symlinks and normalizes the result. ``Path.samefile``
    is checked too, for the same-inode cases resolution alone can miss (e.g.
    a hard link), whenever both paths exist to ask it about.

    Args:
        out: The user-requested output path, not yet resolved.
        db_path: The database file this command is reading from.

    """
    resolved_out = out.resolve()
    resolved_db = db_path.resolve()
    protected = (resolved_db, Path(f"{resolved_db}-wal"), Path(f"{resolved_db}-shm"))

    def _names_the_same_file(candidate: Path) -> bool:
        if resolved_out == candidate:
            return True
        try:
            return resolved_out.exists() and candidate.exists() and resolved_out.samefile(candidate)
        except OSError:
            return False

    for candidate in protected:
        if _names_the_same_file(candidate):
            click.echo(
                f"Refusing to write output to {out}: it names the live "
                f"database ({db_path}) or one of its -wal/-shm files. Choose "
                "a different --output path.",
                err=True,
            )
            sys.exit(1)


# Bounded so a persistent name collision can't retry forever -- with a
# 64-bit random suffix, exhausting this is not expected to happen in
# practice; it exists so a pathological directory fails loudly instead of
# hanging.
_MAX_TEMP_NAME_ATTEMPTS = 10


def _open_same_directory_tempfile(out: Path) -> tuple[Path, TextIO]:
    """Open a temporary file in *out*'s own directory, ready to become *out*.

    Same directory, never a shared temp directory -- see this section's own
    docstring above for why. Created with ``os.open(..., O_CREAT | O_EXCL,
    0o666)`` under a randomly-suffixed name, rather than ``tempfile.mkstemp``:
    the kernel applies the process umask to that ``0o666`` exactly as a plain
    ``open(path, "w")`` would, so a fresh output file comes out with the
    same permissions, not ``mkstemp``'s always-``0o600``. Reading the umask to
    replicate that ourselves would mean flipping it to ``0`` and back, which
    is process-wide state. When *out* already exists, it keeps its permission
    bits (read, write and execute for user, group and other), copied onto the
    new file with ``os.fchmod`` instead: a replace must not silently widen or
    narrow permissions on an existing file.

    Args:
        out: The path this temporary file is standing in for.

    Returns:
        The temporary file's path and its already-open text-mode handle.

    Raises:
        FileExistsError: If a unique name could not be found within
            :data:`_MAX_TEMP_NAME_ATTEMPTS` tries.

    """
    directory = out.parent
    for _attempt in range(_MAX_TEMP_NAME_ATTEMPTS):
        tmp_path = directory / f".{out.name}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            continue
        break
    else:
        msg = (
            f"could not create a unique temporary file next to {out} after "
            f"{_MAX_TEMP_NAME_ATTEMPTS} attempts"
        )
        raise FileExistsError(msg)

    try:
        try:
            target_mode = out.stat().st_mode & 0o777
        except FileNotFoundError:
            pass
        else:
            os.fchmod(fd, target_mode)
        f = os.fdopen(fd, "w", encoding="utf-8")
    except BaseException:
        # `f` (the `fdopen` wrapper) never came into being on this path --
        # `fd` has no owner yet, so it's closed directly rather than leaked
        # along with the file it names. This covers a failing `fchmod` and a
        # failing `fdopen` itself alike: both leave `fd` unwrapped.
        os.close(fd)
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path, f


def _discard_atomic_temp(tmp_path: Path) -> None:
    """Best-effort removal of a temporary file that must not be published."""
    tmp_path.unlink(missing_ok=True)


def _publish_atomic_replacement(tmp_path: Path, out: Path) -> None:
    """Publish *tmp_path* onto *out* -- the guarantee's boundary.

    A failure before the replace succeeds leaves an existing *out* as it was
    and removes *tmp_path* (best effort). After it, *out* holds the
    complete new output, and nothing that follows may undo that -- this must
    be the last operation that can fail before the caller reports success.

    Args:
        tmp_path: The fully-written temporary file, in the same directory as
            *out*.
        out: The publication target.

    """
    try:
        # `os.replace` explicitly, not `Path.replace`: this is the exact
        # publication call the acceptance tests patch to inject a
        # publication-boundary failure, and the one thing standing between
        # this whole module and a `shutil.copy`-shaped implementation that
        # would silently drop the atomicity this section exists for.
        os.replace(tmp_path, out)  # noqa: PTH105
    except BaseException:
        _discard_atomic_temp(tmp_path)
        raise


# ------------------------------------------------------------------
# snapshot (export to JSONL)
# ------------------------------------------------------------------


async def _snapshot_metadata_record(conn: Any) -> dict[str, Any]:  # noqa: ANN401
    """Build the ``{"_type": "metadata", ...}`` header record for a snapshot.

    Reads the stamped schema version, the embedding-model lock (name +
    dimension) when present, and the restore epoch (always written; ``0`` for
    a database no restore has touched). Called from inside the same read
    transaction :func:`_export_db_to_jsonl` opens for its table scans, so this
    header describes the same database state the four table streams do.

    Args:
        conn: Open aiosqlite connection, inside an open read transaction.

    Returns:
        The metadata record, ready to serialize as the snapshot's first line.

    """
    cursor = await conn.execute("PRAGMA user_version")
    row = await cursor.fetchone()
    schema_version = int(row[0]) if row else 0

    model_name: str | None = None
    dimension: int | None = None
    try:
        cursor = await conn.execute(
            "SELECT value FROM _metadata WHERE key = 'embedding_model_name'"
        )
        mrow = await cursor.fetchone()
        if mrow:
            model_name = mrow[0]
        cursor = await conn.execute("SELECT value FROM _metadata WHERE key = 'embedding_dimension'")
        drow = await cursor.fetchone()
        if drow:
            dimension = int(drow[0])
    except (sqlite3.Error, ValueError, TypeError):
        logger.debug("_metadata table not available for snapshot headers")

    meta_record: dict[str, Any] = {
        "_type": "metadata",
        "schema_version": schema_version,
    }
    if model_name is not None:
        meta_record["embedding_model_name"] = model_name
    if dimension is not None:
        meta_record["embedding_dimension"] = dimension
    meta_record["restore_epoch"] = await _snapshot_restore_epoch(conn)
    return meta_record


async def _snapshot_restore_epoch(conn: Any) -> int:  # noqa: ANN401
    """Read the restore epoch a snapshot header records.

    Read outside the broad ``except`` in :func:`_snapshot_metadata_record`, so a
    malformed stored value fails the snapshot instead of being dropped from the
    header. A database with no ``_metadata`` table at all has never been
    restored into and reads ``0``.

    Args:
        conn: Open aiosqlite connection, inside an open read transaction.

    Returns:
        The stored restore epoch, or ``0`` when there is none.

    Raises:
        click.ClickException: If the stored epoch is not a non-negative integer.

    """
    cursor = await conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = '_metadata'"
    )
    if await cursor.fetchone() is None:
        return 0
    return await _read_restore_epoch(conn)


async def _read_restore_epoch(conn: Any) -> int:  # noqa: ANN401
    """Read the restore epoch, reporting a malformed stored value as a command error.

    Args:
        conn: Open aiosqlite connection.

    Returns:
        The stored restore epoch, or ``0`` when the key is absent.

    Raises:
        click.ClickException: If the stored epoch is not a non-negative integer.

    """
    try:
        return await read_restore_epoch(conn)
    except MalformedRestoreEpochError as exc:
        raise click.ClickException(_exception_text(exc)) from exc


_SELECT_ALL_CORE_TABLE_SQL: dict[CoreTable, str] = {
    CoreTable.THOUGHT: "SELECT * FROM thought",
    CoreTable.EDGE: "SELECT * FROM edge",
    CoreTable.EMBEDDING: "SELECT * FROM embedding",
    CoreTable.ACTION: "SELECT * FROM action",
}


async def _checked_payload_rows(
    conn: Any,  # noqa: ANN401
    table: CoreTable,
    *,
    where: str = "",
    params: Sequence[object] = (),
) -> AsyncIterator[dict[str, Any]]:
    """Scan ``thought`` or ``edge`` and yield each row, refusing the first damaged one.

    The two payload columns (``metadata_json``, and ``provenance`` on a thought) are
    read as bytes in a UTF-8 database, so a value the sqlite3 driver could not decode
    reaches the payload check instead of failing the fetch with an error that quotes
    it. Each row is judged as hydration judges it (see
    :func:`~engrava.infrastructure.sqlite.engrava_core._read_stored_payloads`); a
    damaged one raises :class:`~engrava.domain.exceptions.CorruptRecordError` naming
    it, before any later row is yielded. A decodable payload is yielded as text,
    whatever its storage class, so a snapshot or export of a store never holds raw
    bytes for these columns.

    Args:
        conn: Open aiosqlite connection, inside the caller's read transaction.
        table: ``CoreTable.THOUGHT`` or ``CoreTable.EDGE``.
        where: An optional `` WHERE ...`` clause (with its leading space) built only
            from ``?`` placeholders.
        params: The values bound to the clause.

    Yields:
        One column-name-to-value dict per row, in storage order.

    Raises:
        CorruptRecordError: Naming the first damaged row.

    """
    kind: Literal["thought", "edge"] = "thought" if table is CoreTable.THOUGHT else "edge"
    codec = await _read_payload_codec(conn)
    columns = await _payload_safe_columns(conn, kind, codec)
    cursor = await conn.execute(
        f"SELECT {columns} FROM {kind}{where}",  # noqa: S608 -- the table is an enum member; the clause holds only ``?`` placeholders
        params,
    )
    names = [desc[0] for desc in cursor.description] if cursor.description else []
    async for row in cursor:
        record = dict(zip(names, row, strict=True))
        payloads = _read_stored_payloads(
            record.get("metadata_json"),
            record.get("provenance"),
            codec=codec,
            adapter=_THOUGHT_METADATA_ADAPTER if kind == "thought" else _EDGE_METADATA_ADAPTER,
            has_provenance=kind == "thought",
        )
        _refuse_if_damaged(kind, record[f"{kind}_id"], payloads)
        for column in ("metadata_json", "provenance"):
            value = record.get(column)
            if value is not None:
                record[column] = _stored_text(value, codec=codec)
        yield record


async def _stream_table_records(conn: Any, f: TextIO, table: CoreTable) -> int:  # noqa: ANN401
    """Scan one core table and append its rows to an open snapshot file.

    Called once per table, inside the same read transaction every other
    call in the same export shares -- this function itself runs exactly one
    ``SELECT`` and does not open or close a transaction.

    Args:
        conn: Open aiosqlite connection, inside an open read transaction.
        f: The snapshot file, already open for text writing.
        table: Which core table to scan.

    Returns:
        The number of records written for this table.

    """
    written = 0
    if table in (CoreTable.THOUGHT, CoreTable.EDGE):
        # A damaged payload stops the whole snapshot, naming the record: nothing is
        # published (the caller discards the temporary file).
        async for checked in _checked_payload_rows(conn, table):
            line = json.dumps(
                {"_type": table.value, "data": checked}, default=str, ensure_ascii=False
            )
            f.write(line + "\n")
            written += 1
        return written
    cursor = await conn.execute(_SELECT_ALL_CORE_TABLE_SQL[table])
    keys = [desc[0] for desc in cursor.description] if cursor.description else []
    async for row in cursor:
        record: dict[str, Any] = {}
        for i, key in enumerate(keys):
            val = row[i]
            if isinstance(val, bytes):
                import base64  # noqa: PLC0415

                val = base64.b64encode(val).decode("ascii")
            record[key] = val
        line = json.dumps(
            {"_type": table.value, "data": record},
            default=str,
            ensure_ascii=False,
        )
        f.write(line + "\n")
        written += 1
    return written


async def _export_db_to_jsonl(
    conn: Any,  # noqa: ANN401
    out: Path,
    *,
    db_path: Path,
) -> tuple[int, Path, Path]:
    """Export all core tables from a connection to a JSONL file.

    Writes metadata header, then thought/edge/embedding/action records, into
    a temporary file next to *out*'s real target -- see the "Atomic output
    writing" section above. **Does not publish.** Publication (``os.replace``)
    is the caller's job, once the caller has finished closing whatever it
    used to read *conn* (a `commit()`, a connection close, a manager
    teardown) -- only the caller knows when that is fully done, and a
    failure in any of it must still discard the temporary file this
    function created rather than let a partially-closed read publish
    anyway. Every failure from here through a successful return -- opening
    the read transaction, streaming rows, closing it -- leaves an existing
    *out* byte-identical and removes the temporary file itself.

    **Precondition:** the caller has exclusive use of *conn* for the
    duration of this call -- no other task issues statements on it while
    this call is in flight. Every caller satisfies this: the
    single-database ``snapshot`` path's own ``_opened_db`` connection, the
    ``--service`` path's store connection (opened fresh for that one
    command), and the upgrade-path verification script's own connection are
    each used by nothing else for as long as the call is running. The
    rollback rule below reads *conn*'s transaction state once, before this
    call touches it at all, and relies on nothing else changing that state
    concurrently -- a transaction opened by some other task on the same
    connection between that read and this call's own ``BEGIN`` would not be
    this function's to roll back, and nothing here could tell the two
    apart.

    Args:
        conn: Open aiosqlite connection, exclusively owned by the caller
            for the duration of this call -- see the precondition above.
        out: Output file path. A symlink is followed to its real target,
            which is what actually gets written and later replaced -- the
            symlink itself is never touched, so it keeps pointing at the
            (now-replaced) real file.
        db_path: The database file *conn* is reading. Refused as an output
            target, along with its ``-wal``/``-shm`` companions -- see
            :func:`_refuse_output_onto_live_database`.

    Returns:
        The total number of records exported, the fully-written,
        not-yet-published temporary file's path, and the real (symlink-
        resolved) path it must be published onto -- pass both to
        :func:`_publish_atomic_replacement` once every closing step that can
        fail has completed.

    """
    total = 0
    _refuse_output_onto_live_database(out, db_path)
    real_out = _resolve_real_output_path(out)
    tmp_path, f = _open_same_directory_tempfile(real_out)

    # Read before this call touches `conn` at all -- see the `except` block
    # for why that matters more than tracking whether our own `await
    # conn.execute("BEGIN")` below returned successfully.
    caller_in_transaction = conn.in_transaction
    try:
        try:
            # Opening the transaction is inside this same discard-on-failure
            # region: a failing or cancelled `BEGIN` must still remove the
            # temporary file this function already created, not leak it
            # along with `f`'s file handle.
            #
            # Opened explicitly, before any read, so the metadata header and
            # all four table scans below observe one consistent database
            # state -- the same before-or-after state relative to any
            # concurrent writer, for the whole export -- rather than each
            # `await conn.execute(...)` running as its own independent
            # implicit read. A writer committing a new thought and its edge
            # between two scans could otherwise leave the edge in the
            # snapshot while the thought it references never made it in,
            # which restore later refuses as a dangling foreign key. This
            # mirrors how `_import_records_to_db` opens its own explicit
            # `BEGIN` rather than depending on the driver's
            # implicit-transaction default -- read-only here, so the
            # transaction is closed with a `commit()` (equivalent to
            # `rollback()` for a read, but matches the pattern the write
            # path already uses) rather than left open.
            await conn.execute("BEGIN")
            meta_record = await _snapshot_metadata_record(conn)
            f.write(json.dumps(meta_record, ensure_ascii=False) + "\n")
            total += 1
            for table in _CORE_TABLES:
                total += await _stream_table_records(conn, f, table)
            f.flush()
            os.fsync(f.fileno())
        finally:
            f.close()
        # The transaction closes only after the temporary file's content is
        # fully written and durable on disk -- a failing or cancelled
        # `commit()` here must still leave `out` untouched, which it can
        # only do while nothing has been published onto it yet.
        await conn.commit()
    except BaseException:
        # Roll back only when `conn` had no transaction open before this
        # call touched it -- at that point any transaction found now is
        # necessarily ours, whether or not our own `await
        # conn.execute("BEGIN")` above ever returned to us. aiosqlite runs
        # `BEGIN` on its worker thread: a cancellation arriving after that
        # thread has already executed it, but before the `await` resumes
        # here, would leave a flag set only on a *successful return* still
        # false, while the transaction it was meant to track is very much
        # open -- checking the connection's state up front instead of
        # trusting our own control flow to have observed it is what closes
        # that gap. `conn` can also arrive already inside a transaction it
        # did not start -- SQLite then refuses this function's own `BEGIN`
        # with "cannot start a transaction within a transaction", and an
        # unconditional rollback here would discard the *caller's*
        # uncommitted writes, which this function never touched and has no
        # business undoing. `_rollback_quietly` on a connection with no
        # transaction open is already a documented no-op, so this never
        # needs to guess which case it is in.
        if not caller_in_transaction:
            await _rollback_quietly(conn)
        _discard_atomic_temp(tmp_path)
        raise

    return total, tmp_path, real_out


async def _run_export_then_discard_on_failure(
    body: Callable[[list[Path]], Coroutine[Any, Any, tuple[int, Path, Path]]],
) -> tuple[int, Path, Path]:
    """Call *body*, discarding its temporary file if anything about the call failed.

    *body* is expected to read the database, call :func:`_export_db_to_jsonl`,
    and finish every step needed to close its own read (a connection close,
    a service manager's ``close_all()``) before returning -- see
    :func:`_export_db_to_jsonl`'s own docstring for why that ordering
    matters. Publication is still the caller's job, once this returns.

    *body* takes one argument: a list to append the temporary file's path to
    as soon as it has one, before doing anything else that can fail (in
    particular, before its own connection/manager teardown). A closing step
    that fails *after* :func:`_export_db_to_jsonl` already returned
    successfully raises from inside the very statement that would otherwise
    return that result -- the return value itself is never handed back, so
    nothing at the call site here could otherwise learn what temporary file
    needs discarding. Recording it into a mutable list *body* already holds
    a reference to, rather than trying to recover it from a raised
    exception or a return value that failure prevented, is what lets this
    function discard it regardless of which step inside *body* failed.

    Args:
        body: The full per-mode export body (single-database or
            per-service), already bound to its own connection/config.

    Returns:
        Whatever *body* returned: the record count, the temporary file, and
        its real publication target.

    """
    produced: list[Path] = []
    try:
        return await body(produced)
    except BaseException:
        if produced:
            _discard_atomic_temp(produced[0])
        raise


@cli.command()
@click.option("-o", "--output", "output_path", default=None, help="Output JSONL file path.")
@click.option(
    "--service",
    "service_name",
    default=None,
    help="Service name (multi-service mode).",
)
@click.pass_context
def snapshot(ctx: click.Context, output_path: str | None, service_name: str | None) -> None:
    """Export the entire database to a JSONL snapshot file.

    Each line is one JSON object with a _type key: a metadata header line, or
    a record line holding one thought, edge, embedding or action under data.

    In multi-service mode, --service names the service to export. Without it,
    the default service from the configuration is used if there is one;
    otherwise the single database is exported.

    \f
    The export is written to a temporary file that ``_discard_atomic_temp``
    removes when the export fails.
    """  # noqa: D301 -- the form feed is click's cut of the help page
    cfg: EngravaCLIConfig = ctx.obj["config"]
    services_cfg: ServicesConfig | None = ctx.obj.get("services_config")
    full_config: EngravaConfig | None = ctx.obj.get("full_config")

    # Resolve default service from config if --service not given.
    effective_service = service_name
    if effective_service is None and services_cfg is not None:
        effective_service = services_cfg.default_service

    # Validate any resolved service name — an explicit --service (including an
    # empty string, which is falsy) or a config default — up front so a malformed
    # value is a clean ClickException rather than a silent fall-through to the
    # single-database path or a later traceback.
    if effective_service is not None:
        _require_valid_cli_service_name(effective_service)

    async def _snapshot() -> None:
        if effective_service:
            from engrava.infrastructure.service_manager import (  # noqa: PLC0415
                EngravaManager,
            )

            data_dir = services_cfg.data_dir if services_cfg else cfg.db_path.parent
            # ``base_config`` is the loaded ``engrava.yaml`` (when ``--config``
            # was given): it gets the manager's store the same journal /
            # hygiene / TTL / hooks / dreaming wiring a single-database
            # ``from_config`` open gets, instead of only the PRAGMAs and the
            # embedding provider.
            manager = EngravaManager(
                data_dir=data_dir,
                services_config=services_cfg,
                base_config=full_config,
            )
            if not manager.service_exists(effective_service):
                click.echo(
                    f"Service {effective_service!r} not found "
                    f"(no database at {manager._service_db_path(effective_service)}).",  # noqa: SLF001
                    err=True,
                )
                sys.exit(1)
            service_db_path = manager._service_db_path(effective_service)  # noqa: SLF001
            out = (
                Path(output_path)
                if output_path
                else data_dir / f"{effective_service}.snapshot.jsonl"
            )
            # Checked here, before `get_store()` below opens a connection and
            # (via `ensure_schema`'s own WAL setup) stamps the database file's
            # own header -- an output path this refuses must leave that file
            # exactly as it was, not just refuse to publish a snapshot onto it.
            _refuse_output_onto_live_database(out, service_db_path)

            async def _service_export_body(produced: list[Path]) -> tuple[int, Path, Path]:
                try:
                    # snapshot is read-classified, so a behind target is
                    # warned about and attempted rather than refused — but
                    # attempting must not itself migrate the service
                    # database, which calling manager.get_store() on a
                    # behind target would. peek_schema_version() reads the
                    # stamped version without migrating it.
                    existing_version = await manager.peek_schema_version(effective_service)
                    if existing_version is not None:
                        _apply_read_schema_gate_for_version(existing_version, command="snapshot")
                    # service_exists() above already confirmed this service
                    # has a database, so migrate=False opens it exactly as
                    # stored — never a silent implicit migration on a behind
                    # target.
                    store = await manager.get_store(effective_service, migrate=False)
                    db = store._db  # noqa: SLF001
                    result = await _export_db_to_jsonl(db, out, db_path=service_db_path)
                    # Recorded before `close_all()` below runs -- a failure
                    # there must still find this. See
                    # `_run_export_then_discard_on_failure`'s own docstring.
                    produced.append(result[1])
                finally:
                    # `close_all()` can itself fail -- it must finish, along
                    # with everything above, before publication runs.
                    # `_run_export_then_discard_on_failure` discards
                    # `produced`'s temporary file if it does.
                    await manager.close_all()
                return result

            total, tmp_path, real_out = await _run_export_then_discard_on_failure(
                _service_export_body
            )
            _publish_atomic_replacement(tmp_path, real_out)
            click.echo(f"Exported {total} records from service {effective_service!r} to {out}")
        else:
            if not cfg.db_path.exists():
                click.echo(f"Database not found: {cfg.db_path}")
                sys.exit(1)

            out = Path(output_path) if output_path else cfg.db_path.with_suffix(".snapshot.jsonl")
            # Checked here, before `_opened_db` below opens a connection and
            # stamps the database file's own header (WAL mode) -- an output
            # path this refuses must leave that file exactly as it was, not
            # just refuse to publish a snapshot onto it.
            _refuse_output_onto_live_database(out, cfg.db_path)

            async def _single_db_export_body(produced: list[Path]) -> tuple[int, Path, Path]:
                async with _opened_db(cfg) as conn:
                    await _apply_read_schema_gate(conn, command="snapshot")
                    result = await _export_db_to_jsonl(conn, out, db_path=cfg.db_path)
                    # Recorded before this `async with` block exits below --
                    # a close failure there must still find this. See
                    # `_run_export_then_discard_on_failure`'s own docstring.
                    produced.append(result[1])
                # `_opened_db`'s own exit has now closed the connection
                # successfully -- a close failure above propagates from this
                # call exactly like a failure reading the database would.
                return result

            total, tmp_path, real_out = await _run_export_then_discard_on_failure(
                _single_db_export_body
            )
            _publish_atomic_replacement(tmp_path, real_out)
            click.echo(f"Exported {total} records to {out}")

    _run_command(
        _snapshot(),
        command="snapshot",
        # None for --service: that branch never opens cfg.db_path at all, it
        # resolves its own per-service path through EngravaManager instead
        # (see _run's own docstring on why naming cfg.db_path there would
        # name the wrong file).
        db_path=None if effective_service else cfg.db_path,
    )


# ------------------------------------------------------------------
# restore (import from JSONL snapshot)
# ------------------------------------------------------------------


def _unreadable_snapshot_error(input_path: Path, exc: OSError) -> click.ClickException:
    """Describe an OS-level snapshot read failure as an actionable CLI error.

    ``--input`` is a user-typed path, so the ordinary outcomes of a typo — the
    file is not there, the path names a directory, the file is not readable —
    are user errors, not defects, and belong in a message rather than in an
    interpreter traceback. Shared by the open and the read so both report the
    same way.

    Args:
        input_path: Path to the JSONL snapshot file.
        exc: The failure the operating system reported.

    Returns:
        The exception to raise at the CLI boundary.

    """
    detail = exc.strerror or type(exc).__name__
    msg = (
        f"Cannot read snapshot file '{input_path}': {detail}. "
        "Pass an existing JSONL snapshot to --input (-i) — "
        "'engrava snapshot -o <file>' writes one."
    )
    return click.ClickException(msg)


def _open_snapshot(input_path: Path) -> TextIO:
    """Open a snapshot file for reading, or fail with a clean CLI error.

    Args:
        input_path: Path to the JSONL snapshot file.

    Returns:
        The opened text handle, which the caller closes.

    Raises:
        click.ClickException: If the path cannot be opened for reading.

    """
    try:
        return input_path.open(encoding="utf-8")
    except OSError as exc:
        raise _unreadable_snapshot_error(input_path, exc) from exc


def _iter_snapshot_lines(input_path: Path) -> Iterator[tuple[int, str]]:
    """Stream a snapshot file, yielding non-empty ``(line_number, line)`` pairs.

    Streaming reads one line at a time instead of loading the whole snapshot.
    Lines are stripped and blank lines are skipped; line numbers are 1-based
    and count every physical line for accurate error context.

    This is the only place a restore opens the ``--input`` path, so both restore
    modes — single-database and ``--service`` — surface an unusable path as the
    same clean error.

    Args:
        input_path: Path to the JSONL snapshot file.

    Yields:
        ``(line_number, stripped_line)`` for each non-empty line.

    Raises:
        click.ClickException: If the path cannot be opened or read, or if its
            bytes are not UTF-8 text (the shape of pointing ``--input`` at a
            database or another binary file rather than at a snapshot). Reading
            is guarded as well as opening: a path that opens can still fail
            part-way through, and that too is a message rather than a traceback.

    """
    with _open_snapshot(input_path) as handle:
        try:
            for line_number, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if stripped:
                    yield line_number, stripped
        except UnicodeDecodeError as exc:
            msg = (
                f"Snapshot file '{input_path}' is not UTF-8 text: {exc.reason}. "
                "--input (-i) expects a JSONL snapshot written by "
                "'engrava snapshot', not a database or other binary file."
            )
            raise click.ClickException(msg) from exc
        except OSError as exc:
            raise _unreadable_snapshot_error(input_path, exc) from exc


def _format_embedding_identity(identity: tuple[str, int]) -> str:
    """Render a declared ``(model_name, dimension)`` pair for an error message.

    Args:
        identity: The identity to render.

    Returns:
        A human-readable ``'<model>' at dimension <n>`` fragment.

    """
    model_name, dimension = identity
    return f"{model_name!r} at dimension {dimension}"


_TARGET_ROWS_SUBJECT = "one of the target's existing embedding rows"
_SNAPSHOT_ROW_SUBJECT = "a row in the snapshot"


def _embedding_mismatch_message(
    identity: tuple[str, int],
    reference: tuple[str, int],
    reference_label: str,
    subject_label: str,
) -> str:
    """Build the restore error for an embedding identity or width mismatch.

    The two identities come first. The remedy that follows depends on where the
    disagreeing identity came from, because only some flag sets repair each
    state. Every command the remedy offers is in double quotes and is a complete
    set of flags that works for the state the message reports.

    Args:
        identity: The ``(model_name, dimension)`` pair that disagrees.
        reference: The identity it was compared against.
        reference_label: A phrase describing where ``reference`` came from.
        subject_label: A phrase describing where ``identity`` came from. The
            target's own rows (:data:`_TARGET_ROWS_SUBJECT`) get the remedy for a
            target that is inconsistent on its own; any other subject is a
            snapshot row.

    Returns:
        The full error message.

    """
    head = (
        f"Embedding model mismatch: {reference_label} declares "
        f"{_format_embedding_identity(reference)}, but {subject_label} declares "
        f"{_format_embedding_identity(identity)}. "
    )
    if subject_label == _TARGET_ROWS_SUBJECT:
        return head + (
            "The target's own embedding state is inconsistent, so --re-embed and "
            "--skip-embeddings alone do not repair it. Restore with "
            '"--clear --clear-identity", "--clear --skip-embeddings" or '
            '"--clear --re-embed" (an embedding provider must be configured); '
            "each removes the target's existing data first."
        )
    return head + (
        'Restore with "--skip-embeddings" to skip importing vectors, or with '
        '"--clear --re-embed" to replace the target\'s data and regenerate embeddings '
        "(an embedding provider must be configured)."
    )


def _track_embedding_identity(
    identity: tuple[str, int],
    reference: tuple[str, int] | None,
    reference_label: str,
    *,
    subject_label: str,
) -> tuple[str, int]:
    """Compare one declared embedding identity against the running reference.

    The reference is the identity established so far: the target's stored
    model, else its existing non-centroid rows, else the first non-centroid
    row this restore accepts. An identity seen while there is no reference
    establishes it silently; every later one must match exactly, or restore
    fails before committing anything.

    Args:
        identity: The ``(model_name, dimension)`` pair just observed.
        reference: The identity established so far, or ``None`` if this is
            the first one seen.
        reference_label: A phrase describing where ``reference`` came from
            (the target's stored model, its existing rows, or an earlier
            snapshot row), for the mismatch message.
        subject_label: A phrase describing where ``identity`` came from, for
            the mismatch message.

    Returns:
        ``reference`` unchanged when it already matched, or ``identity`` when
        no reference was established yet.

    Raises:
        click.ClickException: If ``identity`` differs from an already
            established ``reference``.

    """
    if reference is None:
        return identity
    if identity == reference:
        return reference
    raise click.ClickException(
        _embedding_mismatch_message(identity, reference, reference_label, subject_label)
    )


def _track_embedding_width(
    identity: tuple[str, int],
    reference: tuple[str, int] | None,
    reference_label: str,
    *,
    subject_label: str,
) -> tuple[str, int]:
    """Compare one declared embedding row's vector width against the running reference.

    Unlike :func:`_track_embedding_identity`, only the dimension component of
    ``identity`` is compared. Every embedding row in a restore -- a centroid
    included -- must declare the same vector width, even though a centroid is
    exempt from the model-name half of the check (see
    :func:`_check_embedding_row_before_insert`); ``identity`` and
    ``reference`` still each carry a model name so the mismatch message can
    name the row that declared it, centroid or provider alike.

    Args:
        identity: The ``(model_name, dimension)`` pair just observed.
        reference: The width reference established so far, together with the
            model name of whichever row set it, or ``None`` if this is the
            first embedding row seen.
        reference_label: A phrase describing where ``reference`` came from
            (the target's stored model, its existing rows, or an earlier
            snapshot row), for the mismatch message.
        subject_label: A phrase describing where ``identity`` came from, for
            the mismatch message.

    Returns:
        ``reference`` unchanged when its width already matched, or
        ``identity`` when no reference was established yet.

    Raises:
        click.ClickException: If ``identity``'s dimension differs from an
            already established ``reference``'s dimension.

    """
    if reference is None:
        return identity
    if identity[1] == reference[1]:
        return reference
    raise click.ClickException(
        _embedding_mismatch_message(identity, reference, reference_label, subject_label)
    )


async def _read_embedding_lock(conn: aiosqlite.Connection) -> tuple[str, int] | None:
    """Read the target's stored embedding-model lock, if any.

    Args:
        conn: Restore connection with an active transaction.

    Returns:
        The ``(model_name, dimension)`` recorded in ``_metadata``, or ``None``
        when the target has never locked a model.

    Raises:
        click.ClickException: If the target has a stored
            ``embedding_dimension`` that is not a valid integer -- the
            target's ``_metadata`` is corrupt and restore cannot verify
            embedding identity against it.

    """
    cursor = await conn.execute("SELECT value FROM _metadata WHERE key = 'embedding_model_name'")
    row = await cursor.fetchone()
    if row is None:
        return None
    model_name = str(row[0])
    dim_cursor = await conn.execute("SELECT value FROM _metadata WHERE key = 'embedding_dimension'")
    dim_row = await dim_cursor.fetchone()
    if dim_row is None:
        return model_name, 0
    try:
        dimension = int(dim_row[0])
    except ValueError as exc:
        msg = (
            "The target's stored embedding_dimension "
            f"({dim_row[0]!r}) is not a valid integer; its _metadata is "
            "corrupt. Repair the target's _metadata directly, or restore "
            "with --clear --clear-identity to reset it, before restoring "
            "again -- plain --clear alone preserves the existing identity "
            "metadata and will not resolve this."
        )
        raise click.ClickException(msg) from exc
    return model_name, dimension


async def _existing_embedding_identities(conn: aiosqlite.Connection) -> list[tuple[str, int]]:
    """Return every distinct declared identity already in the target's ``embedding`` table.

    Excludes rows whose ``model_name`` is :data:`CENTROID_MODEL_NAME`: a
    ``dreaming-centroid`` row is a computed mean of member vectors, not
    something a configured embedding provider produced, so it is bookkeeping
    rather than corpus identity -- exactly as it already is at write time in
    ``SqliteEngravaCore._ensure_embedding_model_lock``. A healthy store with
    reflections legitimately carries both, and comparing the centroid tag
    against the provider identity would refuse that healthy store.

    This is the model-name half only. A centroid row's *width* is not
    excused the same way -- see :func:`_existing_embedding_rows`.

    Args:
        conn: Restore connection with an active transaction.

    Returns:
        Distinct non-centroid ``(model_name, dimension)`` pairs currently
        stored, in no particular order.

    """
    cursor = await conn.execute(
        "SELECT DISTINCT model_name, dimension FROM embedding WHERE model_name != ?",
        (CENTROID_MODEL_NAME,),
    )
    rows = await cursor.fetchall()
    return [(str(row[0]), int(row[1])) for row in rows]


async def _existing_embedding_rows(conn: aiosqlite.Connection) -> list[tuple[str, int]]:
    """Return every distinct declared ``(model_name, dimension)`` pair already stored.

    Centroid rows are included.

    Unlike :func:`_existing_embedding_identities`, nothing is excluded: a
    target's vector width must be consistent across every embedding row it
    holds, ``dreaming-centroid`` bookkeeping included, or a merge restore can
    leave a target whose vec0 index cannot be built on its next open (see
    :func:`_track_embedding_width`). The model-name identity check stays
    centroid-exempt; only the width half widens to cover every row.

    Args:
        conn: Restore connection with an active transaction.

    Returns:
        Distinct ``(model_name, dimension)`` pairs currently stored, in no
        particular order.

    """
    cursor = await conn.execute("SELECT DISTINCT model_name, dimension FROM embedding")
    rows = await cursor.fetchall()
    return [(str(row[0]), int(row[1])) for row in rows]


async def _write_embedding_lock(conn: aiosqlite.Connection, identity: tuple[str, int]) -> None:
    """Adopt a restored corpus's declared identity as the target's new lock.

    Used only when ``_initial_embedding_state`` reported the target eligible
    for adoption (see its docstring). Restore inserts ``embedding`` rows via
    fixed SQL directly (never through ``store_embedding()``), so nothing else
    would ever lock such a target -- it would otherwise end the restore
    holding vectors under no declared model at all.

    Writes only ``embedding_model_name`` and ``embedding_dimension``. A
    snapshot carries neither a document-prefix fingerprint nor a query
    prefix, so this cannot -- and does not -- set them (see the restore
    entry in ``docs/cli.md`` for that limit).

    Args:
        conn: Restore connection with an active transaction.
        identity: The ``(model_name, dimension)`` every non-centroid embedding
            row just inserted was checked to declare.

    """
    model_name, dimension = identity
    await conn.execute(
        "INSERT OR REPLACE INTO _metadata (key, value) VALUES (?, ?)",
        ("embedding_model_name", model_name),
    )
    await conn.execute(
        "INSERT OR REPLACE INTO _metadata (key, value) VALUES (?, ?)",
        ("embedding_dimension", str(dimension)),
    )


async def _finalize_embedding_identity(
    conn: aiosqlite.Connection,
    *,
    may_adopt_identity: bool,
    identity_reference: tuple[str, int] | None,
) -> None:
    """Adopt the restored corpus's declared identity as the target's lock, if eligible.

    ``may_adopt_identity`` is ``True`` only when ``_initial_embedding_state``
    found the target eligible for adoption (see its docstring). The lock is
    written only then, and only when there is an ``identity_reference`` to
    write.

    Args:
        conn: Restore connection with an active transaction.
        may_adopt_identity: Whether ``_initial_embedding_state`` found the
            target eligible for adoption.
        identity_reference: The identity reference as it stands once every
            row has been checked, or ``None`` if there is none.

    """
    if may_adopt_identity and identity_reference is not None:
        await _write_embedding_lock(conn, identity_reference)


async def _initial_embedding_state(
    conn: aiosqlite.Connection,
) -> tuple[tuple[str, int] | None, str, tuple[str, int] | None, str, bool]:
    """Establish the embedding-model identity and vector-width references, pre-restore.

    Reads the target as it stands when it is called, which is after
    ``--clear`` (and ``--clear-identity``, if given) has removed what it
    removes; "starts with" below means that state. Runs whether or not
    ``--skip-embeddings`` is given: that flag only decides whether the
    snapshot's own vectors are imported as incoming rows, never
    whether the target's pre-existing state is internally consistent. Reads
    the target's stored embedding-model lock, if any, and
    every distinct non-centroid identity already declared by its own
    ``embedding`` rows, and asserts the two agree before any snapshot row is
    even parsed -- a
    merge restore into an already-inconsistent target must not report success
    (the check covers rows already in the target, not only incoming ones),
    whether or not ``--skip-embeddings`` is given.

    The corpus carries two separate invariants, tracked separately:

    * **Model-name identity** -- covers non-centroid rows only (a centroid is
      bookkeeping, not a provider's output). Sourced from the stored lock,
      else the target's existing non-centroid rows, else the first
      non-centroid row this restore accepts.
    * **Vector width** -- covers *every* embedding row, centroid included,
      because a merge that lets a mismatched width in leaves a target whose
      vec0 index cannot be built on its next open. Sourced from the stored
      lock, else *every* existing embedding row the target already holds
      (centroids included), else the first embedding row of any kind this
      restore accepts.

    A target with a lock and no vectors, and a target with non-centroid
    vectors and no lock, are different states: the former's reference is its
    lock and never changes; the latter's reference comes from its own
    non-centroid rows, and is never written back as a fresh lock (see
    ``_stream_insert``). A target with **no** lock and **no** non-centroid
    vectors -- whether it holds no embedding rows at all or only centroid
    ones -- is a third state: it has no model-name reference yet, so it is
    eligible to adopt the identity the first incoming non-centroid
    embedding row declares, once every row has been checked to agree on it.
    A centroid must never establish the model-name reference,
    which cuts both ways -- it must not block this adoption either, or a
    centroid-only target that merges a consistent provider corpus would end
    the restore still unlocked, leaving a later, unrelated
    ``store_embedding()`` call free to lock it to whatever it is given. Its
    width still has to agree, though -- see the width reference above, which
    a centroid row's own existing width does bind.

    Args:
        conn: Restore connection with an active transaction.

    Returns:
        A ``(identity_reference, identity_reference_label, width_reference,
        width_reference_label, may_adopt)`` tuple. ``identity_reference`` is
        the ``(model_name, dimension)`` every non-centroid embedding row must
        share, or ``None`` when the target starts with neither a lock nor any
        non-centroid embedding rows. ``width_reference`` is the width every
        embedding row -- centroid included -- must share, or ``None`` when
        the target starts with neither a lock nor any embedding rows at all.
        ``may_adopt`` is ``True`` only when the target starts with neither a
        lock nor any non-centroid embedding rows, making it eligible to have
        the snapshot's identity written as its new lock once every row has
        been checked to agree on it.

    Raises:
        click.ClickException: If the target's own existing embedding rows
            disagree with its stored lock, or with each other when there is
            no lock -- on model name (non-centroid rows) or on width (every
            row).

    """
    stored_lock = await _read_embedding_lock(conn)
    existing_identities = await _existing_embedding_identities(conn)
    existing_rows = await _existing_embedding_rows(conn)

    if stored_lock is not None:
        identity_reference_label = "the target's stored embedding model"
    elif existing_identities:
        identity_reference_label = "the target's existing embedding rows"
    else:
        identity_reference_label = "an earlier row in this snapshot"

    if stored_lock is not None:
        width_reference_label = "the target's stored embedding model"
    elif existing_rows:
        width_reference_label = "the target's existing embedding rows"
    else:
        width_reference_label = "an earlier row in this snapshot"

    identity_reference = stored_lock
    for existing_identity in existing_identities:
        identity_reference = _track_embedding_identity(
            existing_identity,
            identity_reference,
            identity_reference_label,
            subject_label=_TARGET_ROWS_SUBJECT,
        )

    width_reference = stored_lock
    for existing_row in existing_rows:
        width_reference = _track_embedding_width(
            existing_row,
            width_reference,
            width_reference_label,
            subject_label=_TARGET_ROWS_SUBJECT,
        )

    may_adopt = stored_lock is None and not existing_identities
    return (
        identity_reference,
        identity_reference_label,
        width_reference,
        width_reference_label,
        may_adopt,
    )


async def _check_embedding_row_before_insert(
    record: TableRecord,
    identity_reference: tuple[str, int] | None,
    identity_reference_label: str,
    width_reference: tuple[str, int] | None,
    width_reference_label: str,
) -> tuple[tuple[str, int] | None, tuple[str, int] | None]:
    """Validate one about-to-be-inserted embedding row and update both references.

    Called only for an ``embedding``-table record that will actually be
    inserted (the caller has already excluded ``--skip-embeddings`` /
    ``--re-embed``), so this is where the structural check (dimension vs.
    blob), the width check, and the model-name identity check all happen.

    A row declaring ``model_name == CENTROID_MODEL_NAME`` still gets the
    structural check -- its ``dimension`` must still match its own
    ``vector_blob`` -- and its width must still agree with
    ``width_reference``: every embedding row this restore inserts, centroid
    or provider, shares one vector width, or a later open with sqlite-vec
    fails trying to index the odd one out. Only the model-name identity
    check is centroid-exempt, in both directions: a centroid row is never
    compared against ``identity_reference``, and it never becomes (or
    updates) that reference for the rows after it. See
    :func:`_existing_embedding_identities` for why -- the same exemption
    already exists at write time and this mirrors it for restore.

    Args:
        record: A validated ``embedding``-table record about to be inserted.
        identity_reference: The model-name identity established so far, or
            ``None``.
        identity_reference_label: A phrase describing where
            ``identity_reference`` came from, for a mismatch message.
        width_reference: The vector width established so far, or ``None``.
        width_reference_label: A phrase describing where ``width_reference``
            came from, for a mismatch message.

    Returns:
        The ``(identity_reference, width_reference)`` every later row must
        now agree on -- ``identity_reference`` unchanged when this row is a
        centroid row.

    Raises:
        click.ClickException: If the row is structurally invalid, its
            declared width differs from ``width_reference``, or (for a
            non-centroid row) its declared identity differs from
            ``identity_reference``.

    """
    row_identity = await _assert_embedding_row_structurally_valid(record)
    width_reference = _track_embedding_width(
        row_identity,
        width_reference,
        width_reference_label,
        subject_label=_SNAPSHOT_ROW_SUBJECT,
    )
    if row_identity[0] == CENTROID_MODEL_NAME:
        return identity_reference, width_reference
    identity_reference = _track_embedding_identity(
        row_identity,
        identity_reference,
        identity_reference_label,
        subject_label=_SNAPSHOT_ROW_SUBJECT,
    )
    return identity_reference, width_reference


async def _assert_embedding_row_structurally_valid(record: TableRecord) -> tuple[str, int]:
    """Validate one embedding row's declared identity against its own bytes.

    ``EmbeddingRecord`` already validates that ``dimension`` matches the
    decoded ``vector_blob`` length. Restore reuses that validator rather than
    re-implementing it, so a row claiming, say, dimension 384 backed by 16 bytes
    is refused.

    Args:
        record: A validated ``embedding``-table record about to be inserted.

    Returns:
        The row's declared ``(model_name, dimension)`` identity.

    Raises:
        click.ClickException: If the row's ``vector_blob`` is not valid
            base64 (surfaced by ``to_insert()``), or if the decoded record
            fails an ``EmbeddingRecord`` constraint -- including a
            ``dimension`` that does not match the decoded blob length.

    """
    from pydantic import ValidationError  # noqa: PLC0415

    from engrava.domain.models.embedding import EmbeddingRecord  # noqa: PLC0415

    _sql, values = record.to_insert()
    (
        embedding_id,
        owner_type,
        owner_id,
        model_name,
        dimension,
        vector_blob,
        created_at,
    ) = values
    if not (
        isinstance(embedding_id, str)
        and isinstance(owner_type, str)
        and isinstance(owner_id, str)
        and isinstance(model_name, str)
        and isinstance(dimension, int)
        and isinstance(vector_blob, bytes)
        and isinstance(created_at, str)
    ):
        # Unreachable in practice: TableSpec.validate() already enforced these
        # exact types for every required `embedding` column before a
        # TableRecord could exist.
        msg = f"Snapshot line {record.line_number} has a malformed embedding record."
        raise click.ClickException(msg)
    try:
        embedding = EmbeddingRecord(
            embedding_id=embedding_id,
            owner_type=owner_type,
            owner_id=owner_id,
            model_name=model_name,
            dimension=dimension,
            vector_blob=vector_blob,
            created_at=created_at,
        )
    except ValidationError as exc:
        msg = (
            f"Snapshot line {record.line_number} has an invalid embedding record: "
            f"{_exception_text(exc)}"
        )
        raise click.ClickException(msg) from exc
    return embedding.model_name, embedding.dimension


async def _reembed_thoughts(
    conn: aiosqlite.Connection,
    thought_ids: list[str],
    embedding_provider: EmbeddingProviderProtocol,
    *,
    vector_width: int | None = None,
) -> int:
    """Re-embed a batch of imported thoughts via the target provider.

    The whole batch goes to the provider in one call (role-aware when the
    provider has the capability), each input being the thought's
    ``essence`` and ``content`` joined by a newline, as stored when the batch is read. A repeated id
    is embedded once per occurrence, in order, and stored once per occurrence. Each
    returned vector is checked before it is inserted: against ``vector_width`` first,
    when the target's vector index has a configured width, so its mismatch names the thought,
    and then against the provider's own declared dimension, which the identity stamped
    afterwards declares.

    Args:
        conn: Open aiosqlite connection.
        thought_ids: IDs of thoughts to re-embed (a single bounded batch).
        embedding_provider: Async embedding provider.
        vector_width: The width the target's sqlite-vec index is configured for, or
            ``None`` when the target has no such index.

    Returns:
        Number of embeddings created.

    Raises:
        click.ClickException: When the provider returns a vector count that differs
            from the batch, or a vector whose width is not the one the target takes.

    """
    import datetime  # noqa: PLC0415
    import struct  # noqa: PLC0415
    import uuid as _uuid  # noqa: PLC0415

    from engrava.infrastructure.sqlite.engrava_core import (  # noqa: PLC0415
        _embed_documents_batch,
    )

    owners: list[str] = []
    texts: list[str] = []
    for tid in thought_ids:
        cursor = await conn.execute(
            "SELECT essence, content FROM thought WHERE thought_id = ?", (tid,)
        )
        row = await cursor.fetchone()
        if not row:
            continue
        owners.append(tid)
        texts.append(f"{row[0]}\n{row[1]}")
    if not texts:
        return 0
    try:
        vectors = await _embed_documents_batch(embedding_provider, texts)
    except EmbeddingProviderContractError as exc:
        raise click.ClickException(_exception_text(exc)) from exc

    for tid, vector in zip(owners, vectors, strict=True):
        # The configured width first, so its mismatch names the thought; then the provider's
        # own (by now learned) dimension, which is what the identity stamped below declares.
        if vector_width is not None and len(vector) != vector_width:
            raise click.ClickException(
                str(
                    VectorDimensionMismatchError(
                        expected=vector_width, actual=len(vector), thought_id=tid
                    )
                )
            )
        if len(vector) != embedding_provider.dimension:
            msg = (
                f"Embedding provider {embedding_provider.model_name!r} returned "
                f"{len(vector)} dimensions; expected {embedding_provider.dimension}."
            )
            raise click.ClickException(msg)
        blob = struct.pack(f"<{len(vector)}f", *vector)
        now = datetime.datetime.now(tz=datetime.UTC).isoformat()
        await conn.execute(
            "INSERT OR REPLACE INTO embedding "
            "(embedding_id, owner_type, owner_id, "
            "model_name, dimension, vector_blob, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                str(_uuid.uuid4()),
                "THOUGHT",
                tid,
                embedding_provider.model_name,
                len(vector),
                blob,
                now,
            ),
        )
    return len(owners)


async def _delete_embedding_identity_metadata(conn: aiosqlite.Connection) -> None:
    """Issue one ``DELETE`` for the four ``_metadata`` keys that hold a target's embedding identity.

    The keys are the model name, the dimension, the document-prefix fingerprint
    and the query-prefix pairing. The post-re-embed identity replacement and
    ``restore --clear --clear-identity`` both call it.

    Args:
        conn: Restore connection with an active transaction.

    """
    from engrava.infrastructure.sqlite.engrava_core import (  # noqa: PLC0415
        _METADATA_DOCUMENT_PREFIX_FINGERPRINT,
        _METADATA_QUERY_PREFIX,
    )

    await conn.execute(
        "DELETE FROM _metadata WHERE key IN (?, ?, ?, ?)",
        (
            "embedding_model_name",
            "embedding_dimension",
            _METADATA_DOCUMENT_PREFIX_FINGERPRINT,
            _METADATA_QUERY_PREFIX,
        ),
    )


async def _replace_embedding_model_metadata(
    conn: aiosqlite.Connection,
    embedding_provider: EmbeddingProviderProtocol | None,
) -> None:
    """Replace the corpus identity after a successful transactional re-embed.

    Args:
        conn: Restore connection with an active transaction.
        embedding_provider: Provider that generated every imported vector, or
            ``None`` when the restored corpus has no vectors and must remain
            unlocked.

    """
    from engrava.infrastructure.sqlite.engrava_core import (  # noqa: PLC0415
        _METADATA_DOCUMENT_PREFIX_FINGERPRINT,
        _METADATA_QUERY_PREFIX,
        _document_prefix_fingerprint,
        _role_prefixes,
    )

    await _delete_embedding_identity_metadata(conn)
    if embedding_provider is None:
        return

    query_prefix, document_prefix = _role_prefixes(embedding_provider)
    document_fingerprint = _document_prefix_fingerprint(document_prefix)
    metadata = [
        ("embedding_model_name", embedding_provider.model_name),
        ("embedding_dimension", str(embedding_provider.dimension)),
    ]
    if document_fingerprint is not None:
        metadata.append((_METADATA_DOCUMENT_PREFIX_FINGERPRINT, document_fingerprint))
    if query_prefix:
        metadata.append((_METADATA_QUERY_PREFIX, query_prefix))
    await conn.executemany(
        "INSERT OR REPLACE INTO _metadata (key, value) VALUES (?, ?)",
        metadata,
    )


async def _assert_reembed_target_is_safe(
    conn: aiosqlite.Connection,
    *,
    clear: bool,
) -> None:
    """Reject relabelling embeddings that are not part of this restore.

    Args:
        conn: Restore connection with an active transaction.
        clear: Whether restore will clear all existing core records first.

    Raises:
        click.ClickException: If existing embeddings would survive the restore.

    """
    if clear:
        return
    cursor = await conn.execute("SELECT COUNT(*) FROM embedding")
    row = await cursor.fetchone()
    existing_count = int(row[0]) if row is not None else 0
    if existing_count:
        msg = (
            "--re-embed requires an empty embedding target or --clear; "
            f"the target already contains {existing_count} embedding record(s)."
        )
        raise click.ClickException(msg)


async def _has_persisted_vector_index(conn: aiosqlite.Connection) -> bool:
    """Report whether the database carries a persisted vec0 index.

    Asked of ``sqlite_master``, which is an ordinary table: every statement
    naming ``embedding_vec`` itself fails with ``no such module: vec0`` unless
    sqlite-vec has been loaded into the connection first, so this is the only
    question about the index that can be answered before loading it.

    Args:
        conn: An open connection to the database.

    Returns:
        ``True`` when an ``embedding_vec`` table exists.

    """
    cursor = await conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'embedding_vec'"
    )
    return await cursor.fetchone() is not None


async def _reset_sqlite_vec_index_for_restore(conn: aiosqlite.Connection) -> None:
    """Drop a persisted vec0 index before replacing its canonical vectors.

    The ``embedding`` table is the source of truth. A vec0 table may retain old
    rows across ``--clear`` and SQLite may then reuse their rowids, making a
    missing-row-only startup sync mistake stale vectors for current ones.
    Dropping the derived table inside the restore transaction lets the next
    sqlite-vec-enabled open recreate it at the new dimension and backfill it.

    Args:
        conn: Restore connection with an active transaction.

    Raises:
        click.ClickException: If a persisted vec0 table exists but the
            sqlite-vec module cannot be loaded to remove it safely.

    """
    if not await _has_persisted_vector_index(conn):
        return

    from engrava.infrastructure.sqlite.vector_sqlite_vec import load_sqlite_vec  # noqa: PLC0415

    if not await load_sqlite_vec(conn):
        msg = (
            "Restore found an existing sqlite-vec index but could not load "
            "sqlite-vec to rebuild it safely. Install 'engrava[vec]' and retry."
        )
        raise click.ClickException(msg)
    await conn.execute("DROP TABLE embedding_vec")


async def _stale_embedding_rowids_before_replace(
    conn: aiosqlite.Connection,
    record: TableRecord,
) -> list[int]:
    """Return ``embedding`` rowids one incoming record's own insert is about to destroy.

    An ordinary merge restore inserts every record with ``INSERT OR REPLACE``.
    Two of those replacements destroy an existing ``embedding`` row without
    routing through :func:`_reset_sqlite_vec_index_for_restore` (that helper
    only runs for ``--clear``/``--re-embed``): replacing a ``thought`` whose
    id already exists cascade-deletes every ``embedding`` row it owns, and
    replacing an ``embedding`` row that collides on its own ``embedding_id``
    deletes-then-reinserts it directly. Either way the destroyed row's rowid
    is freed, and SQLite is then free to hand that same rowid to a later
    ``embedding`` insert in this same restore -- at which point a vec0 entry
    still keyed to the old rowid would silently resolve to the new row.

    Must be called *before* the record that does the replacing is inserted --
    once it runs, the row this looks up is already gone.

    Args:
        conn: Restore connection with an active transaction.
        record: The about-to-be-inserted record that may replace an existing
            row (only ``thought`` and ``embedding`` records ever do).

    Returns:
        The rowids of ``embedding`` rows this insert is about to destroy,
        empty when the record introduces no collision (the common case).

    """
    if record.spec.table is CoreTable.THOUGHT:
        thought_id = record.data.get("thought_id")
        if not isinstance(thought_id, str):
            return []
        cursor = await conn.execute(
            "SELECT rowid FROM embedding WHERE owner_type = 'THOUGHT' AND owner_id = ?",
            (thought_id,),
        )
    elif record.spec.table is CoreTable.EMBEDDING:
        embedding_id = record.data.get("embedding_id")
        if not isinstance(embedding_id, str):
            return []
        cursor = await conn.execute(
            "SELECT rowid FROM embedding WHERE embedding_id = ?",
            (embedding_id,),
        )
    else:
        return []
    rows = await cursor.fetchall()
    return [int(row[0]) for row in rows]


async def _refresh_sqlite_vec_for_replaced_rows(
    conn: aiosqlite.Connection,
    rowids: frozenset[int],
) -> None:
    """Purge vec0 entries at rowids an ordinary merge restore just replaced.

    Complements :func:`_reset_sqlite_vec_index_for_restore`, which handles
    ``--clear``/``--re-embed`` by dropping the whole index. An ordinary merge
    never drops it, but it can still replace an existing ``embedding`` row
    (directly, or by cascade-deleting it off a replaced ``thought``) and have
    a later insert in the same restore land on the freed rowid -- see
    :func:`_stale_embedding_rowids_before_replace`. ``embedding_vec`` is
    keyed by rowid, and :meth:`SqliteVecSearchBackend.sync_embeddings`'s
    startup reconciliation only backfills a rowid that is entirely *absent*
    from it, never one that is merely stale, so a vec0 entry left behind
    under a reused rowid would keep resolving search hits to the wrong
    vector forever.

    Deleting exactly these rowids here, inside the same restore transaction,
    makes each one absent again by the time this transaction commits, so the
    next sqlite-vec-enabled open's reconciliation treats it as missing and
    backfills it from the ``embedding`` table's current row -- the
    replacement's own vector, never the one it displaced.

    Args:
        conn: Restore connection with an active transaction.
        rowids: Rowids of ``embedding`` rows this restore replaced or
            cascade-deleted, collected before each replacing insert. A no-op
            when empty, which is the common case.

    Raises:
        click.ClickException: If a persisted vec0 index exists but sqlite-vec
            cannot be loaded to refresh it safely.

    """
    if not rowids:
        return
    if not await _has_persisted_vector_index(conn):
        return

    from engrava.infrastructure.sqlite.core.retrieval import _id_chunks  # noqa: PLC0415
    from engrava.infrastructure.sqlite.vector_sqlite_vec import load_sqlite_vec  # noqa: PLC0415

    if not await load_sqlite_vec(conn):
        msg = (
            "Restore replaced embedding rows covered by an existing sqlite-vec "
            "index but could not load sqlite-vec to refresh it safely. Install "
            "'engrava[vec]' and retry."
        )
        raise click.ClickException(msg)
    for chunk in _id_chunks(rowids):
        placeholders = ",".join("?" * len(chunk))
        await conn.execute(
            f"DELETE FROM embedding_vec WHERE rowid IN ({placeholders})",  # noqa: S608
            tuple(chunk),
        )


async def _has_fts_index(conn: aiosqlite.Connection) -> bool:
    """Report whether the target carries the ``thought_fts`` virtual table.

    Mirrors :func:`_has_persisted_vector_index`. The schema bootstrap and the
    core migrations create ``thought_fts``, and on a build without the FTS5
    extension they fail instead, so ``ensure_schema`` raises and the store does
    not open. The table is absent only when something removed it from a
    database that did open, and then there is nothing for the restore to
    rebuild: the rebuild below skips instead of failing on
    ``no such table: thought_fts``.

    Args:
        conn: An open connection to the database.

    Returns:
        ``True`` when a ``thought_fts`` table exists.

    """
    cursor = await conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'thought_fts'"
    )
    return await cursor.fetchone() is not None


async def _rebuild_fts_index_for_restore(conn: aiosqlite.Connection) -> None:
    """Rebuild ``thought_fts`` from ``thought`` so restore never leaves a stale entry behind.

    Every restore path -- an ordinary merge (``INSERT OR REPLACE``), a
    journalled merge (plain ``INSERT``), and ``--clear`` -- writes every
    imported row through :func:`_insert_record`. Without
    ``PRAGMA recursive_triggers`` (unset anywhere under ``src/``, so it stays
    at SQLite's default of off), an ``INSERT OR REPLACE`` that resolves a
    primary-key or ``UNIQUE`` collision by deleting the existing row and
    re-inserting fires ``thought_fts_insert`` for the new row but never fires
    ``thought_fts_delete`` for the one it removed: the delete trigger only
    runs for a ``DELETE`` statement a caller actually issued, not for one
    SQLite performs internally to satisfy a conflicting ``REPLACE``. The old
    entry survives in the index, keyed to a rowid the ``thought`` table may
    later reuse -- at which point the index would resolve a search hit for
    the old content to a completely different, unrelated thought.

    Rebuilding after every restore closes this regardless of
    which of the collisions above produced it, including a stale entry the
    target already carried before the restore began (a merge or ``--clear``
    restore into an already-damaged database comes out consistent too). The
    FTS5 ``'rebuild'`` command reconstructs the index from ``thought``'s
    current rows using the table's already-configured tokenizer
    (``thought_fts_config``, the hyphen-aware ``unicode61`` config
    schema_core.sql sets up) -- it neither touches that configuration nor
    needs to restate it, so this does not duplicate what
    :meth:`CoreSchemaMigrator._rebuild_fts_index` (the core-schema-v3
    migration step) does to *create* that configuration in the first place.

    Args:
        conn: Restore connection with an active transaction. Must run before
            the transaction commits, so a rollback undoes the rebuild with
            everything else.

    """
    if not await _has_fts_index(conn):
        return
    await conn.execute("INSERT INTO thought_fts(thought_fts) VALUES ('rebuild')")


async def _insert_record(
    conn: aiosqlite.Connection,
    record: TableRecord,
    *,
    plain_insert: bool,
) -> None:
    """Insert one validated snapshot record via fixed, allow-listed SQL.

    The statement's column identifiers come only from the record's
    :class:`~engrava.cli.snapshot_records.TableSpec`; no identifier is derived
    from snapshot data, and every value travels as a bound parameter.

    A thought a ``BEFORE INSERT`` trigger skips (``RAISE(IGNORE)``) is not stored and the
    statement raises nothing; for a ``thought`` record the cursor's ``rowcount`` tells, and a
    skipped one fails the restore, whose rollback then undoes the whole transaction. The
    cursor is drained first, since a connection with ``PRAGMA count_changes=ON`` reports 0
    until its result row is consumed.

    Args:
        conn: Open aiosqlite connection.
        record: A validated core-table record.
        plain_insert: When ``True``, insert with an ordinary ``INSERT`` so a
            colliding primary key or ``UNIQUE`` constraint raises instead of
            silently replacing (see the journalled-merge collision gate in
            :func:`_import_records_to_db`).

    Raises:
        sqlite3.IntegrityError: If ``plain_insert`` is set and the record
            collides with an existing row. The caller (:func:`_stream_insert`)
            translates this into a ``click.ClickException``.
        click.ClickException: If a trigger skipped the insert of a ``thought`` record.

    """
    sql, values = record.to_insert(plain_insert=plain_insert)
    cursor = await conn.execute(sql, values)
    if record.spec.table is not CoreTable.THOUGHT:
        return
    await cursor.fetchall()
    if cursor.rowcount == 0:
        msg = (
            f"Restore failed: a BEFORE INSERT trigger on thought skipped snapshot line "
            f"{record.line_number} (thought {record.data['thought_id']}); nothing was restored."
        )
        raise click.ClickException(msg)


def _reembed_id(
    record: TableRecord,
    *,
    re_embed: bool,
    embedding_provider: EmbeddingProviderProtocol | None,
) -> str | None:
    """Return the thought ID to re-embed for a record, or ``None``.

    Args:
        record: A validated core-table record about to be inserted.
        re_embed: Whether re-embedding is requested.
        embedding_provider: Target embedding provider (or ``None``).

    Returns:
        The thought's ID when re-embedding applies to it, otherwise ``None``.

    """
    if not (re_embed and embedding_provider is not None and record.spec.table is CoreTable.THOUGHT):
        return None
    tid = record.data["thought_id"]  # required + non-null, validated at parse
    return tid if isinstance(tid, str) else None


async def _insert_record_under_gate(
    conn: aiosqlite.Connection,
    record: TableRecord,
    *,
    plain_insert: bool,
) -> None:
    """Insert one record, translating a gate-relevant collision into a clean error.

    Thin wrapper around :func:`_insert_record` that exists only to keep the
    ``try``/``except`` out of :func:`_stream_insert`'s already-long loop body.

    Args:
        conn: Open aiosqlite connection.
        record: A validated core-table record.
        plain_insert: See :func:`_insert_record`.

    Raises:
        click.ClickException: If ``plain_insert`` is set and the record
            collides on a primary key or ``UNIQUE`` constraint.

    """
    try:
        await _insert_record(conn, record, plain_insert=plain_insert)
    except sqlite3.IntegrityError as exc:
        if exc.sqlite_errorcode in _JOURNAL_GATE_CONSTRAINT_CODES:
            raise _journal_gate_collision_error(record.line_number) from exc
        raise


async def _insert_record_tracking_replacement(
    conn: aiosqlite.Connection,
    record: TableRecord,
    *,
    plain_insert: bool,
    replaced_rowids: set[int],
) -> None:
    """Insert one record, first recording any ``embedding`` rowid it is about to replace.

    Thin wrapper around :func:`_insert_record_under_gate` that exists only to
    keep the pre-insert lookup out of :func:`_stream_insert`'s already-long
    loop body. Under ``plain_insert`` a collision is refused outright (see
    :func:`_insert_record_under_gate`) rather than replacing anything, so
    there is nothing to look up in that case.

    Args:
        conn: Open aiosqlite connection.
        record: A validated core-table record about to be inserted.
        plain_insert: See :func:`_insert_record`.
        replaced_rowids: Mutated in place with the rowids of any ``embedding``
            row this record's own insert is about to destroy -- see
            :func:`_stale_embedding_rowids_before_replace`.

    Raises:
        click.ClickException: If ``plain_insert`` is set and the record
            collides on a primary key or ``UNIQUE`` constraint.

    """
    if not plain_insert:
        replaced_rowids.update(await _stale_embedding_rowids_before_replace(conn, record))
    await _insert_record_under_gate(conn, record, plain_insert=plain_insert)


async def _capture_revision_floor(conn: aiosqlite.Connection) -> None:
    """Record the revision of every thought, edge and action the target holds.

    The floor is the revision a restored row has to go above. It is captured
    once, right after the restore's ``BEGIN`` and before any write (``--clear``
    included), because a lookup just before each insert would be too late: a
    thought replaced earlier in the same snapshot cascades away its edges and
    actions, so their revisions are gone by the time their own records arrive.

    The floor is an indexed TEMP table filled in SQL, since its size follows the
    whole target rather than the snapshot. Created inside the restore's
    transaction, it is removed by a rollback, and
    :func:`_drop_revision_floor` removes it before a commit.

    Args:
        conn: Restore connection with an active transaction.

    """
    await conn.execute(
        f"CREATE TABLE {_REVISION_FLOOR_TABLE} ("
        "table_name TEXT NOT NULL, row_key TEXT NOT NULL, revision INTEGER NOT NULL, "
        "PRIMARY KEY (table_name, row_key)) WITHOUT ROWID"
    )
    for table, key_column in _REVISION_KEY_COLUMN.items():
        await conn.execute(
            f"INSERT INTO {_REVISION_FLOOR_TABLE} (table_name, row_key, revision) "  # noqa: S608
            f"SELECT '{table.value}', {key_column}, revision FROM {table.value}"
        )


async def _drop_revision_floor(conn: aiosqlite.Connection) -> None:
    """Drop the revision floor so a long-lived connection keeps no residue.

    Args:
        conn: Restore connection with an active transaction.

    """
    await conn.execute(f"DROP TABLE {_REVISION_FLOOR_TABLE}")


async def _insert_record_above_revision_floor(
    conn: aiosqlite.Connection,
    record: TableRecord,
    *,
    plain_insert: bool,
    replaced_rowids: set[int],
) -> None:
    """Insert one record, with a revision above the floor when the target held its id.

    For a thought, edge or action the floor holds, the inserted revision is
    ``max(snapshot revision or 0, floor + 1)``. Any other record keeps the
    snapshot's revision, or the column default when the snapshot has none.
    After the insert the floor for that id becomes the revision just stored, so
    a later copy of the same id in the same snapshot goes above this one.

    The stored revision can be higher still. The ``AFTER INSERT`` trigger of each
    of the three tables moves a row whose revision is at or below the database-wide
    ``revision_floor`` in ``_metadata`` (set to the revision of a deleted row when
    that is higher, the deletes of ``--clear`` included) to one above that value, while
    the floor and the revisions stay within the signed 64-bit range. So the
    revision a restored row
    ends with is the highest of three values: the snapshot's, one above the
    revision the target held for that id, and one above the target's
    ``revision_floor`` when the snapshot's is at or below it. The row is read back
    after the insert, so the per-id floor records the value that was stored.

    Args:
        conn: Open aiosqlite connection (inside the caller's transaction).
        record: A validated core-table record about to be inserted.
        plain_insert: See :func:`_insert_record`.
        replaced_rowids: See :func:`_insert_record_tracking_replacement`.

    Raises:
        click.ClickException: If ``plain_insert`` is set and the record
            collides on a primary key or ``UNIQUE`` constraint.

    """
    table = record.spec.table
    key_column = _REVISION_KEY_COLUMN.get(table)
    if key_column is None:  # an embedding: it carries no revision
        await _insert_record_tracking_replacement(
            conn, record, plain_insert=plain_insert, replaced_rowids=replaced_rowids
        )
        return
    key = record.data[key_column]  # required, non-null, validated at parse
    cursor = await conn.execute(
        f"SELECT revision FROM {_REVISION_FLOOR_TABLE} WHERE table_name = ? AND row_key = ?",  # noqa: S608
        (table.value, key),
    )
    floor_row = await cursor.fetchone()
    if floor_row is not None and table is CoreTable.THOUGHT and not plain_insert:
        # The target holds this thought and the insert replaces it; a provenance
        # SQLite cannot parse would fail that replace inside SQLite, so it is
        # named before the write.
        await refuse_unparseable_provenance(conn, [str(key)])
    if floor_row is not None:
        snapshot_revision = record.data.get("revision")
        revision = max(
            snapshot_revision if isinstance(snapshot_revision, int) else 0, floor_row[0] + 1
        )
        record = replace(record, data={**record.data, "revision": revision})
    await _insert_record_tracking_replacement(
        conn, record, plain_insert=plain_insert, replaced_rowids=replaced_rowids
    )
    # Read back from the table rather than computed: a record with no revision
    # takes the column default, which is the table's to name.
    await conn.execute(
        f"INSERT OR REPLACE INTO {_REVISION_FLOOR_TABLE} (table_name, row_key, revision) "  # noqa: S608
        f"SELECT ?, {key_column}, revision FROM {table.value} WHERE {key_column} = ?",
        (table.value, key),
    )


def _journal_gate_collision_error(line_number: int) -> click.ClickException:
    """Describe a refused collision under the journalled-merge collision gate.

    Args:
        line_number: 1-based snapshot line number of the record that collided.

    Returns:
        A ``click.ClickException`` naming the gate and its override.

    """
    msg = (
        f"Restore refused: snapshot line {line_number} collides with an existing row "
        "(matching primary key or UNIQUE constraint), and the target's journal_entry "
        "table is not empty. Replacing that row would leave the audit trail describing "
        "data this merge discarded, while 'engrava verify' kept reporting the chain as "
        "valid. Re-run with --orphan-journal-entries to allow the merge and accept that "
        "gap, or with --clear to discard the journal along with the data."
    )
    return click.ClickException(msg)


@dataclass(frozen=True, slots=True)
class StreamInsertResult:
    """Outcome of one streaming pass over a snapshot's records.

    Attributes:
        total_records: Total number of records written (inserts plus
            re-embeddings).
        replaced_embedding_rowids: Rowids of ``embedding`` rows this pass
            replaced or cascade-deleted -- directly, or by replacing the
            ``thought`` that owned them -- collected so the caller can refresh
            any persisted vec0 entry still keyed to one of them. Empty for
            the overwhelmingly common restore that replaces nothing.
        snapshot_restore_epoch: The restore epoch the snapshot's header
            records, ``0`` when the snapshot has no header or its header
            lacks the key.

    """

    total_records: int
    replaced_embedding_rowids: frozenset[int]
    snapshot_restore_epoch: int


async def _stream_insert(
    conn: aiosqlite.Connection,
    input_path: Path,
    *,
    skip_embeddings: bool,
    re_embed: bool,
    embedding_provider: EmbeddingProviderProtocol | None,
    plain_insert: bool,
    vector_width: int | None = None,
) -> StreamInsertResult:
    """Stream a snapshot once, validating and inserting each record in order.

    Each record is fully validated -- structure and values -- immediately before
    it is inserted, so a bad record raises before its own write. Re-embedding IDs
    are flushed in bounded batches.

    Every ``embedding`` row in the target when this pass starts must declare
    the same ``model_name``/``dimension`` identity as the target's stored
    embedding-model lock (or, for a target with no lock, as each other) --
    checked whether or not ``skip_embeddings`` is set, because that flag only
    decides whether *incoming* vectors are imported, never whether the
    target's own pre-existing rows are internally consistent. A
    ``dreaming-centroid`` row is exempt from the ``model_name`` comparison,
    not from the ``dimension`` one.

    Unless ``skip_embeddings`` or ``re_embed`` is set, every incoming
    ``embedding`` row about to be inserted must also declare that same
    identity, with the same centroid exemption. This is checked against the
    snapshot's ``embedding`` rows and the target's own data, never against
    ``embedding_provider`` or the snapshot's metadata header: a plain restore
    never resolves a provider, and the header is not proof of anything the
    rows do not already say for themselves. With neither flag set, a target
    that holds neither a lock nor any non-centroid embeddings when the
    inserts begin -- whether it holds none at all or only centroid rows --
    and is restoring a
    snapshot that has a non-centroid embedding row adopts the identity the
    first such row declares as its new lock once every row has been checked
    to agree on it.

    Args:
        conn: Open aiosqlite connection (inside the caller's transaction).
        input_path: Path to the JSONL snapshot file.
        skip_embeddings: Skip embedding records during import.
        re_embed: Re-embed thoughts via the embedding provider after insert.
        embedding_provider: ``EmbeddingProviderProtocol`` for re-embedding.
        plain_insert: When ``True``, every record is written with an ordinary
            ``INSERT`` instead of ``INSERT OR REPLACE`` (the journalled-merge
            collision gate computed once by :func:`_import_records_to_db`), so
            a colliding primary key or ``UNIQUE`` constraint is refused rather
            than silently replacing (or cascade-deleting) the existing row.
        vector_width: The width the target's sqlite-vec index is configured for,
            or ``None`` when it has none; every re-embedded vector must have it.

    Returns:
        The total records written, the ``embedding`` rowids this pass
        replaced and the snapshot header's restore epoch (see
        :class:`StreamInsertResult`).

    Raises:
        click.ClickException: On a malformed record, an invalid value, an
            embedding identity mismatch without an override flag, a
            journalled-merge collision refused under ``plain_insert`` (see
            above), or the target's own existing rows already disagreeing
            among themselves or with its lock.

    """
    check_incoming = not re_embed and not skip_embeddings
    total = 0
    reembedded = 0
    reembed_batch: list[str] = []
    replaced_rowids: set[int] = set()
    snapshot_restore_epoch = 0

    (
        identity_reference,
        identity_reference_label,
        width_reference,
        width_reference_label,
        may_adopt_identity,
    ) = await _initial_embedding_state(conn)

    for line_number, line in _iter_snapshot_lines(input_path):
        record = parse_snapshot_record(line, line_number=line_number)
        if isinstance(record, MetadataRecord):
            snapshot_restore_epoch = max(snapshot_restore_epoch, record.restore_epoch or 0)
            continue
        if not isinstance(record, TableRecord):
            continue
        if record.spec.table is CoreTable.EMBEDDING:
            if not check_incoming:
                continue
            identity_reference, width_reference = await _check_embedding_row_before_insert(
                record,
                identity_reference,
                identity_reference_label,
                width_reference,
                width_reference_label,
            )

        await _insert_record_above_revision_floor(
            conn, record, plain_insert=plain_insert, replaced_rowids=replaced_rowids
        )
        total += 1

        tid = _reembed_id(record, re_embed=re_embed, embedding_provider=embedding_provider)
        if tid is not None and embedding_provider is not None:
            reembed_batch.append(tid)
            if len(reembed_batch) >= _REEMBED_BATCH_SIZE:
                batch_count = await _reembed_thoughts(
                    conn, reembed_batch, embedding_provider, vector_width=vector_width
                )
                total += batch_count
                reembedded += batch_count
                reembed_batch.clear()

    if reembed_batch and embedding_provider is not None:
        batch_count = await _reembed_thoughts(
            conn, reembed_batch, embedding_provider, vector_width=vector_width
        )
        total += batch_count
        reembedded += batch_count
    if re_embed and embedding_provider is not None:
        await _replace_embedding_model_metadata(
            conn,
            embedding_provider if reembedded else None,
        )
    await _finalize_embedding_identity(
        conn, may_adopt_identity=may_adopt_identity, identity_reference=identity_reference
    )
    return StreamInsertResult(
        total_records=total,
        replaced_embedding_rowids=frozenset(replaced_rowids),
        snapshot_restore_epoch=snapshot_restore_epoch,
    )


@dataclass(frozen=True, slots=True)
class RestoreImportResult:
    """Outcome of importing snapshot records into one database connection.

    Attributes:
        total_records: Total records inserted from the snapshot.
        journal_entries_cleared: Rows removed from ``journal_entry`` by
            ``--clear``. Always ``0`` when ``clear`` is not set, since a
            restore without ``--clear`` never touches the journal.

    """

    total_records: int
    journal_entries_cleared: int


async def _journal_entry_has_rows(conn: aiosqlite.Connection) -> bool:
    """Report whether the target's ``journal_entry`` table currently holds a row.

    Scopes the journalled-merge collision gate in :func:`_import_records_to_db`:
    journalling is opt-in and the CLI never enables it itself, so the
    overwhelmingly common restore target has an empty ``journal_entry`` and
    this returns ``False``, so no collision is refused and a colliding row is
    replaced, as in an ordinary merge.

    Args:
        conn: Restore connection with an active transaction.

    Returns:
        ``True`` when at least one row exists in ``journal_entry``.

    """
    cursor = await conn.execute("SELECT 1 FROM journal_entry LIMIT 1")
    return await cursor.fetchone() is not None


async def _import_records_to_db(
    conn: aiosqlite.Connection,
    input_path: Path,
    *,
    clear: bool = False,
    clear_identity: bool = False,
    skip_embeddings: bool = False,
    re_embed: bool = False,
    embedding_provider: EmbeddingProviderProtocol | None = None,
    orphan_journal_entries: bool = False,
    vector_width: int | None = None,
    deferred_vector_index: SqliteVecSearchBackend | None = None,
) -> RestoreImportResult:
    """Import JSONL records into a database connection atomically.

    The whole restore runs in a **single transaction over a single streaming
    pass**: each record is fully validated -- structure and values, including
    base64 decoding of an embedding blob -- immediately before it is inserted,
    and any failure (a malformed record, an embedding-model mismatch, or a bad
    value) rolls the transaction back so nothing is ever committed from an
    invalid snapshot. "Reject before any write" therefore holds as "nothing
    persists", including the optional ``clear``. The file is read exactly once.

    Every path through this function -- an ordinary merge, a journalled merge,
    and ``--clear`` alike -- rebuilds ``thought_fts`` from ``thought`` before
    committing (see :func:`_rebuild_fts_index_for_restore`; a database without
    a ``thought_fts`` table has nothing to rebuild), so a restore never
    leaves a stale full-text index entry an ``INSERT OR REPLACE`` collision
    created, even one the target already carried before the restore.

    ``clear`` also empties ``journal_entry``. Without that, a cleared store's
    data and its existing journal would describe two different histories --
    the journal would keep authenticating thoughts the clear just removed --
    and ``verify_journal()`` would keep reporting that mismatched chain as
    valid.

    A restore without ``--clear`` never writes to ``journal_entry`` itself,
    but that is not the same as leaving the journal *consistent*. Without the
    gate described below, every record is inserted with ``INSERT OR
    REPLACE``, and an incoming thought, edge, or action whose id matches one
    the journal already describes replaces it outright. But an id match is
    not the only way a journalled row is orphaned this way: an incoming edge
    with a brand-new ``edge_id`` still replaces a journalled edge if it
    repeats that table's composite
    ``UNIQUE(from_thought_id, to_thought_id, edge_type)`` (schema_core.sql),
    with no id ever colliding, and replacing a journalled thought cascades an
    ``ON DELETE CASCADE`` foreign-key delete onto *that thought's own* edges,
    embeddings, and actions -- rows whose ids never appeared in the incoming
    snapshot at all. Either way, the journal entries describing what was just
    removed are left behind unchanged, and ``verify_journal()`` keeps
    reporting that mismatched chain as valid, because the chain itself stays internally
    self-consistent; it simply no longer matches what is stored.

    The **journalled-merge collision gate** closes this for every case above,
    because it does not try to enumerate them: when this restore has no
    ``--clear``, no ``orphan_journal_entries`` override, and the target's
    ``journal_entry`` table is non-empty, every incoming record is instead
    written with a plain ``INSERT``, so SQLite itself refuses any uniqueness
    violation -- primary key or ``UNIQUE``, including the composite one above
    -- with a ``click.ClickException`` instead of silently replacing (or
    cascade-deleting) the row. Nothing is deleted first, so the cascade path
    is not merely caught, it never fires. The gate is conservative, not
    precise: it refuses *any* such collision once a journal exists, including
    one on a row the journal never described, and ``orphan_journal_entries``
    exists for a caller who has weighed that and wants the merge anyway --
    which restores the unconditional ``INSERT OR REPLACE`` collision policy
    described above. The gate never applies when ``journal_entry`` is empty,
    which is the overwhelmingly common case since journalling is opt-in and
    the CLI never enables it itself -- that restore refuses no collision. The
    gate decides the collision policy only; the revision rule below applies on
    every path.

    The **restore epoch** (``_metadata`` key ``restore_epoch``) advances inside
    this same transaction, so a restore that commits raises it to one above both
    the target's epoch (read right after ``BEGIN``) and the epoch the snapshot
    header records, and it never moves backwards. The epoch write is not
    journalled, and an import that rolls back -- a malformed stored epoch
    included -- leaves it alone.

    An incoming thought, edge or action whose id the target held when the restore
    began comes back with a revision above the one it had, whatever path the restore takes, while
    that revision is below ``2^63 - 1`` (see :func:`_capture_revision_floor` and
    :func:`_insert_record_above_revision_floor`).
    Any restored row whose revision is at or below the target's ``revision_floor``
    (the highest revision recorded when a ``DELETE`` removed a row, ``--clear``
    included) is given one above it, within the same signed 64-bit range, so a row the
    target never held can come back
    above the snapshot's revision too.

    Args:
        conn: Open aiosqlite connection with schema applied.
        input_path: Path to the JSONL snapshot file.
        clear: Delete existing data before import.
        clear_identity: Also delete the target's stored embedding identity
            (model name, dimension, and prefix metadata) while clearing.
            Only meaningful when ``clear`` is also set -- the caller
            (``restore()``) rejects it otherwise before this function is
            ever reached. Exists to recover a target whose stored
            ``embedding_dimension`` is corrupt: plain ``clear`` deletes the
            core tables but deliberately preserves an existing lock (see
            :func:`_read_embedding_lock`), so it cannot clear a corrupt one.
        skip_embeddings: Skip embedding records during import.
        re_embed: Re-embed thoughts via the embedding provider after import.
        embedding_provider: ``EmbeddingProviderProtocol`` for re-embedding.
        orphan_journal_entries: Opt out of the journalled-merge collision gate
            described above, restoring the unconditional ``INSERT OR REPLACE``
            merge even when the target's journal is non-empty.
        vector_width: The width the target's sqlite-vec index is configured for,
            or ``None`` when it has none; every re-embedded vector must have it.
        deferred_vector_index: The sqlite-vec backend of a store opened without its
            index (see :func:`_restore_service_snapshot`). Its index is created and
            filled from the replacement corpus inside this transaction, which the
            preparation does not commit, so a failure there rolls the restore back.

    Returns:
        The total records imported and how many journal entries ``--clear``
        discarded (zero when ``clear`` is not set).

    Raises:
        click.ClickException: On a malformed snapshot record, an invalid value,
            an embedding-model mismatch without an override flag, a
            collision refused by the journalled-merge collision gate, or a
            stored restore epoch that is not a non-negative integer. The
            transaction is rolled back before the error propagates; a
            failure in that rollback itself is logged and does not replace
            the error above -- see :func:`_rollback_quietly`.

    """
    total = 0
    journal_entries_cleared = 0
    # Open the transaction explicitly so atomicity holds regardless of the
    # connection's isolation configuration (it does not depend on the driver's
    # implicit-transaction default).
    await conn.execute("BEGIN")
    try:
        # Both read before any write: the epoch the restore will advance, and
        # the revisions it will have to write above.
        target_epoch = await _read_restore_epoch(conn)
        if clear:
            # ``--clear`` deletes every thought; a row whose provenance SQLite cannot
            # parse would fail that delete inside SQLite, so it is named first.
            await refuse_unparseable_provenance(conn, None)
        await _capture_revision_floor(conn)
        if re_embed:
            await _assert_reembed_target_is_safe(conn, clear=clear)
        if clear or re_embed:
            await _reset_sqlite_vec_index_for_restore(conn)
        if clear:
            for table in _CORE_TABLES_DELETE_ORDER:
                await conn.execute(f"DELETE FROM {table.value}")  # noqa: S608
            # Fixed literal, never interpolated -- see the module comment
            # above `_CORE_TABLES_DELETE_ORDER` for why `journal_entry` is
            # cleared this way instead of through that enum. `rowcount` on a
            # bare `DELETE FROM` (no `WHERE`) reports the exact number of
            # rows removed.
            journal_cursor = await conn.execute("DELETE FROM journal_entry")
            journal_entries_cleared = journal_cursor.rowcount
            if clear_identity:
                await _delete_embedding_identity_metadata(conn)
        # The journalled-merge collision gate's three-part condition,
        # evaluated once, before the insert loop below. `clear` short-circuits
        # the query entirely -- a `--clear` restore has already emptied
        # `journal_entry` above, so the query would return `False` anyway.
        plain_insert = (
            not clear and not orphan_journal_entries and await _journal_entry_has_rows(conn)
        )
        stream_result = await _stream_insert(
            conn,
            input_path,
            skip_embeddings=skip_embeddings,
            re_embed=re_embed,
            embedding_provider=embedding_provider,
            plain_insert=plain_insert,
            vector_width=vector_width,
        )
        total = stream_result.total_records
        # Ordinary merge never drops the vec0 index the way clear/re_embed do
        # (via _reset_sqlite_vec_index_for_restore above), but it can still
        # have replaced embedding rows whose freed rowid a later insert in
        # this same pass reused -- refresh exactly those before committing.
        await _refresh_sqlite_vec_for_replaced_rows(conn, stream_result.replaced_embedding_rowids)
        if deferred_vector_index is not None:
            await deferred_vector_index.settle_in_transaction(conn)
        # On every restore path -- merge or --clear -- so a stale thought_fts
        # entry (see _rebuild_fts_index_for_restore) can never survive a
        # restore, including one that inherits damage already present in the
        # target. A database without a thought_fts table has nothing to rebuild.
        await _rebuild_fts_index_for_restore(conn)
        # Not journalled: the journal records entity mutations. Written in this
        # transaction, so the rows and the epoch land together or not at all. The
        # transaction is deferred; another writer that changes the epoch after the
        # read above makes this write fail (SQLite refuses to upgrade a stale read
        # snapshot) and the whole restore rolls back, so no increment is lost.
        await conn.execute(
            "INSERT OR REPLACE INTO _metadata (key, value) VALUES (?, ?)",
            (
                RESTORE_EPOCH_METADATA_KEY,
                str(max(target_epoch, stream_result.snapshot_restore_epoch) + 1),
            ),
        )
        await _drop_revision_floor(conn)
        await conn.commit()
    except BaseException:
        # Any validation or insert failure -- or a failure in the commit
        # itself, or a cancellation -- discards the whole restore. That is
        # what the caller needs to see, so a rollback failure here is
        # secondary and goes through ``_rollback_quietly`` rather than
        # replacing it.
        await _rollback_quietly(conn)
        raise
    return RestoreImportResult(
        total_records=total,
        journal_entries_cleared=journal_entries_cleared,
    )


def _require_valid_cli_service_name(service_name: str) -> None:
    """Reject a malformed ``--service`` value with a distinct CLI error.

    ``EngravaManager.service_exists`` / ``get_store`` validate the service name
    and raise :class:`ConfigError` for a malformed value (e.g. a path-escape
    attempt like ``../escape``). Surfacing that as a plain ``ClickException``
    keeps it a clean, user-facing message — never a traceback — and keeps it
    distinct from an embedding-provider initialisation failure.

    This is a rejection gate only, so it discards the validated name the
    validator hands back. That is safe precisely here and nowhere else: the
    value is a command-line argument, which ``click`` always supplies as an
    exact ``str``, and ``EngravaManager`` re-validates and re-owns the name at
    its own boundary before it ever addresses a file with it.

    Args:
        service_name: The ``--service`` value supplied on the command line.

    Raises:
        click.ClickException: If ``service_name`` is not a valid service name.

    """
    from engrava.config import _validate_service_name  # noqa: PLC0415

    try:
        _validate_service_name(service_name)
    except ConfigError as exc:
        msg = f"Invalid --service value: {_exception_text(exc)}"
        raise click.ClickException(msg) from exc


def _configured_vector_width(config: EngravaConfig | None) -> int | None:
    """Return the width a restore must enforce on re-embedded vectors, or ``None``.

    The configured ``extensions.vector.dimension`` binds only with the sqlite-vec
    backend; the NumPy backend ignores it, and a vector there is checked against
    the provider's own declared width instead.

    Args:
        config: The parsed configuration restore loaded, or ``None`` without one.

    Returns:
        The configured sqlite-vec width, or ``None``.

    """
    if config is None or config.vector_backend != "sqlite-vec":
        return None
    return config.embedding_dimension


def _refuse_provider_width_before_restore(
    config: EngravaConfig | None, provider: EmbeddingProviderProtocol
) -> None:
    """Refuse a provider that already declares a width other than the configured one.

    Runs before the restore touches the target, with the check and the text the
    store's open uses. A provider that learns its width on its first call declares
    none; its vectors are checked one by one as they arrive.

    Args:
        config: The parsed configuration restore loaded, or ``None`` without one.
        provider: The provider ``--re-embed`` will call.

    Raises:
        click.ClickException: When the configured sqlite-vec width differs from the
            provider's declared one; the message names both.

    """
    if config is None:
        return
    try:
        SqliteEngravaCore._require_provider_to_match_vector_dimension(  # noqa: SLF001
            backend_name=config.vector_backend,
            embedding_dimension=config.embedding_dimension,
            provider=provider,
        )
    except ConfigError as exc:
        raise click.ClickException(_exception_text(exc)) from exc


async def _restore_service_snapshot(
    *,
    effective_service: str,
    input_path: str,
    clear: bool,
    clear_identity: bool,
    skip_embeddings: bool,
    re_embed: bool,
    orphan_journal_entries: bool,
    cfg: EngravaCLIConfig,
    services_cfg: ServicesConfig | None,
    default_embeddings: EmbeddingConfig | None,
    base_config: EngravaConfig | None,
) -> None:
    """Restore a JSONL snapshot into a named service database.

    Raises:
        click.ClickException: On an invalid service name, an embedding-provider
            initialisation failure, or a missing ``--re-embed`` provider.

    """
    from engrava.infrastructure.service_manager import EngravaManager  # noqa: PLC0415

    # The service name was validated up front by the command (see restore()), so
    # ``effective_service`` is a well-formed, non-empty name here.
    data_dir = services_cfg.data_dir if services_cfg else cfg.db_path.parent
    # ``default_embeddings`` keeps its existing, ``--re-embed``-gated meaning
    # regardless of ``base_config``: passing it explicitly here (rather than
    # relying on ``base_config.embeddings``) is what keeps an ordinary
    # restore from instantiating an embedding provider it was never asked
    # for. ``base_config`` still applies everything else — the journal,
    # hygiene policy, TTL, hooks and dreaming — to the restored store.
    manager = EngravaManager(
        data_dir=data_dir,
        default_embeddings=default_embeddings if re_embed else None,
        services_config=services_cfg,
        base_config=base_config,
    )
    vector_width = _configured_vector_width(base_config) if re_embed else None
    # A cleared service is rebuilt from the replacement corpus: opening it must not
    # build the vector index from the old one, whose width may differ.
    defer_vector_index = clear and vector_width is not None
    manager._defer_vector_index = defer_vector_index  # noqa: SLF001
    try:
        # restore is destructive (an existing target can be cleared, and is
        # always rewritten), and no CLI command migrates a database
        # implicitly. An existing service target must already be at head; a
        # target that does not exist yet is a fresh service, which
        # get_store() below bootstraps to head.
        existing_version = await manager.peek_schema_version(effective_service)
        if existing_version is not None:
            _apply_destructive_schema_gate_for_version(existing_version, command="restore")
        try:
            store = await manager.get_store(effective_service)
        except ConfigError as exc:
            msg = (
                f"Cannot initialize service {effective_service!r} from the configured "
                f"embedding provider: {_exception_text(exc)}"
            )
            raise click.ClickException(msg) from exc
        if defer_vector_index and store._vector_backend is None:  # noqa: SLF001
            # Checked before the import clears anything: without a backend there is no index
            # to build, and the restore would replace the corpus and leave none.
            msg = (
                "--clear --re-embed on a service with the sqlite-vec backend needs sqlite-vec "
                "to build the replacement index, but it could not be loaded. "
                "Install 'engrava[vec]' and retry."
            )
            raise click.ClickException(msg)
        emb_provider = None
        if re_embed:
            emb_provider = store._embedding_provider  # noqa: SLF001
            if emb_provider is None:
                msg = (
                    "--re-embed requires an embedding provider, but none is "
                    f"configured for service {effective_service!r}. "
                    "Set 'embeddings.provider' in engrava.yaml or "
                    "use --skip-embeddings instead."
                )
                raise click.ClickException(msg)
        result = await _import_records_to_db(
            store._db,  # noqa: SLF001
            Path(input_path),
            clear=clear,
            clear_identity=clear_identity,
            skip_embeddings=skip_embeddings,
            re_embed=re_embed,
            embedding_provider=emb_provider,
            orphan_journal_entries=orphan_journal_entries,
            vector_width=vector_width,
            deferred_vector_index=store._vector_backend if defer_vector_index else None,  # noqa: SLF001
        )
        click.echo(
            f"Restored {result.total_records} records to service {effective_service!r} "
            f"from {input_path}"
        )
        if clear:
            click.echo(f"Discarded {result.journal_entries_cleared} journal entries")
    finally:
        await manager.close_all()


async def _restore_single_db(
    *,
    input_path: str,
    clear: bool,
    clear_identity: bool,
    skip_embeddings: bool,
    re_embed: bool,
    orphan_journal_entries: bool,
    cfg: EngravaCLIConfig,
    default_embeddings: EmbeddingConfig | None,
    full_config: EngravaConfig | None,
) -> None:
    """Restore a JSONL snapshot into the single-file database.

    Raises:
        click.ClickException: On an embedding-provider initialisation failure, a
            missing ``--re-embed`` provider, or a provider that declares a width
            other than the configured sqlite-vec one.

    """
    from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore  # noqa: PLC0415

    emb_provider = None
    if re_embed:
        try:
            emb_provider = resolve_embedding_provider(default_embeddings)
        except ConfigError as exc:
            msg = f"Cannot initialize the configured embedding provider: {_exception_text(exc)}"
            raise click.ClickException(msg) from exc
        if emb_provider is None:
            msg = (
                "--re-embed requires an embedding provider, but none is configured. "
                "Set top-level 'embeddings.provider' in engrava.yaml and pass "
                "--config, or use --skip-embeddings instead."
            )
            raise click.ClickException(msg)

    # The provider above is the CLI's own: no store holds it, so this call closes it, on
    # success, on failure and on interrupt, after the connection.
    try:
        vector_width = _configured_vector_width(full_config) if re_embed else None
        if emb_provider is not None:
            # Before the target is opened, let alone cleared, and before any embedding call.
            _refuse_provider_width_before_restore(full_config, emb_provider)
        # restore is destructive, and no CLI command migrates a database
        # implicitly. Checked *before* connecting opens (and therefore creates)
        # the file, so a target that does not exist yet is unambiguously a fresh
        # restore rather than "behind" -- there is nothing to be behind.
        pre_existing = cfg.db_path.exists()

        # _opened_db closes the connection on any exit from this block -- a
        # corrupt existing target, a schema-gate refusal, or a failure inside
        # ensure_schema() while bootstrapping a fresh one -- because opening the
        # connection and entering the protected block are the same step. Neither
        # the constructor below nor ensure_schema() can leak by sitting in front
        # of a try that starts later.
        async with _opened_db(cfg) as conn:
            store = SqliteEngravaCore(conn)
            if pre_existing:
                await _apply_destructive_schema_gate(conn, command="restore")
                # Schema confirmed at head above; ensure_schema() here would be a
                # no-op, so it is skipped entirely rather than called for its side
                # effect of none -- no command migrates implicitly.
            else:
                await store.ensure_schema()

            result = await _import_records_to_db(
                conn,
                Path(input_path),
                clear=clear,
                clear_identity=clear_identity,
                skip_embeddings=skip_embeddings,
                re_embed=re_embed,
                embedding_provider=emb_provider,
                orphan_journal_entries=orphan_journal_entries,
                vector_width=vector_width,
            )
            click.echo(f"Restored {result.total_records} records from {input_path}")
            if clear:
                click.echo(f"Discarded {result.journal_entries_cleared} journal entries")
    finally:
        await _close_provider_for_restore(emb_provider)


@cli.command()
@click.option("-i", "--input", "input_path", required=True, help="JSONL snapshot file to restore.")
@click.option("--clear", is_flag=True, help="Clear existing data before restore.")
@click.option(
    "--clear-identity",
    is_flag=True,
    help=(
        "Also clear the target's stored embedding identity (model name, "
        "dimension, and prefix metadata) while clearing. Requires --clear. "
        "Use this to recover a target whose stored embedding dimension is "
        "corrupt; plain --clear alone preserves an existing identity, "
        "corrupt or not."
    ),
)
@click.option(
    "--skip-embeddings",
    is_flag=True,
    help="Skip embedding records during import.",
)
@click.option(
    "--re-embed",
    is_flag=True,
    help="Re-embed all thoughts via the target provider (ignores source embeddings).",
)
@click.option(
    "--orphan-journal-entries",
    is_flag=True,
    help=(
        "Allow a merge restore (no --clear) to replace rows in a target whose "
        "journal is not empty, even though the journal will then "
        "describe data the merge discarded. Without this flag, such a "
        "collision is refused."
    ),
)
@click.option(
    "--service",
    "service_name",
    default=None,
    help="Service name (multi-service mode).",
)
@click.pass_context
def restore(
    ctx: click.Context,
    input_path: str,
    *,
    clear: bool,
    clear_identity: bool,
    skip_embeddings: bool,
    re_embed: bool,
    orphan_journal_entries: bool,
    service_name: str | None,
) -> None:
    """Restore a database from a JSONL snapshot file.

    A snapshot made with a different embedding model can be restored with
    --re-embed (regenerate the embeddings) or --skip-embeddings (import
    without vectors).

    A merge restore (without --clear) into a database whose journal is not
    empty refuses any record that collides with an existing row, so the audit
    trail never silently describes data the merge replaced or removed. Pass
    --orphan-journal-entries to allow that merge anyway.

    In multi-service mode, --service names the service to restore into.
    Without it, the default service from the configuration is used if there
    is one; otherwise the single database is restored.

    \f
    A service restore runs through ``_restore_service_snapshot``; the
    embedding provider it opens is closed by ``_close_provider_for_restore``.
    """  # noqa: D301 -- the form feed is click's cut of the help page
    cfg: EngravaCLIConfig = ctx.obj["config"]
    services_cfg: ServicesConfig | None = ctx.obj.get("services_config")
    default_embeddings: EmbeddingConfig | None = ctx.obj.get("default_embeddings")
    full_config: EngravaConfig | None = ctx.obj.get("full_config")

    if re_embed and skip_embeddings:
        click.echo("Error: --re-embed and --skip-embeddings are mutually exclusive.", err=True)
        sys.exit(1)

    if clear_identity and not clear:
        click.echo("Error: --clear-identity requires --clear.", err=True)
        sys.exit(1)

    # Resolve default service from config if --service not given.
    effective_service = service_name
    if effective_service is None and services_cfg is not None:
        effective_service = services_cfg.default_service

    # Validate any resolved service name — an explicit --service (including an
    # empty string, which is falsy) or a config default — up front so a malformed
    # value is a clean ClickException rather than a silent fall-through to the
    # single-database path or a mislabelled embedding-provider error.
    if effective_service is not None:
        _require_valid_cli_service_name(effective_service)

    async def _restore() -> None:
        if effective_service:
            await _restore_service_snapshot(
                effective_service=effective_service,
                input_path=input_path,
                clear=clear,
                clear_identity=clear_identity,
                skip_embeddings=skip_embeddings,
                re_embed=re_embed,
                orphan_journal_entries=orphan_journal_entries,
                cfg=cfg,
                services_cfg=services_cfg,
                default_embeddings=default_embeddings,
                base_config=full_config,
            )
        else:
            await _restore_single_db(
                input_path=input_path,
                clear=clear,
                clear_identity=clear_identity,
                skip_embeddings=skip_embeddings,
                re_embed=re_embed,
                orphan_journal_entries=orphan_journal_entries,
                cfg=cfg,
                default_embeddings=default_embeddings,
                full_config=full_config,
            )

    _run_command(
        _restore(),
        command="restore",
        # None for --service: see the matching comment on snapshot's own
        # _run call, and _run's docstring.
        db_path=None if effective_service else cfg.db_path,
    )


# ------------------------------------------------------------------
# gc (garbage-collect archived/soft-deleted thoughts)
# ------------------------------------------------------------------


async def _prepare_vector_index_purge(conn: aiosqlite.Connection) -> bool:
    """Load sqlite-vec when the store has an index the collection must maintain.

    ``embedding_vec`` is a vec0 virtual table that no foreign key reaches, so
    deleting a thought — by any route — leaves its vector behind unless the
    vector is removed explicitly, and removing it needs the module loaded on
    this connection, which the CLI's plain connection helper does not do.

    Called by each pass that is about to physically delete, immediately before
    it does, because the failure has to be refused while the store is still
    whole: continuing would strand the vectors of rows that are already gone,
    which is the state the purge exists to prevent. A pass that deletes nothing
    cannot strand a vector, and a dry run, an archiving expiry sweep and an
    archived pass with no eligible row are not refused for want of the module.
    A delete-strategy expiry pass whose expired rows are all pinned deletes
    nothing either, and is not refused. Loading twice on one connection is
    harmless, so the two passes ask independently rather than sharing a
    resolution neither of them owns.

    Args:
        conn: The command's open connection.

    Returns:
        ``True`` when a persisted index exists and is now reachable, so the
        collection paths must purge it; ``False`` when there is none.

    Raises:
        click.ClickException: If a persisted vec0 index exists but sqlite-vec
            cannot be loaded to maintain it.

    """
    if not await _has_persisted_vector_index(conn):
        return False

    from engrava.infrastructure.sqlite.vector_sqlite_vec import load_sqlite_vec  # noqa: PLC0415

    if not await load_sqlite_vec(conn):
        msg = (
            "This database has a sqlite-vec index, and collecting thoughts "
            "without removing their vectors would strand them in it. "
            "Install 'engrava[vec]' and retry."
        )
        raise click.ClickException(msg)
    return True


async def _reconcile_vector_index(conn: aiosqlite.Connection) -> None:
    """Bring the vec0 index back into agreement with the rows behind it.

    Called after a pass has deleted, so the vectors whose ``embedding`` row
    went with those rows are **among** what this removes — it is the index's
    own reconciliation, not a targeted delete, so a vector some earlier writer
    left behind goes with them provided its rowid is still unowned. One that
    SQLite has since handed to a new embedding is not, and no reconciliation
    phrased this way can tell.

    Phrased as "no ``embedding`` row owns it" rather than as a list of rowids
    on purpose: it is the predicate the index is reconciled by everywhere else,
    it needs no second reading of which rows a sweep actually took, and it
    cannot remove the vector of a thought that is still stored.

    Args:
        conn: The command's connection, with sqlite-vec already loaded by
            :func:`_prepare_vector_index_purge`.

    """
    from engrava.infrastructure.sqlite.vector_sqlite_vec import (  # noqa: PLC0415
        purge_orphan_vectors,
    )

    await purge_orphan_vectors(conn)


async def _gc_expired(
    conn: aiosqlite.Connection,
    cfg: EngravaCLIConfig,
    *,
    dry_run: bool,
) -> bool:
    """Cleanup expired TTL thoughts.

    Under the ``delete`` strategy the sweep physically removes thoughts, so it
    owes their vectors the same purge the collection pass owes its own. The
    sweep and that purge run in **one** transaction: the core commits per
    operation by default, and a purge that failed after that commit would leave
    behind exactly the stranded vectors it exists to remove — and would hand a
    concurrent writer a window in which to reuse a freed ``embedding`` rowid,
    after which the stale vector is indistinguishable from a live one.

    Returns True when the caller should skip the subsequent archived-GC
    (i.e. archive strategy was used and thoughts were moved). A dry run
    assumes the archive succeeds: it answers from the count it reports, so
    its preview does not print a "Would delete" line for archived thoughts
    the real run leaves alone, and it differs from the real run when a
    trigger vetoes every archive.

    A pinned row past its TTL is never archived or deleted here — it is kept
    and reported separately, matching ``cleanup_expired()``'s own behaviour
    (see its docstring).  Under the ``delete`` strategy a pass that counted only
    pinned expired rows reports that and returns before it prepares the vector
    purge or sweeps, so it does not need sqlite-vec; the archived pass that
    follows still runs.  When the loaded config enables the journal, the store
    built below journals this pass's archive/delete the way
    ``cleanup_expired()`` journals its own.
    """
    from engrava.config import (  # noqa: PLC0415
        HygienePolicyConfig,
        JournalConfig,
        TTLConfig,
        load_config,
    )
    from engrava.domain.models.ttl import CleanupStrategy  # noqa: PLC0415
    from engrava.infrastructure.sqlite.engrava_core import (  # noqa: PLC0415
        SqliteEngravaCore,
    )

    ttl_cfg = TTLConfig()
    journal_enabled = JournalConfig.enabled
    # The configured protected priorities decide which ACTIVE REFLECTIONs a delete
    # retires, so the store reads them from the same place the archived pass does.
    hygiene_policy: HygienePolicyConfig | None = None
    if cfg.config_path and cfg.config_path.exists():
        ms_cfg = load_config(cfg.config_path)
        ttl_cfg = ms_cfg.ttl
        journal_enabled = ms_cfg.journal.enabled
        hygiene_policy = ms_cfg.hygiene_policy

    store = SqliteEngravaCore(
        db=conn,
        ttl_strategy=ttl_cfg.strategy,
        journal_enabled=journal_enabled,
        hygiene_policy=hygiene_policy,
    )

    now_iso = datetime.datetime.now(datetime.UTC).isoformat()
    cursor = await conn.execute(
        "SELECT "
        "SUM(CASE WHEN pinned = 0 THEN 1 ELSE 0 END) AS unpinned, "
        "SUM(CASE WHEN pinned != 0 THEN 1 ELSE 0 END) AS pinned "
        "FROM thought WHERE expires_at IS NOT NULL AND expires_at <= ?",
        (now_iso,),
    )
    row = await cursor.fetchone()
    exp_count = (row["unpinned"] if row else 0) or 0
    pinned_count = (row["pinned"] if row else 0) or 0

    if exp_count == 0 and pinned_count == 0:
        click.echo("No expired thoughts to cleanup.")
        return False

    if dry_run:
        click.echo(f"Would {ttl_cfg.strategy} {exp_count} expired thoughts.")
        if pinned_count:
            click.echo(f"Would keep {pinned_count} pinned thoughts with an expired TTL.")
        # The preview assumes the counted rows will be archived: under ``archive``
        # with rows to move, the archived GC is skipped, so its preview must not
        # promise a delete.
        return ttl_cfg.strategy == CleanupStrategy.ARCHIVE and exp_count > 0

    purge_vectors = False
    if ttl_cfg.strategy == CleanupStrategy.DELETE:
        if exp_count == 0:
            # Every expired row is pinned, so the sweep would delete nothing: it
            # strands no vector and needs no access to the index. A row that
            # crosses its expiry after the count is collected by the next run.
            click.echo(f"Cleaned up 0 expired thoughts (strategy: {ttl_cfg.strategy}).")
            click.echo(f"Kept {pinned_count} pinned thoughts with an expired TTL.")
            return False
        purge_vectors = await _prepare_vector_index_purge(conn)

    async with store.suspend_auto_commit():
        result = await store.cleanup_expired()
        if purge_vectors and result.expired_count > 0:
            await _reconcile_vector_index(conn)
    click.echo(
        f"Cleaned up {result.applied_count} expired thoughts (strategy: {result.strategy_applied})."
    )
    if result.vetoed_count:
        click.echo(
            f"Kept {result.vetoed_count} expired thoughts because a trigger refused "
            f"the {ttl_cfg.strategy}."
        )
    if result.pinned_kept_count:
        click.echo(f"Kept {result.pinned_kept_count} pinned thoughts with an expired TTL.")
    return result.strategy_applied == CleanupStrategy.ARCHIVE and result.applied_count > 0


async def _resolve_gc_protection(
    cfg: EngravaCLIConfig, *, include_pinned: bool
) -> tuple[str, list[object], bool, tuple[str, ...]]:
    """Resolve the ``gc`` protection filter and journal setting from ``--config``.

    Args:
        cfg: The CLI's resolved configuration (for ``config_path``).
        include_pinned: When ``True``, no protection is applied to the archived
            rows -- the returned filter and params select every ``ARCHIVED`` row,
            so ``gc`` deletes them without any protection.

    Returns:
        ``(archived_filter, protect_params, journal_enabled, protected_priorities)``:
        ``archived_filter`` is a SQL predicate (``lifecycle_status = 'ARCHIVED'``,
        plus the protection clause unless ``include_pinned``) built only from ``?``
        placeholders; ``protect_params`` are its bind values; ``journal_enabled``
        is ``ms_cfg.journal.enabled`` when ``--config`` names a file, else
        ``False``; ``protected_priorities`` is the configured set or the default,
        resolved whether or not ``include_pinned`` lifts the protection of the
        archived rows, because it also protects the ACTIVE REFLECTIONs a delete
        retires.

    """
    from engrava.config import (  # noqa: PLC0415
        HygienePolicyConfig,
        JournalConfig,
        load_config,
    )

    protected_priorities = HygienePolicyConfig.protected_priorities
    journal_enabled = JournalConfig.enabled
    if cfg.config_path and cfg.config_path.exists():
        ms_cfg = load_config(cfg.config_path)
        if ms_cfg.hygiene_policy is not None:
            protected_priorities = ms_cfg.hygiene_policy.protected_priorities
        journal_enabled = ms_cfg.journal.enabled

    protect_clause = ""
    protect_params: list[object] = []
    if not include_pinned:
        protect_clause = " AND pinned = 0"
        if protected_priorities:
            # One bound value whatever the list's length: the whole list as a JSON array.
            protect_clause += " AND priority NOT IN (SELECT value FROM json_each(?))"
            protect_params.append(json.dumps(list(protected_priorities)))
    return (
        f"lifecycle_status = 'ARCHIVED'{protect_clause}",
        protect_params,
        journal_enabled,
        protected_priorities,
    )


async def _gc_archived_before_snapshots(
    conn: aiosqlite.Connection, archived_filter: str, protect_params: list[object]
) -> dict[str, dict[str, object]]:
    """Read back the pre-delete state of every row ``_gc_archived`` is about to delete.

    Only called when journaling is enabled — the snapshots are the journal's
    ``DELETE_THOUGHT`` ``before`` images, read through the public
    :meth:`~engrava.infrastructure.sqlite.engrava_core.SqliteEngravaCore.get_thought`
    on a throwaway store wrapping the same connection (a pure read: this store
    is never configured with ``journal_enabled`` or ``access_tracking_enabled``,
    so it writes nothing of its own).

    Called only after ``_gc_archived`` has taken the write lock with ``BEGIN
    IMMEDIATE``, so the id read below and the delete it is a before-image of
    see the same rows: no other connection can insert, archive, pin or
    re-prioritise a row in between.

    Args:
        conn: The CLI's own connection.
        archived_filter: The filter built by :func:`_resolve_gc_protection`.
        protect_params: Its bind values.

    Returns:
        Each eligible ``thought_id`` mapped to its row, JSON-serialised.

    """
    from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore  # noqa: PLC0415

    id_cursor = await conn.execute(
        f"SELECT thought_id FROM thought WHERE {archived_filter}",  # noqa: S608 - only ``?`` placeholders
        protect_params,
    )
    eligible_ids = [r["thought_id"] for r in await id_cursor.fetchall()]
    snapshot_store = SqliteEngravaCore(db=conn)
    before_snapshots: dict[str, dict[str, object]] = {}
    for thought_id in eligible_ids:
        thought = await snapshot_store.get_thought(thought_id)
        if thought is not None:
            before_snapshots[thought_id] = thought.model_dump(mode="json")
    return before_snapshots


async def _gc_refuse_damaged(
    conn: aiosqlite.Connection, archived_filter: str, protect_params: list[object]
) -> None:
    """Raise ``CorruptRecordError`` if a row ``gc`` would delete is damaged.

    Reads only the two payloads of each eligible row (a pure read) and names the first
    damaged one in id order.

    Args:
        conn: The CLI's own connection, inside the write transaction ``gc`` holds.
        archived_filter: The filter built by :func:`_resolve_gc_protection`.
        protect_params: Its bind values.

    Raises:
        CorruptRecordError: Naming the first damaged eligible thought.

    """
    id_cursor = await conn.execute(
        f"SELECT thought_id FROM thought WHERE {archived_filter} ORDER BY thought_id",  # noqa: S608 - only ``?`` placeholders
        protect_params,
    )
    eligible_ids = [r["thought_id"] for r in await id_cursor.fetchall()]
    await _refuse_damaged_stored_thoughts(conn, eligible_ids)


async def _journal_gc_deletes(
    conn: aiosqlite.Connection, before_snapshots: dict[str, dict[str, object]]
) -> None:
    """Append one ``DELETE_THOUGHT`` journal entry per row ``_gc_archived`` deleted.

    Args:
        conn: The CLI's own connection, already carrying the deletes this call
            journals — the caller commits once, after this returns, so each
            entry lands in the same transaction as the delete it documents.
        before_snapshots: Each deleted ``thought_id`` mapped to its pre-delete
            row, from :func:`_gc_archived_before_snapshots`.

    """
    from engrava.infrastructure.sqlite.journal_writer import JournalWriter  # noqa: PLC0415

    journal = JournalWriter(conn)
    for thought_id, before in before_snapshots.items():
        await journal.append(
            mutation_type="DELETE_THOUGHT",
            target_id=thought_id,
            delta={"before": before, "after": None},
        )


async def _gc_retire_fed_reflections(
    store: SqliteEngravaCore,
    fed_reflections: dict[str, tuple[str, ...]],
    protected_priorities: tuple[str, ...],
) -> None:
    """Retire the ACTIVE REFLECTIONs the rows ``_gc_archived`` just deleted fed.

    The store's own implementation, shared with every other hard delete (see
    :meth:`~engrava.infrastructure.sqlite.engrava_core.SqliteEngravaCore._retire_fed_reflections`),
    run on the one transaction ``_gc_archived`` holds: only a REFLECTION fed by a
    row that is gone is retired, so a row a trigger kept retires nothing, and a
    pinned or protected-priority REFLECTION stays.

    Args:
        store: A store over the CLI's own connection, journaling when the loaded
            config enables the journal.
        fed_reflections: The REFLECTIONs collected before the deletes.
        protected_priorities: The priorities that protect a REFLECTION: the
            configured ``hygiene_policy.protected_priorities`` or the default.

    Raises:
        click.ClickException: If a trigger refused to retire a REFLECTION. The
            caller rolls its whole transaction back, so nothing was deleted.

    """
    refused = await store._retire_fed_reflections(  # noqa: SLF001 -- same package, one implementation for every hard delete
        fed_reflections, protected_priorities=protected_priorities
    )
    if refused is not None:
        msg = (
            f"gc: a trigger refused to retire REFLECTION {refused}, which summarises "
            "a thought this pass deletes. Nothing was deleted."
        )
        raise click.ClickException(msg)


def _echo_gc_archived_preview(eligible_count: int, protected_count: int) -> None:
    """Report ``--dry-run``'s would-delete and would-keep counts.

    Both numbers print unconditionally, ``0`` included: a preview that drops
    the would-keep line whenever nothing is protected cannot be told apart
    from one that never checked.
    """
    click.echo(
        f"Would delete {eligible_count} archived thoughts, "
        "plus their edges, embeddings, and actions."
    )
    click.echo(f"Would keep {protected_count} archived thoughts because they are protected.")


def _echo_gc_archived_nothing_eligible(protected_count: int, *, quiet: bool) -> None:
    """Report that nothing unprotected was left to collect."""
    if not quiet:
        click.echo("No archived thoughts to collect.")
    if protected_count:
        click.echo(f"Kept {protected_count} archived thoughts because they are protected.")


def _echo_gc_archived_collected(collected: int, protected_count: int, refused_count: int) -> None:
    """Report what a real (non-``--dry-run``) pass actually collected and kept.

    The refused line names the eligible thoughts a ``BEFORE DELETE`` trigger kept
    and prints only when there is one: ``--dry-run`` cannot know it.
    """
    click.echo(f"Collected {collected} archived thoughts.")
    if protected_count:
        click.echo(f"Kept {protected_count} archived thoughts because they are protected.")
    if refused_count:
        click.echo(f"Kept {refused_count} archived thoughts because a trigger refused the delete.")


_GC_ID_CHUNK = 400
"""Ids bound per statement by the archived pass's per-thought child deletes."""


async def _gc_eligible_ids(
    conn: aiosqlite.Connection, archived_filter: str, protect_params: list[object]
) -> list[str]:
    """Return the ids the archived pass will try to delete, in id order."""
    cursor = await conn.execute(
        f"SELECT thought_id FROM thought WHERE {archived_filter} ORDER BY thought_id",  # noqa: S608 - only ``?`` placeholders
        protect_params,
    )
    return [r["thought_id"] for r in await cursor.fetchall()]


async def _gc_surviving_ids(conn: aiosqlite.Connection, thought_ids: list[str]) -> set[str]:
    """Return which of ``thought_ids`` still exist as thought rows."""
    survivors: set[str] = set()
    for start in range(0, len(thought_ids), _GC_ID_CHUNK):
        chunk = thought_ids[start : start + _GC_ID_CHUNK]
        marks = ", ".join("?" for _ in chunk)
        cursor = await conn.execute(
            f"SELECT thought_id FROM thought WHERE thought_id IN ({marks})",  # noqa: S608 - only ``?`` placeholders
            chunk,
        )
        survivors.update(r["thought_id"] for r in await cursor.fetchall())
    return survivors


async def _gc_delete_children_of(conn: aiosqlite.Connection, thought_ids: list[str]) -> None:
    """Delete the edges, embeddings and actions owned by thoughts the pass deleted.

    An edge goes when either endpoint is one of ``thought_ids``; an edge between
    two surviving thoughts is not touched. The deletes are explicit, not left to
    ``ON DELETE CASCADE``, for a connection that does not enforce foreign keys.
    """
    for start in range(0, len(thought_ids), _GC_ID_CHUNK):
        chunk = thought_ids[start : start + _GC_ID_CHUNK]
        marks = ", ".join("?" for _ in chunk)
        await conn.execute(
            f"DELETE FROM edge WHERE from_thought_id IN ({marks}) "  # noqa: S608 - only ``?`` placeholders
            f"OR to_thought_id IN ({marks})",
            [*chunk, *chunk],
        )
        await conn.execute(
            f"DELETE FROM embedding WHERE owner_id IN ({marks})",  # noqa: S608 - only ``?`` placeholders
            chunk,
        )
        await conn.execute(
            f"DELETE FROM action WHERE source_thought_id IN ({marks})",  # noqa: S608 - only ``?`` placeholders
            chunk,
        )


async def _gc_archived(
    conn: aiosqlite.Connection,
    cfg: EngravaCLIConfig,
    *,
    dry_run: bool,
    quiet: bool,
    include_pinned: bool,
) -> None:
    """Physically delete ARCHIVED thoughts, their edges, embeddings, actions and vectors.

    A thought a ``BEFORE DELETE`` trigger refuses to delete (``RAISE(IGNORE)``) is
    kept whole: the thought rows are deleted first, and only the edges (either
    endpoint deleted), embeddings, actions and vectors of the thoughts that are
    actually gone are removed, so an edge between two surviving thoughts stays.
    The report counts the rows collected, kept as protected, and kept because a
    trigger refused; the journal records only the rows deleted.

    Pinned and protected-priority ARCHIVED rows are kept by default — the
    protected-priority set is the configured ``hygiene_policy.protected_priorities``
    when ``--config`` names an ``engrava.yaml``, else the library default
    (``P1``). Pass ``include_pinned=True`` to restore the unconditional delete.

    The counts read above — whether anything is archived at all, and the
    dry-run preview's would-delete / would-keep split — are a lock-free
    preview: they only decide which message to print or whether to return
    early, and change nothing. Once a real pass is going to delete, this
    connection's own ``isolation_level`` is the Python ``sqlite3`` default
    (``""``), under which the driver opens its own implicit transaction only
    before the first DML statement — a plain ``SELECT`` never starts one. Left
    alone, that means the eligible-row read, the before-images and the deletes
    below would not share one transaction, and a second connection could
    insert, archive, pin or re-prioritise a row in the gap between the read
    and the delete — producing a row deleted with no journal entry, or a
    ``DELETE_THOUGHT`` entry for a row that survived.

    So this takes the write lock with an explicit ``BEGIN IMMEDIATE`` first,
    before any of: the eligible-id read, the before-images, the child and
    parent deletes, the journal append and the vector purge. With the lock
    already held, the driver's own implicit-transaction check sees
    ``in_transaction`` already ``True`` and never issues a second, nested
    ``BEGIN`` of its own for the ``DELETE``s that follow. ``_prepare_vector_index_purge``
    only loads the ``sqlite-vec`` extension and reads a count — no statement of
    its own that could start or interact with a transaction. Every statement
    from the lock onward — the eligible-row read, the snapshots, the child
    deletes, the parent delete, the journal append (when the loaded config
    enables the journal) and the vector purge — therefore runs in the one
    transaction this function's own ``commit`` closes, so a failed purge takes
    the deletes with it rather than stranding the vectors of rows that are
    already gone. A failure or cancellation anywhere in that block is rolled
    back before it propagates (see :func:`_rollback_quietly`): no path leaves
    the connection inside a transaction.

    **The unprotected ACTIVE REFLECTIONs the collected thoughts fed are retired in
    the same transaction.** Before any delete, the REFLECTIONs with a
    ``CONSOLIDATED_FROM`` edge to a thought the pass will delete are collected,
    because the child deletes remove those edges. After the thought rows are
    deleted, each of them fed by a row that is actually gone is archived and, when
    the config enables the journal, journaled with an ``UPDATE_THOUGHT`` entry:
    the store's own implementation, shared with every other hard delete. A
    REFLECTION that is pinned or at a priority in the protected set (the
    configured ``hygiene_policy.protected_priorities``, else ``P1``, whether or not
    ``include_pinned`` lifts that protection from the archived rows) stays
    ``ACTIVE``, and so does one fed only by a row a trigger kept. A retirement a
    trigger refuses makes the command exit ``1`` naming the REFLECTION, with this
    pass's whole transaction rolled back (a ``--expired`` TTL pass that ran first
    has already committed). A REFLECTION retired here is not collected in
    the same pass; the next ``gc`` collects it, like any archived row.
    """
    cursor = await conn.execute("SELECT COUNT(*) FROM thought WHERE lifecycle_status = 'ARCHIVED'")
    row = await cursor.fetchone()
    archived_count = row[0] if row else 0

    if archived_count == 0:
        if dry_run:
            _echo_gc_archived_preview(0, 0)
        elif not quiet:
            click.echo("No archived thoughts to collect.")
        return

    (
        archived_filter,
        protect_params,
        journal_enabled,
        protected_priorities,
    ) = await _resolve_gc_protection(cfg, include_pinned=include_pinned)

    eligible_cursor = await conn.execute(
        f"SELECT COUNT(*) FROM thought WHERE {archived_filter}",  # noqa: S608 - only ``?`` placeholders
        protect_params,
    )
    eligible_row = await eligible_cursor.fetchone()
    eligible_count = eligible_row[0] if eligible_row else 0
    protected_count = archived_count - eligible_count

    if dry_run:
        _echo_gc_archived_preview(eligible_count, protected_count)
        return

    if eligible_count == 0:
        _echo_gc_archived_nothing_eligible(protected_count, quiet=quiet)
        return

    try:
        # Inside the ``try``: a cancellation that lands while this await is
        # pending can still let the queued ``BEGIN IMMEDIATE`` run on the
        # worker thread, and the rollback below then closes it. A
        # ``BEGIN`` that fails outright leaves no transaction, and the
        # rollback is a no-op.
        await conn.execute("BEGIN IMMEDIATE")
        # A damaged eligible thought refuses the whole pass before anything is deleted,
        # with or without journaling, so the rows removed and the journal entries
        # written stay aligned.
        await _gc_refuse_damaged(conn, archived_filter, protect_params)
        purge_vectors = await _prepare_vector_index_purge(conn)

        before_snapshots: dict[str, dict[str, object]] = {}
        if journal_enabled:
            before_snapshots = await _gc_archived_before_snapshots(
                conn, archived_filter, protect_params
            )

        # The ACTIVE REFLECTIONs the rows about to be deleted feed, collected now
        # because the deletes below remove the edges that name them.
        store = SqliteEngravaCore(db=conn, journal_enabled=journal_enabled)
        fed_reflections = await store._collect_fed_reflections(  # noqa: SLF001 -- same package, one implementation shared with the store's own deletes
            f"SELECT thought_id FROM thought WHERE {archived_filter}",  # noqa: S608 - only ``?`` placeholders
            protect_params,
        )

        # Recomputed under the lock the report below must match what this
        # pass actually did, not the preview above — a concurrent writer
        # could still have changed the picture in the window before the
        # lock was taken.
        archived_total_cursor = await conn.execute(
            "SELECT COUNT(*) FROM thought WHERE lifecycle_status = 'ARCHIVED'"
        )
        archived_total_row = await archived_total_cursor.fetchone()
        archived_total = archived_total_row[0] if archived_total_row else 0

        # The eligible set, read under the lock and fixed for the rest of the pass.
        eligible_ids = await _gc_eligible_ids(conn, archived_filter, protect_params)

        # The thoughts first, so a ``BEFORE DELETE`` trigger runs before anything
        # else is removed and a thought it keeps stays whole. Then only what the
        # deleted thoughts owned: a kept thought keeps its edges to a surviving
        # thought, its embeddings, actions and vectors.
        await conn.execute(
            f"DELETE FROM thought WHERE {archived_filter}",  # noqa: S608
            protect_params,
        )
        survivors = await _gc_surviving_ids(conn, eligible_ids)
        deleted_ids = [thought_id for thought_id in eligible_ids if thought_id not in survivors]
        await _gc_delete_children_of(conn, deleted_ids)
        collected = len(deleted_ids)
        refused_count = len(eligible_ids) - collected
        await _gc_retire_fed_reflections(store, fed_reflections, protected_priorities)
        if journal_enabled and before_snapshots:
            deleted_set = set(deleted_ids)
            await _journal_gc_deletes(
                conn,
                {tid: row for tid, row in before_snapshots.items() if tid in deleted_set},
            )
        if purge_vectors:
            await _reconcile_vector_index(conn)
        await conn.commit()
    except BaseException:
        await _rollback_quietly(conn)
        raise
    protected_count = archived_total - len(eligible_ids)
    _echo_gc_archived_collected(collected, protected_count, refused_count)


@cli.command()
@click.option("--dry-run", is_flag=True, help="Show what would be deleted without acting.")
@click.option(
    "--expired",
    is_flag=True,
    help="Also cleanup expired TTL thoughts (archive or delete per config).",
)
@click.option(
    "--include-pinned",
    is_flag=True,
    help=(
        "Also delete pinned and protected-priority archived thoughts "
        "(without this flag, they are kept)."
    ),
)
@click.pass_context
def gc(ctx: click.Context, *, dry_run: bool, expired: bool, include_pinned: bool) -> None:
    """Garbage-collect archived thoughts, their edges, embeddings, and actions.

    With --expired, expired TTL thoughts are cleaned up first (archived or
    deleted, per the configured ttl.strategy).

    Pinned and protected-priority archived thoughts are kept by default. The
    protected priority is P1 unless --config names an engrava.yaml with a
    different hygiene_policy.protected_priorities. Pass --include-pinned to
    delete them too.

    \f
    gc deletes, so it first applies ``_apply_destructive_schema_gate``; the
    work is done by ``_gc_archived``.
    """  # noqa: D301 -- the form feed is click's cut of the help page
    cfg: EngravaCLIConfig = ctx.obj["config"]

    async def _gc() -> None:
        if not cfg.db_path.exists():
            click.echo(f"Database not found: {cfg.db_path}")
            sys.exit(1)

        async with _opened_db(cfg) as conn:
            # gc is destructive and never migrates the schema itself (see
            # _gc_archived's own docstring below on the explicit child
            # deletes that limit the damage) -- so it refuses outright on
            # anything but a head schema rather than deleting rows through an
            # engine that does not understand the schema it is deleting from.
            # A database maintained only through gc never migrates, so it
            # must never be allowed to run destructive deletes there either.
            await _apply_destructive_schema_gate(conn, command="gc")
            if expired:
                skip_archived_gc = await _gc_expired(conn, cfg, dry_run=dry_run)
                if skip_archived_gc:
                    return
            await _gc_archived(
                conn, cfg, dry_run=dry_run, quiet=expired, include_pinned=include_pinned
            )

    _run_command(_gc(), command="gc", db_path=cfg.db_path)


# ------------------------------------------------------------------
# migrate
# ------------------------------------------------------------------


@cli.command()
@click.pass_context
def migrate(ctx: click.Context) -> None:
    """Run pending schema migrations (ensure core tables exist).

    Prints "Schema upgraded: <path> (<from> -> <to>)" when this invocation applied
    a migration and "Schema up to date: <path>" otherwise, a fresh database included.
    """
    cfg: EngravaCLIConfig = ctx.obj["config"]

    async def _migrate() -> None:
        from engrava.domain.exceptions import SchemaVersionError  # noqa: PLC0415
        from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore  # noqa: PLC0415

        # _opened_db closes the connection on any exit from this block —
        # a corrupt existing target, a store-construction failure, or a
        # failure inside ensure_schema() alike — because opening the
        # connection and entering the protected block are the same step.
        # migrate's target may not exist yet — aiosqlite.connect() creates
        # the file, which bootstraps a fresh database.
        # One contention budget covers the connection's WAL switch and the
        # whole of ensure_schema(), as it does for a store opened through the
        # factory: a peer that holds the database past it fails the command
        # with a typed error instead of a raw "database is locked".
        budget = ContentionBudget()
        async with _opened_db(cfg, budget) as conn:
            store = SqliteEngravaCore(conn)
            # The store takes over the budget the connection setup began.
            store._open_budget = budget  # noqa: SLF001 -- same package, handed to the store it opens
            try:
                # migrate calls ensure_schema() unconditionally rather than
                # through the schema-version gate — that is its entire job.
                # ensure_schema() itself still refuses a populated sub-floor
                # database or one stamped above this build's head version
                # (SchemaVersionError) rather than mislabelling or silently
                # opening either; caught here so that refusal reads as a
                # clean message, not a traceback.
                await store.ensure_schema()
                await conn.commit()
            except SchemaVersionError as exc:
                click.echo(_exception_text(exc), err=True)
                sys.exit(1)
            # What this invocation's migrator committed, decided under the write lock:
            # a peer that upgraded the database first leaves this one with nothing to report.
            upgraded = store._migrator.upgraded_ranges  # noqa: SLF001
        if upgraded:
            steps = ", ".join(f"{start} -> {end}" for start, end in upgraded)
            click.echo(f"Schema upgraded: {cfg.db_path} ({steps})")
        else:
            click.echo(f"Schema up to date: {cfg.db_path}")

    _run_command(_migrate(), command="migrate", db_path=cfg.db_path)


# ------------------------------------------------------------------
# export (portable JSON with thought details)
# ------------------------------------------------------------------


async def _read_thoughts_and_edges_in_one_transaction(
    conn: Any,  # noqa: ANN401
    *,
    status_filter: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read the ``thought`` and ``edge`` tables from one consistent point in time.

    Opened explicitly, before either scan, so both observe one consistent
    database state -- the same before-or-after state relative to any
    concurrent writer -- rather than each ``await conn.execute(...)``
    running as its own independent implicit read. A writer committing a new
    thought and its edge between the two scans could otherwise leave the
    edge in the export while the thought it references never made it in.
    Mirrors :func:`_export_db_to_jsonl`'s own ``BEGIN``, but without that
    function's caller-supplied-transaction handling -- see the precondition
    below for why.

    ``status_filter`` narrows ``thought`` only. An exported edge can still
    reference a thought the filter excluded -- that is a property of the
    filter, not a defect of the transaction this function opens.

    **Precondition:** every caller of this function is ``export_cmd``'s
    own ``_opened_db`` connection, freshly opened for that command alone and
    used by nothing else, so it can never already be inside a transaction
    this call did not itself start -- the unconditional rollback on any
    failure below is always this call's own transaction, never a caller's.

    Args:
        conn: Open aiosqlite connection, exclusively owned by the caller for
            the duration of this call -- see the precondition above.
        status_filter: Optional ``lifecycle_status`` value to filter
            ``thought`` rows by; ``None`` reads every thought.

    Returns:
        The thought rows, then the edge rows, each as a list of
        column-name-to-value dicts, both read from the same transaction.

    """
    try:
        await conn.execute("BEGIN")
        if status_filter:
            thoughts = [
                record
                async for record in _checked_payload_rows(
                    conn,
                    CoreTable.THOUGHT,
                    where=" WHERE lifecycle_status = ?",
                    params=(status_filter,),
                )
            ]
        else:
            thoughts = [record async for record in _checked_payload_rows(conn, CoreTable.THOUGHT)]
        edges = [record async for record in _checked_payload_rows(conn, CoreTable.EDGE)]

        # Closed here, before the caller writes any output, so the read
        # lock is not held during the file write -- matches
        # `_export_db_to_jsonl`'s own ordering.
        await conn.commit()
    except BaseException:
        await _rollback_quietly(conn)
        raise
    return thoughts, edges


@cli.command(name="export")
@click.option("-o", "--output", "output_path", default=None, help="Output JSON file path.")
@click.option("--status", "status_filter", default=None, help="Filter by lifecycle_status.")
@click.pass_context
def export_cmd(ctx: click.Context, output_path: str | None, status_filter: str | None) -> None:
    """Export thoughts to a portable JSON format with edges and metadata."""
    cfg: EngravaCLIConfig = ctx.obj["config"]

    async def _export() -> None:
        if not cfg.db_path.exists():
            click.echo(f"Database not found: {cfg.db_path}")
            sys.exit(1)

        out = Path(output_path) if output_path else cfg.db_path.with_suffix(".export.json")
        _refuse_output_onto_live_database(out, cfg.db_path)
        real_out = _resolve_real_output_path(out)
        tmp_path, f = _open_same_directory_tempfile(real_out)

        try:
            try:
                async with _opened_db(cfg) as conn:
                    await _apply_read_schema_gate(conn, command="export")
                    thoughts, edges = await _read_thoughts_and_edges_in_one_transaction(
                        conn, status_filter=status_filter
                    )

                    export_data = {
                        "format": "engrava-export",
                        "version": "0.1.0",
                        "thoughts": thoughts,
                        "edges": edges,
                        "stats": {
                            "thought_count": len(thoughts),
                            "edge_count": len(edges),
                        },
                    }

                    f.write(json.dumps(export_data, indent=2, default=str, ensure_ascii=False))
                    f.flush()
                    os.fsync(f.fileno())
                    # `_opened_db`'s own exit closes the connection right
                    # here, once this `async with` block returns -- after the
                    # temporary file's content is fully written and durable,
                    # before publication. The read transaction
                    # `_read_thoughts_and_edges_in_one_transaction` opened is
                    # already committed by this point, so this close is only
                    # about releasing the connection itself: a failure here
                    # must still leave `out` untouched, which only holds
                    # while nothing has been published onto it yet.
            finally:
                f.close()
        except BaseException:
            _discard_atomic_temp(tmp_path)
            raise

        _publish_atomic_replacement(tmp_path, real_out)
        click.echo(f"Exported {len(thoughts)} thoughts, {len(edges)} edges to {out}")

    _run_command(_export(), command="export", db_path=cfg.db_path)


# ------------------------------------------------------------------
# One-shot memory verbs (remember / recall / link)
# ------------------------------------------------------------------
#
# Defined in their own module — engrava.cli.memory_commands — rather than
# inline here, and registered on `cli` purely by importing it: each command
# is declared there with `@cli.command()` against the very `cli` group
# object this module defines above, so the import's only observable effect
# is that import-time decoration running. Kept as a separate module so the
# three verbs and their shared store-resolution helper live apart from this
# file's own commands.
from engrava.cli import memory_commands as _memory_commands  # noqa: E402, F401

# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------


def main() -> None:
    """CLI entry point for ``engrava`` command.

    Extension CLI commands are discovered lazily by the root group after global
    options have been parsed, so ``--no-extensions`` can prevent all entry-point
    loading.
    """
    cli()


if __name__ == "__main__":
    # Running this file directly (``python -m engrava.cli.main``, or
    # ``python path/to/main.py``) executes it as ``__main__`` — a module
    # object distinct from ``engrava.cli.main`` even though they share this
    # file's code. ``engrava.cli.memory_commands`` (imported above via the
    # dotted path) decorates the ``cli`` Group belonging to *that* import,
    # registering remember / recall / link on it — not on this run's
    # ``__main__.cli``, which therefore never gains the three commands.
    # Re-entering through the dotted import's own ``main()`` runs the
    # canonical, fully-decorated module instead of this half-decorated one.
    from engrava.cli.main import main as _canonical_main

    _canonical_main()
