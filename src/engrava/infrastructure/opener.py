"""Open a store from a database path in one ``async with``.

:func:`open_store` is the supported way to open a read-write store from a
path: it needs no configuration file and no hand-opened connection. A
configuration, a provider and the timeouts are keywords. It is built on the same
store builder as ``SqliteEngravaCore.from_config`` and the service manager, so
the pragmas, the wiring, the migration and the failure cleanup are not a second
copy.

:func:`open_read_only` opens the same file read-only at the SQLite level: a
``mode=ro`` connection that never switches the journal mode, migrates, creates the
database file or writes database content, and yields a
:class:`~engrava.infrastructure.read_only_store.ReadOnlyEngrava`.

Both openers are context managers only, with no awaited form: the store is
closed when the block ends, and the exit rules are the store's own (a failure of
the body wins over an ordinary close failure; a cancellation is never
swallowed). A long-lived caller, such as a server, enters the opener on an
``contextlib.AsyncExitStack``.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

from engrava.config import EngravaConfig
from engrava.domain.exceptions import ReadOnlyOpenError
from engrava.infrastructure.read_only_store import ReadOnlyEngrava
from engrava.infrastructure.sqlite.engrava_core import (
    _CLOSE_TIMEOUT_SECONDS,
    _WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS,
    SqliteEngravaCore,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from engrava.domain.protocols.cycle_provider import CycleProvider
    from engrava.domain.protocols.embedding_provider import EmbeddingProviderProtocol

_IN_MEMORY = ":memory:"

#: Bytes 18 and 19 of the database header hold the file-format version numbers;
#: both are ``2`` for a database in WAL mode.
_WAL_HEADER_VERSION = 2
_HEADER_PREFIX = b"SQLite format 3\x00"


def _database_path(database: str | os.PathLike[str]) -> Path:
    """Return *database* as a ``Path``, exactly as given.

    The argument is always a filesystem path, never a URI: a string that begins
    with ``file:`` is a file name like any other. A relative path stays relative
    here and resolves against the current working directory when the file is
    opened. ``":memory:"`` maps to itself.

    Args:
        database: A ``str`` or ``os.PathLike`` naming the database file.

    Returns:
        The path.

    """
    return Path(os.fspath(database))


@contextlib.asynccontextmanager
async def open_store(
    database: str | os.PathLike[str],
    *,
    config: EngravaConfig | None = None,
    embedding_provider: EmbeddingProviderProtocol | None = None,
    cycle_provider: CycleProvider | None = None,
    write_lock_acquire_timeout_seconds: float = _WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS,
    close_timeout_seconds: float = _CLOSE_TIMEOUT_SECONDS,
) -> AsyncIterator[SqliteEngravaCore]:
    """Open a read-write store on a database path and close it when the block ends.

    ::

        async with engrava.open_store("memory.db") as store:
            await store.create_thought(...)

    Creates the file when it does not exist and brings an existing database to
    the head schema (running any extension migrations the configuration names),
    exactly as ``SqliteEngravaCore.from_config`` does. The parent directory must
    exist.

    Args:
        database: A ``str`` or ``os.PathLike`` naming the database file. Always
            a filesystem path, never a URI: a string that begins with ``file:``
            is a file name like any other. A relative path resolves against the
            current working directory when the file is opened. ``":memory:"``
            opens a private in-memory database.
        config: An :class:`~engrava.config.EngravaConfig` whose settings are
            wired. It needs no ``database_path``, and one it carries is ignored;
            *database* is the file opened. ``None`` means every setting at its
            default, which is the store a configuration file holding only
            ``database.path`` gives: the default search weights, WAL, no
            provider.
        embedding_provider: A pre-built embedding provider used instead of one
            resolved from ``config.embeddings``. A provider passed in stays the
            caller's: the store never closes it, so the caller closes it
            (``await provider.aclose()`` on the remote providers). A provider
            resolved from ``config.embeddings`` belongs to the store, which closes
            it when the block ends and when the open fails.
        cycle_provider: Optional runtime-only cognitive-cycle source,
            forwarded to the store.
        write_lock_acquire_timeout_seconds: Forwarded to the store.
        close_timeout_seconds: Forwarded to the store.

    Yields:
        The open store. Its connection is closed when the block ends.

    Raises:
        sqlite3.OperationalError: If the file cannot be opened, for example
            because its directory does not exist.
        ConfigError: If a dotted ``hooks_class`` or manifest path in *config*
            cannot be resolved, an embedding provider cannot be built, or the
            backend is ``sqlite-vec`` and its configured dimension differs from
            the provider's declared ``dimension`` (checked before the file is
            written to).
        SchemaVersionError: If the database cannot be brought to the head
            schema, for example one written by a newer engrava.
        JournalIntegrityError: If ``config.journal.verify_on_open`` is enabled
            and the persisted hash chain fails verification.

    """
    path = _database_path(database)
    effective = config if config is not None else EngravaConfig()
    store = await SqliteEngravaCore._build_configured_store(  # noqa: SLF001
        effective,
        path,
        migrate=True,
        embeddings=effective.embeddings,
        embedding_provider=embedding_provider,
        cycle_provider=cycle_provider,
        write_lock_acquire_timeout_seconds=write_lock_acquire_timeout_seconds,
        close_timeout_seconds=close_timeout_seconds,
    )
    async with store:
        yield store


def _is_wal_database(path: Path) -> bool:
    """Return whether *path* is a SQLite database file in WAL mode.

    Reads the first 20 bytes of the file, which is itself a read-only action.
    An unreadable or short file is not reported as WAL.
    """
    try:
        with path.open("rb") as handle:
            header = handle.read(20)
    except OSError:
        return False
    return (
        len(header) == 20  # noqa: PLR2004 -- the header prefix plus the two version bytes
        and header.startswith(_HEADER_PREFIX)
        and header[18] == _WAL_HEADER_VERSION
        and header[19] == _WAL_HEADER_VERSION
    )


def _read_only_refusal(path: Path, error: sqlite3.OperationalError) -> ReadOnlyOpenError | None:
    """Explain a failed read-only open, or return ``None`` when it is not one we refuse.

    Two causes are refused on purpose, with their cause in the message:

    * the file (or a directory above it) does not exist, since a read-only open
      never creates one;
    * the database is in WAL mode, its directory is not writable and no writing
      connection holds it open, so SQLite cannot create the ``-shm`` file a WAL
      reader needs. ``immutable=1`` would read it, but takes no locks and reads
      inconsistently once a writer appears, so it is never used as a fallback.

    Args:
        path: The database path as given.
        error: The ``sqlite3`` error the open raised.

    Returns:
        The refusal to raise in place of *error*, or ``None`` when *error*
        should propagate unchanged.

    """
    if not path.exists():
        return ReadOnlyOpenError(
            f"Cannot open {path} read-only: the file does not exist, and a read-only "
            f"open never creates one ({error})."
        )
    directory = path.resolve().parent
    if (
        "readonly" in str(error).lower()
        and _is_wal_database(path)
        and not os.access(directory, os.W_OK | os.X_OK)
    ):
        shm = f"{path.name}-shm"
        return ReadOnlyOpenError(
            f"Cannot open {path} read-only: the database is in WAL mode, its directory "
            f"is not writable by this process, and no other connection holds it open, "
            f"so SQLite cannot create the shared-memory file ({shm}) a reader needs. "
            "Make the directory writable, open the database while the writing "
            "application holds it open, or switch the database to the rollback "
            "journal (PRAGMA journal_mode=DELETE) from a writable location "
            f"({error})."
        )
    return None


@contextlib.asynccontextmanager
async def open_read_only(
    database: str | os.PathLike[str],
    *,
    config: EngravaConfig | None = None,
    embedding_provider: EmbeddingProviderProtocol | None = None,
    cycle_provider: CycleProvider | None = None,
    close_timeout_seconds: float = _CLOSE_TIMEOUT_SECONDS,
) -> AsyncIterator[ReadOnlyEngrava]:
    """Open an existing database read-only and close it when the block ends.

    ::

        async with engrava.open_read_only("memory.db") as store:
            result = await store.search_hybrid("harbour")

    The connection is a SQLite ``mode=ro`` connection, so SQLite itself refuses
    a write. The open never switches the journal mode, never calls
    ``ensure_schema()`` or an extension migration, never creates the database
    file, and never writes the database's content. SQLite's own sidecar files
    (``-shm`` and ``-wal``) may be created beside a WAL database in a writable
    directory: that is SQLite's locking, not a content write. Reads stage no
    access-count write, and every write method on the yielded view raises
    :class:`~engrava.domain.exceptions.ReadOnlyViolationError`.

    With ``vector_backend`` set to ``sqlite-vec``, the store binds the database's
    sqlite-vec index when the database carries the counters that tell whether the
    index is current, the index table exists at the configured width and the
    extension loads. Each search then checks the counters in the statement that
    reads the index and answers from the ``embedding`` table with NumPy when the
    index is behind, so results are right whatever state the index is in. The
    open never creates, fills or repairs an index. When the index cannot be
    bound, the backend is NumPy and one log line says why. On a large store NumPy
    costs memory and latency.

    Args:
        database: A ``str`` or ``os.PathLike`` naming an existing database file.
            Always a filesystem path, never a URI: a string that begins with
            ``file:`` is a file name like any other. A relative path resolves
            against the current working directory when the file is opened.
            ``":memory:"`` is refused.
        config: An :class:`~engrava.config.EngravaConfig` whose settings are
            wired (a caller passes ``config=load_config(path)`` for a
            configuration file). It needs no ``database_path``, and one it
            carries is ignored. ``None`` means every setting at its default.
        embedding_provider: A pre-built embedding provider used to embed a query
            text, instead of one resolved from ``config.embeddings``. A provider
            passed in stays the caller's: the store never closes it. A provider
            resolved from ``config.embeddings`` belongs to the store, which
            closes it when the block ends and when the open fails.
        cycle_provider: Optional runtime-only cognitive-cycle source, forwarded
            to the store.
        close_timeout_seconds: Forwarded to the store.

    Yields:
        A read-only view over the open store. The connection is closed when the
        block ends.

    Raises:
        ValueError: If *database* is ``":memory:"``; an empty private database
            cannot be read-only and useful.
        ReadOnlyOpenError: If the file does not exist, or the database is in WAL
            mode in a directory this process cannot write with no writer
            holding it open. The original ``sqlite3`` error is chained.
        SchemaVersionError: With reason ``"newer_than_head"`` if the database
            was written by a newer engrava, or ``"behind_head_read_only"`` if its
            schema is behind this build's head. Open it once read-write first.
        JournalIntegrityError: If ``config.journal.verify_on_open`` is enabled
            and the persisted hash chain fails verification.
        sqlite3.OperationalError: For any other failure to open the file.

    """
    path = _database_path(database)
    if str(path) == _IN_MEMORY:
        msg = "open_read_only cannot open ':memory:': an empty private database cannot be read-only"
        raise ValueError(msg)
    effective = config if config is not None else EngravaConfig()
    try:
        store = await SqliteEngravaCore._build_configured_store(  # noqa: SLF001
            effective,
            path,
            read_only=True,
            embeddings=effective.embeddings,
            embedding_provider=embedding_provider,
            cycle_provider=cycle_provider,
            write_lock_acquire_timeout_seconds=_WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS,
            close_timeout_seconds=close_timeout_seconds,
        )
    except sqlite3.OperationalError as error:
        refusal = _read_only_refusal(path, error)
        if refusal is None:
            raise
        raise refusal from error
    async with store:
        yield ReadOnlyEngrava(store)
