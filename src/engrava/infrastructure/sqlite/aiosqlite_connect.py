"""A connect helper that waits for aiosqlite's worker thread after a failure.

In aiosqlite 0.22, awaiting ``aiosqlite.connect()`` starts its background worker thread
before knowing whether the underlying ``sqlite3`` connect call will succeed.
On failure the worker is told to stop, with a future on the running loop, but
nothing waits for it, so a caller whose event loop closes right after can leave
that thread posting to a loop that is no longer there.
"""

from __future__ import annotations

import asyncio
import os
import re
import threading
from pathlib import Path, PurePath
from typing import Any, Final
from urllib.parse import quote

import aiosqlite

#: Seconds of event-loop time after which :func:`connect` starts no new poll of
#: aiosqlite's worker thread after a failed connect.
WORKER_STOP_TIMEOUT_SECONDS: Final = 2.0

_POLL_INTERVAL_SECONDS: Final = 0.05

_IN_MEMORY: Final = ":memory:"

#: A Windows drive prefix in a path's forward-slash spelling, such as ``C:/``.
_DRIVE_PREFIX: Final = re.compile(r"[A-Za-z]:/")


async def connect(
    database: str,
    **kwargs: Any,  # noqa: ANN401 -- forwarded verbatim to aiosqlite.connect
) -> aiosqlite.Connection:
    """Open an aiosqlite connection, as ``await aiosqlite.connect(...)`` does.

    On a failed connect under aiosqlite 0.22, polls its worker thread until it
    stops or :data:`WORKER_STOP_TIMEOUT_SECONDS` of loop time have passed, then
    re-raises the original exception. A cancellation or ``KeyboardInterrupt``
    raised while it sleeps between polls is held and re-raised instead, once
    the polling ends; an interruption raised outside those sleeps ends the
    polling early.
    """
    conn = aiosqlite.connect(database, **kwargs)
    try:
        return await conn
    except BaseException:
        await _wait_for_worker_stop(_stopping_worker_thread(conn))
        raise


def read_write_target(path: str | os.PathLike[str]) -> str:
    """Return the name that opens *path* read-write as a plain file, on every SQLite build.

    A SQLite built with ``SQLITE_USE_URI=1`` reads a file name that starts with
    ``file:`` as a URI even when ``connect()`` is called without ``uri=True``, so
    a relative ``file:data.db`` would open ``data.db`` instead. An absolute path
    starts with ``/`` (or a drive letter), which is never URI syntax, so a
    relative path is made absolute against the current working directory at the
    time of the call. ``":memory:"`` is returned as it is: it is SQLite's own
    name for a private in-memory database, not a file.

    Args:
        path: The database file, as a ``str`` or ``os.PathLike``. Need not exist.

    Returns:
        The name to pass to ``connect()``, without ``uri=True``.

    """
    text = os.fspath(path)
    if text == _IN_MEMORY:
        return text
    return str(Path(text).absolute())


def read_only_uri(path: Path) -> str:
    """Return the SQLite URI that opens *path* read-only, for ``connect(..., uri=True)``.

    The path is made absolute (a relative one resolves against the current
    working directory at the time of the call) and percent-encoded, so a space,
    ``%``, ``?``, ``#`` or a non-ASCII character in a file name is part of the
    name and never URI syntax. The URI carries ``mode=ro`` and nothing else:
    ``immutable`` is never set, because it takes no locks and reads a database
    inconsistently once a writer appears.

    Args:
        path: The database file. Need not exist; opening it read-only then fails.

    Returns:
        A ``file:`` URI ending in ``?mode=ro``, as :func:`absolute_read_only_uri`
        spells it for the resolved path.

    """
    return absolute_read_only_uri(path.resolve())


def read_write_existing_uri(path: Path) -> str:
    """Return the SQLite URI that opens the existing *path* read-write, for ``uri=True``.

    The path is made absolute and percent-encoded exactly as :func:`read_only_uri`
    does, so a space, ``%``, ``?``, ``#`` or a non-ASCII character in a file name
    is part of the name and never URI syntax. The URI carries ``mode=rw`` and
    nothing else: unlike a plain read-write open, ``mode=rw`` never creates the
    file, so a database that is gone by the time it is opened is an error and
    not a new empty database.

    Args:
        path: The database file.

    Returns:
        A ``file:`` URI ending in ``?mode=rw``.

    """
    return _absolute_uri(path.resolve(), "rw")


def absolute_read_only_uri(path: PurePath) -> str:
    r"""Return the SQLite URI that opens the absolute *path* read-only.

    A pure function of the path's text, so it serves any flavour of path. The
    URI always has an empty authority (``file://`` followed by the path), which
    SQLite accepts for a local file:

    * a POSIX path ``/data/a.db`` gives ``file:///data/a.db?mode=ro``;
    * a drive path ``C:\data\a.db`` gives ``file:///C:/data/a.db?mode=ro``;
    * a Windows network path ``\\server\share\a.db`` gives
      ``file:////server/share/a.db?mode=ro``. Written as ``file://server/...``
      its first component would be read as the authority, which SQLite rejects.

    Every other character is percent-encoded, so a space, ``%``, ``?``, ``#`` or
    a non-ASCII character in a name is part of the name and never URI syntax.
    The URI carries ``mode=ro`` and nothing else.

    Args:
        path: An absolute path. A relative one is read as if rooted at ``/``.

    Returns:
        A ``file:`` URI ending in ``?mode=ro``.

    """
    return _absolute_uri(path, "ro")


def _absolute_uri(path: PurePath, mode: str) -> str:
    """Spell the absolute *path* as a ``file:`` URI that opens it with ``mode=<mode>``."""
    posix = path.as_posix()
    if _DRIVE_PREFIX.match(posix):
        return f"file:///{posix[:2]}{quote(posix[2:])}?mode={mode}"
    if not posix.startswith("/"):
        posix = f"/{posix}"
    return f"file://{quote(posix)}?mode={mode}"


def _stopping_worker_thread(conn: object) -> threading.Thread | None:
    """Return the worker thread a failed aiosqlite 0.22 connect told to stop.

    Returns ``None`` for older aiosqlite, where the connection is itself the
    thread and stopping it posts nothing back to the loop.
    """
    if isinstance(conn, threading.Thread):
        return None
    # aiosqlite 0.22 keeps the worker on the private `_thread` attribute, the
    # only handle on the thread its failed connect has just told to stop.
    found = getattr(conn, "_thread", None)
    return found if isinstance(found, threading.Thread) else None


async def _wait_for_worker_stop(thread: threading.Thread | None) -> None:
    """Poll *thread* until it stops or the timeout has passed.

    A cancellation or ``KeyboardInterrupt`` raised while it sleeps between polls
    does not end the polling early; the last one is re-raised after it. An
    interruption raised outside those sleeps ends the polling early.
    """
    if thread is None:
        return
    loop = asyncio.get_running_loop()
    deadline = loop.time() + WORKER_STOP_TIMEOUT_SECONDS
    interrupted: asyncio.CancelledError | KeyboardInterrupt | None = None
    while thread.is_alive() and loop.time() < deadline:
        try:
            await asyncio.sleep(_POLL_INTERVAL_SECONDS)
        except (asyncio.CancelledError, KeyboardInterrupt) as exc:
            interrupted = exc
    if interrupted is not None:
        raise interrupted
