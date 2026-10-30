"""Tests for the connect helper that waits out a failed-connect worker thread.

aiosqlite 0.22's worker thread can still be mid-shutdown when a failed
connect's exception reaches the caller; if the caller's event loop closes
before the thread notices, the thread raises unhandled. The tests below
delay the worker so that this timing is very likely, and check the helper's
wait.
"""

from __future__ import annotations

import asyncio
import sqlite3
import sys
import threading
import time
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

import aiosqlite
import aiosqlite.core as aiosqlite_core
import pytest

from engrava.infrastructure.sqlite import aiosqlite_connect
from engrava.infrastructure.sqlite.aiosqlite_connect import (
    absolute_read_only_uri,
    connect,
    read_only_uri,
    read_write_target,
)

if TYPE_CHECKING:
    from typing import NoReturn

#: How long the worker's stop-item ``get()`` call is delayed. A caller that
#: does not wait for the thread normally lets ``asyncio.run()`` close its loop
#: well within this time; the helper's wait is longer.
_RACE_DELAY_SECONDS = 0.3


def _aiosqlite_matches_the_known_race() -> bool:
    """Whether this aiosqlite build has the internals the race depends on."""
    return hasattr(aiosqlite_core, "SimpleQueue") and hasattr(aiosqlite.Connection, "stop")


def _delayed_second_get_queue_class() -> type:
    """Build a queue class whose second ``get()`` call sleeps before returning.

    aiosqlite's worker thread calls ``get()`` once for the connector, and
    again for the stop item a failed connect enqueues. Delaying the second
    call makes the worker pick up that stop item late. Built on demand, after
    the skip check, because it subclasses an aiosqlite internal.
    """

    class _DelayedSecondGetQueue(aiosqlite_core.SimpleQueue):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self._get_calls = 0

        def get(
            self,
            *args: Any,  # noqa: ANN401 -- matches queue.SimpleQueue.get's own signature
            **kwargs: Any,  # noqa: ANN401 -- matches queue.SimpleQueue.get's own signature
        ) -> Any:  # noqa: ANN401 -- matches queue.SimpleQueue.get's own signature
            self._get_calls += 1
            if self._get_calls == 2:
                time.sleep(_RACE_DELAY_SECONDS)
            return super().get(*args, **kwargs)

    return _DelayedSecondGetQueue


def _run_forced_connect_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cancel_during_wait: bool = False,
) -> tuple[list[threading.ExceptHookArgs], list[BaseException], threading.Thread]:
    """Connect to a directory with the worker delayed, and report what happened.

    With *cancel_during_wait*, the connect task is cancelled once the helper
    has entered its wait for the delayed worker.
    Returns the thread exceptions captured during the run, the exception(s)
    the connect call raised, and the worker thread after a bounded join.
    """
    monkeypatch.setattr(aiosqlite_core, "SimpleQueue", _delayed_second_get_queue_class())

    created_connections: list[aiosqlite.Connection] = []
    original_connect = aiosqlite.connect

    def _spy_connect(
        *args: Any,  # noqa: ANN401 -- matches aiosqlite.connect's own signature
        **kwargs: Any,  # noqa: ANN401 -- matches aiosqlite.connect's own signature
    ) -> aiosqlite.Connection:
        conn = original_connect(*args, **kwargs)
        created_connections.append(conn)
        return conn

    monkeypatch.setattr(aiosqlite, "connect", _spy_connect)

    captured_thread_exceptions: list[threading.ExceptHookArgs] = []
    raised: list[BaseException] = []
    original_hook = threading.excepthook
    threading.excepthook = captured_thread_exceptions.append

    original_wait = aiosqlite_connect._wait_for_worker_stop
    wait_entered = asyncio.Event()

    async def _spy_wait(thread: threading.Thread | None) -> None:
        wait_entered.set()
        await original_wait(thread)

    monkeypatch.setattr(aiosqlite_connect, "_wait_for_worker_stop", _spy_wait)

    async def _main() -> None:
        task = asyncio.ensure_future(connect(str(tmp_path)))
        if cancel_during_wait:
            # Bounded, so a helper that never enters its wait fails the test
            # instead of hanging it.
            await asyncio.wait_for(wait_entered.wait(), timeout=_RACE_DELAY_SECONDS + 2.0)
            task.cancel()
        try:
            await task
        except BaseException as exc:  # noqa: BLE001 -- captured for the assertions below
            raised.append(exc)

    try:
        asyncio.run(_main())
        assert created_connections, "aiosqlite.connect was never called"
        worker = created_connections[-1]._thread
        # Join while our hook is still installed, so a worker exception raised
        # during this wait is captured as well.
        worker.join(timeout=_RACE_DELAY_SECONDS + 2.0)
    finally:
        threading.excepthook = original_hook

    return captured_thread_exceptions, raised, worker


def test_failed_connect_waits_for_the_worker_before_reraising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the worker delayed, a failed connect leaves no unhandled thread exception.

    Connecting to a directory fails inside the worker thread. The helper keeps
    the loop running until the delayed worker has stopped.
    """
    if not _aiosqlite_matches_the_known_race():
        pytest.skip("aiosqlite internals do not match the known 0.22 connect-failure race")

    thread_exceptions, raised, worker = _run_forced_connect_race(tmp_path, monkeypatch)

    assert not worker.is_alive(), "worker thread did not stop within the join timeout"
    assert not thread_exceptions, f"worker thread raised unhandled: {thread_exceptions}"
    assert len(raised) == 1
    assert isinstance(raised[0], sqlite3.OperationalError)


def test_a_cancellation_during_the_wait_still_lets_the_worker_stop_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancellation that lands inside the helper's wait does not cut it short.

    The caller still receives the cancellation, but only after the delayed
    worker has stopped, so the worker never posts to a closed loop.
    """
    if not _aiosqlite_matches_the_known_race():
        pytest.skip("aiosqlite internals do not match the known 0.22 connect-failure race")

    thread_exceptions, raised, worker = _run_forced_connect_race(
        tmp_path, monkeypatch, cancel_during_wait=True
    )

    assert not worker.is_alive(), "worker thread did not stop within the join timeout"
    assert not thread_exceptions, f"worker thread raised unhandled: {thread_exceptions}"
    assert len(raised) == 1
    assert isinstance(raised[0], asyncio.CancelledError)


def test_an_older_aiosqlite_connection_is_not_waited_for() -> None:
    """A connection that is itself the worker thread (aiosqlite < 0.22) has nothing to wait for."""
    assert aiosqlite_connect._stopping_worker_thread(threading.Thread(target=lambda: None)) is None


async def test_connect_returns_a_working_connection_on_success(tmp_path: Path) -> None:
    """The helper's connection behaves like a normal, usable aiosqlite connection."""
    db_path = tmp_path / "ok.db"
    conn = await connect(str(db_path))
    try:
        cursor = await conn.execute("SELECT 1")
        row = await cursor.fetchone()
        assert row == (1,)
    finally:
        await conn.close()


async def test_connect_reraises_the_identical_exception_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed connect re-raises the exact object the underlying await raised.

    Not merely an equal or same-typed exception: the same object, as a bare
    ``raise`` (and nothing else) produces. A connection stand-in with no
    ``_thread`` at all also checks the no-thread-found path takes it straight
    to that re-raise.
    """
    sentinel = RuntimeError("boom")

    class _FailingAwaitable:
        def __await__(self) -> NoReturn:
            raise sentinel

    monkeypatch.setattr(aiosqlite, "connect", lambda *_a, **_kw: _FailingAwaitable())

    with pytest.raises(RuntimeError) as exc_info:
        await connect("ignored")

    assert exc_info.value is sentinel


class TestReadWriteTarget:
    """The name handed to a read-write connect is absolute, so it is never read as a URI."""

    def test_a_relative_name_becomes_absolute_against_the_working_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)

        assert read_write_target("file:data.db") == str(tmp_path / "file:data.db")
        assert read_write_target(Path("sub") / "data.db") == str(tmp_path / "sub" / "data.db")

    def test_the_working_directory_is_read_at_the_time_of_the_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        monkeypatch.chdir(tmp_path / "a")
        first = read_write_target("x.db")
        monkeypatch.chdir(tmp_path / "b")

        assert first == str(tmp_path / "a" / "x.db")
        assert read_write_target("x.db") == str(tmp_path / "b" / "x.db")

    def test_an_absolute_name_is_returned_unchanged(self, tmp_path: Path) -> None:
        target = tmp_path / "file:data.db"

        assert read_write_target(target) == str(target)
        assert read_write_target(str(target)) == str(target)

    @pytest.mark.parametrize("memory", [":memory:", Path(":memory:")])
    def test_the_in_memory_name_is_returned_as_it_is(self, memory: str | Path) -> None:
        assert read_write_target(memory) == ":memory:"


#: Absolute paths of every flavour and the URI each one must give.
_READ_ONLY_URIS: list[tuple[PurePath, str]] = [
    (PurePosixPath("/data/a.db"), "file:///data/a.db?mode=ro"),
    (PurePosixPath("/data/a b.db"), "file:///data/a%20b.db?mode=ro"),
    (PurePosixPath("/data/what?.db"), "file:///data/what%3F.db?mode=ro"),
    (PurePosixPath("/data/tag#1.db"), "file:///data/tag%231.db?mode=ro"),
    (PurePosixPath("/data/50%.db"), "file:///data/50%25.db?mode=ro"),
    (PurePosixPath("/data/100%25.db"), "file:///data/100%2525.db?mode=ro"),
    (PurePosixPath("/data/file:literal.db"), "file:///data/file%3Aliteral.db?mode=ro"),
    (PureWindowsPath("C:/data/a.db"), "file:///C:/data/a.db?mode=ro"),
    (PureWindowsPath("d:\\data\\a b#1.db"), "file:///d:/data/a%20b%231.db?mode=ro"),
    (PureWindowsPath("C:\\50%.db"), "file:///C:/50%25.db?mode=ro"),
    (PureWindowsPath("\\\\server\\share\\literal.db"), "file:////server/share/literal.db?mode=ro"),
    (
        PureWindowsPath("\\\\server\\share\\a b#1\\50%.db"),
        "file:////server/share/a%20b%231/50%25.db?mode=ro",
    ),
]


class TestAbsoluteReadOnlyUri:
    """The read-only URI always has an empty authority, whatever flavour the path is."""

    @pytest.mark.parametrize(("path", "expected"), _READ_ONLY_URIS)
    def test_the_uri_for_each_flavour_of_path(self, path: PurePath, expected: str) -> None:
        assert absolute_read_only_uri(path) == expected

    @pytest.mark.parametrize("path", [path for path, _ in _READ_ONLY_URIS])
    def test_the_authority_is_empty_and_the_path_round_trips(self, path: PurePath) -> None:
        parts = urlsplit(absolute_read_only_uri(path))

        assert parts.scheme == "file"
        assert parts.netloc == ""
        assert parts.query == "mode=ro"
        assert parts.fragment == ""
        posix = path.as_posix()
        assert unquote(parts.path) == (posix if posix.startswith("/") else f"/{posix}")

    def test_a_network_path_is_not_spelled_with_its_server_as_the_authority(self) -> None:
        uri = absolute_read_only_uri(PureWindowsPath("\\\\server\\share\\literal.db"))

        assert not uri.startswith("file://server")
        assert uri == "file:////server/share/literal.db?mode=ro"

    def test_a_relative_path_is_read_as_if_rooted_at_the_slash(self) -> None:
        assert absolute_read_only_uri(PurePosixPath("data/a.db")) == "file:///data/a.db?mode=ro"

    def test_read_only_uri_resolves_a_relative_path_against_the_working_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)

        assert read_only_uri(Path("what?#50%.db")) == absolute_read_only_uri(
            (tmp_path / "what?#50%.db").resolve()
        )

    def test_a_posix_uri_opens_the_database_read_only(self, tmp_path: Path) -> None:
        database = tmp_path / "what?#50%.db"
        writer = sqlite3.connect(database)
        try:
            writer.execute("CREATE TABLE t (x INTEGER)")
            writer.execute("INSERT INTO t VALUES (1)")
            writer.commit()
        finally:
            writer.close()

        reader = sqlite3.connect(read_only_uri(database), uri=True)
        try:
            assert reader.execute("SELECT x FROM t").fetchall() == [(1,)]
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                reader.execute("INSERT INTO t VALUES (2)")
        finally:
            reader.close()

    @pytest.mark.skipif(
        sys.platform == "win32", reason="a leading double slash is a network path there"
    )
    def test_sqlite_accepts_the_empty_authority_spelling_of_a_double_slash_path(
        self, tmp_path: Path
    ) -> None:
        """The URI for a network path parses: SQLite finds an empty authority and a local path."""
        database = tmp_path / "double.db"
        writer = sqlite3.connect(database)
        try:
            writer.execute("CREATE TABLE t (x INTEGER)")
            writer.commit()
        finally:
            writer.close()
        uri = absolute_read_only_uri(PurePosixPath(f"/{database.as_posix()}"))
        assert uri.startswith("file:////")

        reader = sqlite3.connect(uri, uri=True)
        try:
            assert reader.execute("SELECT COUNT(*) FROM t").fetchone() == (0,)
        finally:
            reader.close()

    def test_sqlite_refuses_the_server_name_as_an_authority(self) -> None:
        """Why the empty authority is needed: SQLite rejects the server name before any lookup."""
        with pytest.raises(sqlite3.OperationalError, match="invalid uri authority"):
            sqlite3.connect("file://server/share/literal.db?mode=ro", uri=True)
