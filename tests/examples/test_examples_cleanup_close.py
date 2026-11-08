"""In-process tests for the examples' cleanup-close ordering.

Each of ``agent_loop.py``, ``notes_memory.py`` and ``quickstart.py`` opens its
store with ``engrava.open_store`` in one ``async with``. The store's own exit
decides what a close failure does: when the body already raised, a failure of
the close is logged and the body's error is what propagates; the opener adds no
rule of its own (``tests/test_public_opener.py`` pins that for the opener). These
tests import each example as a module (the subprocess-driven tests in
``test_quickstart_runs.py`` cannot patch code running in another process) and
force both a body failure and a close failure to prove the body's own exception
is what actually propagates out of each example.
"""

from __future__ import annotations

import dataclasses
import importlib.util

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from tests._aiosqlite_worker import stop_worker, worker_is_alive

requires_local_embeddings = pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is None,
    reason="sentence-transformers not installed (engrava[embeddings-local] extra)",
)


def _install_failing_close_spy(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Patch ``SqliteEngravaCore.close`` so every close releases the connection, then fails.

    Returns a mutable counter dict so the caller can assert the close was
    actually attempted (a regression that drops the cleanup close entirely
    would also let the original exception escape untouched, so that alone
    would not be enough to trust). Goes through ``monkeypatch`` so the patch
    cannot leak into another test.
    """
    close_calls = {"n": 0}
    real_close = SqliteEngravaCore.close

    async def _close_blows_up(self: SqliteEngravaCore) -> None:
        close_calls["n"] += 1
        await real_close(self)
        msg = "close blew up during cleanup"
        raise RuntimeError(msg)

    monkeypatch.setattr(SqliteEngravaCore, "close", _close_blows_up)
    return close_calls


@dataclasses.dataclass
class _ConnectionLog:
    """What the never-releasing close spy saw.

    Attributes:
        opened: Every connection created while the spy was installed, recorded when it is
            created, so a test that fails before any close is attempted can still stop
            the worker of each one.
        close_attempts: The connections whose ``close`` was called.
    """

    opened: list[aiosqlite.Connection] = dataclasses.field(default_factory=list)
    close_attempts: list[aiosqlite.Connection] = dataclasses.field(default_factory=list)


def _install_never_releasing_close_spy(monkeypatch: pytest.MonkeyPatch) -> _ConnectionLog:
    """Record every connection as it is created, and make every close raise before releasing.

    The store's physical close reaches the connection through ``close``, so after the
    failure the connection and its non-daemon worker thread stay alive. Returns the log
    the caller checks, and uses in a ``finally`` to stop every worker. Goes through
    ``monkeypatch`` so the patches cannot leak into another test.
    """
    log = _ConnectionLog()
    real_init = aiosqlite.Connection.__init__

    def _recording_init(self: aiosqlite.Connection, *args: object, **kwargs: object) -> None:
        real_init(self, *args, **kwargs)  # type: ignore[arg-type]
        log.opened.append(self)

    async def _close_raises_before_releasing_anything(self: aiosqlite.Connection) -> None:
        log.close_attempts.append(self)
        msg = "close blew up before releasing anything"
        raise RuntimeError(msg)

    monkeypatch.setattr(aiosqlite.Connection, "__init__", _recording_init)
    monkeypatch.setattr(aiosqlite.Connection, "close", _close_raises_before_releasing_anything)
    return log


def _assert_close_attempts_released_nothing(log: _ConnectionLog) -> None:
    """Require a close attempt that released nothing: connection open, worker running."""
    assert log.close_attempts, (
        "the close spy never saw a close -- the cleanup close was not attempted"
    )
    for conn in log.close_attempts:
        assert conn._connection is not None, (
            "the connection was released although the close spy never touched "
            "the real close -- a failed close was papered over"
        )
        assert worker_is_alive(conn), (
            "the worker thread stopped although the close spy raised before releasing anything"
        )


async def _stop_every_opened_worker(log: _ConnectionLog) -> None:
    """Stop the worker of every connection the spy saw created, attempted close or not."""
    for conn in log.opened:
        await stop_worker(conn)


def _install_failing_body(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the first write each example's body issues raise the failure under test."""

    async def _create_thought_blows_up(
        self: SqliteEngravaCore, *args: object, **kwargs: object
    ) -> None:
        msg = "original body failure"
        raise ValueError(msg)

    monkeypatch.setattr(SqliteEngravaCore, "create_thought", _create_thought_blows_up)


async def test_agent_loop_body_failure_survives_a_failing_cleanup_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``agent_loop.main()`` must not let a close failure replace the body's."""
    import examples.agent_loop as agent_loop_module

    close_calls = _install_failing_close_spy(monkeypatch)
    _install_failing_body(monkeypatch)

    with pytest.raises(ValueError, match="original body failure"):
        await agent_loop_module.main()

    assert close_calls["n"] == 1


async def test_notes_memory_body_failure_survives_a_failing_cleanup_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``notes_memory.main()`` must not let a close failure replace the body's."""
    import examples.notes_memory as notes_memory_module

    close_calls = _install_failing_close_spy(monkeypatch)
    _install_failing_body(monkeypatch)

    with pytest.raises(ValueError, match="original body failure"):
        await notes_memory_module.main()

    assert close_calls["n"] == 1


@requires_local_embeddings
async def test_quickstart_body_failure_survives_a_failing_cleanup_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``quickstart.main()`` must not let a close failure replace the body's.

    The real ``SentenceTransformerProvider`` loads a local model on
    construction, which this test has no need to pay for -- the failure
    is forced before any embedding ever happens -- so the deferred import
    inside ``main()`` is patched to a lightweight stand-in first.
    """
    import engrava.embeddings.sentence_transformer as st_module
    import examples.quickstart as quickstart_module

    class _FakeProvider:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

    monkeypatch.setattr(st_module, "SentenceTransformerProvider", _FakeProvider)

    close_calls = _install_failing_close_spy(monkeypatch)
    _install_failing_body(monkeypatch)

    with pytest.raises(ValueError, match="original body failure"):
        await quickstart_module.main()

    assert close_calls["n"] == 1


async def test_agent_loop_body_failure_survives_a_close_that_never_releases_anything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``agent_loop.main()`` must not let a close that releases nothing replace the body's failure.

    The test above releases the connection before its close raises. Here the
    close raises first: the body's error still propagates and the connection
    and its worker are still alive, so a forced release on a failed close is
    caught.
    """
    import examples.agent_loop as agent_loop_module

    log = _install_never_releasing_close_spy(monkeypatch)
    _install_failing_body(monkeypatch)

    try:
        with pytest.raises(ValueError, match="original body failure"):
            await agent_loop_module.main()

        _assert_close_attempts_released_nothing(log)
    finally:
        await _stop_every_opened_worker(log)


async def test_notes_memory_body_failure_survives_a_close_that_never_releases_anything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``notes_memory.main()`` must not let a close that releases nothing win over the body's."""
    import examples.notes_memory as notes_memory_module

    log = _install_never_releasing_close_spy(monkeypatch)
    _install_failing_body(monkeypatch)

    try:
        with pytest.raises(ValueError, match="original body failure"):
            await notes_memory_module.main()

        _assert_close_attempts_released_nothing(log)
    finally:
        await _stop_every_opened_worker(log)


@requires_local_embeddings
async def test_quickstart_body_failure_survives_a_close_that_never_releases_anything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``quickstart.main()`` must not let a close that releases nothing replace the body's failure.

    The embedding provider is replaced by a lightweight stand-in first, as in
    the sibling above: the failure is forced before any embedding happens.
    """
    import engrava.embeddings.sentence_transformer as st_module
    import examples.quickstart as quickstart_module

    class _FakeProvider:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

    monkeypatch.setattr(st_module, "SentenceTransformerProvider", _FakeProvider)

    log = _install_never_releasing_close_spy(monkeypatch)
    _install_failing_body(monkeypatch)

    try:
        with pytest.raises(ValueError, match="original body failure"):
            await quickstart_module.main()

        _assert_close_attempts_released_nothing(log)
    finally:
        await _stop_every_opened_worker(log)
