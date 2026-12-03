"""One ``_close_quietly`` serves the store, the service manager and the CLI.

The shield-and-redraw close lives once, in ``core/_cleanup.py``. The store and the service
manager bind that function under the name ``_close_quietly``; the CLI's ``_close_quietly`` is a
delegate that only supplies its own log call. A close failure is logged as a description plus a
frame-only stack, never through ``exc_info``, so an exception whose ``__str__`` raises cannot
break the line, and an interrupt raised while describing it is not absorbed.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypeAlias

import pytest

import engrava
from engrava.cli.main import _close_quietly as cli_close_quietly
from engrava.infrastructure import service_manager
from engrava.infrastructure.exception_text import _STR_RAISED
from engrava.infrastructure.sqlite import engrava_core as core_module
from engrava.infrastructure.sqlite.core import _cleanup
from engrava.infrastructure.sqlite.engrava_core import _close_quietly as core_close_quietly

_Close: TypeAlias = Callable[[object], Awaitable[None]]
_CORE_LOGGER = "engrava.infrastructure.sqlite.engrava_core"
_CLI_LOGGER = "engrava.cli.main"
_LEADING = "Error closing connection during cleanup: "
_SHAPE = re.compile(
    re.escape(_LEADING)
    + r"(?P<description>.+); stack \(file:line in function, not a full exception-chain "
    r"rendering\):\n(?P<stack>(?:  \S+:\d+ in \S+\n?)+)\Z"
)


class _StrRaises(Exception):  # noqa: N818 -- a deliberately hostile test double
    """An exception whose own ``__str__`` raises an ordinary exception."""

    def __str__(self) -> str:
        msg = "str() exploded"
        raise RuntimeError(msg)


class _StrInterrupts(Exception):  # noqa: N818 -- a deliberately hostile test double
    """An exception whose own ``__str__`` raises ``KeyboardInterrupt``, like a Ctrl-C mid-read."""

    def __str__(self) -> str:
        raise KeyboardInterrupt


class _ClosesWith:
    """A connection whose ``close()`` raises the given exception."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    async def close(self) -> None:
        raise self._error


class _CancelsOnLog(logging.Handler):
    """A log handler that requests a cancellation of ``task`` while the record is emitted."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.task: asyncio.Future[object] | None = None

    def emit(self, record: logging.LogRecord) -> None:
        assert self.task is not None
        self.task.cancel()


_CALLERS = [
    pytest.param(core_close_quietly, _CORE_LOGGER, id="core"),
    pytest.param(cli_close_quietly, _CLI_LOGGER, id="cli"),
]


def _records(caplog: pytest.LogCaptureFixture, logger_name: str) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == logger_name]


class TestOneImplementation:
    """There is one close implementation, bound under the same name in each caller module."""

    def test_the_core_name_is_the_shared_function(self) -> None:
        assert core_module._close_quietly is _cleanup._close_quietly
        assert core_close_quietly is _cleanup._close_quietly

    def test_the_service_manager_uses_the_shared_function(self) -> None:
        assert service_manager._close_quietly is _cleanup._close_quietly

    def test_only_the_shared_function_holds_the_close_logic(self) -> None:
        """Two functions carry the name: the shared one, and a CLI delegate with no handler."""
        found: dict[str, ast.AsyncFunctionDef | ast.FunctionDef] = {}
        for path in sorted(Path(engrava.__file__).parent.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
                    and node.name == "_close_quietly"
                ):
                    found[path.relative_to(Path(engrava.__file__).parent).as_posix()] = node
        assert sorted(found) == ["cli/main.py", "infrastructure/sqlite/core/_cleanup.py"]
        walked = {path: [type(n).__name__ for n in ast.walk(node)] for path, node in found.items()}
        assert "Try" not in walked["cli/main.py"]
        assert "Try" in walked["infrastructure/sqlite/core/_cleanup.py"]
        shared_source = ast.unparse(found["infrastructure/sqlite/core/_cleanup.py"])
        assert "_quiet_shield(close_task)" in shared_source
        assert "asyncio.sleep(0)" in shared_source
        assert "asyncio" not in ast.unparse(found["cli/main.py"])


class TestACloseFailureIsLoggedWithoutRenderingTheException:
    """A close failure logs the fixed line for every caller, under that caller's logger."""

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_an_exception_whose_str_raises_logs_the_placeholder(
        self,
        close: _Close,
        logger_name: str,
        caplog: pytest.LogCaptureFixture,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=logger_name):
            await close(_ClosesWith(_StrRaises("close")))

        records = _records(caplog, logger_name)
        assert len(records) == 1
        record = records[0]
        assert record.exc_info is None
        assert "Logging error" not in capsys.readouterr().err
        match = _SHAPE.match(record.getMessage())
        assert match is not None, record.getMessage()
        assert match["description"] == f"_StrRaises: {_STR_RAISED}"

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_an_ordinary_failure_logs_why_and_where(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        error = PermissionError(13, "Permission denied")
        with caplog.at_level(logging.WARNING, logger=logger_name):
            await close(_ClosesWith(error))

        (record,) = _records(caplog, logger_name)
        assert record.exc_info is None
        match = _SHAPE.match(record.getMessage())
        assert match is not None, record.getMessage()
        assert match["description"] == "PermissionError: [Errno 13] Permission denied"

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_a_keyboard_interrupt_from_the_str_propagates(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            caplog.at_level(logging.WARNING, logger=logger_name),
            pytest.raises(KeyboardInterrupt),
        ):
            await close(_ClosesWith(_StrInterrupts("close")))

        assert _records(caplog, logger_name) == []

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_a_cancelled_close_still_logs_a_failure_and_re_raises(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A cancellation waits for the shielded close, logs its failure, then propagates."""
        release = asyncio.Event()

        class _FailsAfterRelease:
            async def close(self) -> None:
                await release.wait()
                msg = "close"
                raise _StrRaises(msg)

        with caplog.at_level(logging.WARNING, logger=logger_name):
            task = asyncio.ensure_future(close(_FailsAfterRelease()))
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task

        (record,) = _records(caplog, logger_name)
        assert record.exc_info is None
        assert f"_StrRaises: {_STR_RAISED}" in record.getMessage()


class TestTheServiceManagerUsesTheSameHelper:
    """A service manager cleanup logs the same line under the core logger."""

    @staticmethod
    def _manager_with(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, close_error: Exception
    ) -> service_manager.EngravaManager:

        class _Connection:
            async def execute(self, *_: object) -> None:
                msg = "read failed"
                raise RuntimeError(msg)

            async def close(self) -> None:
                raise close_error

        async def _connect(*_: object, **__: object) -> _Connection:
            return _Connection()

        monkeypatch.setattr(service_manager, "connect", _connect)
        (tmp_path / "svc.db").write_bytes(b"")
        return service_manager.EngravaManager(data_dir=tmp_path)

    async def test_a_failed_close_logs_the_placeholder_under_the_core_logger(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        manager = self._manager_with(monkeypatch, tmp_path, _StrRaises("close"))
        with (
            caplog.at_level(logging.WARNING, logger=_CORE_LOGGER),
            pytest.raises(RuntimeError, match="read failed"),
        ):
            await manager.peek_schema_version("svc")

        (record,) = _records(caplog, _CORE_LOGGER)
        assert record.exc_info is None
        assert "Logging error" not in capsys.readouterr().err
        match = _SHAPE.match(record.getMessage())
        assert match is not None, record.getMessage()
        assert match["description"] == f"_StrRaises: {_STR_RAISED}"

    async def test_a_keyboard_interrupt_from_the_str_propagates(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        manager = self._manager_with(monkeypatch, tmp_path, _StrInterrupts("close"))
        with pytest.raises(KeyboardInterrupt):
            await manager.peek_schema_version("svc")


class TestACancellationRequestedWhileLoggingIsDelivered:
    """After an ordinary failure the helper suspends once, so a pending cancellation arrives."""

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_a_cancellation_requested_in_the_log_reaches_the_caller(
        self, close: _Close, logger_name: str
    ) -> None:
        handler = _CancelsOnLog()
        target = logging.getLogger(logger_name)
        target.addHandler(handler)
        previous = target.level
        target.setLevel(logging.WARNING)

        async def caller() -> None:
            try:
                msg = "the original failure"
                raise ValueError(msg)  # noqa: TRY301
            except ValueError:
                await close(_ClosesWith(RuntimeError("close failed")))
                raise

        task = asyncio.ensure_future(caller())
        handler.task = task
        try:
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            target.removeHandler(handler)
            target.setLevel(previous)
