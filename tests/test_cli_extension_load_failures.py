"""A failing extension entry point is logged like every other CLI failure site.

``exc_info=True`` would make the standard library render the exception, its chain and its
context through their own ``__str__``, outside every guard, and its formatter swallows a
``KeyboardInterrupt`` raised on the way. The two loaders log the guarded description and
the frame-only stack instead, as the other CLI sites do.
"""

from __future__ import annotations

import logging
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING, NoReturn

import pytest

from engrava.cli import main as cli_main

if TYPE_CHECKING:
    from collections.abc import Callable

#: Which exception's ``__str__`` ran, in order.
_STR_CALLS: list[str] = []
#: Every ``__traceback__`` read that went through the exception's ``__getattribute__``.
_TRACEBACK_READS: list[str] = []


class _ContextError(Exception):
    """The exception being handled when the entry point fails."""

    def __str__(self) -> str:
        _STR_CALLS.append("context")
        return "the context"


class _HostileLoadError(Exception):
    """An entry point's failure whose ``__str__`` raises and whose attribute reads are watched."""

    def __getattribute__(self, name: str) -> object:
        if name == "__traceback__":
            _TRACEBACK_READS.append(name)
        return object.__getattribute__(self, name)

    def __str__(self) -> str:
        _STR_CALLS.append("original")
        msg = "hostile text"
        raise RuntimeError(msg)


class _InterruptingLoadError(Exception):
    def __str__(self) -> str:
        raise KeyboardInterrupt


class _ExitingLoadError(Exception):
    def __str__(self) -> str:
        raise SystemExit(7)


def _raise_context() -> NoReturn:
    raise _ContextError


def _fail_with(error: Exception) -> Callable[[], NoReturn]:
    """An entry point's ``load`` that fails with ``error`` while another exception is handled."""

    def load() -> NoReturn:
        try:
            _raise_context()
        except _ContextError:
            # The implicit ``__context__`` is the point: a traceback render would show it.
            raise error  # noqa: B904

    return load


_LOADERS = {
    "mindql": (cli_main._load_mindql_extensions, "Failed to load extension", {}),
    "cli": (cli_main._discover_extension_commands, "Failed to load CLI extension", []),
}


@pytest.fixture(autouse=True)
def _reset_probes() -> None:
    _STR_CALLS.clear()
    _TRACEBACK_READS.clear()


@pytest.fixture(params=list(_LOADERS), ids=list(_LOADERS))
def loader(request: pytest.FixtureRequest) -> tuple[Callable[[], object], str, object]:
    return _LOADERS[request.param]


def _entry_points(monkeypatch: pytest.MonkeyPatch, load: Callable[[], object]) -> None:
    point = SimpleNamespace(name="broken", load=load)
    monkeypatch.setattr(cli_main, "entry_points", lambda **_kwargs: [point])


def _split(message: str) -> tuple[str, list[str]]:
    """Split a loader warning into its first line and its frame lines, checking their shape."""
    head, *stack = message.splitlines()
    assert stack, message
    assert all(re.fullmatch(r"  \S.*:\d+ in \S+", line) for line in stack), stack
    return head, stack


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelno == logging.WARNING]


class TestAFailingEntryPointIsLoggedThroughTheGuardedDescription:
    def test_the_warning_is_logged_and_the_original_is_not_rendered_again(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        loader: tuple[Callable[[], object], str, object],
    ) -> None:
        function, prefix, empty = loader
        _entry_points(monkeypatch, _fail_with(_HostileLoadError()))

        with caplog.at_level(logging.WARNING):
            assert function() == empty

        (record,) = _warnings(caplog)
        assert record.exc_info is None
        head, stack = _split(record.getMessage())
        assert head == (
            f"{prefix} broken: _HostileLoadError: <str() raised>; stack (file:line in function, "
            "not a full exception-chain rendering):"
        )
        # the frame-only stack names where it failed
        assert re.fullmatch(rf"  {re.escape(__file__)}:\d+ in load", stack[-1])
        assert _STR_CALLS == ["original"]  # read once, by the guarded description
        assert _TRACEBACK_READS == []

    def test_an_ordinary_failure_logs_its_type_and_text(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        loader: tuple[Callable[[], object], str, object],
    ) -> None:
        function, prefix, empty = loader
        _entry_points(monkeypatch, _fail_with(RuntimeError("plain failure")))

        with caplog.at_level(logging.WARNING):
            assert function() == empty

        (record,) = _warnings(caplog)
        assert record.exc_info is None
        head, stack = _split(record.getMessage())
        assert head == (
            f"{prefix} broken: RuntimeError: plain failure; stack (file:line in function, "
            "not a full exception-chain rendering):"
        )
        assert re.fullmatch(rf"  {re.escape(__file__)}:\d+ in load", stack[-1])

    def test_a_keyboard_interrupt_raised_while_describing_is_not_absorbed(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        loader: tuple[Callable[[], object], str, object],
    ) -> None:
        function, _prefix, _empty = loader
        _entry_points(monkeypatch, _fail_with(_InterruptingLoadError()))

        with caplog.at_level(logging.WARNING), pytest.raises(KeyboardInterrupt):
            function()

        assert _warnings(caplog) == []

    def test_a_system_exit_raised_while_describing_is_not_absorbed(
        self,
        monkeypatch: pytest.MonkeyPatch,
        loader: tuple[Callable[[], object], str, object],
    ) -> None:
        function, _prefix, _empty = loader
        _entry_points(monkeypatch, _fail_with(_ExitingLoadError()))

        with pytest.raises(SystemExit) as caught:
            function()

        assert caught.value.code == 7
