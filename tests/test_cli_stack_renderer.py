"""The CLI's stack renderer survives a code object whose names are hostile.

``code.replace()`` keeps a ``str`` subclass as ``co_filename`` or ``co_name``, so
a frame can carry text whose ``__format__`` and ``__str__`` raise. The renderer
that builds the ``--verbose`` stack text of a failure must read the underlying
text without running either method, and the command must still print its named
error and exit ``1``.
"""

from __future__ import annotations

import re
import types
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner

from engrava import SqliteEngravaCore
from engrava.cli.exception_reporting import _frame_only_stack
from engrava.cli.main import cli

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

#: Every call to a hostile method, by name, in the order it happened.
_CALLS: list[str] = []


class _HostileText(str):
    """Reads as its real text; both rendering methods raise and count the call."""

    __slots__ = ()

    def __format__(self, format_spec: str) -> str:
        _CALLS.append("__format__")
        msg = "hostile __format__ ran"
        raise RuntimeError(msg)

    def __str__(self) -> str:
        _CALLS.append("__str__")
        msg = "hostile __str__ ran"
        raise RuntimeError(msg)


@pytest.fixture(autouse=True)
def _reset_calls() -> None:
    _CALLS.clear()


def _failing() -> None:
    msg = "boom"
    raise RuntimeError(msg)


async def _failing_metrics(self: SqliteEngravaCore) -> None:
    msg = "boom"
    raise RuntimeError(msg)


def _with_names(
    function: Callable[..., object],
    *,
    filename: str | None = None,
    name: str | None = None,
) -> types.FunctionType:
    """Copy ``function`` onto a code object carrying hostile ``co_filename`` / ``co_name``."""
    changes: dict[str, str] = {}
    if filename is not None:
        changes["co_filename"] = _HostileText(filename)
    if name is not None:
        changes["co_name"] = _HostileText(name)
    code = function.__code__  # type: ignore[attr-defined]
    hostile_code = code.replace(**changes)
    if filename is not None:
        assert type(hostile_code.co_filename) is _HostileText
    if name is not None:
        assert type(hostile_code.co_name) is _HostileText
    return types.FunctionType(hostile_code, globals())


def _stack_of(function: Callable[[], object]) -> str:
    """Render the stack of the error ``function`` raises, failing cleanly if rendering raises.

    A renderer failure is turned into a plain message outside the handler: pytest
    would otherwise try to print the chained traceback, whose frames carry the
    hostile names, and fail inside its own reporting.
    """
    stack: str | None = None
    render_error: str | None = None
    try:
        function()
    except RuntimeError as exc:
        try:
            stack = _frame_only_stack(exc)
        except Exception as error:  # noqa: BLE001 -- any failure of the renderer is the finding
            render_error = type(error).__name__
    if render_error is not None:
        pytest.fail(f"_frame_only_stack raised {render_error}", pytrace=False)
    assert stack is not None
    return stack


class TestFrameOnlyStackNormalizesFrameMetadata:
    def test_a_hostile_filename_renders_as_its_text_without_running_a_method(self) -> None:
        stack = _stack_of(_with_names(_failing, filename="/hostile/file.py"))

        assert _CALLS == []
        caller, hostile = stack.splitlines()
        assert re.fullmatch(rf"  {re.escape(__file__)}:\d+ in _stack_of", caller)
        assert re.fullmatch(r"  /hostile/file\.py:\d+ in _failing", hostile)

    def test_a_hostile_function_name_renders_as_its_text_without_running_a_method(self) -> None:
        stack = _stack_of(_with_names(_failing, name="hostile_function"))

        assert _CALLS == []
        caller, hostile = stack.splitlines()
        assert re.fullmatch(rf"  {re.escape(__file__)}:\d+ in _stack_of", caller)
        assert re.fullmatch(rf"  {re.escape(__file__)}:\d+ in hostile_function", hostile)

    def test_both_names_hostile_at_once(self) -> None:
        stack = _stack_of(_with_names(_failing, filename="/hostile/both.py", name="both_names"))

        assert _CALLS == []
        caller, hostile = stack.splitlines()
        assert re.fullmatch(rf"  {re.escape(__file__)}:\d+ in _stack_of", caller)
        assert re.fullmatch(r"  /hostile/both\.py:\d+ in both_names", hostile)

    def test_an_ordinary_frame_renders_as_the_tracebacks_own_frame(self) -> None:
        try:
            _failing()
        except RuntimeError as exc:
            stack = _frame_only_stack(exc)
            traceback_ = exc.__traceback__

        assert traceback_ is not None
        frames: list[str] = []
        walker: types.TracebackType | None = traceback_
        while walker is not None:
            code = walker.tb_frame.f_code
            frames.append(f"  {code.co_filename}:{walker.tb_lineno} in {code.co_name}")
            walker = walker.tb_next
        assert stack == "\n".join(frames)

    def test_an_exception_without_frames_renders_the_no_frames_text(self) -> None:
        assert _frame_only_stack(RuntimeError("never raised")) == "  <no frames>"


class TestACommandFailingThroughAHostileFrameStillReportsItsNamedError:
    @pytest.mark.parametrize(
        "names",
        [
            {"filename": "/hostile/file.py"},
            {"name": "hostile_function"},
            {"filename": "/hostile/both.py", "name": "both_names"},
        ],
        ids=["filename", "function-name", "both"],
    )
    def test_info_under_verbose_prints_its_error_and_exits_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: dict[str, str]
    ) -> None:
        db = tmp_path / "stack.db"
        runner = CliRunner()
        assert runner.invoke(cli, ["--db", str(db), "migrate"]).exit_code == 0
        monkeypatch.setattr(SqliteEngravaCore, "metrics", _with_names(_failing_metrics, **names))

        result = runner.invoke(cli, ["--db", str(db), "--verbose", "info"])

        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert result.exit_code == 1
        assert _CALLS == []
        # stderr is the verbose log (the header, then the stack of the caught exception,
        # one line per frame) followed by the command's named error.
        header, announcement, *stack, error = result.stderr.splitlines()
        assert header == "DEBUG engrava.cli.main: Verbose logging enabled"
        assert announcement == (
            "DEBUG engrava.cli.main: Unexpected RuntimeError: boom in 'info'; caught exception's "
            "stack (file:line in function, not a full exception-chain rendering):"
        )
        assert error == f"info: {db}: unexpected RuntimeError: boom"
        assert all(re.fullmatch(r"  \S.*:\d+ in \S+", line) for line in stack), stack
        # The last frame is the hostile one, rendered as its underlying text.
        filename = names.get("filename", __file__)
        function = names.get("name", "_failing_metrics")
        assert re.fullmatch(rf"  {re.escape(filename)}:\d+ in {re.escape(function)}", stack[-1])
