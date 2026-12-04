"""Every exception the CLI renders into a message is read through one guarded helper.

An f-string replacement field calls ``format(exc)``, so an exception whose text
raises would make the failure path itself fail. The helper reads the text once,
normalizes it, and substitutes a fixed placeholder when the read raises. A direct
``KeyboardInterrupt``, ``SystemExit`` and ``CorruptRecordError`` are not converted.
The three reporters that run after every boundary replace a corrupt-record error
with the placeholder instead, because nothing above them would catch it.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, NoReturn

import pytest
from click.testing import CliRunner

from engrava import CorruptRecordError
from engrava.cli import main as cli_main
from engrava.cli import memory_commands
from engrava.cli.exception_reporting import (
    _describe_for_log,
    _exception_text,
    _terminal_exception_text,
)
from engrava.cli.main import cli

if TYPE_CHECKING:
    from pathlib import Path

PLACEHOLDER = "<str() raised>"


def _stored_record_error() -> CorruptRecordError:
    return CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",))


class _TextRaises(Exception):  # noqa: N818 -- a stand-in for a hostile exception
    """An ordinary failure whose text raises an ordinary exception."""

    def __str__(self) -> str:
        msg = "hostile text"
        raise RuntimeError(msg)


class _TextRaisesInterrupt(Exception):  # noqa: N818
    def __str__(self) -> str:
        raise KeyboardInterrupt


class _TextRaisesExit(Exception):  # noqa: N818
    def __str__(self) -> str:
        raise SystemExit(7)


class _TextRaisesCorruptRecord(Exception):  # noqa: N818
    """An ordinary exception whose text reads a damaged record."""

    def __str__(self) -> str:
        raise _stored_record_error()


class _TextReturnsHostileStr(Exception):  # noqa: N818
    """Its ``__str__`` returns a ``str`` subclass whose methods raise."""

    calls: list[str] = []  # noqa: RUF012 -- class-level record read by the test

    def __str__(self) -> str:
        class Hostile(str):
            __slots__ = ()

            def __format__(self, spec: str) -> str:
                _TextReturnsHostileStr.calls.append("__format__")
                raise RuntimeError(spec)

            def __iter__(self):  # type: ignore[no-untyped-def]  # noqa: ANN204
                _TextReturnsHostileStr.calls.append("__iter__")
                raise RuntimeError

        return Hostile("the real text")


class _NestedCorruptError(CorruptRecordError):
    """A corrupt-record error whose own text raises another corrupt-record error."""

    def __str__(self) -> str:
        raise _stored_record_error()


class _CorruptRaisesRuntimeError(CorruptRecordError):
    """A corrupt-record error whose own text raises an ordinary error."""

    def __str__(self) -> str:
        msg = "hostile text"
        raise RuntimeError(msg)


class _CorruptRaisesInterruptError(CorruptRecordError):
    """A corrupt-record error whose own text raises ``KeyboardInterrupt``."""

    def __str__(self) -> str:
        raise KeyboardInterrupt


class _CorruptRaisesExitError(CorruptRecordError):
    """A corrupt-record error whose own text raises ``SystemExit``."""

    def __str__(self) -> str:
        raise SystemExit(7)


def _nested(cls: type[CorruptRecordError]) -> CorruptRecordError:
    return cls("thought", "t-9")


class TestTheTextHelper:
    def test_an_ordinary_exception_reads_as_its_text(self) -> None:
        assert _exception_text(ValueError("a b")) == "a b"
        assert _exception_text(ValueError()) == ""

    def test_a_str_subclass_result_is_normalized_without_running_its_methods(self) -> None:
        _TextReturnsHostileStr.calls.clear()

        text = _exception_text(_TextReturnsHostileStr())

        assert type(text) is str
        assert text == "the real text"
        assert _TextReturnsHostileStr.calls == []

    def test_a_text_that_raises_yields_the_placeholder(self) -> None:
        assert _exception_text(_TextRaises()) == PLACEHOLDER

    def test_a_direct_keyboard_interrupt_is_not_absorbed(self) -> None:
        with pytest.raises(KeyboardInterrupt):
            _exception_text(_TextRaisesInterrupt())

    def test_a_direct_system_exit_is_not_absorbed(self) -> None:
        with pytest.raises(SystemExit) as caught:
            _exception_text(_TextRaisesExit())

        assert caught.value.code == 7

    def test_a_corrupt_record_error_is_not_absorbed(self) -> None:
        with pytest.raises(CorruptRecordError) as caught:
            _exception_text(_TextRaisesCorruptRecord())

        assert caught.value.record_id == "t-1"


class TestTheTerminalTextHelper:
    def test_an_ordinary_exception_reads_as_its_text(self) -> None:
        assert _terminal_exception_text(ValueError("a b")) == "a b"

    def test_a_text_that_raises_yields_the_placeholder(self) -> None:
        assert _terminal_exception_text(_TextRaises()) == PLACEHOLDER

    def test_a_corrupt_record_error_from_the_text_yields_the_placeholder(self) -> None:
        assert _terminal_exception_text(_TextRaisesCorruptRecord()) == PLACEHOLDER

    def test_a_direct_keyboard_interrupt_still_escapes(self) -> None:
        with pytest.raises(KeyboardInterrupt):
            _terminal_exception_text(_TextRaisesInterrupt())

    def test_a_direct_system_exit_still_escapes(self) -> None:
        with pytest.raises(SystemExit) as caught:
            _terminal_exception_text(_TextRaisesExit())

        assert caught.value.code == 7


class TestTheLogDescriptionsCorruptRecordFallback:
    """``_describe_for_log`` renders the second error under the same rules."""

    def test_an_ordinary_stored_record_error_keeps_its_fixed_text(self) -> None:
        assert (
            _describe_for_log(_TextRaisesCorruptRecord())
            == f"corrupt_record: {_stored_record_error()}"
        )

    def test_a_second_error_whose_text_raises_yields_the_fixed_text(self) -> None:
        class Reads(Exception):  # noqa: N818
            def __str__(self) -> str:
                raise _nested(_CorruptRaisesRuntimeError)

        assert _describe_for_log(Reads()) == f"corrupt_record: {PLACEHOLDER}"

    def test_a_second_error_whose_text_raises_another_corrupt_record_error(self) -> None:
        class Reads(Exception):  # noqa: N818
            def __str__(self) -> str:
                raise _nested(_NestedCorruptError)

        assert _describe_for_log(Reads()) == f"corrupt_record: {PLACEHOLDER}"

    def test_a_keyboard_interrupt_from_the_second_error_propagates(self) -> None:
        class Reads(Exception):  # noqa: N818
            def __str__(self) -> str:
                raise _nested(_CorruptRaisesInterruptError)

        with pytest.raises(KeyboardInterrupt):
            _describe_for_log(Reads())

    def test_a_system_exit_from_the_second_error_propagates(self) -> None:
        class Reads(Exception):  # noqa: N818
            def __str__(self) -> str:
                raise _nested(_CorruptRaisesExitError)

        with pytest.raises(SystemExit) as caught:
            _describe_for_log(Reads())

        assert caught.value.code == 7


class TestTheTerminalCorruptRecordReporters:
    """The three reporters that run after every boundary, given a corrupt-record error
    whose own text raises another one.

    Nothing above them would catch what the plain helper re-raises, so each reports the
    command's corrupt-record error with the placeholder, exit 1 and no traceback.
    """

    def test_the_run_command_reporter(self, capsys: pytest.CaptureFixture[str]) -> None:
        async def failing() -> NoReturn:
            raise _nested(_NestedCorruptError)

        with pytest.raises(SystemExit) as caught:
            cli_main._run_command(failing(), command="info", db_path=None)

        assert caught.value.code == 1
        assert capsys.readouterr().err == f"info: corrupt_record: {PLACEHOLDER}\n"

    def test_the_run_command_reporter_names_the_database(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as caught:
            cli_main._report_corrupt_record(
                _nested(_NestedCorruptError), command="info", db_path=tmp_path / "a.db"
            )

        assert caught.value.code == 1
        expected = f"info: {tmp_path / 'a.db'}: corrupt_record: {PLACEHOLDER}\n"
        assert capsys.readouterr().err == expected

    def test_an_exception_whose_text_reads_a_nested_corrupt_error_reaches_it(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        class Reads(Exception):  # noqa: N818
            def __str__(self) -> str:
                raise _nested(_NestedCorruptError)

        async def failing() -> NoReturn:
            raise Reads

        with pytest.raises(SystemExit) as caught:
            cli_main._run_command(failing(), command="verify", db_path=None)

        assert caught.value.code == 1
        assert capsys.readouterr().err == f"verify: corrupt_record: {PLACEHOLDER}\n"

    def test_the_run_command_reporter_lets_an_interrupt_escape(self) -> None:
        with pytest.raises(KeyboardInterrupt):
            cli_main._report_corrupt_record(
                _nested(_CorruptRaisesInterruptError), command="info", db_path=None
            )

    def test_the_run_command_reporter_lets_a_system_exit_escape(self) -> None:
        with pytest.raises(SystemExit) as caught:
            cli_main._report_corrupt_record(
                _nested(_CorruptRaisesExitError), command="info", db_path=None
            )

        assert caught.value.code == 7

    def test_the_discovery_handler_through_help(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def discover() -> list[object]:
            raise _nested(_NestedCorruptError)

        monkeypatch.setattr(cli_main, "_discover_extension_commands", discover)
        monkeypatch.setattr(cli, "_extension_commands_loaded", False)

        result = CliRunner().invoke(cli, ["--help"])

        assert isinstance(result.exception, SystemExit)
        assert result.exit_code == 1
        assert result.stderr == f"Error: corrupt_record: {PLACEHOLDER}\n"

    @pytest.mark.parametrize("hostile", [_CorruptRaisesInterruptError, _CorruptRaisesExitError])
    def test_the_discovery_handler_lets_a_control_flow_exit_escape(
        self, monkeypatch: pytest.MonkeyPatch, hostile: type[CorruptRecordError]
    ) -> None:
        def discover() -> list[object]:
            raise _nested(hostile)

        monkeypatch.setattr(cli_main, "_discover_extension_commands", discover)
        group = cli_main._ExtensionAwareGroup(name="engrava")
        escaped = KeyboardInterrupt if hostile is _CorruptRaisesInterruptError else SystemExit

        with pytest.raises(escaped):
            group._register_extension_commands()

    def test_the_memory_verb_reporter_through_a_command(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing(*_args: object, **_kwargs: object) -> NoReturn:
            raise _nested(_NestedCorruptError)

        monkeypatch.setattr(memory_commands.uuid, "uuid4", failing)
        db = tmp_path / "m.db"

        result = CliRunner().invoke(cli, ["--db", str(db), "remember", "hi", "--json"])

        assert isinstance(result.exception, SystemExit)
        assert result.exit_code == 1
        error = {
            "schema": "engrava.cli.error.v1",
            "error": "corrupt_record",
            "message": f"remember: {db}: {PLACEHOLDER}",
        }
        assert result.stderr == f"Created database: {db}\n{json.dumps(error)}\n"

    @pytest.mark.parametrize("hostile", [_CorruptRaisesInterruptError, _CorruptRaisesExitError])
    def test_the_memory_verb_reporter_lets_a_control_flow_exit_escape(
        self, hostile: type[CorruptRecordError]
    ) -> None:
        escaped = KeyboardInterrupt if hostile is _CorruptRaisesInterruptError else SystemExit

        with pytest.raises(escaped):
            memory_commands._exit_on_corrupt_record(
                _nested(hostile),
                command="remember",
                database=memory_commands._ResolvedDatabasePath(),
                as_json=True,
            )
