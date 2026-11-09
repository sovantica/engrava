"""``snapshot`` and ``restore`` report an unusable ``--config`` instead of a traceback.

The group callback loads ``--config`` for these two commands before any command body runs,
so no command's own boundary is there to catch what the load raises. A directory or a file
that is not UTF-8 raises ``OSError`` or ``UnicodeDecodeError``; the callback reports it as
``"<command>: <path>: unexpected <description>"`` with exit ``1``, as every other command's
boundary does, and keeps the message of a malformed config.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner, Result

from engrava import ConfigError, CorruptRecordError
from engrava.cli.main import cli
from engrava.config import load_config

if TYPE_CHECKING:
    from pathlib import Path


def _directory(tmp_path: Path) -> Path:
    path = tmp_path / "config-dir"
    path.mkdir()
    return path


def _not_utf8(tmp_path: Path) -> Path:
    path = tmp_path / "engrava.yaml"
    path.write_bytes(b"\xff\xfe\x00 not utf-8")
    return path


def _invoke(command: str, tmp_path: Path, config: Path) -> Result:
    snapshot = tmp_path / "input.jsonl"
    snapshot.write_text("", encoding="utf-8")
    arguments = ["--db", str(tmp_path / "x.db"), "--config", str(config), command]
    if command == "restore":
        arguments += ["-i", str(snapshot)]
    return CliRunner().invoke(cli, arguments)


@pytest.mark.parametrize("command", ["snapshot", "restore"])
class TestAnUnusableConfigIsReportedByName:
    def test_a_directory(self, tmp_path: Path, command: str) -> None:
        config = _directory(tmp_path)

        result = _invoke(command, tmp_path, config)

        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert result.exit_code == 1
        assert result.stderr == (
            f"{command}: {config}: unexpected IsADirectoryError: "
            f"[Errno 21] Is a directory: '{config}'\n"
        )
        assert result.stdout == ""

    def test_a_file_that_is_not_utf8(self, tmp_path: Path, command: str) -> None:
        config = _not_utf8(tmp_path)

        result = _invoke(command, tmp_path, config)

        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert result.exit_code == 1
        with pytest.raises(UnicodeDecodeError) as expected:
            config.read_bytes().decode("utf-8")
        assert (
            result.stderr
            == f"{command}: {config}: unexpected UnicodeDecodeError: {expected.value}\n"
        )
        assert result.stdout == ""

    def test_a_malformed_config_keeps_its_message(self, tmp_path: Path, command: str) -> None:
        config = tmp_path / "engrava.yaml"
        config.write_text("services: [\n", encoding="utf-8")
        with pytest.raises(ConfigError) as expected:
            load_config(config)

        result = _invoke(command, tmp_path, config)

        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert result.exit_code == 1
        assert result.stderr == f"Error: {expected.value}\n"

    def test_a_missing_config_keeps_its_message(self, tmp_path: Path, command: str) -> None:
        config = tmp_path / "absent.yaml"

        result = _invoke(command, tmp_path, config)

        assert result.exit_code == 1
        assert result.stderr == f"Error: Config file not found: {config}\n"


class TestTheOtherCommandsHandleTheConfigThemselves:
    def test_remember_still_reports_a_directory_config_through_its_own_boundary(
        self, tmp_path: Path
    ) -> None:
        config = _directory(tmp_path)

        result = CliRunner().invoke(cli, ["--config", str(config), "remember", "hi", "--json"])

        assert result.exit_code == 1
        assert json.loads(result.stderr) == {
            "schema": "engrava.cli.error.v1",
            "error": "unexpected_error",
            "message": (
                f"remember: unexpected IsADirectoryError: [Errno 21] Is a directory: '{config}'"
            ),
        }

    def test_info_does_not_load_the_config_at_all(self, tmp_path: Path) -> None:
        config = _directory(tmp_path)

        result = CliRunner().invoke(
            cli, ["--db", str(tmp_path / "absent.db"), "--config", str(config), "info"]
        )

        assert result.exit_code == 1
        assert result.output == f"Database not found: {tmp_path / 'absent.db'}\n"


class _TextRaises(Exception):  # noqa: N818 -- a stand-in for a hostile exception
    def __str__(self) -> str:
        msg = "hostile text"
        raise RuntimeError(msg)


class TestWhatTheLoadRaisesIsDescribedOrPropagated:
    @staticmethod
    def _failing_load(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> None:
        def load_config(_path: object) -> object:
            raise error

        monkeypatch.setattr("engrava.config.load_config", load_config)

    def test_an_exception_whose_text_raises_is_described_with_the_placeholder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = tmp_path / "engrava.yaml"
        self._failing_load(monkeypatch, _TextRaises())

        result = _invoke("snapshot", tmp_path, config)

        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert result.exit_code == 1
        assert result.stderr == f"snapshot: {config}: unexpected _TextRaises: <str() raised>\n"

    def test_an_exception_whose_text_reads_a_damaged_record_is_reported_as_that_record(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        damaged = CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",))

        class Reads(Exception):  # noqa: N818
            def __str__(self) -> str:
                raise damaged

        config = tmp_path / "engrava.yaml"
        self._failing_load(monkeypatch, Reads())

        result = _invoke("snapshot", tmp_path, config)

        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert result.exit_code == 1
        assert result.stderr == f"snapshot: {config}: corrupt_record: {damaged}\n"

    def test_a_corrupt_record_error_from_the_load_is_reported_under_its_own_kind(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        damaged = CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",))
        config = tmp_path / "engrava.yaml"
        self._failing_load(monkeypatch, damaged)

        result = _invoke("snapshot", tmp_path, config)

        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert result.exit_code == 1
        assert result.stderr == f"snapshot: {config}: corrupt_record: {damaged}\n"
        assert result.stdout == ""

    def test_a_system_exit_from_the_load_propagates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._failing_load(monkeypatch, SystemExit(7))

        result = _invoke("snapshot", tmp_path, tmp_path / "engrava.yaml")

        assert result.exit_code == 7
        assert result.output == ""

    def test_a_keyboard_interrupt_from_the_load_is_not_converted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._failing_load(monkeypatch, KeyboardInterrupt())

        result = _invoke("snapshot", tmp_path, tmp_path / "engrava.yaml")

        assert result.exit_code == 1
        assert result.stderr == "\nAborted!\n"  # click prints a blank line, then the notice
        assert result.stdout == ""
