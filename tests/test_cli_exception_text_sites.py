"""The CLI's messages read an exception through the guarded helper, and read as before.

Each case raises the same kind of exception at one site twice: an ordinary one, whose
message must be exactly what an f-string interpolation gave, and one whose ``__str__``
raises, whose message carries the fixed placeholder instead of the command failing
somewhere else.
"""

from __future__ import annotations

import asyncio
import json
import struct
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple, NoReturn, TypeVar

import click
import pytest
from click.testing import CliRunner, Result
from pydantic import ValidationError

from engrava import ConfigError, CorruptRecordError, SqliteEngravaCore
from engrava.cli import main as cli_main
from engrava.cli import memory_commands
from engrava.cli.main import cli
from engrava.cli.snapshot_records import TableRecord, parse_snapshot_record
from engrava.domain.exceptions import SchemaVersionError
from engrava.domain.models.embedding import EmbeddingRecord
from engrava.infrastructure.service_manager import EngravaManager
from engrava.infrastructure.sqlite.core.restore_epoch import MalformedRestoreEpochError
from engrava.mindql.parser import MindQLParseError
from tests.test_snapshot_records import _embedding_line, _minimal_thought_data, _thought_line

PLACEHOLDER = "<str() raised>"

E = TypeVar("E", bound=BaseException)


def _hostile(base: type[E], *args: object) -> E:
    """Build an instance of a subclass of ``base`` whose ``__str__`` raises."""

    class HostileError(base):  # type: ignore[valid-type, misc]
        def __str__(self) -> str:
            msg = "hostile text"
            raise RuntimeError(msg)

    return HostileError(*args)  # type: ignore[no-any-return]


def _database(tmp_path: Path) -> Path:
    db = tmp_path / "m.db"
    assert CliRunner().invoke(cli, ["--db", str(db), "migrate"]).exit_code == 0
    return db


def _raising(exc: BaseException) -> Callable[..., NoReturn]:
    def raise_it(*_args: object, **_kwargs: object) -> NoReturn:
        raise exc

    return raise_it


def _raising_async(exc: BaseException) -> Callable[..., object]:
    async def raise_it(*_args: object, **_kwargs: object) -> NoReturn:
        raise exc

    return raise_it


def _empty_snapshot(tmp_path: Path) -> Path:
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    return path


# Each trigger raises ``exc`` at one site and returns the command's result. The template
# is the message the site writes around the exception's text.
def _parse_error(tmp_path: Path, mp: pytest.MonkeyPatch, exc: BaseException) -> Result:
    db = _database(tmp_path)
    mp.setattr("engrava.mindql.parser.parse", _raising(exc))
    return CliRunner().invoke(cli, ["--db", str(db), "query", "x"])


def _query_error(tmp_path: Path, mp: pytest.MonkeyPatch, exc: BaseException) -> Result:
    db = _database(tmp_path)
    mp.setattr(SqliteEngravaCore, "execute_mindql", _raising_async(exc))
    return CliRunner().invoke(cli, ["--db", str(db), "query", "COUNT thoughts"])


def _service_name(tmp_path: Path, mp: pytest.MonkeyPatch, exc: BaseException) -> Result:
    mp.setattr("engrava.config._validate_service_name", _raising(exc))
    return CliRunner().invoke(cli, ["--db", str(tmp_path / "x.db"), "snapshot", "--service", "s"])


def _restore_service(tmp_path: Path, mp: pytest.MonkeyPatch, exc: BaseException) -> Result:
    mp.setattr(EngravaManager, "get_store", _raising_async(exc))
    snapshot = _empty_snapshot(tmp_path)
    args = ["--db", str(tmp_path / "s.db"), "restore", "-i", str(snapshot), "--service", "svc"]
    return CliRunner().invoke(cli, args)


def _restore_provider(tmp_path: Path, mp: pytest.MonkeyPatch, exc: BaseException) -> Result:
    mp.setattr(cli_main, "resolve_embedding_provider", _raising(exc))
    snapshot = _empty_snapshot(tmp_path)
    args = ["--db", str(tmp_path / "s.db"), "restore", "-i", str(snapshot), "--re-embed"]
    return CliRunner().invoke(cli, args)


def _migrate(tmp_path: Path, mp: pytest.MonkeyPatch, exc: BaseException) -> Result:
    mp.setattr(SqliteEngravaCore, "ensure_schema", _raising_async(exc))
    return CliRunner().invoke(cli, ["--db", str(tmp_path / "n.db"), "migrate"])


def _load_config(tmp_path: Path, mp: pytest.MonkeyPatch, exc: BaseException) -> Result:
    mp.setattr("engrava.config.load_config", _raising(exc))
    config = tmp_path / "engrava.yaml"
    config.write_text("{}\n", encoding="utf-8")
    return CliRunner().invoke(
        cli, ["--db", str(tmp_path / "x.db"), "--config", str(config), "snapshot"]
    )


_Trigger = Callable[[Path, pytest.MonkeyPatch, BaseException], Result]


class _Site(NamedTuple):
    trigger: _Trigger
    exception: type[BaseException]
    leading_args: tuple[object, ...]
    template: str

    def exception_with(self, text: str) -> BaseException:
        return self.exception(*self.leading_args, text)

    def hostile(self) -> BaseException:
        return _hostile(self.exception, *self.leading_args, "unused")


_SITES = {
    "parse-error": _Site(_parse_error, MindQLParseError, (), "Parse error: {}\n"),
    "query-error": _Site(_query_error, MindQLParseError, (), "Query error: {}\n"),
    "service-name": _Site(_service_name, ConfigError, (), "Error: Invalid --service value: {}\n"),
    "restore-service": _Site(
        _restore_service,
        ConfigError,
        (),
        "Error: Cannot initialize service 'svc' from the configured embedding provider: {}\n",
    ),
    "restore-provider": _Site(
        _restore_provider,
        ConfigError,
        (),
        "Error: Cannot initialize the configured embedding provider: {}\n",
    ),
    "migrate": _Site(_migrate, SchemaVersionError, (99, "newer_than_head"), "{}\n"),
    "load-config": _Site(_load_config, ConfigError, (), "Error: {}\n"),
}


@pytest.fixture(params=list(_SITES), ids=list(_SITES))
def site(request: pytest.FixtureRequest) -> _Site:
    return _SITES[request.param]


class TestEachSiteReadsTheExceptionThroughTheHelper:
    def test_an_ordinary_exception_reads_exactly_as_before(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: _Site
    ) -> None:
        result = site.trigger(tmp_path, monkeypatch, site.exception_with("the message"))

        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert result.exit_code == 1
        assert result.stderr == site.template.format("the message")

    def test_an_exception_whose_text_raises_gets_the_placeholder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: _Site
    ) -> None:
        result = site.trigger(tmp_path, monkeypatch, site.hostile())

        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert result.exit_code == 1
        assert result.stderr == site.template.format(PLACEHOLDER)


class TestTheRestoreEpochMessage:
    @staticmethod
    def _message(mp: pytest.MonkeyPatch, exc: BaseException) -> str:
        mp.setattr(cli_main, "read_restore_epoch", _raising_async(exc))
        with pytest.raises(click.ClickException) as caught:
            asyncio.run(cli_main._read_restore_epoch(None))
        return caught.value.message

    def test_an_ordinary_exception_reads_exactly_as_before(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exc = MalformedRestoreEpochError("restore epoch is not an int")

        assert self._message(monkeypatch, exc) == "restore epoch is not an int"

    def test_an_exception_whose_text_raises_gets_the_placeholder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exc = _hostile(MalformedRestoreEpochError, "unused")

        assert self._message(monkeypatch, exc) == PLACEHOLDER


def _embedding_snapshot(tmp_path: Path) -> tuple[Path, str]:
    """A snapshot whose embedding line (line 2) declares 384 dimensions for a 16-byte blob."""
    blob = struct.pack("4f", 0.1, 0.2, 0.3, 0.4)
    line = _embedding_line("e-bad-dim", "t-bad-dim", "model-F", 384, blob)
    snapshot = tmp_path / "snap.jsonl"
    snapshot.write_text(
        _thought_line(_minimal_thought_data("t-bad-dim")) + "\n" + line + "\n", encoding="utf-8"
    )
    return snapshot, line


class TestTheInvalidEmbeddingRecordMessage:
    def test_a_known_validation_error_reads_exactly_as_before(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        known = ValidationError.from_exception_data(
            "EmbeddingRecord",
            [
                {
                    "type": "value_error",
                    "loc": ("dimension",),
                    "input": 384,
                    "ctx": {"error": ValueError("a known failure")},
                }
            ],
        )
        monkeypatch.setattr("engrava.domain.models.embedding.EmbeddingRecord", _raising(known))
        snapshot, _line = _embedding_snapshot(tmp_path)

        result = CliRunner().invoke(
            cli, ["--db", str(tmp_path / "t.db"), "restore", "-i", str(snapshot)]
        )

        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert result.exit_code == 1
        assert result.stderr == f"Error: Snapshot line 2 has an invalid embedding record: {known}\n"

    def test_the_real_validation_error_reads_exactly_as_the_same_call_gives_it(
        self, tmp_path: Path
    ) -> None:
        snapshot, line = _embedding_snapshot(tmp_path)
        record = parse_snapshot_record(line, line_number=2)
        assert isinstance(record, TableRecord)
        _sql, values = record.to_insert()
        keys = (
            "embedding_id",
            "owner_type",
            "owner_id",
            "model_name",
            "dimension",
            "vector_blob",
            "created_at",
        )
        with pytest.raises(ValidationError) as expected:
            EmbeddingRecord(**dict(zip(keys, values, strict=True)))

        result = CliRunner().invoke(
            cli, ["--db", str(tmp_path / "t.db"), "restore", "-i", str(snapshot)]
        )

        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert result.exit_code == 1
        assert result.stderr == (
            f"Error: Snapshot line 2 has an invalid embedding record: {expected.value}\n"
        )


class TestTheMetadataMessages:
    @pytest.mark.parametrize(
        ("validator", "prefix"),
        [
            ("_validate_metadata", "remember: --meta is invalid: "),
            ("_validate_thought_scope", "remember: --meta scope is invalid: "),
        ],
        ids=["metadata", "scope"],
    )
    @pytest.mark.parametrize("hostile", [False, True], ids=["ordinary", "hostile"])
    def test_the_message_carries_the_exceptions_text(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        validator: str,
        prefix: str,
        *,
        hostile: bool,
    ) -> None:
        exc = _hostile(ValueError, "unused") if hostile else ValueError("the message")
        monkeypatch.setattr(memory_commands, validator, _raising(exc))
        db = tmp_path / "m.db"

        result = CliRunner().invoke(cli, ["--db", str(db), "remember", "hi", "--json"])

        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert result.exit_code == 2
        assert json.loads(result.stderr) == {
            "schema": "engrava.cli.error.v1",
            "error": "invalid_metadata",
            "message": prefix + (PLACEHOLDER if hostile else "the message"),
        }


def _stored_record_error() -> CorruptRecordError:
    return CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",))


class TestTheCorruptRecordReporters:
    def test_the_command_reporter_reads_the_fixed_text_as_before(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exc = _stored_record_error()

        with pytest.raises(SystemExit):
            cli_main._report_corrupt_record(exc, command="info", db_path=tmp_path / "a.db")

        assert capsys.readouterr().err == f"info: {tmp_path / 'a.db'}: corrupt_record: {exc}\n"

    def test_the_discovery_handler_reads_the_fixed_text_as_before(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exc = _stored_record_error()
        monkeypatch.setattr(cli_main, "_discover_extension_commands", _raising(exc))
        group = cli_main._ExtensionAwareGroup(name="engrava")

        with pytest.raises(click.ClickException) as caught:
            group._register_extension_commands()

        assert caught.value.message == f"corrupt_record: {exc}"

    @pytest.mark.parametrize("named", [False, True], ids=["no-database", "database"])
    def test_the_memory_verb_reporter_reads_the_fixed_text_as_before(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], *, named: bool
    ) -> None:
        exc = _stored_record_error()
        database = memory_commands._ResolvedDatabasePath()
        database.path = tmp_path / "x.db" if named else None

        with pytest.raises(SystemExit):
            memory_commands._exit_on_corrupt_record(
                exc, command="remember", database=database, as_json=False
            )

        where = f"{database.path}: " if named else ""
        assert capsys.readouterr().err == f"remember: {where}{exc}\n"

    def test_a_hostile_text_gets_the_placeholder_at_the_memory_verb_reporter(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        hostile = _hostile(CorruptRecordError, "thought", "t-1")
        monkeypatch.setattr(memory_commands.uuid, "uuid4", _raising(hostile))
        db = tmp_path / "m.db"

        result = CliRunner().invoke(cli, ["--db", str(db), "remember", "hi", "--json"])

        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert result.exit_code == 1
        error = {
            "schema": "engrava.cli.error.v1",
            "error": "corrupt_record",
            "message": f"remember: {db}: {PLACEHOLDER}",
        }
        assert result.stderr == f"Created database: {db}\n{json.dumps(error)}\n"
