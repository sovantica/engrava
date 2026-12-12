"""A damaged record read by extension code is raised, whatever loads that code.

``resolve_hooks``, ``resolve_manifests``, ``compose_dreaming_consolidator``,
``discover_manifests`` (strict and lenient), the CLI's two discovery functions and the LLM
judge wrapper all call code they do not own and turn an ordinary failure into their own error
(or a log line and a skip). A ``CorruptRecordError`` from that code is not an ordinary failure:
it propagates as itself, for a synchronous factory, an entry point, a module that reads the
store when it is imported and a lazy module attribute. Controls: an ordinary failure keeps its
wrapping, and the lenient skip.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
from collections import defaultdict
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final

import click
import pytest
from click.testing import CliRunner

from engrava import CorruptRecordError, DreamingConfig, SqliteEngravaCore
from engrava._composition import compose_dreaming_consolidator
from engrava.benchmarks.longmemeval.evaluate import LLMJudgeError, evaluate_llm
from engrava.cli import main as cli_main
from engrava.cli import memory_commands
from engrava.cli.exception_reporting import _describe_exception, _describe_for_log
from engrava.config import ConfigError, resolve_hooks, resolve_manifests
from engrava.infrastructure import extension_discovery
from engrava.infrastructure.service_manager import EngravaManager
from engrava.infrastructure.sqlite.engrava_core import _describe_ttl_value
from tests import _corrupt_record_callbacks as callbacks
from tests._corrupt_record_support import (
    SENTINEL,
    THOUGHT_DAMAGES,
    RecordingHandler,
    damage_thought,
    new_store,
    open_connection,
    thought,
)
from tests.test_cli_exception_text import _CorruptRaisesInterruptError, _nested

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, ItemsView, Iterator, KeysView
    from pathlib import Path

_DAMAGE = next(d for d in THOUGHT_DAMAGES if d.name == "top-level-array")
_CALLBACKS = "tests._corrupt_record_callbacks"
_module_numbers = itertools.count()


@pytest.fixture(params=[False, True], ids=["journal-off", "journal-on"])
def journaling(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


@pytest.fixture
def damaged_db(tmp_path: Path, journaling: bool, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A database file whose thought ``template`` is damaged; ``callbacks.DB_PATH`` names it."""
    path = tmp_path / "damaged.db"

    async def build() -> None:
        conn = await open_connection(path)
        try:
            store = await new_store(conn, journaling=journaling)
            await store.create_thought(thought("template"))
            await damage_thought(conn, "template", _DAMAGE)
        finally:
            await conn.close()

    asyncio.run(build())
    monkeypatch.setattr(callbacks, "DB_PATH", str(path))
    return path


def _module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str) -> str:
    """Write a module that reads the damaged record as the source says; return its name."""
    name = f"_corrupt_record_ext_{next(_module_numbers)}"
    (tmp_path / f"{name}.py").write_text(
        f"from tests import _corrupt_record_callbacks as cb\n{source}\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    return name


class TestConfigFactories:
    def test_a_hooks_class_that_reads_a_damaged_record_raises_it(self, damaged_db: Path) -> None:
        with pytest.raises(CorruptRecordError) as caught:
            resolve_hooks(f"{_CALLBACKS}.HooksReadingDamagedRecord")

        assert caught.value.record_id == "template"
        assert SENTINEL not in str(caught.value)

    def test_a_hooks_class_that_fails_keeps_its_config_error(self, damaged_db: Path) -> None:
        with pytest.raises(ConfigError, match="plain failure"):
            resolve_hooks(f"{_CALLBACKS}.HooksThatFail")

    def test_a_manifest_factory_that_reads_a_damaged_record_raises_it(
        self, damaged_db: Path
    ) -> None:
        with pytest.raises(CorruptRecordError):
            resolve_manifests([f"{_CALLBACKS}:manifest_reading_damaged_record"])

    def test_a_manifest_factory_that_fails_keeps_its_config_error(self, damaged_db: Path) -> None:
        with pytest.raises(ConfigError, match="plain failure"):
            resolve_manifests([f"{_CALLBACKS}:manifest_that_fails"])

    def test_a_dreaming_factory_that_reads_a_damaged_record_raises_it(
        self, damaged_db: Path
    ) -> None:
        config = DreamingConfig(
            enabled=True, implementation=f"{_CALLBACKS}.dreaming_reading_damaged_record"
        )

        with pytest.raises(CorruptRecordError):
            compose_dreaming_consolidator(config)

    def test_a_dreaming_factory_that_fails_keeps_its_config_error(self, damaged_db: Path) -> None:
        config = DreamingConfig(enabled=True, implementation=f"{_CALLBACKS}.dreaming_that_fails")

        with pytest.raises(ConfigError, match="plain failure"):
            compose_dreaming_consolidator(config)


class TestImportAndLazyExport:
    def test_a_module_that_reads_the_store_when_imported_raises_it(
        self, damaged_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        name = _module(tmp_path, monkeypatch, "cb.read_damaged_record()")

        with pytest.raises(CorruptRecordError):
            compose_dreaming_consolidator(
                DreamingConfig(enabled=True, implementation=f"{name}.Factory")
            )

    def test_a_lazy_attribute_that_reads_the_store_raises_it(
        self, damaged_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        name = _module(
            tmp_path, monkeypatch, "def __getattr__(attr):\n    cb.read_damaged_record()\n"
        )

        with pytest.raises(CorruptRecordError):
            compose_dreaming_consolidator(
                DreamingConfig(enabled=True, implementation=f"{name}.Factory")
            )
        with pytest.raises(CorruptRecordError):
            resolve_hooks(f"{name}.Hooks")
        with pytest.raises(CorruptRecordError):
            resolve_manifests([f"{name}:MANIFEST"])

    def test_a_missing_attribute_keeps_its_config_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        name = _module(tmp_path, monkeypatch, "")

        with pytest.raises(ConfigError, match="not found"):
            compose_dreaming_consolidator(
                DreamingConfig(enabled=True, implementation=f"{name}.Factory")
            )


def _entry_point(name: str, load: Callable[[], object]) -> SimpleNamespace:
    return SimpleNamespace(name=name, load=load)


class TestEntryPointDiscovery:
    @pytest.fixture
    def entry_points(self, monkeypatch: pytest.MonkeyPatch) -> list[SimpleNamespace]:
        points: list[SimpleNamespace] = []
        monkeypatch.setattr(extension_discovery, "entry_points", lambda **_kwargs: list(points))
        return points

    @pytest.mark.parametrize("strict", [True, False], ids=["strict", "lenient"])
    def test_an_entry_point_that_reads_a_damaged_record_raises_it(
        self, damaged_db: Path, entry_points: list[SimpleNamespace], strict: bool
    ) -> None:
        entry_points.append(_entry_point("reads", callbacks.manifest_reading_damaged_record))

        with pytest.raises(CorruptRecordError):
            extension_discovery.discover_manifests(strict=strict)

    def test_default_discovery_raises_instead_of_returning_an_empty_list(
        self,
        damaged_db: Path,
        entry_points: list[SimpleNamespace],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        entry_points.append(_entry_point("reads", callbacks.manifest_reading_damaged_record))

        with caplog.at_level(logging.WARNING), pytest.raises(CorruptRecordError):
            extension_discovery.discover_manifests()

        assert caplog.records == []  # nothing was logged away

    def test_an_ordinary_failure_is_still_a_config_error_when_strict(
        self, entry_points: list[SimpleNamespace]
    ) -> None:
        entry_points.append(_entry_point("fails", callbacks.manifest_that_fails))

        with pytest.raises(ConfigError, match="plain failure"):
            extension_discovery.discover_manifests(strict=True)

    def test_an_ordinary_failure_is_still_skipped_with_a_warning_when_lenient(
        self, entry_points: list[SimpleNamespace], caplog: pytest.LogCaptureFixture
    ) -> None:
        entry_points.append(_entry_point("fails", callbacks.manifest_that_fails))

        with caplog.at_level(logging.WARNING):
            assert extension_discovery.discover_manifests() == []

        assert [r.levelno for r in caplog.records] == [logging.WARNING]


_KIND: Final = "thought"


def _command(name: str, output: str | None = None) -> click.Command:
    """A click command that prints ``output`` (its name by default)."""
    text = name if output is None else output

    def run() -> None:
        click.echo(text)

    return click.Command(name, callback=run)


class _ObservingName(click.Command):
    """A command that inspects its group when its name is read, then fails or answers once.

    The first read happens while discovery reads names, after every entry point loaded
    and after the earlier command's name was read, so a group that registered that
    command live shows it here. With ``fail`` the first read raises after inspecting;
    otherwise it answers, and any later read raises.
    """

    def __init__(
        self,
        name: str,
        group: click.Group,
        seen: list[tuple[list[str], click.Command | None]],
        *,
        fail: bool,
    ) -> None:
        self._group = group
        self._seen = seen
        self._fail = fail
        self._reads = 0
        self._stored = name
        super().__init__(name, callback=lambda: click.echo(name))

    @property
    def name(self) -> str:
        self._reads += 1
        if self._reads > 1:
            msg = "the name was read again"
            raise RuntimeError(msg)
        self._seen.append(_view(self._group, disabled=True))
        self._seen.append(_view(self._group, disabled=False))
        if self._fail:
            raise CorruptRecordError(_KIND, "t-9")
        return self._stored

    @name.setter
    def name(self, value: str) -> None:
        self._stored = value


class _ClashingName(str):
    """A name that shares one hash with its peers and cannot be compared."""

    __slots__ = ()

    def __hash__(self) -> int:
        return 7

    def __eq__(self, other: object) -> bool:
        msg = "the name was compared"
        raise RuntimeError(msg)


class _AddsOnRead(click.Command):
    """A command whose name getter registers another command on the group first."""

    def __init__(self, name: str, group: click.Group, other: click.Command, as_name: str) -> None:
        self._stored = name
        self._group = group
        self._other = other
        self._as_name = as_name
        super().__init__(name, callback=lambda: click.echo(name))

    @property
    def name(self) -> str:
        self._group.add_command(self._other, self._as_name)
        return self._stored

    @name.setter
    def name(self, value: str) -> None:
        self._stored = value


class _ReadOnceName(click.Command):
    """A command whose name answers once; any later read raises."""

    def __init__(self, name: str, output: str) -> None:
        self._stored = name
        self._reads = 0
        super().__init__(name, callback=lambda: click.echo(output))

    @property
    def name(self) -> str:
        self._reads += 1
        if self._reads > 1:
            msg = "the name was read again"
            raise RuntimeError(msg)
        return self._stored

    @name.setter
    def name(self, value: str) -> None:
        self._stored = value


class _RecordingCommands(dict[str, click.Command]):
    """A command dict that records each read or write made through its methods."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def __iter__(self) -> Iterator[str]:
        self.calls.append("__iter__")
        return super().__iter__()

    def __contains__(self, key: object) -> bool:
        self.calls.append("__contains__")
        return super().__contains__(key)

    def __getitem__(self, key: str) -> click.Command:
        self.calls.append("__getitem__")
        return super().__getitem__(key)

    def __setitem__(self, key: str, value: click.Command) -> None:
        self.calls.append("__setitem__")
        super().__setitem__(key, value)

    def keys(self) -> KeysView[str]:
        self.calls.append("keys")
        return super().keys()

    def items(self) -> ItemsView[str, click.Command]:
        self.calls.append("items")
        return super().items()

    def update(self, *args: object, **kwargs: click.Command) -> None:
        self.calls.append("update")
        super().update(*args, **kwargs)  # type: ignore[arg-type]


def _damaged_entry_point() -> SimpleNamespace:
    def load() -> object:
        raise CorruptRecordError(_KIND, "t-9")

    return _entry_point("damaged", load)


def _view(group: click.Group, *, disabled: bool) -> tuple[list[str], click.Command | None]:
    """What the group shows for a first command, without starting a scan when disabled."""
    ctx = click.Context(group)
    ctx.meta[cli_main._DISABLE_EXTENSIONS_META_KEY] = disabled
    return group.list_commands(ctx), group.get_command(ctx, "first")


class TestCliDiscovery:
    @pytest.fixture
    def entry_points(self, monkeypatch: pytest.MonkeyPatch) -> list[SimpleNamespace]:
        points: list[SimpleNamespace] = []
        monkeypatch.setattr(cli_main, "entry_points", lambda **_kwargs: list(points))
        return points

    def test_mindql_discovery_raises_a_damaged_record(
        self, damaged_db: Path, entry_points: list[SimpleNamespace]
    ) -> None:
        entry_points.append(_entry_point("reads", callbacks.manifest_reading_damaged_record))

        with pytest.raises(CorruptRecordError):
            cli_main._load_mindql_extensions()

    def test_cli_discovery_raises_a_damaged_record(
        self, damaged_db: Path, entry_points: list[SimpleNamespace]
    ) -> None:
        entry_points.append(_entry_point("reads", callbacks.manifest_reading_damaged_record))

        with pytest.raises(CorruptRecordError):
            cli_main._discover_extension_commands()

    def test_the_group_reports_it_under_the_corrupt_record_kind(
        self, damaged_db: Path, entry_points: list[SimpleNamespace]
    ) -> None:
        """Discovery runs before any command, so the group is the boundary that reports it."""
        entry_points.append(_entry_point("reads", callbacks.manifest_reading_damaged_record))
        group = cli_main._ExtensionAwareGroup(name="engrava")

        with pytest.raises(click.ClickException) as caught:
            group._register_extension_commands()

        assert str(caught.value.message).startswith("corrupt_record: ")
        assert SENTINEL not in caught.value.message

    def test_ordinary_failures_are_still_logged_and_skipped(
        self, entry_points: list[SimpleNamespace], caplog: pytest.LogCaptureFixture
    ) -> None:
        entry_points.append(_entry_point("fails", callbacks.manifest_that_fails))

        with caplog.at_level(logging.WARNING):
            assert cli_main._load_mindql_extensions() == {}
            assert cli_main._discover_extension_commands() == []

        assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 2

    @pytest.fixture
    def scans(
        self, entry_points: list[SimpleNamespace], monkeypatch: pytest.MonkeyPatch
    ) -> list[int]:
        """One item per scan of the entry points, over the same list the tests fill."""
        calls: list[int] = []

        def counting(**_kwargs: object) -> list[SimpleNamespace]:
            calls.append(1)
            return list(entry_points)

        monkeypatch.setattr(cli_main, "entry_points", counting)
        return calls

    @staticmethod
    def _group() -> cli_main._ExtensionAwareGroup:
        return cli_main._ExtensionAwareGroup(name="engrava")

    @pytest.mark.parametrize("retry", ["help-first", "direct"])
    def test_a_failed_scan_is_retried_on_the_same_group(
        self, entry_points: list[SimpleNamespace], scans: list[int], retry: str
    ) -> None:
        group = self._group()
        runner = CliRunner()
        entry_points.append(_damaged_entry_point())

        failed = runner.invoke(group, ["--help"])

        assert failed.exit_code == 1
        assert "corrupt_record" in failed.output
        assert len(scans) == 1
        entry_points[:] = [_entry_point("good", lambda: _command("first"))]

        if retry == "help-first":
            listed = runner.invoke(group, ["--help"])
            assert listed.exit_code == 0
            assert "first" in listed.output
            invoked = runner.invoke(group, ["first"])
            assert (invoked.exit_code, invoked.output) == (0, "first\n")
            assert len(scans) == 2
        else:
            invoked = runner.invoke(group, ["first"])
            assert (invoked.exit_code, invoked.output) == (0, "first\n")
            assert len(scans) == 2

    def test_an_interrupt_while_discovery_reports_propagates_and_is_retried(
        self, entry_points: list[SimpleNamespace], scans: list[int]
    ) -> None:
        group = self._group()

        def interrupting() -> object:
            raise _nested(_CorruptRaisesInterruptError)

        entry_points.append(_entry_point("interrupts", interrupting))

        with pytest.raises(KeyboardInterrupt):
            group._register_extension_commands()
        entry_points[:] = [_entry_point("good", lambda: _command("first"))]
        group._register_extension_commands()

        assert len(scans) == 2
        assert "first" in group.commands

    def test_an_entry_point_that_lists_the_group_while_loading_is_loaded_once(
        self, entry_points: list[SimpleNamespace], scans: list[int]
    ) -> None:
        group = self._group()
        seen: list[list[str]] = []

        def load() -> click.Command:
            ctx = click.Context(group)
            seen.append(group.list_commands(ctx))
            return _command("first")

        entry_points.append(_entry_point("lists", load))

        enabled, command = _view(group, disabled=False)

        assert len(scans) == 1
        assert seen == [[]]
        assert enabled == ["first"]
        assert command is not None
        disabled, hidden = _view(group, disabled=True)
        assert (disabled, hidden) == ([], None)

    def test_a_failing_registration_publishes_nothing_until_the_scan_succeeds(
        self, entry_points: list[SimpleNamespace], scans: list[int]
    ) -> None:
        group = self._group()
        seen: list[tuple[list[str], click.Command | None]] = []
        entry_points.extend(
            [
                _entry_point("one", lambda: _command("first")),
                _entry_point("two", lambda: _ObservingName("second", group, seen, fail=True)),
            ]
        )

        with pytest.raises(CorruptRecordError):
            group._register_extension_commands()

        assert seen == [([], None), ([], None)]
        assert group.commands == {}
        assert group._extension_command_names == frozenset()
        seen.clear()
        entry_points[1] = _entry_point(
            "two", lambda: _ObservingName("second", group, seen, fail=False)
        )
        group._register_extension_commands()

        assert seen == [([], None), ([], None)]
        assert len(scans) == 2
        assert set(group.commands) == {"first", "second"}
        disabled = click.Context(group)
        disabled.meta[cli_main._DISABLE_EXTENSIONS_META_KEY] = True
        assert group.list_commands(disabled) == []
        assert group.get_command(disabled, "first") is None
        assert group.get_command(disabled, "second") is None

    def test_publication_runs_no_extension_code_on_the_names(
        self, entry_points: list[SimpleNamespace], scans: list[int]
    ) -> None:
        group = self._group()
        group.add_command(_command("builtin"))
        entry_points.extend(
            [
                _entry_point("a", lambda: _command(_ClashingName("alpha"))),
                _entry_point("b", lambda: _command(_ClashingName("bravo"))),
            ]
        )

        group._register_extension_commands()

        assert set(group.commands) == {"builtin", "alpha", "bravo"}
        assert group._extension_command_names == frozenset({"alpha", "bravo"})
        disabled = click.Context(group)
        disabled.meta[cli_main._DISABLE_EXTENSIONS_META_KEY] = True
        assert group.list_commands(disabled) == ["builtin"]

    def test_a_command_registered_while_the_scan_runs_keeps_its_name(
        self, entry_points: list[SimpleNamespace], scans: list[int]
    ) -> None:
        group = self._group()
        builtin = _command("same", "builtin")
        entry_points.extend(
            [
                _entry_point("a", lambda: _command("same", "extension")),
                _entry_point("b", lambda: _AddsOnRead("other", group, builtin, "same")),
            ]
        )

        group._register_extension_commands()

        enabled = click.Context(group)
        disabled = click.Context(group)
        disabled.meta[cli_main._DISABLE_EXTENSIONS_META_KEY] = True
        assert group.get_command(enabled, "same") is builtin
        assert group.get_command(disabled, "same") is builtin
        assert group._extension_command_names == frozenset({"other"})
        assert group.get_command(disabled, "other") is None

    @pytest.mark.parametrize("scan_has_extension", [False, True], ids=["empty", "nonempty"])
    def test_a_group_sharing_the_registry_keeps_seeing_the_same_commands(
        self, entry_points: list[SimpleNamespace], scans: list[int], scan_has_extension: bool
    ) -> None:
        cli = self._group()
        other = click.Group(name="other", commands=cli.commands)
        if scan_has_extension:
            entry_points.append(_entry_point("good", lambda: _command("first")))

        cli._register_extension_commands()
        other.add_command(_command("later"))

        runner = CliRunner()
        assert other.commands is cli.commands
        assert runner.invoke(cli, ["later"]).output == "later\n"
        if scan_has_extension:
            assert "first" in other.commands
            assert runner.invoke(other, ["first"]).output == "first\n"

    @pytest.mark.parametrize("scan_has_extension", [False, True], ids=["empty", "nonempty"])
    @pytest.mark.parametrize("register_through", ["extension-aware", "ordinary"])
    def test_a_supplied_dict_stays_the_registry_of_both_groups(
        self,
        entry_points: list[SimpleNamespace],
        scans: list[int],
        scan_has_extension: bool,
        register_through: str,
    ) -> None:
        shared: dict[str, click.Command] = {}
        cli = cli_main._ExtensionAwareGroup(name="engrava", commands=shared)
        other = click.Group(name="other", commands=shared)
        if scan_has_extension:
            entry_points.append(_entry_point("good", lambda: _command("first")))
        runner = CliRunner()

        assert runner.invoke(cli, ["--help"]).exit_code == 0
        registrar = cli if register_through == "extension-aware" else other
        registrar.add_command(_command("later"))

        assert len(scans) == 1
        expected = ["first", "later"] if scan_has_extension else ["later"]
        for group in (cli, other):
            for name in expected:
                assert runner.invoke(group, [name]).output == f"{name}\n"
        assert sorted(shared) == expected
        assert cli.commands is shared
        assert other.commands is shared

    def test_commands_reassigned_to_a_plain_dict_before_discovery_still_work(
        self, entry_points: list[SimpleNamespace], scans: list[int]
    ) -> None:
        cli = self._group()
        replacement: dict[str, click.Command] = {"builtin": _command("builtin")}
        cli.commands = replacement
        entry_points.append(_entry_point("good", lambda: _command("first")))
        runner = CliRunner()

        listed = runner.invoke(cli, ["--help"])

        assert listed.exit_code == 0
        assert "first" in listed.output
        assert cli.commands is replacement
        assert sorted(replacement) == ["builtin", "first"]
        assert runner.invoke(cli, ["first"]).output == "first\n"

    def test_the_registry_still_copies_after_a_scan(
        self, entry_points: list[SimpleNamespace], scans: list[int]
    ) -> None:
        cli = self._group()
        builtin = _command("builtin")
        cli.add_command(builtin)
        first = _command("first")
        entry_points.append(_entry_point("good", lambda: first))
        cli._register_extension_commands()

        copied = cli.commands.copy()  # type: ignore[attr-defined]

        assert copied == {"builtin": builtin, "first": first}
        assert copied is not cli.commands

    def test_an_empty_scan_leaves_the_registry_untouched(
        self, entry_points: list[SimpleNamespace], scans: list[int]
    ) -> None:
        supplied = _RecordingCommands()
        cli = cli_main._ExtensionAwareGroup(name="engrava", commands=supplied)
        supplied.calls.clear()

        cli._register_extension_commands()

        assert len(scans) == 1
        assert supplied.calls == []
        assert cli._extension_commands_loaded
        assert cli.commands is supplied

    def test_a_disabled_lookup_of_a_missing_name_reads_a_supplied_mapping_as_click_does(
        self, entry_points: list[SimpleNamespace], scans: list[int]
    ) -> None:
        supplied: defaultdict[str, click.Command] = defaultdict(lambda: _command("made"))
        cli = cli_main._ExtensionAwareGroup(name="engrava", commands=supplied)
        disabled = click.Context(cli)
        disabled.meta[cli_main._DISABLE_EXTENSIONS_META_KEY] = True

        assert cli.get_command(disabled, "missing") is None
        assert dict(supplied) == {}
        assert scans == []

    @pytest.mark.parametrize("chain", [False, True], ids=["plain", "chain"])
    def test_an_empty_name_is_read_once(
        self, entry_points: list[SimpleNamespace], scans: list[int], chain: bool
    ) -> None:
        group = cli_main._ExtensionAwareGroup(name="engrava", chain=chain)
        entry_points.append(_entry_point("empty", lambda: _ReadOnceName("", "ran")))

        result = CliRunner().invoke(group, [""])

        assert (result.exit_code, result.output) == (0, "ran\n")
        assert len(scans) == 1

    def test_a_command_returned_twice_has_its_name_read_once(
        self,
        entry_points: list[SimpleNamespace],
        scans: list[int],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        group = self._group()
        command = _ReadOnceName("demo", "ran")

        def factory() -> list[click.Command]:
            return [command, command]

        entry_points.append(_entry_point("twice", lambda: factory))

        with caplog.at_level(logging.WARNING, logger="engrava.cli.main"):
            result = CliRunner().invoke(group, ["demo"])

        assert (result.exit_code, result.output) == (0, "ran\n")
        assert len(scans) == 1
        assert group._extension_command_names == frozenset({"demo"})
        assert ["already registered" in r.getMessage() for r in caplog.records] == [True]

    def test_a_nested_group_in_chain_mode_fails_the_scan_and_the_retry_succeeds(
        self, entry_points: list[SimpleNamespace], scans: list[int]
    ) -> None:
        group = cli_main._ExtensionAwareGroup(name="engrava", chain=True)
        entry_points.append(_entry_point("nested", lambda: click.Group("inner")))

        with pytest.raises(RuntimeError, match="chain mode"):
            group._register_extension_commands()

        assert dict(group.commands) == {}
        assert not group._extension_commands_loaded
        entry_points[:] = [_entry_point("good", lambda: _command("first"))]
        group._register_extension_commands()

        assert len(scans) == 2
        assert set(group.commands) == {"first"}

    def test_name_collisions_resolve_as_before_after_a_failed_scan(
        self, entry_points: list[SimpleNamespace], scans: list[int]
    ) -> None:
        group = self._group()
        builtin = _command("builtin")
        group.add_command(builtin)
        entry_points.append(_damaged_entry_point())
        with pytest.raises(click.ClickException):
            group._register_extension_commands()
        winner = _command("same", "winner")
        entry_points[:] = [
            _entry_point("a", lambda: winner),
            _entry_point("b", lambda: _command("same", "loser")),
            _entry_point("c", lambda: _command("builtin", "impostor")),
        ]
        group._register_extension_commands()

        enabled = click.Context(group)
        assert group.get_command(enabled, "builtin") is builtin
        assert group.get_command(enabled, "same") is winner
        disabled = click.Context(group)
        disabled.meta[cli_main._DISABLE_EXTENSIONS_META_KEY] = True
        assert group.get_command(disabled, "builtin") is builtin
        assert group.get_command(disabled, "same") is None
        assert group.list_commands(disabled) == ["builtin"]

    def test_two_successful_help_invocations_scan_once(
        self, entry_points: list[SimpleNamespace], scans: list[int]
    ) -> None:
        group = self._group()
        runner = CliRunner()
        entry_points.append(_entry_point("good", lambda: _command("first")))

        first = runner.invoke(group, ["--help"])
        second = runner.invoke(group, ["--help"])

        assert (first.exit_code, second.exit_code) == (0, 0)
        assert len(scans) == 1


class TestTheJudge:
    @pytest.fixture
    async def store(self, journaling: bool) -> AsyncIterator[SqliteEngravaCore]:
        conn = await open_connection()
        store = await new_store(conn, journaling=journaling)
        await store.create_thought(thought("template"))
        await damage_thought(conn, "template", _DAMAGE)
        yield store
        await conn.close()

    async def test_a_judge_that_reads_a_damaged_record_raises_it_not_llm_judge_error(
        self, store: SqliteEngravaCore
    ) -> None:
        class Reading:
            async def judge(self, *, system: str, user: str) -> str:
                await store.get_thought("template")
                return "YES"

        with pytest.raises(CorruptRecordError) as caught:
            await evaluate_llm("answer", ["context"], "question", judge=Reading())

        assert not isinstance(caught.value, LLMJudgeError)
        assert caught.value.record_id == "template"

    async def test_an_ordinary_judge_failure_is_still_an_llm_judge_error(
        self, store: SqliteEngravaCore
    ) -> None:
        class Failing:
            async def judge(self, *, system: str, user: str) -> str:
                msg = "plain failure"
                raise RuntimeError(msg)

        with pytest.raises(LLMJudgeError, match="plain failure"):
            await evaluate_llm("answer", ["context"], "question", judge=Failing())


class _BodyError(Exception):
    """The exception of a ``with`` body, for the close that fails behind it."""


class _ReadingError(Exception):
    """An exception whose text reads the damaged record, as a caller's exception might."""

    def __str__(self) -> str:
        callbacks.read_damaged_record()
        return "never reached"


class _ReadingInt(int):
    """An int subclass whose ``bit_length`` reads the damaged record."""

    def bit_length(self) -> int:
        callbacks.read_damaged_record()
        return 1


class TestFormattingCallerValues:
    def test_a_ttl_value_whose_bit_length_reads_a_damaged_record_raises_it(
        self, damaged_db: Path
    ) -> None:
        with pytest.raises(CorruptRecordError) as caught:
            _describe_ttl_value(_ReadingInt(5))

        assert caught.value.record_id == "template"

    def test_an_ordinary_unprintable_ttl_value_keeps_its_fixed_text(self) -> None:
        class Unprintable(int):
            def bit_length(self) -> int:
                msg = "plain failure"
                raise RuntimeError(msg)

        assert _describe_ttl_value(Unprintable(5)) == "an unprintable value"

    def test_describing_an_exception_whose_text_reads_a_damaged_record_raises_it(
        self, damaged_db: Path
    ) -> None:
        with pytest.raises(CorruptRecordError) as caught:
            _describe_exception(_ReadingError())

        assert caught.value.record_id == "template"

    def test_an_exception_whose_text_fails_ordinarily_keeps_the_placeholder(self) -> None:
        class Failing(Exception):  # noqa: N818
            def __str__(self) -> str:
                msg = "plain failure"
                raise RuntimeError(msg)

        assert _describe_exception(Failing()) == "Failing: <str() raised>"

    def test_a_log_line_carries_the_kind_and_fixed_text_instead(self, damaged_db: Path) -> None:
        described = _describe_for_log(_ReadingError())

        assert described.startswith("corrupt_record: stored thought 'template'")
        assert SENTINEL not in described

    def test_the_command_boundary_reports_it_under_the_corrupt_record_kind(
        self, damaged_db: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        async def failing() -> None:
            raise _ReadingError

        with pytest.raises(SystemExit) as caught:
            cli_main._run_command(failing(), command="info", db_path=None)

        assert caught.value.code == 1
        error = capsys.readouterr().err
        assert error.startswith("info: corrupt_record: stored thought 'template'")
        assert "unexpected" not in error
        assert SENTINEL not in error

    def test_the_memory_verb_boundary_reports_it_under_the_corrupt_record_kind(
        self, damaged_db: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with (
            pytest.raises(SystemExit) as caught,
            memory_commands._error_boundary(as_json=True, command="remember"),
        ):
            raise _ReadingError

        assert caught.value.code == 1
        captured = capsys.readouterr()
        envelope = json.loads(captured.out or captured.err)
        assert envelope["error"] == "corrupt_record"
        assert "unexpected" not in captured.out + captured.err
        assert SENTINEL not in captured.out + captured.err


class _FlushReadsTemplate(SqliteEngravaCore):
    """A store whose flush of access counts (overridable) reads the damaged record."""

    async def flush_access_buffer(self) -> int:
        await self.get_thought("template")
        return 0


class _CloseReadsTemplate(SqliteEngravaCore):
    """A store whose close (overridable) reads the damaged record first."""

    async def close(self) -> None:
        await self.get_thought("template")
        await super().close()


class TestCloseCleanup:
    async def _damaged(
        self, cls: type[SqliteEngravaCore], journaling: bool, **options: object
    ) -> SqliteEngravaCore:
        conn = await open_connection()
        boot = await new_store(conn, journaling=journaling)
        await boot.create_thought(thought("template"))
        await damage_thought(conn, "template", _DAMAGE)
        store = cls(conn, journal_enabled=journaling, **options)  # type: ignore[arg-type]
        store._owns_connection = True  # the test closes the connection through the store
        await store._probe_fts()
        return store

    async def test_a_flush_override_that_reads_a_damaged_record_is_raised_after_the_close(
        self, journaling: bool
    ) -> None:
        store = await self._damaged(_FlushReadsTemplate, journaling, access_tracking_enabled=True)
        conn = store._db

        with pytest.raises(CorruptRecordError) as caught:
            await store.close()

        assert caught.value.record_id == "template"
        assert SENTINEL not in str(caught.value)
        with pytest.raises(ValueError, match="no active connection"):
            await conn.execute("SELECT 1")  # the close still ran

    async def test_an_ordinary_flush_failure_is_still_best_effort(self, journaling: bool) -> None:
        class Failing(SqliteEngravaCore):
            async def flush_access_buffer(self) -> int:
                msg = "plain failure"
                raise RuntimeError(msg)

        store = await self._damaged(Failing, journaling, access_tracking_enabled=True)

        await store.close()  # returns: counts are best-effort

    async def test_a_close_override_that_reads_a_damaged_record_propagates_on_a_clean_exit(
        self, journaling: bool
    ) -> None:
        store = await self._damaged(_CloseReadsTemplate, journaling)

        with pytest.raises(CorruptRecordError) as caught:
            async with store:
                pass

        assert caught.value.record_id == "template"
        await SqliteEngravaCore.close(store)

    async def test_on_an_exceptional_exit_the_bodys_exception_wins_and_the_log_is_fixed_text(
        self, journaling: bool
    ) -> None:
        store = await self._damaged(_CloseReadsTemplate, journaling)
        handler = RecordingHandler()
        logger = logging.getLogger("engrava")
        previous = logger.level
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        try:
            with pytest.raises(_BodyError):
                async with store:
                    raise _BodyError
        finally:
            logger.removeHandler(handler)
            logger.setLevel(previous)
        await SqliteEngravaCore.close(store)

        [record] = [r for r in handler.records if r.levelno == logging.WARNING]
        text = handler.format(record)
        assert "stored thought 'template'" in text
        assert record.exc_info is None
        assert all(SENTINEL not in line for line in handler.formatted())


_MANAGER_LOGGER = "engrava.infrastructure.service_manager"


@pytest.fixture
def log() -> Iterator[RecordingHandler]:
    handler = RecordingHandler()
    logger = logging.getLogger("engrava")
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(previous)


def _manager_warnings(log: RecordingHandler) -> list[logging.LogRecord]:
    return [r for r in log.records if r.levelno >= logging.WARNING and r.name == _MANAGER_LOGGER]


class TestACreationThatMeetsADamagedRecord:
    """A provider factory reads a damaged record while a service's store is being created.

    The creating ``get_store()`` call receives the typed error. A ``close_all`` or a
    ``delete_service`` that waits for that creation does not raise it a second time and does
    not attach it to a log record: it logs the service name and the error's fixed text.
    """

    @pytest.fixture
    async def creation(
        self, damaged_db: Path, tmp_path: Path
    ) -> AsyncIterator[tuple[EngravaManager, asyncio.Event]]:
        def factory(service_name: str) -> None:
            del service_name
            callbacks.read_damaged_record_from_a_thread()

        manager = EngravaManager(tmp_path / "services", embedding_provider_factory=factory)  # type: ignore[arg-type]
        gate = asyncio.Event()
        original = manager._create_store

        async def gated(service_name: str, *, migrate: bool = True) -> SqliteEngravaCore:
            await gate.wait()
            return await original(service_name, migrate=migrate)

        manager._create_store = gated  # type: ignore[method-assign]
        yield manager, gate
        await manager.close_all()

    @staticmethod
    async def _in_flight(manager: EngravaManager) -> asyncio.Task[SqliteEngravaCore]:
        creator = asyncio.create_task(manager.get_store("svc"))
        for _ in range(10):
            await asyncio.sleep(0)
        assert "svc" in manager._creating
        return creator

    @staticmethod
    async def _let_it_wait() -> None:
        for _ in range(10):
            await asyncio.sleep(0)

    async def test_close_all_racing_it_returns_and_logs_the_fixed_text_once(
        self, creation: tuple[EngravaManager, asyncio.Event], log: RecordingHandler
    ) -> None:
        manager, gate = creation
        creator = await self._in_flight(manager)
        closer = asyncio.create_task(manager.close_all())
        await self._let_it_wait()

        gate.set()
        with pytest.raises(CorruptRecordError) as caught:
            await creator
        await closer

        assert caught.value.record_id == "template"
        [record] = _manager_warnings(log)
        text = log.format(record)
        assert "'svc'" in text
        assert "stored thought 'template'" in text
        assert record.exc_info is None
        assert all(SENTINEL not in line for line in log.formatted())

    async def test_delete_service_racing_it_returns_and_logs_the_fixed_text_once(
        self, creation: tuple[EngravaManager, asyncio.Event], log: RecordingHandler
    ) -> None:
        manager, gate = creation
        creator = await self._in_flight(manager)
        deleter = asyncio.create_task(manager.delete_service("svc"))
        await self._let_it_wait()

        gate.set()
        with pytest.raises(CorruptRecordError):
            await creator
        await deleter

        [record] = _manager_warnings(log)
        text = log.format(record)
        assert "'svc'" in text
        assert "stored thought 'template'" in text
        assert record.exc_info is None
        assert all(SENTINEL not in line for line in log.formatted())

    async def test_an_ordinary_creation_failure_keeps_its_logged_description_in_close_all(
        self, tmp_path: Path, log: RecordingHandler
    ) -> None:
        def factory(service_name: str) -> None:
            del service_name
            msg = "plain failure"
            raise RuntimeError(msg)

        manager = EngravaManager(tmp_path / "services", embedding_provider_factory=factory)  # type: ignore[arg-type]
        gate = asyncio.Event()
        original = manager._create_store

        async def gated(service_name: str, *, migrate: bool = True) -> SqliteEngravaCore:
            await gate.wait()
            return await original(service_name, migrate=migrate)

        manager._create_store = gated  # type: ignore[method-assign]
        creator = await self._in_flight(manager)
        closer = asyncio.create_task(manager.close_all())
        await self._let_it_wait()

        gate.set()
        with pytest.raises(RuntimeError, match="plain failure"):
            await creator
        await closer

        [record] = _manager_warnings(log)
        assert record.exc_info is None
        assert "RuntimeError: plain failure" in log.format(record)
