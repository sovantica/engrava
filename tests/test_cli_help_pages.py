"""The CLI's help pages say what a command does and carry no implementation notes.

``engrava <command> --help`` is the first thing a newcomer reads. Each built-in
command's page must hold plain words only: no private function names, no
reStructuredText markup, no docstring section headers. The implementation notes
stay in the docstring, below click's form-feed cut.
"""

from __future__ import annotations

import re

import pytest
from click.testing import CliRunner

from engrava.cli.main import cli

#: The built-in commands, registered in ``engrava.cli.main`` and ``engrava.cli.memory_commands``.
_BUILT_INS = (
    "remember",
    "recall",
    "link",
    "verify",
    "query",
    "snapshot",
    "restore",
    "gc",
    "info",
    "migrate",
    "export",
)

#: A private name (the wire key ``_type`` is real and allowed).
_PRIVATE_NAME = re.compile(r"\b_(?!type\b)[a-z][A-Za-z0-9_]*")
_RST_ROLE = re.compile(r":[a-z]+:")
_SECTION_HEADERS = ("Args:", "Returns:", "Raises:")


def _help(*command: str) -> str:
    result = CliRunner().invoke(cli, ["--no-extensions", *command, "--help"])
    assert result.exit_code == 0, result.output
    return result.stdout


def _problems(page: str) -> list[str]:
    found = [f"private name {match.group(0)!r}" for match in _PRIVATE_NAME.finditer(page)]
    if "``" in page:
        found.append("double backticks")
    found += [f"reST role {match.group(0)!r}" for match in _RST_ROLE.finditer(page)]
    found += [f"section header {header!r}" for header in _SECTION_HEADERS if header in page]
    between = page.partition("Usage:")[2].partition("Options:")[0]
    if not between.partition("\n")[2].strip():
        found.append("no descriptive text between Usage: and Options:")
    return found


class TestEveryHelpPageIsClean:
    def test_the_root_page_is_clean(self) -> None:
        assert _problems(_help()) == []

    @pytest.mark.parametrize("command", _BUILT_INS)
    def test_a_command_page_is_clean(self, command: str) -> None:
        assert _problems(_help(command)) == []

    def test_the_root_lists_every_built_in(self) -> None:
        page = _help()
        assert all(f"\n  {command} " in page for command in _BUILT_INS)


class TestTheUserFactsStayVisible:
    def test_remember_says_it_reads_stdin_and_what_it_defaults_to(self) -> None:
        page = _help("remember")
        assert "stdin" in page
        assert "OBSERVATION" in page
        assert "P2" in page

    def test_recall_says_it_exits_3_for_a_missing_database(self) -> None:
        page = _help("recall")
        assert "exits with code 3" in " ".join(page.split()).lower()

    def test_recall_says_when_the_missing_provider_note_prints(self) -> None:
        flat = " ".join(_help("recall").split())
        assert (
            "When no provider is configured, a nonblank query with a positive vector weight "
            "(the default) prints a note on stderr" in flat
        )

    def test_recall_says_how_to_hide_the_missing_provider_note(self) -> None:
        flat = " ".join(_help("recall").split())
        assert (
            "To hide the note on a database at the current schema, put the database under "
            "database.path and default_vector_weight: 0 under search in an engrava.yaml, and "
            "run engrava --config engrava.yaml recall ... without --db or ENGRAVA_DB." in flat
        )
        assert "default_vector_weight: 0" in flat
        assert "recall skips vector search" in flat
        assert "matches words" not in flat

    @pytest.mark.parametrize("command", ["snapshot", "restore"])
    def test_snapshot_and_restore_say_how_the_service_is_chosen(self, command: str) -> None:
        flat = " ".join(_help(command).split())
        assert "--service" in flat
        assert "default service" in flat

    def test_the_wire_key_type_is_allowed_in_the_snapshot_page(self) -> None:
        assert _PRIVATE_NAME.search("{_type, data}") is None


class TestTheQueryExamples:
    def test_each_example_renders_on_its_own_line(self) -> None:
        page = _help("query")
        assert "\x08" not in page
        lines = [line.strip() for line in page.splitlines()]
        for example in (
            "engrava query \"FIND thoughts WHERE lifecycle_status = 'ACTIVE'\"",
            "engrava query \"COUNT thoughts WHERE priority = 'P1'\"",
            'engrava query "SELECT thought_id, essence FROM thought LIMIT 5"',
            "engrava query \"UPDATE THOUGHT 't1' SET priority = P1 EXPECT REVISION 'rv1.abc'\"",
        ):
            assert example in lines


@pytest.mark.parametrize("command", ["verify", "query", "snapshot", "restore", "gc"])
def test_implementation_notes_stay_below_the_cut(command: str) -> None:
    page = _help(command)
    assert "``" not in page
    assert "_apply_" not in page
    assert "execute_mindql" not in page
    assert "_discard_atomic_temp" not in page
    assert "_restore_service_snapshot" not in page
    assert "_gc_archived" not in page
