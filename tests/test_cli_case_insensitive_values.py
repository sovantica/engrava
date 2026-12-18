"""``remember --type``, ``remember --priority`` and ``link --type`` accept any letter case.

The stored value is always the canonical upper-case one. A value that is no member
at all is still refused, quoted exactly as typed, and the global ``--format`` choice
keeps its own spelling.
"""

from __future__ import annotations

import json
import sqlite3
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner

from engrava.cli.main import cli

if TYPE_CHECKING:
    from pathlib import Path


def _remember(db: Path, text: str, *options: str) -> str:
    result = CliRunner().invoke(cli, ["--db", str(db), "remember", text, *options])
    assert result.exit_code == 0, result.output
    return result.stdout.strip()


_QUERIES = {
    ("thought", "thought_type"): "SELECT thought_type FROM thought WHERE thought_id = ?",
    ("thought", "priority"): "SELECT priority FROM thought WHERE thought_id = ?",
    ("edge", "edge_type"): "SELECT edge_type FROM edge WHERE edge_id = ?",
}


def _column(db: Path, table: str, row_id: str, column: str) -> str:
    conn = sqlite3.connect(db)
    try:
        row = conn.execute(_QUERIES[table, column], (row_id,)).fetchone()
    finally:
        conn.close()
    assert row is not None
    return str(row[0])


class TestRememberValues:
    @pytest.mark.parametrize("spelling", ["observation", "Observation", "OBSERVATION"])
    def test_type_in_any_case_stores_the_canonical_value(
        self, tmp_path: Path, spelling: str
    ) -> None:
        db = tmp_path / "m.db"
        thought_id = _remember(db, "a note", "--type", spelling)
        assert _column(db, "thought", thought_id, "thought_type") == "OBSERVATION"

    @pytest.mark.parametrize("spelling", ["p1", "P1"])
    def test_priority_in_any_case_stores_the_canonical_value(
        self, tmp_path: Path, spelling: str
    ) -> None:
        db = tmp_path / "m.db"
        thought_id = _remember(db, "a note", "--priority", spelling)
        assert _column(db, "thought", thought_id, "priority") == "P1"

    def test_an_unknown_type_is_still_refused(self, tmp_path: Path) -> None:
        result = CliRunner().invoke(
            cli, ["--db", str(tmp_path / "m.db"), "remember", "x", "--type", "nonsense"]
        )
        assert result.exit_code == 2
        assert "nonsense" in result.stderr


class TestLinkType:
    @pytest.mark.parametrize("spelling", ["supersedes", "Supersedes", "SUPERSEDES"])
    def test_edge_type_in_any_case_stores_the_canonical_value(
        self, tmp_path: Path, spelling: str
    ) -> None:
        db = tmp_path / "m.db"
        first = _remember(db, "first")
        second = _remember(db, "second")
        result = CliRunner().invoke(
            cli, ["--db", str(db), "link", first, second, "--type", spelling, "--json"]
        )
        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        assert payload["edge_type"] == "SUPERSEDES"
        assert _column(db, "edge", payload["edge_id"], "edge_type") == "SUPERSEDES"

    def test_a_bogus_edge_type_quotes_the_token_as_typed(self, tmp_path: Path) -> None:
        db = tmp_path / "m.db"
        first = _remember(db, "first")
        second = _remember(db, "second")
        result = CliRunner().invoke(
            cli, ["--db", str(db), "link", first, second, "--type", "BoGuS", "--json"]
        )
        assert result.exit_code == 2
        error = json.loads(result.stderr.strip().splitlines()[-1])
        assert error["error"] == "invalid_edge_type"
        assert "'BoGuS'" in error["message"]


class TestGlobalFormatKeepsItsSpelling:
    def test_an_upper_case_format_is_still_rejected(self, tmp_path: Path) -> None:
        result = CliRunner().invoke(
            cli, ["--db", str(tmp_path / "m.db"), "--format", "JSON", "info"]
        )
        assert result.exit_code == 2
