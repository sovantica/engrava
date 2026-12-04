"""``engrava link`` refuses an edge from a thought to itself, as a usage error.

``create_edge()`` refuses equal endpoints with a ``ValueError``. Left to reach it,
``link`` would create the database first and report the refusal as the generic
``unexpected_error`` with exit ``1``. The command checks the two ids itself, ahead
of the database, like its other input checks: exit ``2`` and the ``invalid_endpoints``
kind, with the message naming both ids.
"""

from __future__ import annotations

import json
import sqlite3
from typing import TYPE_CHECKING

from click.testing import CliRunner

from engrava.cli.main import cli

if TYPE_CHECKING:
    from pathlib import Path


def _last_line(output: str) -> str:
    lines = [line for line in output.splitlines() if line]
    return lines[-1] if lines else ""


def _count(db_path: Path, table: str) -> int:
    conn = sqlite3.connect(db_path)
    try:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])  # noqa: S608
    finally:
        conn.close()


class TestEqualEndpointsAreAUsageError:
    def test_text_mode_exits_2_naming_both_ids_before_creating_the_database(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "deep" / "nested" / "missing.db"
        runner = CliRunner()

        result = runner.invoke(
            cli, ["--db", str(db), "link", "same-id", "same-id", "--type", "BRIDGE"]
        )

        assert not db.exists()
        assert not db.parent.exists()
        assert result.exit_code == 2
        assert "link: FROM ('same-id') and TO ('same-id')" in result.output
        assert "unexpected" not in result.output

    def test_json_mode_emits_the_error_object(self, tmp_path: Path) -> None:
        db = tmp_path / "m.db"
        runner = CliRunner()

        result = runner.invoke(
            cli, ["--db", str(db), "link", "same-id", "same-id", "--type", "BRIDGE", "--json"]
        )

        assert not db.exists()
        assert result.exit_code == 2
        payload = json.loads(_last_line(result.output))
        assert payload["schema"] == "engrava.cli.error.v1"
        assert payload["error"] == "invalid_endpoints"
        assert payload["message"].count("'same-id'") == 2

    def test_an_existing_database_is_left_untouched(self, tmp_path: Path) -> None:
        db = tmp_path / "m.db"
        runner = CliRunner()
        thought_id = _last_line(
            runner.invoke(cli, ["--db", str(db), "remember", "a thought"]).output
        )

        result = runner.invoke(
            cli, ["--db", str(db), "link", thought_id, thought_id, "--type", "ASSOCIATED"]
        )

        assert _count(db, "edge") == 0
        assert _count(db, "thought") == 1
        assert result.exit_code == 2
        assert thought_id in result.output

    def test_equal_ids_naming_no_thought_are_a_usage_error_not_a_missing_thought(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "m.db"
        runner = CliRunner()
        runner.invoke(cli, ["--db", str(db), "remember", "a thought"])

        result = runner.invoke(
            cli, ["--db", str(db), "link", "ghost", "ghost", "--type", "ASSOCIATED", "--json"]
        )

        assert result.exit_code == 2
        assert json.loads(_last_line(result.output))["error"] == "invalid_endpoints"


class TestADifferentPairStillLinks:
    def test_text_mode_prints_the_edge_id_and_stores_the_edge(self, tmp_path: Path) -> None:
        db = tmp_path / "m.db"
        runner = CliRunner()
        from_id = _last_line(runner.invoke(cli, ["--db", str(db), "remember", "source"]).output)
        to_id = _last_line(runner.invoke(cli, ["--db", str(db), "remember", "target"]).output)

        result = runner.invoke(cli, ["--db", str(db), "link", from_id, to_id, "--type", "BRIDGE"])

        assert result.exit_code == 0, result.output
        assert _count(db, "edge") == 1

    def test_json_mode_emits_the_link_object(self, tmp_path: Path) -> None:
        db = tmp_path / "m.db"
        runner = CliRunner()
        from_id = _last_line(runner.invoke(cli, ["--db", str(db), "remember", "source"]).output)
        to_id = _last_line(runner.invoke(cli, ["--db", str(db), "remember", "target"]).output)

        result = runner.invoke(
            cli, ["--db", str(db), "link", from_id, to_id, "--type", "BRIDGE", "--json"]
        )

        assert result.exit_code == 0, result.output
        payload = json.loads(_last_line(result.output))
        assert payload["schema"] == "engrava.cli.link.v1"
        assert payload["from_thought_id"] == from_id
        assert payload["to_thought_id"] == to_id
