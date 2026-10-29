"""``engrava remember`` reports a ``--meta`` the store would refuse as a usage error.

The store refuses a ``scope`` outside ``^[a-z0-9][a-z0-9_.:-]{0,63}$`` and any
other metadata its shape and size rules reject. For a ``--meta`` value that is the
caller's mistake, not an unexpected failure: ``remember`` answers with kind
``invalid_metadata`` and exit ``2``, writes nothing, and does not create a
database. ``--meta`` values are always strings (the CLI takes no typed values), so
there is no JSON-typed scope to give it. ``remember`` is the only command that takes
``--meta`` or writes caller metadata: ``link`` has no metadata option and
``restore`` copies rows back verbatim.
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


def _last_line(output: str) -> str:
    lines = [line for line in output.splitlines() if line]
    return lines[-1] if lines else ""


def _thought_count(db_path: Path) -> int:
    conn = sqlite3.connect(db_path)
    try:
        return int(conn.execute("SELECT COUNT(*) FROM thought").fetchone()[0])
    finally:
        conn.close()


def _seed(db_path: Path) -> None:
    """Create the database with one valid thought, so a refusal can be seen to add none."""
    result = CliRunner().invoke(cli, ["--db", str(db_path), "remember", "seed thought"])
    assert result.exit_code == 0, result.output
    assert _thought_count(db_path) == 1


class TestAnOffGrammarScope:
    @pytest.mark.parametrize(
        "scope",
        ["Team", "-a", "_a", "a b", "A", "", "a" * 65],
        ids=[
            "uppercase",
            "leading-hyphen",
            "leading-underscore",
            "space",
            "capital",
            "empty",
            "65",
        ],
    )
    def test_exits_2_with_kind_invalid_metadata_and_writes_nothing(
        self, tmp_path: Path, scope: str
    ) -> None:
        db = tmp_path / "m.db"
        _seed(db)

        result = CliRunner().invoke(
            cli, ["--db", str(db), "remember", "new thought", "--meta", f"scope={scope}", "--json"]
        )

        assert _thought_count(db) == 1
        assert result.exit_code == 2
        payload = json.loads(_last_line(result.output))
        assert payload["error"] == "invalid_metadata"
        assert "scope" in payload["message"]

    def test_the_plain_text_message_names_the_key_and_the_value_as_typed(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "m.db"
        _seed(db)

        result = CliRunner().invoke(
            cli, ["--db", str(db), "remember", "new thought", "--meta", "scope=Team"]
        )

        assert result.exit_code == 2
        message = _last_line(result.output)
        assert message.startswith("remember: --meta scope is invalid")
        assert "'Team'" in message
        assert "unexpected" not in message
        assert _thought_count(db) == 1

    def test_it_creates_no_database(self, tmp_path: Path) -> None:
        db = tmp_path / "never-created.db"

        result = CliRunner().invoke(
            cli, ["--db", str(db), "remember", "x", "--meta", "scope=Team", "--json"]
        )

        assert result.exit_code == 2
        assert json.loads(_last_line(result.output))["error"] == "invalid_metadata"
        assert not db.exists()

    def test_the_last_of_a_repeated_key_is_the_one_judged(self, tmp_path: Path) -> None:
        db = tmp_path / "m.db"
        _seed(db)
        runner = CliRunner()

        refused = runner.invoke(
            cli,
            ["--db", str(db), "remember", "t1", "--meta", "scope=ok", "--meta", "scope=Bad"],
        )
        accepted = runner.invoke(
            cli,
            ["--db", str(db), "remember", "t2", "--meta", "scope=Bad", "--meta", "scope=ok"],
        )

        assert refused.exit_code == 2
        assert accepted.exit_code == 0, accepted.output
        assert _thought_count(db) == 2

    def test_dedup_does_not_change_it(self, tmp_path: Path) -> None:
        db = tmp_path / "m.db"
        _seed(db)

        result = CliRunner().invoke(
            cli,
            ["--db", str(db), "remember", "seed thought", "--meta", "scope=Team", "--dedup"],
        )

        assert result.exit_code == 2
        assert _thought_count(db) == 1

    def test_a_long_value_is_cut_short_in_the_message(self, tmp_path: Path) -> None:
        db = tmp_path / "m.db"

        result = CliRunner().invoke(
            cli, ["--db", str(db), "remember", "x", "--meta", f"scope={'A' * 5000}", "--json"]
        )

        assert result.exit_code == 2
        message = json.loads(_last_line(result.output))["message"]
        assert "A" * 10 in message
        assert "A" * 200 not in message
        assert len(message) < 400


class TestAMetadataRefusalThatIsNotTheScope:
    def test_metadata_over_the_size_cap_is_invalid_metadata_too(self, tmp_path: Path) -> None:
        db = tmp_path / "m.db"
        _seed(db)

        result = CliRunner().invoke(
            cli,
            [
                "--db",
                str(db),
                "remember",
                "new thought",
                "--meta",
                f"blob={'x' * 70_000}",
                "--json",
            ],
        )

        assert _thought_count(db) == 1
        assert result.exit_code == 2
        payload = json.loads(_last_line(result.output))
        assert payload["error"] == "invalid_metadata"
        assert "scope" not in payload["message"]
        assert "xxxxxxxxxx" not in payload["message"]

    def test_the_plain_text_form_exits_2_without_the_word_unexpected(self, tmp_path: Path) -> None:
        db = tmp_path / "m.db"

        result = CliRunner().invoke(
            cli, ["--db", str(db), "remember", "x", "--meta", f"blob={'x' * 70_000}"]
        )

        assert result.exit_code == 2
        assert "unexpected" not in result.output
        assert not db.exists()


class TestTheErrorObjectMatchesTheOtherKinds:
    def test_it_has_the_same_three_fields_and_schema_as_a_sibling_kind(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "m.db"
        runner = CliRunner()
        sibling = runner.invoke(cli, ["--db", str(db), "remember", "x", "--meta", "nope", "--json"])
        refused = runner.invoke(
            cli, ["--db", str(db), "remember", "x", "--meta", "scope=Team", "--json"]
        )

        sibling_payload = json.loads(_last_line(sibling.output))
        payload = json.loads(_last_line(refused.output))

        assert sibling_payload["error"] == "malformed_meta"
        assert set(payload) == set(sibling_payload) == {"schema", "error", "message"}
        assert payload["schema"] == sibling_payload["schema"] == "engrava.cli.error.v1"
        assert sibling.exit_code == refused.exit_code == 2


class TestControls:
    """What was accepted before is accepted now."""

    @pytest.mark.parametrize("scope", ["team-a", "a", "team.ops:1", "7", "a" * 64])
    def test_a_valid_scope_is_stored(self, tmp_path: Path, scope: str) -> None:
        db = tmp_path / "m.db"

        result = CliRunner().invoke(
            cli, ["--db", str(db), "remember", "x", "--meta", f"scope={scope}", "--json"]
        )

        assert result.exit_code == 0, result.output
        conn = sqlite3.connect(db)
        try:
            stored = conn.execute("SELECT metadata_json FROM thought").fetchone()[0]
        finally:
            conn.close()
        assert json.loads(stored) == {"scope": scope}

    def test_other_metadata_keys_are_unaffected(self, tmp_path: Path) -> None:
        db = tmp_path / "m.db"

        result = CliRunner().invoke(
            cli, ["--db", str(db), "remember", "x", "--meta", "Topic=Weather", "--meta", "n=1"]
        )

        assert result.exit_code == 0, result.output
        assert _thought_count(db) == 1

    def test_malformed_meta_keeps_its_own_kind(self, tmp_path: Path) -> None:
        result = CliRunner().invoke(
            cli, ["--db", str(tmp_path / "m.db"), "remember", "x", "--meta", "nope", "--json"]
        )

        assert result.exit_code == 2
        assert json.loads(_last_line(result.output))["error"] == "malformed_meta"
