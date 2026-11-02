"""``engrava query`` runs the four mutations, on the database ``--db`` or ``--config`` names.

A mutation takes the write schema gate, then runs through the bare store at the resolved path or,
for a ``--config`` target, through the store that configuration builds (journal, hooks and the
rest). The configuration is parsed once, at resolution, and the store is opened from that parsed
object at the path that was gated, never from a second load of the file.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING

from click.testing import CliRunner

from engrava import EngravaConfig, SqliteEngravaCore
from engrava.cli.main import cli
from engrava.config import load_config
from tests._mindql_mutation_support import CLI_HOOK_CALLS, seeded_store
from tests.test_schema_version_gate import _ahead_db, _behind_db

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

_UPDATE = "UPDATE THOUGHT 't-1' SET essence = 'via the cli'"
_CREATE = (
    "CREATE THOUGHT 'n-1' SET thought_type = OBSERVATION, essence = 'created', content = 'body', "
    "priority = P2, lifecycle_status = ACTIVE, source = 'cli'"
)


def _build_db(path: Path) -> Path:
    """Create a head-schema database holding t-1, t-2, t-3, an edge and an action."""

    async def build() -> None:
        conn, _, _ = await seeded_store(str(path))
        await conn.close()

    asyncio.run(build())
    return path


def _config(path: Path, db: Path, extra: str = "") -> Path:
    """Write a configuration file naming *db*."""
    path.write_text(f"database:\n  path: {db}\n{extra}", encoding="utf-8")
    return path


def _essence(db: Path, thought_id: str = "t-1") -> str | None:
    """Read a thought's essence through a fresh connection, or ``None`` for no such row."""
    with closing(sqlite3.connect(db)) as conn:
        row = conn.execute(
            "SELECT essence FROM thought WHERE thought_id = ?", (thought_id,)
        ).fetchone()
    return None if row is None else str(row[0])


def _journal(db: Path) -> list[tuple[str, str]]:
    with closing(sqlite3.connect(db)) as conn:
        rows = conn.execute(
            "SELECT mutation_type, target_id FROM journal_entry ORDER BY sequence_number"
        ).fetchall()
    return [(str(row[0]), str(row[1])) for row in rows]


def _invoke(*args: str) -> object:
    return CliRunner().invoke(cli, list(args))


class TestTheTarget:
    """One database per invocation, chosen as the memory verbs choose theirs."""

    def test_db_wins_over_a_config_for_another_database(self, tmp_path: Path) -> None:
        """``--db A --config cfg-for-B``: A is written, B is untouched."""
        a = _build_db(tmp_path / "a.db")
        b = _build_db(tmp_path / "b.db")
        config = _config(tmp_path / "b.yaml", b, "journal:\n  enabled: true\n")
        journal_before = _journal(b)

        result = CliRunner().invoke(
            cli, ["--db", str(a), "--config", str(config), "query", _UPDATE]
        )

        assert _essence(b) == "essence of t-1"
        assert _journal(b) == journal_before
        assert _essence(a) == "via the cli"
        assert result.exit_code == 0, result.output

    def test_a_config_alone_names_the_database(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``--config cfg-for-B`` without ``--db`` writes B, and not ``./engrava.db``."""
        b = _build_db(tmp_path / "b.db")
        elsewhere = tmp_path / "cwd"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        config = _config(tmp_path / "b.yaml", b)

        result = CliRunner().invoke(cli, ["--config", str(config), "query", _UPDATE])

        assert _essence(b) == "via the cli"
        assert list(elsewhere.iterdir()) == []
        assert result.exit_code == 0, result.output

    def test_the_existence_check_runs_against_the_config_database(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing ``database.path`` is named in the refusal."""
        monkeypatch.chdir(tmp_path)
        missing = tmp_path / "nowhere" / "b.db"
        config = _config(tmp_path / "b.yaml", missing)

        result = CliRunner().invoke(cli, ["--config", str(config), "query", _UPDATE])

        assert result.exit_code == 1
        assert f"Database not found: {missing}" in result.output

    def test_the_schema_gate_runs_against_the_config_database_and_opens_no_store(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A behind B is refused; the configured store, and so its migrations, never open."""
        monkeypatch.chdir(tmp_path)
        behind = _behind_db(tmp_path, "b.db")
        config = _config(tmp_path / "b.yaml", behind)
        opened: list[object] = []
        original = SqliteEngravaCore._build_configured_store.__func__  # type: ignore[attr-defined]  # a classmethod on the class

        async def spy(cls: type[SqliteEngravaCore], *args: object, **kwargs: object) -> object:
            opened.append(args)
            return await original(cls, *args, **kwargs)

        monkeypatch.setattr(SqliteEngravaCore, "_build_configured_store", classmethod(spy))

        result = CliRunner().invoke(cli, ["--config", str(config), "query", _UPDATE])

        assert opened == []
        assert _essence(behind) == "e"
        assert result.exit_code != 0
        assert "before running 'query' on it" in result.output

    def test_a_config_replaced_after_resolution_cannot_name_another_database(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The loader returns config A, then B: the gated database A is written, B never built."""
        a = _build_db(tmp_path / "a.db")
        b = tmp_path / "b.db"
        config_a = _config(tmp_path / "a.yaml", a)
        config_b = _config(tmp_path / "b.yaml", b)
        loads: list[Path] = []
        replies = iter([load_config(config_a), load_config(config_b)])

        def replaced(path: Path) -> EngravaConfig:
            loads.append(path)
            return next(replies)

        monkeypatch.setattr("engrava.config.load_config", replaced)

        result = CliRunner().invoke(cli, ["--config", str(config_a), "query", _UPDATE])

        assert not b.exists(), "the replacement config's database was built"
        assert _essence(a) == "via the cli"
        assert len(loads) == 1, "the configuration must be loaded once, at resolution"
        assert result.exit_code == 0, result.output

    def test_a_read_under_a_config_reads_the_config_database(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The one behaviour change for reads: ``--config`` without ``--db`` reads its database."""
        b = _build_db(tmp_path / "b.db")
        elsewhere = tmp_path / "cwd"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        config = _config(tmp_path / "b.yaml", b)

        result = CliRunner().invoke(cli, ["--config", str(config), "query", "COUNT thoughts"])

        assert result.exit_code == 0, result.output
        assert "3" in result.output
        assert list(elsewhere.iterdir()) == []

    def test_an_open_failure_names_the_config_database(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A config database that is not SQLite is named in the failure, not ``./engrava.db``."""
        monkeypatch.chdir(tmp_path)
        not_sqlite = tmp_path / "actual.db"
        not_sqlite.write_text("not a database", encoding="utf-8")
        config = _config(tmp_path / "b.yaml", not_sqlite)

        result = CliRunner().invoke(cli, ["--config", str(config), "query", "COUNT thoughts"])

        assert result.exit_code == 1
        assert f"query: {not_sqlite}: " in result.output
        assert "engrava.db" not in result.output

    def test_a_broken_config_without_db_is_reported_and_nothing_runs(self, tmp_path: Path) -> None:
        """A named config that cannot load is an error, as it is for the memory verbs."""
        broken = tmp_path / "broken.yaml"
        broken.write_text("not: valid: yaml: [", encoding="utf-8")

        result = CliRunner().invoke(cli, ["--config", str(broken), "query", _UPDATE])

        assert result.exit_code == 1
        assert "Error:" in result.output


class TestMutationsThroughTheCommandLine:
    """The statement runs, prints its outcome row, and is durable when the command exits."""

    def test_create_exits_zero_prints_the_row_and_a_new_connection_sees_it(
        self, tmp_path: Path
    ) -> None:
        """Table output by default; the row is committed."""
        db = _build_db(tmp_path / "a.db")

        result = CliRunner().invoke(cli, ["--db", str(db), "query", _CREATE])

        assert _essence(db, "n-1") == "created"
        assert result.exit_code == 0, result.output
        assert "CREATE" in result.output
        assert "n-1" in result.output
        assert "rv1." in result.output

    def test_format_json_prints_the_row_as_json(self, tmp_path: Path) -> None:
        """One object with the four keys; ``revision`` is a token for an update."""
        db = _build_db(tmp_path / "a.db")

        result = CliRunner().invoke(cli, ["--db", str(db), "--format", "json", "query", _UPDATE])

        assert result.exit_code == 0, result.output
        rows = json.loads(result.output)
        assert len(rows) == 1
        assert set(rows[0]) == {"command", "entity", "id", "revision"}
        assert (rows[0]["command"], rows[0]["entity"], rows[0]["id"]) == (
            "UPDATE",
            "thought",
            "t-1",
        )
        assert rows[0]["revision"].startswith("rv1.")

    def test_a_delete_prints_a_null_revision(self, tmp_path: Path) -> None:
        """No entity is left to carry a revision."""
        db = _build_db(tmp_path / "a.db")

        result = CliRunner().invoke(
            cli, ["--db", str(db), "--format", "json", "query", "DELETE THOUGHT 't-3'"]
        )

        assert result.exit_code == 0, result.output
        assert json.loads(result.output)[0]["revision"] is None
        assert _essence(db, "t-3") is None

    def test_the_outcome_row_token_guards_the_next_statement(self, tmp_path: Path) -> None:
        """A second statement with the first one's token succeeds, a third with it is stale."""
        db = _build_db(tmp_path / "a.db")
        runner = CliRunner()
        first = runner.invoke(cli, ["--db", str(db), "--format", "json", "query", _UPDATE])
        token = json.loads(first.output)[0]["revision"]

        guarded = "UPDATE THOUGHT 't-1' SET essence = '{}' EXPECT REVISION '{}'"
        second = runner.invoke(cli, ["--db", str(db), "query", guarded.format("b", token)])
        third = runner.invoke(cli, ["--db", str(db), "query", guarded.format("c", token)])

        assert second.exit_code == 0, second.output
        assert third.exit_code == 1
        assert "StaleDataError" in third.output
        assert _essence(db) == "b"

    def test_a_refused_plan_is_a_query_error_and_changes_nothing(self, tmp_path: Path) -> None:
        """``UPDATE ACTION`` of a field it lacks is refused with the dispatcher's message."""
        db = _build_db(tmp_path / "a.db")

        result = CliRunner().invoke(
            cli, ["--db", str(db), "query", "UPDATE ACTION 'a-1' SET intent = 'x'"]
        )

        assert result.exit_code == 1
        assert "Query error:" in result.output
        assert "assigns only status" in result.output

    def test_under_db_the_store_is_bare_and_under_config_it_is_configured(
        self, tmp_path: Path
    ) -> None:
        """No journal entry without ``--config``; the configured journal records the update."""
        db = _build_db(tmp_path / "a.db")
        config = _config(tmp_path / "a.yaml", db, "journal:\n  enabled: true\n")
        before = _journal(db)

        CliRunner().invoke(cli, ["--db", str(db), "query", _UPDATE])
        after_bare = _journal(db)
        result = CliRunner().invoke(
            cli, ["--config", str(config), "query", "UPDATE THOUGHT 't-2' SET essence = 'cfg'"]
        )

        assert after_bare == before
        assert result.exit_code == 0, result.output
        assert _journal(db) == [*before, ("UPDATE_THOUGHT", "t-2")]

    def test_a_config_with_the_journal_and_a_hook_applies_both(self, tmp_path: Path) -> None:
        """The journal has the entry and the configured hook ran."""
        db = _build_db(tmp_path / "a.db")
        config = _config(
            tmp_path / "a.yaml",
            db,
            "journal:\n  enabled: true\nhooks:\n  class: tests._mindql_mutation_support.CliHooks\n",
        )
        before = _journal(db)
        CLI_HOOK_CALLS.clear()

        result = CliRunner().invoke(cli, ["--config", str(config), "query", _CREATE])

        assert result.exit_code == 0, result.output
        assert _journal(db) == [*before, ("INSERT_THOUGHT", "n-1")]
        assert ("on_store", "n-1") in CLI_HOOK_CALLS


class TestTheWriteGate:
    """A mutation needs the current schema; a read on the same schema behaves as before."""

    def test_a_mutation_on_a_behind_schema_is_refused(self, tmp_path: Path) -> None:
        """Refused with the migrate hint, and the database is as it was."""
        behind = _behind_db(tmp_path)

        result = CliRunner().invoke(cli, ["--db", str(behind), "query", _UPDATE])

        assert _essence(behind) == "e"
        assert result.exit_code != 0
        assert "before running 'query' on it" in result.output

    def test_a_read_on_the_same_schema_warns_and_runs(self, tmp_path: Path) -> None:
        """The control: the read gate is unchanged."""
        behind = _behind_db(tmp_path)

        result = CliRunner().invoke(cli, ["--db", str(behind), "query", "FIND thoughts"])

        assert result.exit_code == 0, result.output
        assert "behind" in result.output.lower()
        assert "t-1" in result.output

    def test_a_mutation_on_an_ahead_schema_is_refused(self, tmp_path: Path) -> None:
        """Newer than this build understands: refused like every command."""
        ahead = _ahead_db(tmp_path)

        result = CliRunner().invoke(cli, ["--db", str(ahead), "query", _UPDATE])

        assert result.exit_code != 0
        assert "newer" in result.output.lower()
