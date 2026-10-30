"""The CLI names a damaged record under the error kind ``corrupt_record`` and exits ``1``.

``recall``, ``query``, ``snapshot``, ``export`` and ``gc`` report the error with what it
names (kind, id, columns); no line of their output, and no ``--verbose`` DEBUG log,
carries the stored text. ``snapshot`` and ``export`` leave no output file, ``gc`` deletes
nothing and journals nothing, and ``info`` (which hydrates nothing) still succeeds.
``restore`` replaces a damaged row and ``restore --clear`` removes it, under the journal
gate and with its override.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner

from engrava import LifecycleStatus
from engrava.cli.main import cli
from tests._corrupt_record_support import (
    CODECS,
    EDGE_DAMAGES,
    SENTINEL,
    THOUGHT_DAMAGES,
    Damage,
    edge,
    new_store,
    open_connection,
    thought,
)

if TYPE_CHECKING:
    from pathlib import Path

_DAMAGES = [
    next(d for d in THOUGHT_DAMAGES if d.name == "top-level-array"),
    next(d for d in THOUGHT_DAMAGES if d.name == "invalid-utf8-metadata-text"),
    next(d for d in THOUGHT_DAMAGES if d.name == "invalid-utf8-provenance-text"),
    next(d for d in THOUGHT_DAMAGES if d.name == "provenance-fails-its-model"),
]
_TEXT_INVALID = [d for d in _DAMAGES if d.name.startswith("invalid-utf8")]


@pytest.fixture(params=[False, True], ids=["journal-off", "journal-on"])
def journaling(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


def _store_raw(path: Path, table: str, row_id: str, damage: Damage) -> None:
    """Write a damage into one stored row with sqlite3, the way a damaged file holds it."""
    con = sqlite3.connect(path)
    try:
        for column, raw in (("metadata_json", damage.metadata), ("provenance", damage.provenance)):
            if raw is None:
                continue
            if isinstance(raw, tuple):
                kind, data = raw
                con.execute(
                    f"UPDATE {table} SET {column} = {'CAST(? AS TEXT)' if kind == 'text' else '?'} "  # noqa: S608
                    f"WHERE {table}_id = ?",
                    (data, row_id),
                )
            else:
                con.execute(
                    f"UPDATE {table} SET {column} = ? WHERE {table}_id = ?",  # noqa: S608
                    (raw, row_id),
                )
        con.commit()
    finally:
        con.close()


async def _build(
    path: Path,
    *,
    journaling: bool = False,
    archived: bool = False,
    expired: bool = False,
    encoding: str = "UTF-8",
) -> None:
    conn = await open_connection(path)
    try:
        if encoding != "UTF-8":
            await conn.execute(f'PRAGMA encoding = "{encoding}"')  # before the first table
        store = await new_store(conn, journaling=journaling)
        status = LifecycleStatus.ARCHIVED if archived else LifecycleStatus.ACTIVE
        await store.create_thought(
            thought("healthy", content="alpha healthy", lifecycle_status=status)
        )
        await store.create_thought(
            thought("damaged", content="alpha damaged", lifecycle_status=status)
        )
        await store.create_edge(edge("e-1", "healthy", "damaged"))
        if expired:
            await conn.execute("UPDATE thought SET expires_at = '2000-01-01T00:00:00+00:00'")
        await conn.commit()
    finally:
        await conn.close()


def _invoke(runner: CliRunner, *args: str) -> object:
    return runner.invoke(cli, ["--verbose", *args])


def _temp_debris(directory: Path) -> list[Path]:
    """Any leftover atomic-write temporary file (a leading dot, a trailing ``.tmp``)."""
    return [p for p in directory.glob(".*.tmp") if p.is_file()]


def _count(path: Path, table: str) -> int:
    con = sqlite3.connect(path)
    try:
        return int(con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])  # noqa: S608
    finally:
        con.close()


def _assert_names_the_record(output: str, kind: str, record_id: str, damage: Damage) -> None:
    assert "corrupt_record" in output
    assert f"stored {kind} '{record_id}'" in output
    for column in damage.columns:
        assert column in output
    assert SENTINEL not in output


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


class TestRecall:
    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_json_names_the_error_kind_and_the_record(
        self, runner: CliRunner, tmp_path: Path, damage: Damage
    ) -> None:
        path = tmp_path / "s.db"
        await _build(path)
        _store_raw(path, "thought", "damaged", damage)

        result = await asyncio.to_thread(
            _invoke, runner, "--db", str(path), "recall", "alpha", "--json"
        )

        assert result.exit_code == 1, result.output  # type: ignore[attr-defined]
        output = result.output  # type: ignore[attr-defined]
        error = json.loads(next(line for line in output.splitlines() if line.startswith("{")))
        assert error["schema"] == "engrava.cli.error.v1"
        assert error["error"] == "corrupt_record"
        assert "stored thought 'damaged'" in error["message"]
        assert SENTINEL not in output

    async def test_plain_output_names_the_record_too(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        path = tmp_path / "s.db"
        await _build(path)
        _store_raw(path, "thought", "damaged", _DAMAGES[0])

        result = await asyncio.to_thread(_invoke, runner, "--db", str(path), "recall", "alpha")

        assert result.exit_code == 1  # type: ignore[attr-defined]
        assert "stored thought 'damaged'" in result.output  # type: ignore[attr-defined]
        assert SENTINEL not in result.output  # type: ignore[attr-defined]

    async def test_control_a_healthy_store_still_recalls(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        path = tmp_path / "s.db"
        await _build(path)

        result = await asyncio.to_thread(
            _invoke, runner, "--db", str(path), "recall", "alpha", "--json"
        )

        assert result.exit_code == 0, result.output  # type: ignore[attr-defined]


class TestQuery:
    @pytest.mark.parametrize("damage", _TEXT_INVALID, ids=repr)
    async def test_a_find_over_an_invalid_utf8_payload_is_named(
        self, runner: CliRunner, tmp_path: Path, damage: Damage
    ) -> None:
        path = tmp_path / "s.db"
        await _build(path)
        _store_raw(path, "thought", "damaged", damage)

        result = await asyncio.to_thread(
            _invoke, runner, "--db", str(path), "query", "FIND thought"
        )

        output = result.output  # type: ignore[attr-defined]
        assert result.exit_code == 1, output  # type: ignore[attr-defined]
        assert "corrupt_record" in output
        assert "stored thought cannot be read" in output
        assert damage.columns[0] in output
        assert SENTINEL not in output
        assert "Could not decode" not in output

    async def test_a_passthrough_select_leaves_the_source_unknown(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        path = tmp_path / "s.db"
        await _build(path)
        _store_raw(path, "thought", "damaged", _TEXT_INVALID[0])

        result = await asyncio.to_thread(
            _invoke,
            runner,
            "--db",
            str(path),
            "query",
            "SELECT metadata_json AS payload FROM thought",
        )

        output = result.output  # type: ignore[attr-defined]
        assert result.exit_code == 1, output  # type: ignore[attr-defined]
        assert "a stored value cannot be decoded" in output
        assert "payload" not in output
        assert SENTINEL not in output


class TestSnapshotAndExport:
    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    @pytest.mark.parametrize("command", ["snapshot", "export"])
    async def test_a_damaged_thought_stops_it_and_leaves_no_file(
        self, runner: CliRunner, tmp_path: Path, command: str, damage: Damage
    ) -> None:
        path = tmp_path / "s.db"
        out = tmp_path / "out.jsonl"
        await _build(path)
        _store_raw(path, "thought", "damaged", damage)

        result = await asyncio.to_thread(
            _invoke, runner, "--db", str(path), command, "-o", str(out)
        )

        output = result.output  # type: ignore[attr-defined]
        assert result.exit_code == 1, output  # type: ignore[attr-defined]
        _assert_names_the_record(output, "thought", "damaged", damage)
        assert not out.exists()
        assert _temp_debris(tmp_path) == []

    @pytest.mark.parametrize("damage", EDGE_DAMAGES, ids=repr)
    @pytest.mark.parametrize("command", ["snapshot", "export"])
    async def test_a_damaged_edge_stops_it_too(
        self, runner: CliRunner, tmp_path: Path, command: str, damage: Damage
    ) -> None:
        path = tmp_path / "s.db"
        out = tmp_path / "out.jsonl"
        await _build(path)
        _store_raw(path, "edge", "e-1", damage)

        result = await asyncio.to_thread(
            _invoke, runner, "--db", str(path), command, "-o", str(out)
        )

        output = result.output  # type: ignore[attr-defined]
        assert result.exit_code == 1, output  # type: ignore[attr-defined]
        _assert_names_the_record(output, "edge", "e-1", damage)
        assert not out.exists()
        assert _temp_debris(tmp_path) == []

    @pytest.mark.parametrize("command", ["snapshot", "export"])
    async def test_an_existing_output_file_is_left_byte_identical(
        self, runner: CliRunner, tmp_path: Path, command: str
    ) -> None:
        path = tmp_path / "s.db"
        out = tmp_path / "out.jsonl"
        out.write_bytes(b"previous contents\n")
        await _build(path)
        _store_raw(path, "thought", "damaged", _DAMAGES[0])

        result = await asyncio.to_thread(
            _invoke, runner, "--db", str(path), command, "-o", str(out)
        )

        assert result.exit_code == 1  # type: ignore[attr-defined]
        assert out.read_bytes() == b"previous contents\n"

    @pytest.mark.parametrize("command", ["snapshot", "export"])
    async def test_control_a_healthy_store_is_written_as_before(
        self, runner: CliRunner, tmp_path: Path, command: str
    ) -> None:
        path = tmp_path / "s.db"
        out = tmp_path / "out.jsonl"
        await _build(path)

        result = await asyncio.to_thread(
            _invoke, runner, "--db", str(path), command, "-o", str(out)
        )

        assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
        assert out.exists()

    async def test_a_blob_payload_is_written_as_the_text_it_holds(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        """A decodable payload stored as a BLOB comes out as text, not as base64."""
        path = tmp_path / "s.db"
        out = tmp_path / "out.jsonl"
        await _build(path)
        con = sqlite3.connect(path)
        con.execute(
            "UPDATE thought SET metadata_json = ? WHERE thought_id = 'healthy'", (b'{"k": "v"}',)
        )
        con.commit()
        con.close()

        result = await asyncio.to_thread(
            _invoke, runner, "--db", str(path), "snapshot", "-o", str(out)
        )

        assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
        records = [json.loads(line) for line in out.read_text().splitlines()]
        healthy = next(r for r in records if r.get("data", {}).get("thought_id") == "healthy")
        assert healthy["data"]["metadata_json"] == '{"k": "v"}'


class TestGc:
    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_it_refuses_before_deleting_anything(
        self, runner: CliRunner, tmp_path: Path, journaling: bool, damage: Damage
    ) -> None:
        path = tmp_path / "s.db"
        await _build(path, journaling=journaling, archived=True)
        _store_raw(path, "thought", "damaged", damage)
        args = ["--db", str(path)]
        if journaling:
            config = tmp_path / "engrava.yaml"
            config.write_text(f"database:\n  path: {path}\njournal:\n  enabled: true\n")
            args += ["--config", str(config)]
        thoughts, edges, journal = (
            _count(path, "thought"),
            _count(path, "edge"),
            _count(path, "journal_entry"),
        )

        result = await asyncio.to_thread(_invoke, runner, *args, "gc")

        output = result.output  # type: ignore[attr-defined]
        assert result.exit_code == 1, output  # type: ignore[attr-defined]
        _assert_names_the_record(output, "thought", "damaged", damage)
        assert (_count(path, "thought"), _count(path, "edge"), _count(path, "journal_entry")) == (
            thoughts,
            edges,
            journal,
        )

    async def test_the_expired_sweep_refuses_too(self, runner: CliRunner, tmp_path: Path) -> None:
        path = tmp_path / "s.db"
        await _build(path, expired=True)
        _store_raw(path, "thought", "damaged", _DAMAGES[0])
        thoughts = _count(path, "thought")

        result = await asyncio.to_thread(_invoke, runner, "--db", str(path), "gc", "--expired")

        assert result.exit_code == 1, result.output  # type: ignore[attr-defined]
        assert "corrupt_record" in result.output  # type: ignore[attr-defined]
        assert _count(path, "thought") == thoughts

    async def test_control_a_healthy_store_is_collected_as_before(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        path = tmp_path / "s.db"
        await _build(path, archived=True)

        result = await asyncio.to_thread(_invoke, runner, "--db", str(path), "gc")

        assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
        assert _count(path, "thought") == 0


class TestInfo:
    async def test_it_hydrates_nothing_and_stays_successful(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        path = tmp_path / "s.db"
        await _build(path)
        _store_raw(path, "thought", "damaged", _DAMAGES[1])

        result = await asyncio.to_thread(
            _invoke, runner, "--db", str(path), "--format", "json", "info"
        )

        assert result.exit_code == 0, result.output  # type: ignore[attr-defined]


class TestRestore:
    """``restore`` is administrative recovery: it replaces a damaged row, ``--clear`` removes it."""

    async def _prepare(
        self, runner: CliRunner, tmp_path: Path, damage: Damage, *, journaling: bool
    ) -> tuple[Path, Path]:
        path = tmp_path / "live.db"
        await _build(path, journaling=journaling)
        snapshot = tmp_path / "before.jsonl"
        result = await asyncio.to_thread(
            runner.invoke, cli, ["--db", str(path), "snapshot", "-o", str(snapshot)]
        )
        assert result.exit_code == 0, result.output
        con = sqlite3.connect(path)
        con.execute(
            "INSERT INTO thought (thought_id, thought_type, essence, content, content_hash,"
            " priority, lifecycle_status, created_cycle, updated_cycle, source, source_type) "
            "SELECT 'extra', thought_type, essence, content, content_hash,"
            " priority, lifecycle_status, created_cycle, updated_cycle, source, source_type "
            "FROM thought WHERE thought_id = 'healthy'"
        )
        con.commit()
        con.close()
        _store_raw(path, "thought", "damaged", damage)
        _store_raw(path, "thought", "extra", damage)
        return path, snapshot

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_merge_replaces_the_damaged_row_and_keeps_the_others(
        self, runner: CliRunner, tmp_path: Path, journaling: bool, damage: Damage
    ) -> None:
        path, snapshot = await self._prepare(runner, tmp_path, damage, journaling=journaling)
        args = ["--db", str(path), "restore", "-i", str(snapshot)]
        if journaling:
            # The journal gate refuses a colliding replace once a journal exists...
            gated = await asyncio.to_thread(_invoke, runner, *args)
            assert gated.exit_code != 0  # type: ignore[attr-defined]
            assert SENTINEL not in gated.output  # type: ignore[attr-defined]
            # ...and its override replaces the row.
            args.append("--orphan-journal-entries")

        result = await asyncio.to_thread(_invoke, runner, *args)

        assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
        assert SENTINEL not in result.output  # type: ignore[attr-defined]
        read = await asyncio.to_thread(
            _invoke, runner, "--db", str(path), "recall", "alpha", "--json"
        )
        # "extra" is not in the snapshot, so it stays damaged and still stops a recall.
        assert read.exit_code == 1  # type: ignore[attr-defined]
        assert "stored thought 'extra'" in read.output  # type: ignore[attr-defined]
        assert "stored thought 'damaged'" not in read.output  # type: ignore[attr-defined]

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_clear_removes_the_damaged_rows(
        self, runner: CliRunner, tmp_path: Path, journaling: bool, damage: Damage
    ) -> None:
        path, snapshot = await self._prepare(runner, tmp_path, damage, journaling=journaling)

        result = await asyncio.to_thread(
            _invoke, runner, "--db", str(path), "restore", "-i", str(snapshot), "--clear"
        )

        assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
        assert SENTINEL not in result.output  # type: ignore[attr-defined]
        read = await asyncio.to_thread(
            _invoke, runner, "--db", str(path), "recall", "alpha", "--json"
        )
        assert read.exit_code == 0, read.output  # type: ignore[attr-defined]
        assert _count(path, "thought") == 2


@pytest.mark.parametrize("encoding", ["UTF-16le", "UTF-16be"])
class TestAUtf16Store:
    """The error kind and the secrecy rule hold in a UTF-16 database."""

    #: A model-invalid payload (text), and a payload stored as a BLOB that is not valid UTF-16.
    _DAMAGES = ("model-invalid", "blob-lone-surrogate")

    @staticmethod
    def _damage(path: Path, kind: str, encoding: str, *, table: str, row_id: str) -> None:
        codec = CODECS[encoding]
        con = sqlite3.connect(path)
        try:
            value: str | bytes = (
                f'["{SENTINEL}"]'
                if kind == "model-invalid"
                else "\ud800".encode(codec, "surrogatepass")
            )
            con.execute(
                f"UPDATE {table} SET metadata_json = ? WHERE {table}_id = ?",  # noqa: S608
                (value, row_id),
            )
            con.commit()
        finally:
            con.close()

    @pytest.mark.parametrize("kind", _DAMAGES)
    async def test_recall_names_the_thought(
        self, runner: CliRunner, tmp_path: Path, encoding: str, kind: str
    ) -> None:
        path = tmp_path / "s.db"
        await _build(path, encoding=encoding)
        self._damage(path, kind, encoding, table="thought", row_id="damaged")

        result = await asyncio.to_thread(
            _invoke, runner, "--db", str(path), "recall", "alpha", "--json"
        )

        output = result.output  # type: ignore[attr-defined]
        assert result.exit_code == 1, output  # type: ignore[attr-defined]
        error = json.loads(next(line for line in output.splitlines() if line.startswith("{")))
        assert error["error"] == "corrupt_record"
        assert "stored thought 'damaged'" in error["message"]
        assert SENTINEL not in output

    @pytest.mark.parametrize("kind", _DAMAGES)
    @pytest.mark.parametrize("command", ["export", "snapshot"])
    async def test_export_and_snapshot_name_the_edge_and_leave_no_file(
        self, runner: CliRunner, tmp_path: Path, encoding: str, kind: str, command: str
    ) -> None:
        path = tmp_path / "s.db"
        out = tmp_path / "out.json"
        await _build(path, encoding=encoding)
        self._damage(path, kind, encoding, table="edge", row_id="e-1")

        result = await asyncio.to_thread(
            _invoke, runner, "--db", str(path), command, "-o", str(out)
        )

        output = result.output  # type: ignore[attr-defined]
        assert result.exit_code == 1, output  # type: ignore[attr-defined]
        assert "corrupt_record" in output
        assert "stored edge 'e-1'" in output
        assert SENTINEL not in output
        assert not out.exists()
        assert _temp_debris(tmp_path) == []

    async def test_control_a_healthy_utf16_store_exports_as_before(
        self, runner: CliRunner, tmp_path: Path, encoding: str
    ) -> None:
        path = tmp_path / "s.db"
        out = tmp_path / "out.json"
        await _build(path, encoding=encoding)

        result = await asyncio.to_thread(
            _invoke, runner, "--db", str(path), "export", "-o", str(out)
        )

        assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
        exported = json.loads(out.read_text())
        assert {t["thought_id"] for t in exported["thoughts"]} == {"healthy", "damaged"}
