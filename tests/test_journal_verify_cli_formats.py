"""``engrava verify`` names the entries in the earlier hash format and fails an unreadable row.

The text and the JSON output of a journal written in the first hash format, of one that mixes
both formats, and of one in the second format only (whose text is unchanged); and the failed
output for a row that cannot be read.
"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

from click.testing import CliRunner

from engrava.cli.main import cli
from engrava.infrastructure.sqlite.journal_writer import JournalWriter
from tests._journal_hash_support import build_chain, insert_rows, open_db, set_column

if TYPE_CHECKING:
    from pathlib import Path

#: The text of a clean journal in the second format only, as it has always been.
_PLAIN_OK = "Journal integrity OK \u2014 3 entries verified.\n"


async def _seed(
    path: Path, formats: list[bool], *, appended: int = 0, damage_delta_at: int | None = None
) -> None:
    connection = await open_db(path)
    try:
        await insert_rows(connection, build_chain(formats))
        writer = JournalWriter(connection)
        for index in range(appended):
            await writer.append("UPDATE_THOUGHT", f"new{index}", {"before": None, "after": {}})
        await connection.commit()
        if damage_delta_at is not None:
            await set_column(connection, damage_delta_at, "delta", "not json")
    finally:
        await connection.close()


def _verify(path: Path, *, output: str = "text") -> tuple[int, str]:
    arguments = ["--db", str(path)]
    if output == "json":
        arguments += ["--format", "json"]
    result = CliRunner().invoke(cli, [*arguments, "verify"])
    return result.exit_code, result.output


class TestTheTextOutput:
    def test_a_journal_in_the_second_format_only_prints_what_it_always_printed(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "second.db"
        asyncio.run(_seed(path, [False] * 3))

        assert _verify(path) == (0, _PLAIN_OK)

    def test_a_journal_in_the_first_format_names_the_count(self, tmp_path: Path) -> None:
        path = tmp_path / "first.db"
        asyncio.run(_seed(path, [True] * 3))

        code, output = _verify(path)

        assert code == 0
        assert output.startswith("Journal integrity OK")
        assert "3 entries verified" in output
        assert "3 of them in the earlier hash format" in output

    def test_a_mixed_journal_names_the_count_of_the_earlier_entries_only(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "mixed.db"
        asyncio.run(_seed(path, [True, True], appended=2))

        code, output = _verify(path)

        assert code == 0
        assert "4 entries verified" in output
        assert "2 of them in the earlier hash format" in output

    def test_a_failed_verification_names_the_count_when_there_is_one(self, tmp_path: Path) -> None:
        path = tmp_path / "failed.db"
        asyncio.run(_seed(path, [True, True, False]))
        asyncio.run(_edit(path, 3, "created_at", "1999-01-01T00:00:00+00:00"))

        code, output = _verify(path)

        assert code == 1
        assert "Journal integrity FAILED at sequence 3" in output
        assert "2 in the earlier hash format" in output

    def test_a_failed_verification_without_earlier_entries_says_nothing_of_them(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "failed-plain.db"
        asyncio.run(_seed(path, [False] * 3))
        asyncio.run(_edit(path, 2, "created_at", "1999-01-01T00:00:00+00:00"))

        code, output = _verify(path)

        assert code == 1
        assert "FAILED at sequence 2" in output
        assert "earlier hash format" not in output

    def test_an_unreadable_row_is_a_failed_verification_and_not_a_traceback(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "unreadable.db"
        asyncio.run(_seed(path, [False] * 3, damage_delta_at=2))

        code, output = _verify(path)

        assert code == 1
        assert "Journal integrity FAILED at sequence 2" in output
        assert "column delta" in output
        assert "Traceback" not in output


class TestTheJsonOutput:
    def test_it_carries_legacy_entries_for_a_first_format_journal(self, tmp_path: Path) -> None:
        path = tmp_path / "first-json.db"
        asyncio.run(_seed(path, [True] * 3))

        code, output = _verify(path, output="json")

        payload = json.loads(output)
        assert code == 0
        assert (payload["valid"], payload["entries_checked"]) == (True, 3)
        assert payload["legacy_entries"] == 3

    def test_it_carries_legacy_entries_for_a_mixed_journal(self, tmp_path: Path) -> None:
        path = tmp_path / "mixed-json.db"
        asyncio.run(_seed(path, [True, True], appended=2))

        _code, output = _verify(path, output="json")

        payload = json.loads(output)
        assert (payload["entries_checked"], payload["legacy_entries"]) == (4, 2)

    def test_it_carries_zero_for_a_second_format_journal(self, tmp_path: Path) -> None:
        path = tmp_path / "second-json.db"
        asyncio.run(_seed(path, [False] * 3))

        _code, output = _verify(path, output="json")

        assert json.loads(output)["legacy_entries"] == 0

    def test_an_unreadable_row_is_reported_in_the_payload(self, tmp_path: Path) -> None:
        path = tmp_path / "unreadable-json.db"
        asyncio.run(_seed(path, [False] * 3, damage_delta_at=3))

        code, output = _verify(path, output="json")

        payload = json.loads(output)
        assert code == 1
        assert (payload["valid"], payload["first_invalid_sequence"]) == (False, 3)


async def _edit(path: Path, sequence: int, column: str, value: str) -> None:
    connection = await open_db(path)
    try:
        await set_column(connection, sequence, column, value)
    finally:
        await connection.close()
