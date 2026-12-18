"""``engrava query`` names a missing thought and an unusable revision token.

Both are mistakes in the query, not an unexpected failure: the stderr text carries the typed
message in the style ``query`` already uses for MindQL execution errors, stdout stays empty
(under ``--format json`` too), the exit code stays 1 and the stored state is unchanged. The
two routes that execute a query are covered: the bare ``--db`` connection and the store a
``--config`` file builds for a mutation.
"""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING

import aiosqlite
import pytest
from click.testing import CliRunner

from engrava.cli.main import cli
from tests._corrupt_record_writes_support import world
from tests._mindql_mutation_support import seeded_store

if TYPE_CHECKING:
    from pathlib import Path

_MISSING = "DELETE THOUGHT 'absent'"
_UNDECODABLE_REVISION = "UPDATE THOUGHT 't-1' SET essence = 'changed' EXPECT REVISION 'garbage'"


@pytest.fixture(autouse=True)
def _no_inherited_engrava_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test without the caller's ``ENGRAVA_*`` variables.

    ``ENGRAVA_DB`` outranks a ``--config`` file, so an inherited one would send the
    ``--config`` route, and its ``DELETE``, to the caller's own database.
    """
    for name in [name for name in os.environ if name.startswith("ENGRAVA_")]:
        monkeypatch.delenv(name)


def _build_db(path: Path) -> Path:
    async def build() -> None:
        conn, _, _ = await seeded_store(str(path))
        await conn.close()

    asyncio.run(build())
    return path


def _tables(db: Path) -> dict[str, list[tuple[object, ...]]]:
    """Every row of the thought, edge, action and journal tables."""

    async def read() -> dict[str, list[tuple[object, ...]]]:
        async with aiosqlite.connect(db) as conn:
            return await world(conn)

    return asyncio.run(read())


def _route_args(route: str, tmp_path: Path, db: Path) -> list[str]:
    if route == "db":
        return ["--db", str(db)]
    config = tmp_path / "engrava.yaml"
    config.write_text(f"database:\n  path: {db}\n", encoding="utf-8")
    return ["--config", str(config)]


@pytest.mark.parametrize("route", ["db", "config"])
@pytest.mark.parametrize("output_format", ["json", "table"])
@pytest.mark.parametrize(
    ("mql", "stderr"),
    [
        (_MISSING, "Query error: Thought not found: absent\n"),
        (
            _UNDECODABLE_REVISION,
            "Query error: Invalid revision token: no known version prefix (expected 'rv1.')\n",
        ),
    ],
)
def test_the_error_is_named_and_nothing_is_written(
    tmp_path: Path, route: str, output_format: str, mql: str, stderr: str
) -> None:
    """Stderr is exactly the named error, stdout is empty, the exit code is 1, no table changes."""
    db = _build_db(tmp_path / "a.db")
    before = _tables(db)

    result = CliRunner().invoke(
        cli, [*_route_args(route, tmp_path, db), "--format", output_format, "query", mql]
    )

    assert result.exit_code == 1
    assert result.stderr == stderr
    assert result.stdout == ""
    assert _tables(db) == before
