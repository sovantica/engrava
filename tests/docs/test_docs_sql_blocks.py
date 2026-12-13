"""The documented SQL runs, and what the pages say it does holds.

Two of the four ``sql`` fences registered as ``raw-sql-illustration`` are already extracted
from their page and run by other tests (``docs/error-handling.md`` by
``tests/test_corrupt_record_blocked_repairs.py``, ``docs/upgrade.md`` by
``tests/test_scope_on_writes.py``); they are listed here so that a fence nobody runs is
noticed. This module extracts and runs the other two, and the SQL arguments of the exempt
``sqlite3`` command lines:

* the named-parameter ``SELECT`` of ``docs/guides/migrating-from-other-memory.md`` runs with
  ``user_id`` bound, and returns exactly the two thoughts of that user, most recent first;
* ``docs/data-lifecycle.md``'s ``VACUUM`` and ``VACUUM INTO`` are both seen to run, and the
  file ``VACUUM INTO`` writes opens as an engrava store with the source's thought count;
* the exempt ``sqlite3`` lines: ``VACUUM INTO``, ``PRAGMA wal_checkpoint(TRUNCATE)`` (which
  must return ``(0, 0, 0)`` on a closed and reopened store with no other connection) and the
  full-text ``'rebuild'``, whose statement must equal the literal ``tests/test_cli.py`` runs.
  The ``.backup`` dot-command is listed as not run.

A preflight checks every statement before the new tests run it: each ``VACUUM INTO`` target is
a literal relative path that resolves inside the sandbox (no ``file:`` URI), and nothing opens
another file (``ATTACH``, ``load_extension``). Both entry points, the fence runner and the
exempt-argument runner, go through it. The existing tests that already run page SQL keep
running it as they do today.

Documented SQL does not run in the pytest process. All the statements of one call run in one
child Python process, started through the one runner of ``_docs_sandbox`` (``run_process``): the
built environment, the sandbox's ``python`` launcher (so the network guard and the write guard
are installed, and the launcher checks that they are), the sandbox as working directory, and a
process group that is killed at :data:`SQL_TIMEOUT`, so a statement with no end fails the test
naming the fence instead of holding the suite. The child imports only the standard library, runs
each statement and prints one JSON result: the rows with their types kept, the statements SQLite
traced, and its own process id. The fixtures and the checks around the runner (the seed, the
count of a copy) are the tests' own constant code and open ``sqlite3`` and ``aiosqlite``
connections directly, as the rest of the suite does.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import PurePath
from typing import TYPE_CHECKING, Any

import pytest

from engrava import open_read_only
from engrava.infrastructure.sqlite.engrava_core import CORE_SCHEMA_HEAD_VERSION
from tests.docs._docs_pages import REPO_ROOT, append_fence, copy_pages, edit_page, fenced_blocks
from tests.docs._docs_sandbox import (
    build_environment,
    docs_test_environment,
    make_sandbox,
    process_is_alive,
    run_process,
    write_launchers,
)
from tests.docs._docs_synthetic import (
    assert_autouse_guard_is_active,
    assert_guard_refuses_all_three_calls,
)
from tests.docs._docs_template import (
    make_thought,
    write_store,
)
from tests.docs._md_blocks import ExemptionReason, block_digest
from tests.docs.test_docs_examples_full_census import BARE_AND_MISC_BLOCKS
from tests.docs.test_docs_shell_examples import EXEMPT_BASH_BLOCKS, _anchor_matches
from tests.test_cli import _FTS_REBUILD_STATEMENT

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    from engrava import ThoughtRecord
    from tests.docs._md_blocks import CodeBlock
    from tests.docs._network_guard import RecordingTransport

pytestmark = pytest.mark.integration

CensusRow = tuple[str, str, str, ExemptionReason, str]
ExemptRow = tuple[str, str, ExemptionReason, str]

# Page, language, anchor, digest and how the fence is covered: ``named-parameter``,
# ``vacuum``, or ``elsewhere`` (the file that runs it already).
FENCES: tuple[tuple[str, str, str, str, str], ...] = (
    ("docs/data-lifecycle.md", "sql", "VACUUM INTO 'copy.db'", "cd6fe83d833e30f8", "vacuum"),
    (
        "docs/guides/migrating-from-other-memory.md",
        "sql",
        "json_extract(metadata_json",
        "c8d8688ac76f417d",
        "named-parameter",
    ),
    (
        "docs/upgrade.md",
        "sql",
        "json_each(metadata_json) WHERE key = 'scope'",
        "3670092f4498c8cd",
        "elsewhere:tests/test_scope_on_writes.py",
    ),
    (
        "docs/error-handling.md",
        "sql",
        "DROP INDEX idx_thought_prov_session",
        "bba490bb5eae2b84",
        "elsewhere:tests/test_corrupt_record_blocked_repairs.py",
    ),
)

# Exempt ``sqlite3`` blocks: page, anchor, digest and the result the page claims for the SQL.
EXEMPT_SQL: tuple[tuple[str, str, str, str], ...] = (
    (
        "docs/backup-and-recovery.md",
        "VACUUM INTO 'engrava-backup.db'",
        "4e3cb5488560033b",
        "vacuum-into",
    ),
    ("docs/backup-and-recovery.md", "test -f engrava.db", "fc844eb00d129556", "wal-checkpoint"),
    ("docs/troubleshooting.md", "INSERT INTO thought_fts", "090cf395f71ce64e", "fts-rebuild"),
)

#: ``(user_id, updated_cycle, id)`` of the thoughts of the named-parameter query's store.
USER_ID = "u-1"
_USER_ROWS = (("t-old", USER_ID, 5), ("t-new", USER_ID, 9), ("t-other", "u-2", 7))
EXPECTED_USER_ROWS = [("t-new", "essence of t-new"), ("t-old", "essence of t-old")]

_SQLITE3_RE = re.compile(r"sqlite3\s+(?P<database>\S+)\s+(?P<argument>\"[^\"]*\"|'[^']*')")


class SqlRefusedError(AssertionError):
    """SQL the preflight refused to run."""


# ---------------------------------------------------------------------------
# Statements, the preflight and the two entry points
# ---------------------------------------------------------------------------


def _trailing_comments(sql: str, end: int) -> int:
    """Return where the comments that start on the line of a statement's boundary end.

    From ``end`` (just after the ``;``) only white space and complete comments are consumed, each
    character once. A comment that starts on the boundary's line belongs to the statement, even
    when a block comment continues onto later lines; a comment that starts on a later line does
    not. A block comment that is never closed is not consumed.
    """
    length = len(sql)
    last = position = end
    while True:
        while position < length and sql[position] in " \t\r":
            position += 1
        if sql.startswith("--", position):
            newline = sql.find("\n", position)
            return length if newline == -1 else newline
        if not sql.startswith("/*", position):
            return last
        close = sql.find("*/", position + 2)
        if close == -1:
            return last
        crossed = sql.find("\n", position, close) != -1
        last = position = close + 2
        if crossed:
            return last


def split_statements(sql: str) -> list[str]:
    """Split SQL text into statements at complete-statement boundaries, anywhere in the text.

    The text is cut at a ``;`` when SQLite says the text from the start of the statement through
    that ``;`` is a complete statement, so a ``;`` in a string literal, a quoted name or a comment
    does not split, a ``CREATE TRIGGER ... BEGIN ...; END;`` stays one statement, and two
    statements on one line are two. After a boundary only white space and complete comments are
    consumed: a comment that starts on the boundary's line stays with its statement, even when it
    continues onto later lines, and a comment that starts on a later line begins the next
    statement. At the end, the text that remains may hold only white space and complete comments;
    anything else, an unterminated ``/*`` included, is refused as an incomplete statement.
    """
    statements: list[str] = []
    start = 0
    at = sql.find(";")
    while at != -1:
        if sqlite3.complete_statement(sql[start : at + 1]):
            end = _trailing_comments(sql, at + 1)
            statements.append(sql[start:end].strip())
            start = end
            at = sql.find(";", end)
        else:
            at = sql.find(";", at + 1)
    rest = sql[start:]
    assert not sql_tokens(rest), f"the SQL ends in an incomplete statement: {rest!r}"
    return statements


_SQL_TOKEN_RE = re.compile(
    r"""
      (?P<comment>--[^\n]*|/\*.*?\*/)
    | (?P<string>'(?:[^']|'')*')
    | (?P<ident>"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\])
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<space>\s+)
    | (?P<other>.)
    """,
    re.VERBOSE | re.DOTALL,
)


def sql_tokens(sql: str) -> list[tuple[str, str]]:
    """Split SQL into ``(kind, text)`` tokens, comments and white space dropped.

    The kinds are ``string``, ``ident`` (a quoted name), ``word`` and ``other``. A word inside
    a string literal or a comment is not a word, and a comment between two keywords does not
    join or hide them.
    """
    return [
        (match.lastgroup or "other", match.group())
        for match in _SQL_TOKEN_RE.finditer(sql)
        if match.lastgroup not in {"comment", "space"}
    ]


def _is_word(token: tuple[str, str], name: str) -> bool:
    return token[0] == "word" and token[1].upper() == name


def _vacuum_into_target(
    tokens: Sequence[tuple[str, str]], start: int
) -> tuple[tuple[str, str], tuple[str, str] | None] | None:
    """Return the target of a ``VACUUM [schema] INTO target`` that begins at ``start``.

    Returns:
        ``None`` for a ``VACUUM`` with no ``INTO``; else the target's first token and the token
        after it (``None`` at the end of the text).

    """
    position = start + 1
    if (
        position < len(tokens)
        and tokens[position][0] in {"word", "ident", "string"}
        and not _is_word(tokens[position], "INTO")
    ):
        position += 1
    if position >= len(tokens) or not _is_word(tokens[position], "INTO"):
        return None
    if position + 1 >= len(tokens):
        return ("other", ""), None
    following = tokens[position + 2] if position + 2 < len(tokens) else None
    return tokens[position + 1], following


def _check_destination(
    target: tuple[str, str], following: tuple[str, str] | None, sandbox: Path
) -> None:
    """A ``VACUUM INTO`` destination is one string literal naming a relative file in the sandbox."""
    if target[0] != "string" or (following is not None and following != ("other", ";")):
        message = f"the VACUUM INTO target starting at {target[1]!r} is not a string literal"
        raise SqlRefusedError(message)
    path = target[1][1:-1].replace("''", "'")
    if not path:
        message = "the VACUUM INTO target is empty"
        raise SqlRefusedError(message)
    if path.startswith("file:"):
        message = f"the VACUUM INTO target {path!r} is a URI"
        raise SqlRefusedError(message)
    if PurePath(path).is_absolute():
        message = f"the VACUUM INTO target {path!r} is absolute, not a relative path"
        raise SqlRefusedError(message)
    if sandbox.resolve() not in (sandbox / path).resolve().parents:
        message = f"the VACUUM INTO target {path!r} resolves outside the sandbox"
        raise SqlRefusedError(message)


def preflight_sql(sql: str, sandbox: Path) -> None:
    """Refuse SQL that could reach a file outside the sandbox.

    The statement is read as SQLite reads it, token by token. Every ``VACUUM [schema] INTO``
    target must be a string literal naming a literal relative filesystem path (no ``file:`` URI
    and no absolute path) that resolves to a file inside the sandbox, and no statement may open
    another file (``ATTACH``, a ``load_extension`` call).

    Raises:
        SqlRefusedError: Naming what was refused.

    """
    tokens = sql_tokens(sql)
    for kind, text in tokens:
        name = text.strip('"`[]').lower() if kind in {"word", "ident"} else ""
        if name in {"attach", "load_extension"}:
            message = f"{name.upper() if name == 'attach' else name} opens or loads another file"
            raise SqlRefusedError(message)
    for index, token in enumerate(tokens):
        found = _vacuum_into_target(tokens, index) if _is_word(token, "VACUUM") else None
        if found is not None:
            _check_destination(*found, sandbox)


@dataclass(frozen=True)
class SqlResult:
    """What running SQL produced.

    Attributes:
        rows: The rows of each statement, with the types SQLite returned.
        trace: The statements SQLite traced.
        pid: The process id of the child that ran the SQL (0 for a result that was not run).

    """

    rows: list[list[tuple[object, ...]]]
    trace: list[str]
    pid: int = 0


class SqlTimeoutError(AssertionError):
    """The SQL of a fence or an exempt line outlived :data:`SQL_TIMEOUT`; its group was killed."""

    def __init__(self, message: str, pid: int) -> None:
        super().__init__(message)
        self.pid = pid


#: Seconds the SQL of one fence or one exempt line may run before its process group is killed.
#: Generous: no documented statement runs for more than a fraction of a second on the fixtures.
SQL_TIMEOUT = 60.0

#: What the child process runs (``python -c``). Standard library only. It prints a line
#: ``{"start": index}`` before each statement, so that a killed child can be asked which statement
#: it was in, and one last line with the typed rows, the trace, its pid and the error, if any.
_SQL_CHILD = """\
import json
import os
import sqlite3
import sys


def typed(value):
    if value is None:
        return ["null", None]
    if isinstance(value, int):
        return ["int", value]
    if isinstance(value, float):
        return ["float", repr(value)]
    if isinstance(value, str):
        return ["str", value]
    if isinstance(value, bytes):
        return ["blob", value.hex()]
    raise TypeError("SQLite returned a " + type(value).__name__)


def emit(line):
    sys.stdout.write(json.dumps(line) + "\\n")
    sys.stdout.flush()


request = json.loads(sys.argv[1])
trace = []
rows = []
error = None
connection = None
try:
    connection = sqlite3.connect(request["database"], isolation_level=None)
    connection.set_trace_callback(trace.append)
    for index, statement in enumerate(request["statements"]):
        emit({"start": index})
        fetched = connection.execute(statement, request["params"]).fetchall()
        rows.append([[typed(value) for value in row] for row in fetched])
except sqlite3.Error as failure:
    error = {"class": type(failure).__name__, "message": str(failure)}
finally:
    if connection is not None:
        connection.close()
emit({"pid": os.getpid(), "trace": trace, "rows": rows, "error": error})
"""

_DECODERS: dict[str, Callable[[Any], object]] = {
    "null": lambda _text: None,
    "int": int,
    "float": float,
    "str": str,
    "blob": bytes.fromhex,
}


def _decode(pair: list[Any]) -> object:
    kind, value = pair
    return _DECODERS[kind](value)


def _events(output: str, *, strict: bool) -> list[dict[str, Any]]:
    """Read the JSON lines a child printed; a killed child's last line may be cut short."""
    events: list[dict[str, Any]] = []
    for line in output.splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            if strict:
                message = f"the SQL process printed a line that is not JSON: {line[:200]!r}"
                raise AssertionError(message) from None
    return events


def execute_sql(
    database: Path, sandbox: Path, sql: str, params: dict[str, object] | None = None
) -> SqlResult:
    """Run each statement of ``sql`` on ``database`` in a child process, in the sandbox.

    Raises:
        sqlite3.Error: The class SQLite raised in the child, with its message.
        SqlTimeoutError: When the child outlived :data:`SQL_TIMEOUT` and its group was killed;
            the message gives the first words of the statement it was in.
        AssertionError: When the child ended without a result (a failed guard check, a crash).

    """
    statements = split_statements(sql)
    box = make_sandbox(sandbox, {})
    write_launchers(box)
    request = json.dumps(
        {"database": str(database), "statements": statements, "params": params or {}}
    )
    result = run_process(
        [str(box.bin_dir / "python"), "-c", _SQL_CHILD, request],
        cwd=box.path,
        env=build_environment(box),
        timeout=SQL_TIMEOUT,
        merge_stderr=False,
    )
    events = _events(result.output, strict=not result.timed_out)
    if result.timed_out:
        started = [event["start"] for event in events if "start" in event]
        words = " ".join(statements[started[-1]].split())[:80] if started else "before the first"
        message = (
            f"the statement did not finish within {SQL_TIMEOUT:g} s and its process group was "
            f"killed: {words!r}"
        )
        raise SqlTimeoutError(message, result.pid)
    if result.returncode != 0 or not events or "pid" not in events[-1]:
        message = (
            f"the SQL process ended with status {result.returncode} and no result: "
            f"{result.stderr.strip()[-400:]!r}"
        )
        raise AssertionError(message)
    final = events[-1]
    if final["error"] is not None:
        failure = getattr(sqlite3, final["error"]["class"], sqlite3.Error)
        raise failure(final["error"]["message"])
    rows = [[tuple(_decode(pair) for pair in row) for row in fetched] for fetched in final["rows"]]
    return SqlResult(rows, final["trace"], final["pid"])


def run_fence(
    database: Path,
    sandbox: Path,
    sql: str,
    params: dict[str, object] | None = None,
    executor: Callable[..., SqlResult] = execute_sql,
) -> SqlResult:
    """Run the SQL of a ``sql`` fence, after the preflight."""
    preflight_sql(sql, sandbox)
    return executor(database, sandbox, sql, params)


def run_exempt_argument(
    database: Path,
    sandbox: Path,
    sql: str,
    executor: Callable[..., SqlResult] = execute_sql,
) -> SqlResult:
    """Run the SQL argument of an exempt ``sqlite3`` line, after the same preflight."""
    preflight_sql(sql, sandbox)
    return executor(database, sandbox, sql, None)


# ---------------------------------------------------------------------------
# A freshly created, seeded engrava database
# ---------------------------------------------------------------------------


def seed_database(path: Path) -> None:
    """Create a file-backed store with the three thoughts of the named-parameter query, closed.

    The store is built by the shared ``write_store`` helper: it takes the path as a path (a
    configuration file with the path written into its YAML was cut at a `` #`` in the scratch
    root).
    """
    write_store(
        path,
        [
            make_thought(
                thought_id, f"content of {thought_id}", cycle=cycle, metadata={"user_id": user_id}
            ).model_copy(update={"essence": f"essence of {thought_id}"})
            for thought_id, user_id, cycle in _USER_ROWS
        ],
    )
    # The store a configuration builds is in WAL mode (``wal_mode`` defaults to on), and the
    # checkpoint the backup page runs only means something in that mode.
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")


@pytest.fixture(autouse=True)
def hermetic(tmp_path: Path) -> Iterator[RecordingTransport]:
    """Run every test of this module under the network guard, with a clean environment."""
    with docs_test_environment(tmp_path) as transport:
        yield transport


def _sandbox(tmp_path: Path) -> tuple[Path, Path]:
    """Return a sandbox directory and a freshly created, seeded database inside it."""
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    database = sandbox / "engrava.db"
    seed_database(database)
    return sandbox, database


def _count(path: Path) -> int:
    with contextlib.closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as connection:
        return int(connection.execute("SELECT COUNT(*) FROM thought").fetchone()[0])


async def _read_thought(path: Path, thought_id: str) -> ThoughtRecord | None:
    async with open_read_only(path) as store:
        return await store.get_thought(thought_id)


def _opens_as_a_store(path: Path, thoughts: int, thought_id: str = "t-new") -> None:
    """Check that a copy is an engrava store: the version, integrity, the count, and a read.

    The last step opens the copy read-only through engrava and reads one seeded thought by id,
    checking its content: a database stamped at the head version whose ``thought`` table is
    something else passes the first three and fails there.
    """
    with contextlib.closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == CORE_SCHEMA_HEAD_VERSION
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert _count(path) == thoughts
    try:
        found = asyncio.run(_read_thought(path, thought_id))
    except sqlite3.Error as exc:
        message = f"{path.name}: engrava cannot read thought {thought_id!r} from the copy: {exc}"
        raise AssertionError(message) from None
    assert found is not None, f"{path.name}: engrava finds no thought {thought_id!r} in the copy"
    assert found.content == f"content of {thought_id}", (
        f"{path.name}: thought {thought_id!r} has content {found.content!r}"
    )


# ---------------------------------------------------------------------------
# The fences
# ---------------------------------------------------------------------------


def discover_fences(
    root: Path, census_rows: Sequence[CensusRow]
) -> list[tuple[CodeBlock, str, str]]:
    """Find the ``raw-sql-illustration`` ``sql`` fences the census registers under ``root``.

    Returns:
        ``(block, digest, how it is covered)``; a fence with no row here is covered by the
        generic handler, which runs every statement and expects each to succeed.

    """
    found: list[tuple[CodeBlock, str, str]] = []
    known = {(rel, anchor): (digest, how) for rel, _l, anchor, digest, how in FENCES}
    for rel, language, anchor, reason, _digest in census_rows:
        if reason is not ExemptionReason.RAW_SQL_ILLUSTRATION or language != "sql":
            continue
        matches = [
            block
            for block in fenced_blocks(root, "sql")
            if block.rel == rel and anchor in block.body
        ]
        assert len(matches) == 1, f"anchor {anchor!r} matched {len(matches)} sql fences in {rel}"
        digest, how = known.get((rel, anchor), ("", "generic"))
        found.append((matches[0], digest, how))
    return found


def check_fence(sandbox: Path, database: Path, block: CodeBlock, digest: str, how: str) -> None:
    """Run one ``sql`` fence the way its row says, and check what the page claims.

    A statement that does not finish within :data:`SQL_TIMEOUT` fails the check, and the failure
    names the fence.
    """
    try:
        _check_fence(sandbox, database, block, digest, how)
    except SqlTimeoutError as exc:
        message = f"{block.location}: {exc}"
        raise SqlTimeoutError(message, exc.pid) from None


def _check_fence(sandbox: Path, database: Path, block: CodeBlock, digest: str, how: str) -> None:
    where = block.location
    if digest:
        assert block_digest(block.body) == digest, (
            f"{where}: the fence changed after it was registered"
        )
    if how.startswith("elsewhere:"):
        runner = REPO_ROOT / how.split(":", 1)[1]
        assert runner.is_file(), f"{where}: {runner} does not exist"
        assert block.rel.rsplit("/", 1)[-1] in runner.read_text(encoding="utf-8"), (
            f"{where}: {runner.name} does not read this page"
        )
        return
    if how == "named-parameter":
        _check_named_parameter(sandbox, database, block)
    elif how == "vacuum":
        _check_vacuum(sandbox, database, block)
    else:
        try:
            run_fence(database, sandbox, block.body)
        except sqlite3.Error as exc:
            message = f"{where}: execution failed: {exc}"
            raise AssertionError(message) from None


def _check_named_parameter(sandbox: Path, database: Path, block: CodeBlock) -> None:
    where = block.location
    result = run_fence(database, sandbox, block.body, {"user_id": USER_ID})
    rows = result.rows[-1]
    assert {row[0] for row in rows} == {"t-old", "t-new"}, (
        f"{where}: the query returned {rows!r}, not exactly the two thoughts of {USER_ID}"
    )
    assert [row[0] for row in rows] == ["t-new", "t-old"], (
        f"{where}: the rows are not most recent first: {rows!r}"
    )
    assert [tuple(row) for row in rows] == EXPECTED_USER_ROWS, (
        f"{where}: the columns are not (thought_id, essence): {rows!r}"
    )


def _check_vacuum(sandbox: Path, database: Path, block: CodeBlock) -> None:
    where = block.location
    thoughts = _count(database)
    result = run_fence(database, sandbox, block.body)
    traced = [statement.strip().rstrip(";").upper() for statement in result.trace]
    assert "VACUUM" in traced, f"{where}: the plain VACUUM never ran: {result.trace!r}"
    assert any(statement.startswith("VACUUM INTO") for statement in traced), (
        f"{where}: VACUUM INTO never ran: {result.trace!r}"
    )
    copy = sandbox / "copy.db"
    assert copy.exists(), f"{where}: VACUUM INTO wrote no copy.db"
    _opens_as_a_store(copy, thoughts)


FENCE_ROWS = discover_fences(REPO_ROOT, BARE_AND_MISC_BLOCKS)


def test_the_in_process_guard_refuses_all_three_socket_calls(
    hermetic: RecordingTransport,
) -> None:
    """Control: under this module's autouse guard, no socket entry point reaches an address."""
    assert_guard_refuses_all_three_calls(hermetic)


def test_the_autouse_fixture_alone_guards_the_process() -> None:
    """Control: no fixture is requested here, so the guard comes from ``autouse`` alone."""
    assert_autouse_guard_is_active()


def test_the_four_sql_fences_are_all_accounted_for() -> None:
    """Discovery finds the four fences; two run here, two are run by the files that name them."""
    assert [block.location for block, _d, _h in FENCE_ROWS] == [
        "docs/data-lifecycle.md:373",
        "docs/guides/migrating-from-other-memory.md:287",
        "docs/upgrade.md:1255",
        "docs/error-handling.md:372",
    ]
    assert sum(how.startswith("elsewhere") for _b, _d, how in FENCE_ROWS) == 2


@pytest.mark.parametrize(
    "location", [block.location for block, _d, _h in FENCE_ROWS], ids=lambda value: value
)
def test_each_documented_sql_fence_runs_and_holds(tmp_path: Path, location: str) -> None:
    """Every ``sql`` fence runs where it is not already run, and its stated result holds."""
    block, digest, how = next(row for row in FENCE_ROWS if row[0].location == location)
    sandbox, database = _sandbox(tmp_path)
    check_fence(sandbox, database, block, digest, how)


# ---------------------------------------------------------------------------
# The exempt ``sqlite3`` lines
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExemptSql:
    """One SQL argument of an exempt ``sqlite3`` command line."""

    block: CodeBlock
    database: str
    argument: str


def discover_exempt_sql(
    root: Path, exempt_rows: Sequence[ExemptRow]
) -> tuple[list[ExemptSql], list[str]]:
    """Extract the SQL arguments of the exempt ``sqlite3`` lines under ``root``.

    The argument is the quoted word after the database operand, including one inside a
    command substitution. A dot-command (``.backup``) is not SQL: it is returned apart.

    Returns:
        The SQL arguments, and the dot-commands that are listed as not run.

    """
    every = fenced_blocks(root, "bash")
    arguments: list[ExemptSql] = []
    dot_commands: list[str] = []
    for rel, anchor, _reason, digest in exempt_rows:
        matches = [b for b in every if b.rel == rel and _anchor_matches(anchor, b.body)]
        if len(matches) != 1 or block_digest(matches[0].body) != digest:
            continue
        for match in _SQLITE3_RE.finditer(matches[0].body):
            argument = match.group("argument")[1:-1]
            if argument.startswith("."):
                dot_commands.append(f"{matches[0].location}: {argument}")
            else:
                arguments.append(ExemptSql(matches[0], match.group("database"), argument))
    return arguments, dot_commands


def check_exempt(
    sandbox: Path, database: Path, item: ExemptSql, digest_rows: Sequence[tuple[str, str, str, str]]
) -> None:
    """Run one exempt SQL argument, and check the result its page claims for it."""
    where = item.block.location
    how = next(
        (
            kind
            for rel, anchor, _digest, kind in digest_rows
            if rel == item.block.rel and _anchor_matches(anchor, item.block.body)
        ),
        "generic",
    )
    try:
        result = run_exempt_argument(database, sandbox, item.argument)
    except SqlTimeoutError as exc:
        message = f"{where}: {exc}"
        raise SqlTimeoutError(message, exc.pid) from None
    except sqlite3.Error as exc:
        message = f"{where}: execution failed: {exc}"
        raise AssertionError(message) from None
    if how == "wal-checkpoint":
        assert result.rows[-1] == [(0, 0, 0)], (
            f"{where}: the checkpoint returned {result.rows[-1]!r}, the page says busy=0 and "
            "every frame checkpointed"
        )
    elif how == "vacuum-into":
        copy = sandbox / "engrava-backup.db"
        assert copy.exists(), f"{where}: VACUUM INTO wrote no engrava-backup.db"
        _opens_as_a_store(copy, 3)
    elif how == "fts-rebuild":
        assert item.argument == _FTS_REBUILD_STATEMENT, (
            f"{where}: the page publishes {item.argument!r}, the repair tests/test_cli.py "
            f"runs is {_FTS_REBUILD_STATEMENT!r}"
        )


EXEMPT_ARGUMENTS, DOT_COMMANDS = discover_exempt_sql(REPO_ROOT, EXEMPT_BASH_BLOCKS)


def test_the_exempt_sqlite3_arguments_are_the_three_the_tip_has() -> None:
    """Three SQL arguments are extracted, and the one dot-command is listed as not run."""
    assert [item.argument for item in EXEMPT_ARGUMENTS] == [
        "VACUUM INTO 'engrava-backup.db';",
        "PRAGMA wal_checkpoint(TRUNCATE);",
        "INSERT INTO thought_fts(thought_fts) VALUES('rebuild');",
    ]
    assert len(DOT_COMMANDS) == 1
    assert ".backup" in DOT_COMMANDS[0]


@pytest.mark.parametrize(
    "item", EXEMPT_ARGUMENTS, ids=[f"{item.block.location}" for item in EXEMPT_ARGUMENTS]
)
def test_each_exempt_sqlite3_argument_runs_and_holds(tmp_path: Path, item: ExemptSql) -> None:
    """Each SQL argument discovery finds runs on a closed and reopened store; its claim holds."""
    sandbox, database = _sandbox(tmp_path)
    check_exempt(sandbox, database, item, EXEMPT_SQL_BY_ANCHOR)


def test_the_page_statement_for_the_fts_repair_is_the_one_the_cli_test_runs() -> None:
    """The statement taken from ``docs/troubleshooting.md`` equals the CLI test's literal."""
    [statement] = [i.argument for i in EXEMPT_ARGUMENTS if i.block.rel == "docs/troubleshooting.md"]
    assert statement == _FTS_REBUILD_STATEMENT


EXEMPT_SQL_BY_ANCHOR = EXEMPT_SQL


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------


def _fence_of(root: Path, rel: str) -> tuple[CodeBlock, str]:
    rows = [row for row in BARE_AND_MISC_BLOCKS if row[0] == rel]
    [(block, _digest, how)] = discover_fences(root, rows)
    return block, how


@pytest.mark.parametrize(
    ("old", "new", "fragment"),
    [
        (
            "-- thoughts for one user, highest updated_cycle first\nSELECT thought_id, essence",
            "-- thoughts for one user, highest updated_cycle first\nSELECT thought_id, content",
            "columns are not",
        ),
        (
            "ORDER BY updated_cycle DESC\nLIMIT 20;",
            "ORDER BY updated_cycle ASC\nLIMIT 20;",
            "most recent first",
        ),
    ],
    ids=["wrong-column", "ascending-order"],
)
def test_the_named_parameter_query_fails_on_a_wrong_column_or_order(
    tmp_path: Path, old: str, new: str, fragment: str
) -> None:
    """Control: a copy of the page whose query selects another column, or sorts ``ASC``, fails."""
    rel = "docs/guides/migrating-from-other-memory.md"
    root = copy_pages(tmp_path / "pages", (rel,))
    edit_page(root, rel, old, new)
    block, how = _fence_of(root, rel)
    sandbox, database = _sandbox(tmp_path)
    with pytest.raises(AssertionError, match=fragment) as caught:
        check_fence(sandbox, database, block, block_digest(block.body), how)
    assert block.location in str(caught.value)


def test_a_copy_without_the_first_vacuum_fails_the_trace_assertion(tmp_path: Path) -> None:
    """Control: ``docs/data-lifecycle.md`` without its plain ``VACUUM`` is seen not to run it."""
    rel = "docs/data-lifecycle.md"
    root = copy_pages(tmp_path / "pages", (rel,))
    edit_page(
        root,
        rel,
        "VACUUM;                 -- rebuild in place (exclusive lock against writers)\n",
        "",
    )
    block, how = _fence_of(root, rel)
    sandbox, database = _sandbox(tmp_path)
    with pytest.raises(AssertionError, match="the plain VACUUM never ran"):
        check_fence(sandbox, database, block, block_digest(block.body), how)


def test_a_changed_fts_statement_fails_the_page_equals_constant_check(tmp_path: Path) -> None:
    """Control: a copy of ``docs/troubleshooting.md`` whose statement has another argument fails."""
    rel = "docs/troubleshooting.md"
    root = copy_pages(tmp_path / "pages", (rel,))
    edit_page(root, rel, "VALUES('rebuild')", "VALUES('optimize')")
    rows = [
        (r, a, reason, block_digest(b.body))
        for r, a, reason, _d in EXEMPT_BASH_BLOCKS
        for b in fenced_blocks(root, "bash")
        if b.rel == r and _anchor_matches(a, b.body)
    ]
    items, _ = discover_exempt_sql(root, rows)
    [item] = [i for i in items if i.block.rel == rel]
    sandbox, database = _sandbox(tmp_path)
    with pytest.raises(AssertionError, match="the page publishes"):
        check_exempt(sandbox, database, item, EXEMPT_SQL)


def _rows_for(root: Path, rel: str, anchor: str) -> list[ExemptRow]:
    """Register the one exempt block of ``rel`` that holds ``anchor``, with its current digest."""
    [block] = [
        b for b in fenced_blocks(root, "bash") if b.rel == rel and _anchor_matches(anchor, b.body)
    ]
    return [(rel, anchor, ExemptionReason.NOT_AN_ENGRAVA_INVOCATION, block_digest(block.body))]


def test_the_checkpoint_sql_is_read_from_the_page(tmp_path: Path) -> None:
    """Control: ``PRAGMA user_version;`` in place of the checkpoint fails the result check."""
    rel = "docs/backup-and-recovery.md"
    root = copy_pages(tmp_path / "pages", (rel,))
    edit_page(root, rel, "PRAGMA wal_checkpoint(TRUNCATE);", "PRAGMA user_version;")
    items, _ = discover_exempt_sql(root, _rows_for(root, rel, "test -f engrava.db"))
    [item] = [i for i in items if i.argument == "PRAGMA user_version;"]
    sandbox, database = _sandbox(tmp_path)
    with pytest.raises(AssertionError, match="the checkpoint returned"):
        check_exempt(sandbox, database, item, EXEMPT_SQL)


def test_an_exempt_sqlite3_block_added_to_a_page_is_discovered_and_its_sql_fails(
    tmp_path: Path,
) -> None:
    """Control: a scratch page with one added exempt block, registered, runs SQL that fails."""
    rel = "docs/troubleshooting.md"
    root = copy_pages(tmp_path / "pages", (rel,))
    append_fence(root, rel, "bash", 'sqlite3 engrava.db "SELECT * FROM no_such_table;"')
    items, _ = discover_exempt_sql(root, _rows_for(root, rel, "no_such_table"))
    found = [i for i in items if "no_such_table" in i.argument]
    assert len(found) == 1, "the added exempt block was not discovered"
    [item] = found
    sandbox, database = _sandbox(tmp_path)
    with pytest.raises(AssertionError, match="execution failed") as caught:
        check_exempt(sandbox, database, item, EXEMPT_SQL)
    assert item.block.location in str(caught.value)


def test_a_sql_fence_added_to_a_page_is_discovered_and_its_statement_fails(tmp_path: Path) -> None:
    """Control: a scratch page with one added, registered ``sql`` fence holds a failing one."""
    rel = "docs/added.md"
    root = tmp_path / "scratch"
    (root / "docs").mkdir(parents=True)
    (root / rel).write_text(
        "# Page\n\n```sql\nSELECT * FROM no_such_table;\n```\n", encoding="utf-8"
    )
    rows = [(rel, "sql", "no_such_table", ExemptionReason.RAW_SQL_ILLUSTRATION, "")]
    [(block, digest, how)] = discover_fences(root, rows)
    sandbox, database = _sandbox(tmp_path)
    with pytest.raises(AssertionError, match="execution failed: no such table") as caught:
        check_fence(sandbox, database, block, digest, how)
    assert block.location in str(caught.value)


_NEVER_ENDS = (
    "WITH RECURSIVE forever(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM forever)\n"
    "SELECT count(*) FROM forever;"
)


#: The independent bound of the controls that kill a child: far above their timeout, far below
#: the runner's own default, so a timeout that is not passed to the runner cannot pass them.
_BOUND = 30.0


def _scratch_fence(tmp_path: Path, body: str) -> tuple[CodeBlock, str, str]:
    """Register one ``sql`` fence holding ``body`` on a scratch page, and discover it."""
    rel = "docs/added.md"
    root = tmp_path / "scratch"
    (root / "docs").mkdir(parents=True)
    (root / rel).write_text(f"# Page\n\n```sql\n{body}\n```\n", encoding="utf-8")
    rows = [(rel, "sql", body.splitlines()[0], ExemptionReason.RAW_SQL_ILLUSTRATION, "")]
    [found] = discover_fences(root, rows)
    return found


def test_a_fence_whose_query_never_ends_is_killed_and_names_the_fence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: a scratch ``sql`` fence with an endless recursive query fails at the SQL timeout.

    The query runs through the generic fence runner, in a child process whose group is killed at
    the timeout (cut to 3 s here). The failure names the page and the line of the fence and the
    first words of the statement, comes within an independent bound, and the child is gone.
    """
    monkeypatch.setattr(sys.modules[__name__], "SQL_TIMEOUT", 3.0)
    block, digest, how = _scratch_fence(tmp_path, _NEVER_ENDS)
    sandbox, database = _sandbox(tmp_path)
    started = time.monotonic()
    with pytest.raises(
        SqlTimeoutError, match=r"docs/added\.md:4: the statement did not finish"
    ) as caught:
        check_fence(sandbox, database, block, digest, how)
    assert time.monotonic() - started < _BOUND
    assert "within 3 s and its process group was killed" in str(caught.value)
    assert "WITH RECURSIVE forever" in str(caught.value)
    assert caught.value.pid > 0
    assert not process_is_alive(caught.value.pid)


def test_an_exempt_sqlite3_line_whose_query_never_ends_is_killed_and_names_the_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: the same endless query in an exempt ``sqlite3`` line fails at the SQL timeout."""
    monkeypatch.setattr(sys.modules[__name__], "SQL_TIMEOUT", 3.0)
    rel = "docs/troubleshooting.md"
    root = copy_pages(tmp_path / "pages", (rel,))
    query = " ".join(_NEVER_ENDS.split())
    append_fence(root, rel, "bash", f'sqlite3 engrava.db "{query}"')
    items, _ = discover_exempt_sql(root, _rows_for(root, rel, "RECURSIVE forever"))
    [item] = [i for i in items if "RECURSIVE forever" in i.argument]
    sandbox, database = _sandbox(tmp_path)
    started = time.monotonic()
    with pytest.raises(SqlTimeoutError, match=r"did not finish within 3 s") as caught:
        check_exempt(sandbox, database, item, EXEMPT_SQL)
    assert time.monotonic() - started < _BOUND
    assert item.block.location in str(caught.value)
    assert not process_is_alive(caught.value.pid)


def test_documented_sql_runs_in_a_child_process_not_in_the_test_process(tmp_path: Path) -> None:
    """Control: ``SELECT 1;`` through the fence runner reports a process that is not this one."""
    sandbox, database = _sandbox(tmp_path)
    result = run_fence(database, sandbox, "SELECT 1;")
    assert result.rows == [[(1,)]]
    assert result.pid > 0
    assert result.pid != os.getpid(), "the documented SQL ran in the test process"
    assert not process_is_alive(result.pid)


def test_the_rows_come_back_from_the_child_with_their_types(tmp_path: Path) -> None:
    """Control: an int, a float, a str, NULL and a blob return equal, and of the same types."""
    sandbox, database = _sandbox(tmp_path)
    wanted = (9223372036854775807, 2.5, 'caf\u00e9 "quoted"', None, b"\x00\xff\x80")
    result = run_fence(
        database,
        sandbox,
        "SELECT 9223372036854775807, 2.5, 'caf\u00e9 \"quoted\"', NULL, x'00ff80';\nSELECT 1.0, 7;",
    )
    [first_row] = result.rows[0]
    assert first_row == wanted
    assert [type(value) for value in first_row] == [int, float, str, type(None), bytes]
    [second_row] = result.rows[1]
    assert [type(value) for value in second_row] == [float, int]


def test_a_failing_statement_raises_sqlites_own_error_with_its_message(tmp_path: Path) -> None:
    """Control: the child's error comes back as the same ``sqlite3`` class and message."""
    sandbox, database = _sandbox(tmp_path)
    with pytest.raises(sqlite3.OperationalError, match=r"^no such table: no_such_table$"):
        run_fence(database, sandbox, "SELECT 1;\nSELECT * FROM no_such_table;")


_TRIGGER = (
    "CREATE TRIGGER t AFTER INSERT ON a BEGIN INSERT INTO b VALUES (1);"
    " INSERT INTO b VALUES (2); END;"
)


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        pytest.param("SELECT 1; SELECT 2;", ["SELECT 1;", "SELECT 2;"], id="two-on-one-line"),
        pytest.param("SELECT 'a;b';", ["SELECT 'a;b';"], id="semicolon-in-a-string"),
        pytest.param('SELECT "a;b" FROM t;', ['SELECT "a;b" FROM t;'], id="semicolon-in-a-name"),
        pytest.param("SELECT 1 -- a; b\n;", ["SELECT 1 -- a; b\n;"], id="semicolon-in-a-comment"),
        pytest.param("SELECT 1 /* a; b */ ;", ["SELECT 1 /* a; b */ ;"], id="in-a-block-comment"),
        pytest.param(
            f"{_TRIGGER} SELECT 1;", [_TRIGGER, "SELECT 1;"], id="trigger-is-one-statement"
        ),
        pytest.param(
            "-- first\nSELECT 1;  -- trailing\nSELECT 2;",
            ["-- first\nSELECT 1;  -- trailing", "SELECT 2;"],
            id="comments-stay-with-their-statement",
        ),
        pytest.param("SELECT 1;\n\n  SELECT 2;\n", ["SELECT 1;", "SELECT 2;"], id="lines"),
        pytest.param(
            "SELECT 1; /* detail\ncontinued */",
            ["SELECT 1; /* detail\ncontinued */"],
            id="a-block-comment-that-continues-stays-with-its-statement",
        ),
        pytest.param(
            "SELECT 1; /* note */ SELECT 2;",
            ["SELECT 1; /* note */", "SELECT 2;"],
            id="a-comment-on-the-boundary-line-goes-to-the-first-statement",
        ),
        pytest.param(
            "SELECT 1; /* a\nb */ -- c\nSELECT 2;",
            ["SELECT 1; /* a\nb */", "-- c\nSELECT 2;"],
            id="a-comment-that-starts-on-a-later-line-begins-the-next-statement",
        ),
        pytest.param(
            "SELECT 1; -- a; b;\nSELECT 2;",
            ["SELECT 1; -- a; b;", "SELECT 2;"],
            id="semicolons-in-a-trailing-line-comment",
        ),
        pytest.param("SELECT 1;\n-- only a comment", ["SELECT 1;"], id="comments-at-the-end"),
    ],
)
def test_statements_are_split_at_complete_statement_boundaries_anywhere_in_the_text(
    sql: str, expected: list[str]
) -> None:
    """Control: a ``;`` splits only where SQLite says the text so far is a complete statement."""
    assert split_statements(sql) == expected


@pytest.mark.parametrize(
    "sql",
    [
        pytest.param("SELECT 1; SELECT", id="a-statement-that-never-completes"),
        pytest.param("SELECT 1; /* open", id="an-unterminated-block-comment"),
        pytest.param("SELECT 1; /* a */ junk", id="text-after-a-comment"),
    ],
)
def test_text_that_is_not_a_statement_or_a_comment_after_the_last_boundary_is_refused(
    sql: str,
) -> None:
    """Control: what remains after the last boundary may only be white space and comments."""
    with pytest.raises(AssertionError, match="ends in an incomplete statement"):
        split_statements(sql)


def test_a_trailing_block_comment_that_continues_runs_as_one_statement(tmp_path: Path) -> None:
    """Control: SQLite accepts ``SELECT 1; /* detail`` and a new line and ``continued */``."""
    sandbox, database = _sandbox(tmp_path)
    result = run_fence(database, sandbox, "SELECT 1; /* detail\ncontinued */")
    assert result.rows == [[(1,)]]


def test_two_statements_on_one_line_run_and_return_two_row_sets(tmp_path: Path) -> None:
    """Control: ``SELECT 1; SELECT 2;`` through the fence runner is two statements, not an error."""
    sandbox, database = _sandbox(tmp_path)
    result = run_fence(database, sandbox, "SELECT 1; SELECT 2;")
    assert result.rows == [[(1,)], [(2,)]]


def test_a_trigger_body_runs_as_one_statement(tmp_path: Path) -> None:
    """Control: ``CREATE TRIGGER ... BEGIN ...; END;`` runs, and the trigger fires twice."""
    sandbox, database = _sandbox(tmp_path)
    sql = (
        "CREATE TABLE a (x INTEGER); CREATE TABLE b (y INTEGER);"
        " CREATE TRIGGER t AFTER INSERT ON a BEGIN INSERT INTO b VALUES (NEW.x);"
        " INSERT INTO b VALUES (0); END;"
        " INSERT INTO a VALUES (5); INSERT INTO a VALUES (6); SELECT count(*) FROM b;"
    )
    assert len(split_statements(sql)) == 6
    assert run_fence(database, sandbox, sql).rows[-1] == [(4,)]


def test_a_database_path_that_is_a_directory_raises_sqlites_own_error(tmp_path: Path) -> None:
    """Control: a connection that cannot be opened reports SQLite's class and message."""
    sandbox, _database = _sandbox(tmp_path)
    directory = sandbox / "a-directory"
    directory.mkdir()
    with pytest.raises(sqlite3.OperationalError, match=r"^unable to open database file$"):
        run_fence(directory, sandbox, "SELECT 1;")


def test_the_documented_sql_splits_into_the_statements_the_tip_has() -> None:
    """The statement counts of the fences and of the exempt arguments, all seven of them."""
    assert {block.location: len(split_statements(block.body)) for block, _d, _h in FENCE_ROWS} == {
        "docs/data-lifecycle.md:373": 2,
        "docs/guides/migrating-from-other-memory.md:287": 1,
        "docs/upgrade.md:1255": 1,
        "docs/error-handling.md:372": 7,
    }
    assert [len(split_statements(item.argument)) for item in EXEMPT_ARGUMENTS] == [1, 1, 1]


def test_a_copy_that_only_looks_like_a_store_fails_the_read_through_engrava(
    tmp_path: Path,
) -> None:
    """Control: a database at the head version with three rows in ``thought(unrelated INTEGER)``.

    It has the version, passes the integrity check and holds three rows in a table called
    ``thought``, so only the read through engrava (``no such column: thought_id``) tells it from a
    store. The positive case runs the same helper on the seed database itself, not on a copy.
    """
    fake = tmp_path / "fake.db"
    with contextlib.closing(sqlite3.connect(fake)) as connection:
        connection.execute(f"PRAGMA user_version = {CORE_SCHEMA_HEAD_VERSION}")
        connection.execute("CREATE TABLE thought (unrelated INTEGER)")
        connection.executemany("INSERT INTO thought VALUES (?)", [(1,), (2,), (3,)])
        connection.commit()
    assert _count(fake) == 3
    with pytest.raises(
        AssertionError,
        match=r"fake\.db: engrava cannot read thought 't-new' from the copy: "
        r"no such column: thought_id",
    ):
        _opens_as_a_store(fake, 3)
    _sandbox_dir, database = _sandbox(tmp_path)
    _opens_as_a_store(database, 3)


def test_the_seed_database_is_built_under_a_root_with_a_hash_and_a_quote(tmp_path: Path) -> None:
    """Control: the seed lands in the database under a root like ``docs run's #456? 100% boxes``.

    A configuration file with the database path written into its YAML lost everything after a
    `` #``; the seed takes the path as a path.
    """
    root = tmp_path / "docs run's #456? 100% boxes"
    root.mkdir()
    seed_database(root / "engrava.db")
    assert _count(root / "engrava.db") == 3
    assert not list(root.glob("*.yaml")), "the seed wrote a configuration file"


class _Spy:
    """An executor that only counts its calls."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, *_args: object) -> SqlResult:
        self.calls += 1
        return SqlResult([], [])


_REFUSED = [
    pytest.param("VACUUM INTO 'file:copy.db?mode=rwc';", "a URI", id="file-uri"),
    pytest.param("ATTACH DATABASE 'x.db' AS x;", "ATTACH", id="attach"),
    pytest.param("SELECT load_extension('x');", "load_extension", id="load-extension"),
    pytest.param("VACUUM INTO '../copy.db';", "outside the sandbox", id="outside"),
    pytest.param("VACUUM INTO ':memory:' || 'x';", "not a string literal", id="expression"),
    pytest.param("VACUUM INTO '{sandbox}/copy.db';", "absolute", id="absolute-inside"),
    pytest.param("VACUUM main INTO '../copy.db';", "outside the sandbox", id="schema-name"),
    pytest.param("VACUUM \"main\" INTO '../copy.db';", "outside the sandbox", id="quoted-schema"),
    pytest.param("VACUUM /* c */ INTO '../copy.db';", "outside the sandbox", id="block-comment"),
    pytest.param("VACUUM INTO -- c\n'../copy.db';", "outside the sandbox", id="line-comment"),
    pytest.param("VACUUM main /* a */ INTO /* b */ '../copy.db';", "outside", id="both"),
    pytest.param("VACUUM INTO :target;", "not a string literal", id="parameter"),
    pytest.param(
        "EXPLAIN VACUUM 'main' INTO :dst;", "not a string literal", id="quoted-schema-explain"
    ),
    pytest.param("VACUUM 'main' INTO :dst;", "not a string literal", id="quoted-schema-parameter"),
    pytest.param(
        "EXPLAIN VACUUM 'main' INTO '../copy.db';", "outside the sandbox", id="quoted-schema-target"
    ),
    pytest.param("EXPLAIN VACUUM main INTO :dst;", "not a string literal", id="explain-plain"),
    pytest.param("VACUUM INTO ?;", "not a string literal", id="positional-parameter"),
    pytest.param("VACUUM INTO '';", "empty", id="empty"),
    pytest.param("ATTACH/**/DATABASE 'x.db' AS x;", "ATTACH", id="attach-with-comment"),
    pytest.param("SELECT \"load_extension\"('x');", "load_extension", id="quoted-load-extension"),
]


@pytest.mark.parametrize(("sql", "fragment"), _REFUSED)
@pytest.mark.parametrize("entry", ["fence", "exempt-argument"])
def test_the_preflight_refuses_before_either_entry_point_executes(
    tmp_path: Path, sql: str, fragment: str, entry: str
) -> None:
    """Control: a URI target, ``ATTACH``, ``load_extension`` and a target outside the sandbox.

    Each is refused through the fence runner and through the exempt-argument runner, before
    an executor is called, and nothing is written next to the sandbox.
    """
    sandbox, database = _sandbox(tmp_path)
    sql = sql.replace("{sandbox}", str(sandbox))
    spy = _Spy()

    def call() -> SqlResult:
        if entry == "fence":
            return run_fence(database, sandbox, sql, None, spy)
        return run_exempt_argument(database, sandbox, sql, spy)

    with pytest.raises(SqlRefusedError, match=fragment):
        call()
    assert spy.calls == 0
    assert not (sandbox.parent / "copy.db").exists()


def test_a_fence_that_writes_outside_the_sandbox_fails_before_execution(tmp_path: Path) -> None:
    """Control: a scratch fence ``VACUUM INTO '../copy.db';`` is refused and writes nothing."""
    rel = "docs/added.md"
    root = tmp_path / "scratch"
    (root / "docs").mkdir(parents=True)
    (root / rel).write_text("# Page\n\n```sql\nVACUUM INTO '../copy.db';\n```\n", encoding="utf-8")
    [(block, digest, how)] = discover_fences(
        root, [(rel, "sql", "VACUUM INTO", ExemptionReason.RAW_SQL_ILLUSTRATION, "")]
    )
    sandbox, database = _sandbox(tmp_path)
    with pytest.raises(SqlRefusedError, match="outside the sandbox"):
        check_fence(sandbox, database, block, digest, how)
    assert not (sandbox.parent / "copy.db").exists()
