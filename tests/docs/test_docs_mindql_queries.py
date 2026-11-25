"""Every documented MindQL query parses and runs.

The bare fences registered as ``mindql-query`` in the full census hold 33 queries. They are
split by one rule: skip blank lines and ``--`` comment lines, parse line by line, and join a
line to the next while the joined text does not yet parse. Every query must parse with
``engrava.mindql.parser.parse``. Then all of them run in page order, fence after fence,
against one database: each as its own ``engrava --db <db> query <query>`` process (an argv
list, no shell) through the shared runner, with a timeout. A registry pins each fence's query
count, and a row names the one query that is expected to fail (its sample revision token).

The database is seeded with two thoughts whose ids no query names, the edge ``e-7`` between
them and a ``PLANNED`` action ``a-3``. ``t-100`` is not seeded: the documented ``CREATE``
makes it, and it must succeed.

Every discovery function takes its root and the census rows as parameters, so a control can
run it on a scratch copy of the pages.
"""

from __future__ import annotations

import shutil
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from engrava.mindql.parser import MindQLParseError, parse
from tests.docs._docs_checks import Reason, Row
from tests.docs._docs_lines import BlockTimeoutError, run_query
from tests.docs._docs_pages import (
    REPO_ROOT,
    copy_pages,
    edit_page,
    fenced_blocks,
    page_paths,
)
from tests.docs._docs_sandbox import (
    docs_test_environment,
    hermetic_process,
    make_sandbox,
    process_is_alive,
    write_launchers,
)
from tests.docs._docs_synthetic import (
    assert_autouse_guard_is_active,
    assert_guard_refuses_all_three_calls,
    install_cli_standin,
)
from tests.docs._docs_template import link_thoughts, make_thought, planned_action, write_store
from tests.docs._md_blocks import ExemptionReason, block_digest
from tests.docs.test_docs_examples_full_census import BARE_AND_MISC_BLOCKS

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from tests.docs._docs_sandbox import Sandbox
    from tests.docs._md_blocks import CodeBlock
    from tests.docs._network_guard import RecordingTransport

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        sys.platform == "win32" or shutil.which("bash") is None,
        reason="the documented queries run through the shell-run sandbox",
    ),
]

#: Fences and queries at the tip.
EXPECTED_FENCES = 11
EXPECTED_QUERIES = 33

DATABASE = "m.db"


@dataclass(frozen=True)
class FenceSpec:
    """The registry row of one ``mindql-query`` fence.

    Attributes:
        rel: The page.
        anchor: The census anchor of the fence (it must match one fence).
        digest: The fence's ``block_digest``.
        count: How many queries the fence holds.
        rows: The queries that are expected to fail, by exact text.

    """

    rel: str
    anchor: str
    digest: str
    count: int
    rows: tuple[Row, ...] = ()


_REVISION_QUERY = (
    'UPDATE THOUGHT \'t-100\' SET priority = P1, metadata = JSON \'{"team": "it", '
    "\"ticket\": 4021}' EXPECT REVISION 'rv1.token-from-a-read'"
)

SPECS: tuple[FenceSpec, ...] = (
    FenceSpec(
        "README.md", "COUNT thoughts WHERE lifecycle_status = 'ACTIVE'", "adb1e1cf9734cbb0", 3
    ),
    FenceSpec(
        "docs/mindql.md", "FIND edges WHERE edge_type = 'ASSOCIATED' LIMIT 5", "b8a76919f1d1fdbf", 5
    ),
    FenceSpec("docs/mindql.md", "priority ASC, created_cycle DESC LIMIT 10", "260e3972b6398a5e", 2),
    FenceSpec("docs/mindql.md", "LIMIT 20 OFFSET 40", "83ecca865a01c4cd", 1),
    FenceSpec("docs/mindql.md", "created_cycle IN (1, 2, 3)", "e80a710e157c6fbe", 2),
    FenceSpec("docs/mindql.md", "AND source = 'x'", "42d564130107260d", 3),
    FenceSpec("docs/mindql.md", "COUNT edges", "54549c8975269855", 3),
    FenceSpec(
        "docs/mindql.md",
        "SELECT thought_id, priority, essence FROM thought WHERE thought_type = 'BELIEF' LIMIT 20",
        "5b82d3ea94b4a06b",
        2,
    ),
    FenceSpec(
        "docs/mindql.md",
        "EXPLAIN SELECT thought_id FROM thought WHERE lifecycle_status = 'ACTIVE'",
        "ce4bac745fb260f3",
        3,
    ),
    FenceSpec(
        "docs/mindql.md",
        "valid_between '2026-01-01T00:00:00+00:00' '2026-12-31T00:00:00+00:00'",
        "d1b141871c6f7cac",
        4,
    ),
    FenceSpec(
        "docs/mindql.md",
        "CREATE THOUGHT 't-100' SET thought_type",
        "563012cf16533000",
        5,
        (
            Row(
                _REVISION_QUERY,
                1,
                "query: m.db: unexpected InvalidRevisionTokenError: "
                "Invalid revision token: the payload cannot be decoded",
                Reason.PLACEHOLDER_VALUE,
            ),
        ),
    ),
)

CensusRow = tuple[str, str, str, ExemptionReason, str]


@dataclass(frozen=True)
class QueryBlock:
    """One fence, with the queries it holds and any text that never parsed."""

    block: CodeBlock
    queries: tuple[str, ...]
    unparsed: tuple[str, ...]


@dataclass(frozen=True)
class QueryRun:
    """One query that ran: where it is, its exit code and its output."""

    location: str
    query: str
    code: int | None
    output: str


def split_queries(body: str) -> tuple[list[str], list[str]]:
    """Split a fence into queries; return them and the text that never parsed.

    Blank lines and ``--`` comment lines are skipped, each remaining line is parsed on its
    own, and a line is joined to the next while the joined text does not yet parse.
    """
    queries: list[str] = []
    pending = ""
    for line in (raw.strip() for raw in body.splitlines()):
        if not line or line.startswith("--"):
            continue
        candidate = f"{pending} {line}".strip() if pending else line
        try:
            parse(candidate)
        except MindQLParseError:
            pending = candidate
        else:
            queries.append(candidate)
            pending = ""
    return queries, [pending] if pending else []


def discover_query_blocks(root: Path, census_rows: Sequence[CensusRow]) -> list[QueryBlock]:
    """Find the ``mindql-query`` fences the census registers under ``root``, in page order.

    Args:
        root: A tree with ``README.md`` and ``docs/``.
        census_rows: Rows of the full census (page, info string, anchor, reason, digest).

    Raises:
        AssertionError: When a row's anchor matches no fence, or several.

    """
    found: list[CodeBlock] = []
    for rel, language, anchor, reason, _digest in census_rows:
        if reason is not ExemptionReason.MINDQL_QUERY:
            continue
        matches = [
            block
            for block in fenced_blocks(root, language)
            if block.rel == rel and anchor in block.body
        ]
        assert len(matches) == 1, f"anchor {anchor!r} matched {len(matches)} fences in {rel}"
        found.append(matches[0])
    order = {
        path.relative_to(root).as_posix(): index for index, path in enumerate(page_paths(root))
    }
    found.sort(key=lambda block: (order[block.rel], block.start_line))
    return [QueryBlock(block, *map(tuple, split_queries(block.body))) for block in found]


def run_query_blocks(
    sandbox: Sandbox, blocks: Sequence[QueryBlock], *, timeout: float = 120.0
) -> list[QueryRun]:
    """Run every query, in page order, each as its own process, against one database.

    Args:
        sandbox: A sandbox holding the seeded database.
        blocks: The fences, in page order.
        timeout: Seconds a query may run.

    Returns:
        One entry per query, in the order they ran.

    """
    runs: list[QueryRun] = []
    for block in blocks:
        for query in block.queries:
            label = f"{block.block.location}: {query!r}"
            result = run_query(sandbox, DATABASE, query, label=label, timeout=timeout)
            runs.append(QueryRun(block.block.location, query, result.returncode, result.output))
    return runs


def check_query_outcomes(
    runs: Sequence[QueryRun], specs: Sequence[FenceSpec], blocks: Sequence[QueryBlock]
) -> None:
    """Every query exits 0 unless a row names it, and a row holds for its own query.

    Raises:
        AssertionError: Naming the block and the query.

    """
    rows = {
        (block.block.location, row.line): row
        for block in blocks
        for spec in specs
        if spec.rel == block.block.rel and spec.anchor in block.block.body
        for row in spec.rows
    }
    seen: set[tuple[str, str]] = set()
    for run in runs:
        row = rows.get((run.location, run.query))
        if row is None:
            assert run.code == 0, (
                f"{run.location}: the query {run.query!r} exited {run.code}: {run.output!r}"
            )
            continue
        seen.add((run.location, run.query))
        assert run.code == row.code, (
            f"{run.location}: the query {run.query!r} exited {run.code}, the row says {row.code}"
        )
        printed = [line.rstrip() for line in run.output.splitlines()]
        assert row.output.rstrip() in printed, (
            f"{run.location}: the query {run.query!r} did not print {row.output!r}: {printed!r}"
        )
    missing = [key for key in rows if key not in seen]
    assert not missing, f"registered rows for queries that no longer exist: {missing!r}"


def check_counts(blocks: Sequence[QueryBlock], specs: Sequence[FenceSpec]) -> None:
    """Each fence parses completely and holds the pinned number of queries.

    Raises:
        AssertionError: Naming the fence, and the query that never parsed or the two counts.

    """
    for block in blocks:
        where = block.block.location
        assert not block.unparsed, f"{where}: this text never parses as a query: {block.unparsed!r}"
        matching = [
            spec
            for spec in specs
            if spec.rel == block.block.rel and spec.anchor in block.block.body
        ]
        assert len(matching) == 1, f"{where}: {len(matching)} registry rows match this fence"
        assert block_digest(block.block.body) == matching[0].digest, (
            f"{where}: the fence changed after it was registered"
        )
        assert len(block.queries) == matching[0].count, (
            f"{where}: the fence holds {len(block.queries)} queries, the registry pins "
            f"{matching[0].count}"
        )


# ---------------------------------------------------------------------------
# The seeded database and the sandbox
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def hermetic(tmp_path: Path) -> Iterator[RecordingTransport]:
    """Run every test of this module under the network guard, with a clean environment."""
    with docs_test_environment(tmp_path) as transport:
        yield transport


@pytest.fixture(scope="module")
def seeded_database(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the database the queries run against: two thoughts, ``e-7`` and ``a-3``."""
    directory = tmp_path_factory.mktemp("mindql-seed")
    home = directory / "home"
    home.mkdir()
    path = directory / DATABASE
    with hermetic_process(home):
        write_store(
            path,
            [make_thought("m-one", "first seeded thought"), make_thought("m-two", "second one")],
            edges=[link_thoughts("e-7", "m-one", "m-two")],
            actions=[planned_action("a-3", "m-one")],
        )
    return path


def query_sandbox(seeded: Path, where: Path) -> Sandbox:
    """Create a sandbox holding a copy of the seeded database, and a pristine one beside it."""
    sandbox = make_sandbox(where)
    write_launchers(sandbox)
    shutil.copyfile(seeded, sandbox.path / DATABASE)
    shutil.copyfile(seeded, sandbox.path / f"seed-{DATABASE}")
    return sandbox


BLOCKS = discover_query_blocks(REPO_ROOT, BARE_AND_MISC_BLOCKS)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_the_in_process_guard_refuses_all_three_socket_calls(
    hermetic: RecordingTransport,
) -> None:
    """Control: under this module's autouse guard, no socket entry point reaches an address."""
    assert_guard_refuses_all_three_calls(hermetic)


def test_the_autouse_fixture_alone_guards_the_process() -> None:
    """Control: no fixture is requested here, so the guard comes from ``autouse`` alone."""
    assert_autouse_guard_is_active()


def test_the_fences_and_queries_are_the_ones_the_tip_has() -> None:
    """11 fences, 33 queries, and every fence's count is the one the registry pins."""
    assert len(BLOCKS) == EXPECTED_FENCES
    assert sum(len(block.queries) for block in BLOCKS) == EXPECTED_QUERIES
    check_counts(BLOCKS, SPECS)


def test_every_documented_query_parses() -> None:
    """Every query of every fence parses with the MindQL parser, and no text is left over."""
    for block in BLOCKS:
        assert not block.unparsed, f"{block.block.location}: never parses: {block.unparsed!r}"
        for query in block.queries:
            parse(query)


def test_every_documented_query_runs(seeded_database: Path, tmp_path: Path) -> None:
    """All 33 run in page order against one database: 32 exit 0, one is its registered row."""
    sandbox = query_sandbox(seeded_database, tmp_path / "sandbox")
    runs = run_query_blocks(sandbox, BLOCKS)
    expected = [(block.block.location, query) for block in BLOCKS for query in block.queries]
    assert [(run.location, run.query) for run in runs] == expected
    check_query_outcomes(runs, SPECS, BLOCKS)
    assert sum(run.code == 0 for run in runs) == EXPECTED_QUERIES - 1
    assert any(run.query.startswith("CREATE THOUGHT 't-100'") and run.code == 0 for run in runs)


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------


def _scratch_blocks(root: Path, rows: Sequence[CensusRow]) -> list[QueryBlock]:
    return discover_query_blocks(root, rows)


def _scratch_row(root: Path, rel: str, body_anchor: str) -> tuple[CensusRow, FenceSpec]:
    """Register the one bare fence of a scratch page that holds ``body_anchor``."""
    block = next(b for b in fenced_blocks(root, "") if b.rel == rel and body_anchor in b.body)
    digest = block_digest(block.body)
    row = (rel, "", body_anchor, ExemptionReason.MINDQL_QUERY, digest)
    return row, FenceSpec(rel, body_anchor, digest, len(split_queries(block.body)[0]))


def test_a_misspelled_keyword_fails_naming_the_fence_and_the_query(tmp_path: Path) -> None:
    """Control: a copy of a fence with one keyword misspelled never parses, and is named."""
    root = copy_pages(tmp_path / "pages")
    edit_page(
        root,
        "docs/mindql.md",
        "FIND thoughts WHERE priority IN ('P1', 'P2') ORDER BY created_cycle DESC LIMIT 20",
        "FIND thoughts WHERE priority IN ('P1', 'P2') ORDER BYY created_cycle DESC LIMIT 20",
    )
    blocks = _scratch_blocks(root, BARE_AND_MISC_BLOCKS)
    with pytest.raises(
        AssertionError, match=r"docs/mindql\.md:51: this text never parses"
    ) as caught:
        check_counts(blocks, SPECS)
    assert "ORDER BYY" in str(caught.value)


def test_a_changed_query_count_fails_naming_the_fence(tmp_path: Path) -> None:
    """Control: a copy of a fence with one query more fails the count pin."""
    root = copy_pages(tmp_path / "pages")
    edit_page(
        root,
        "docs/mindql.md",
        "COUNT edges\n",
        "COUNT edges\nCOUNT thoughts WHERE priority = 'P1'\n",
    )
    blocks = _scratch_blocks(root, BARE_AND_MISC_BLOCKS)
    spec = next(s for s in SPECS if s.anchor == "COUNT edges")
    edited = [s for s in SPECS if s is not spec]
    block = next(b for b in blocks if "COUNT edges" in b.block.body)
    edited.append(
        FenceSpec(spec.rel, spec.anchor, block_digest(block.block.body), spec.count, spec.rows)
    )
    with pytest.raises(AssertionError, match=r"docs/mindql\.md:191: the fence holds 4 queries"):
        check_counts(blocks, edited)


def _scratch_pages(
    tmp_path: Path, pages: dict[str, str]
) -> tuple[Path, list[CensusRow], list[FenceSpec]]:
    """Write scratch pages, one bare fence each, and register them in a scratch census."""
    root = tmp_path / "scratch"
    rows: list[CensusRow] = []
    specs: list[FenceSpec] = []
    for rel, body in pages.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"# Page\n\n```\n{body}\n```\n", encoding="utf-8")
    for rel, body in pages.items():
        row, spec = _scratch_row(root, rel, body.splitlines()[0])
        rows.append(row)
        specs.append(spec)
    return root, rows, specs


def test_a_fence_added_to_a_page_is_discovered_and_its_failing_query_fails(
    seeded_database: Path, tmp_path: Path
) -> None:
    """Control: a scratch page with one added, registered fence holds a query that fails to run."""
    root, rows, specs = _scratch_pages(tmp_path, {"docs/added.md": "SELECT * FROM no_such_table"})
    blocks = discover_query_blocks(root, rows)
    assert [block.block.location for block in blocks] == ["docs/added.md:4"]
    check_counts(blocks, specs)
    runs = run_query_blocks(query_sandbox(seeded_database, tmp_path / "sandbox"), blocks)
    with pytest.raises(
        AssertionError, match=r"docs/added\.md:4: the query 'SELECT \* FROM no_such_table'"
    ):
        check_query_outcomes(runs, specs, blocks)


def test_the_fences_run_in_page_order_against_one_database(
    seeded_database: Path, tmp_path: Path
) -> None:
    """Control: a second page updates the thought the first page creates.

    It succeeds only when the pages run in order against the same database, so a run with a
    fresh database per fence or per page fails at the outcome assertion.
    """
    root, rows, specs = _scratch_pages(
        tmp_path,
        {
            "docs/b-second.md": "UPDATE THOUGHT 'o-1' SET priority = P1",
            "docs/a-first.md": (
                "CREATE THOUGHT 'o-1' SET thought_type = OBSERVATION, essence = 'e', "
                "content = 'c', priority = P2, lifecycle_status = ACTIVE, source = 'ops'"
            ),
        },
    )
    blocks = discover_query_blocks(root, rows)
    assert [block.block.rel for block in blocks] == ["docs/a-first.md", "docs/b-second.md"]
    runs = run_query_blocks(query_sandbox(seeded_database, tmp_path / "sandbox"), blocks)
    assert [run.location for run in runs] == [block.block.location for block in blocks]
    check_query_outcomes(runs, specs, blocks)


def test_a_read_replaced_by_a_failing_query_fails_naming_the_fence_and_the_query(
    seeded_database: Path, tmp_path: Path
) -> None:
    """Control: a read replaced by one that parses but cannot run keeps the count and fails."""
    root = copy_pages(tmp_path / "pages")
    edit_page(
        root,
        "docs/mindql.md",
        "SELECT thought_id, essence FROM thought WHERE lifecycle_status = 'ACTIVE'",
        "SELECT missing_column FROM thought",
    )
    block = next(
        b
        for b in _scratch_blocks(root, BARE_AND_MISC_BLOCKS)
        if "SELECT missing_column FROM thought" in b.block.body
    )
    assert len(block.queries) == 2
    runs = run_query_blocks(query_sandbox(seeded_database, tmp_path / "sandbox"), [block])
    with pytest.raises(
        AssertionError, match=r"docs/mindql\.md:205: the query 'SELECT missing_column FROM thought'"
    ):
        check_query_outcomes(runs, SPECS, [block])


def test_a_query_process_that_outlives_the_timeout_is_killed(tmp_path: Path) -> None:
    """Control: the timeout is enforced through the MindQL entry of the one runner.

    The query subprocess is replaced by a stand-in that starts a background ``sleep 300`` and
    sleeps past the timeout. The failure names the query, and within 5 s neither the shell
    nor the recorded child exists.
    """
    sandbox = make_sandbox(tmp_path / "sandbox")
    write_launchers(sandbox)
    install_cli_standin(sandbox, "sleep 300 &\necho $! > child.pid\nsleep 60")
    with pytest.raises(BlockTimeoutError, match=r"docs/x\.md:1: 'COUNT thoughts'") as caught:
        run_query(
            sandbox, DATABASE, "COUNT thoughts", label="docs/x.md:1: 'COUNT thoughts'", timeout=2.0
        )
    child_pid = int((sandbox.path / "child.pid").read_text())
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and (
        process_is_alive(child_pid) or process_is_alive(caught.value.result.pid)
    ):
        time.sleep(0.1)
    assert not process_is_alive(child_pid), "the recorded child survived the timeout"
    assert not process_is_alive(caught.value.result.pid), "the shell survived the timeout"
