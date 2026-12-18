"""The messages the documentation quotes in full equal the code that raises them.

Five messages are quoted at eight sites: the restore collision (three pages), the
``--re-embed`` / ``--skip-embeddings`` conflict, the refusal of ``gc`` on a store with a
sqlite-vec index (two pages), the referential-integrity message and the journal-retry message.
For each site the published text is taken from the page (a fence, with its lines joined to
one) and compared in full, by equality, with the text the code produces when the documented
situation is reproduced. A truncated quote fails as well as a changed one.

Sites are found by their text, not by Markdown structure. A registry lists each site by page
and anchor, and each listed site is compared. Separately, every page is read with its
container markers removed (blockquote ``>`` at any depth, list markers with their indentation,
table pipes) and its wrapped lines joined into paragraphs. Every fence line, every whole fence
with its lines joined, every such paragraph and every cell of a table row is a candidate, and a
candidate whose
``difflib.SequenceMatcher`` ratio to one of the five produced texts is at least 0.8 must be a
listed site. And every occurrence of a message's anchor, wherever it is, must be inside a
registered site: a listed fence, or a registered sentence of prose (see ``ProseSite``), which is
named but not quoted and is checked by its own digest. So a new copy fails until it is listed,
even with its opening words changed, its text wrapped across lines, or the quotation inside a
list item, a nested quote or a table.

The page is read by a small reader (``_PageReader``) that follows the block structure of
CommonMark for the constructs a documentation page uses: blockquotes and list items as a stack
of open containers, paragraphs with lazy continuation, ATX and setext headings, thematic breaks,
fenced and indented code, and the seven kinds of HTML block. A line first matches the open
containers, outermost first: a quote needs its ``>``, a list item the indentation of its content
(or a blank line). A line that starts a block (a ``>``, a list item, a heading, a thematic
break, a fence or an HTML block) closes the containers it did not match and the paragraph above
it, and is never a lazy continuation. A line that starts no block and matched fewer containers
than are open continues the open paragraph, as ``> b`` does after ``> > a``. So a change of quote
depth ends a paragraph only when the line is not a lazy continuation, a line indented less than a
list item's content ends the item unless it is one, and a ``>`` line at the left margin after
``- > a`` is a new quote.

Known limits of the reader. A tab is expanded to a four-column stop before the line is read, where
CommonMark counts a tab in a container prefix by columns. A list item that begins with a blank line
is read like any other. Link reference definitions, footnotes and the table syntax are not parsed:
a definition is a paragraph line, and so is a table row, whose pipes are read as spaces in the
joined text and whose cells are candidates of their own, beside it. A cell is the text between two
pipes with each run of white space collapsed to one space; a pipe is escaped when an odd number of
backslashes precedes it, and where renderers differ on an even number (marked splits at a pipe
after two backslashes, markdown-it does not) the cells of both readings are candidates. A row whose
every non-empty cell is delimiter-shaped (``---``, ``:--``) is the delimiter row and is dropped
whole; in any other row every non-empty cell is kept. A registered prose sentence lists only the
text inside its own span, so a cell or an anchor beside it in the same row is not listed by it.
Inline structure
(emphasis, code spans, links, entities, backslash escapes) is not parsed, so a quotation is
compared as it is written, with only the container markers removed. A message split over two blocks
(by a blank line, or by a new ``>``) is two paragraphs, as CommonMark renders it, and is not joined.
An HTML line inside a quote paragraph (``> <br>``), followed by a line indented four spaces, is read
as a lazy continuation, as the CommonMark reading has it, where some renderers (markdown-it,
micromark) start a code block.

The CLI messages are produced in process with ``CliRunner``, under the module's autouse guard,
which also sets ``HOME``, removes the ``ENGRAVA_*`` variables and keeps the working directory
under ``tmp_path``. The two ``gc`` sites need ``sqlite_vec`` (in the ``[dev]`` extra) and skip,
with that reason, where it cannot be imported.
"""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import difflib
import itertools
import re
import sqlite3
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import aiosqlite
import click
import pytest
from click.testing import CliRunner

from engrava import (
    EdgeRecord,
    EdgeType,
    LifecycleStatus,
    ReferentialIntegrityError,
    SqliteEngravaCore,
)
from engrava.cli.main import cli
from engrava.infrastructure.sqlite.journal_writer import JournalWriter
from tests.docs._docs_pages import REPO_ROOT, all_fences, copy_pages, edit_page, page_paths
from tests.docs._docs_sandbox import docs_test_environment, hermetic_process
from tests.docs._docs_synthetic import (
    assert_autouse_guard_is_active,
    assert_guard_refuses_all_three_calls,
)
from tests.docs._docs_template import make_thought, write_store
from tests.docs._md_blocks import ExemptionReason, block_digest, exemption_digest_problems
from tests.docs.test_docs_examples_full_census import BARE_AND_MISC_BLOCKS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    from tests.docs._md_blocks import CodeBlock
    from tests.docs._network_guard import RecordingTransport

pytestmark = pytest.mark.integration

SIMILARITY = 0.8

CensusRow = tuple[str, str, str, ExemptionReason, str]

MESSAGES = ("restore-collision", "flag-conflict", "vec-refusal", "referential", "journal-retry")


@dataclass(frozen=True)
class Site:
    """One published copy of a message: the page, the fence's info string and an anchor.

    The anchor is a prefix or a middle of the message, so that a copy whose last word is
    changed or removed is still the same site.
    """

    message: str
    rel: str
    language: str
    anchor: str
    digest: str


SITES: tuple[Site, ...] = (
    Site(
        "restore-collision",
        "docs/backup-and-recovery.md",
        "text",
        "Restore refused: snapshot line 2 collides",
        "756cfa1ea1bbfa00",
    ),
    Site(
        "restore-collision",
        "docs/audit-trail.md",
        "text",
        "Restore refused: snapshot line 2 collides",
        "756cfa1ea1bbfa00",
    ),
    Site(
        "restore-collision",
        "docs/upgrade.md",
        "text",
        "Restore refused: snapshot line 2 collides",
        "756cfa1ea1bbfa00",
    ),
    Site(
        "flag-conflict", "docs/cli.md", "", "--re-embed and --skip-embeddings", "883e8035f28c362b"
    ),
    Site("vec-refusal", "docs/cli.md", "text", "has a sqlite-vec index", "2a8e2b5318ed8fad"),
    Site(
        "vec-refusal",
        "docs/data-lifecycle.md",
        "text",
        "has a sqlite-vec index",
        "2a8e2b5318ed8fad",
    ),
    Site(
        "referential",
        "docs/troubleshooting.md",
        "",
        "referential integrity violation",
        "5425dd16017cb21b",
    ),
    Site(
        "journal-retry",
        "docs/concurrency.md",
        "",
        "Failed to append journal entry",
        "2976185a48a5a4a6",
    ),
)

#: The two ``gc`` sites need sqlite-vec.
_NEEDS_VEC = {"vec-refusal"}
_PLACEHOLDER_ID = "'...'"
_MISSING_ID = "ghost"


@dataclass(frozen=True)
class Candidate:
    """Text of a page that might be a copy of a message."""

    rel: str
    line: int
    text: str
    kind: str
    fence_start: int = 0
    end: int = 0
    paragraph: int = 0
    span: tuple[int, int] = (0, 0)


def normalize(text: str) -> str:
    """Join text to one line, as a Markdown renderer does with a quote the page wraps.

    Only the published text is joined. What the code produces keeps its white space as it is,
    so a newline added to a message fails the comparison.
    """
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Producing the five messages
# ---------------------------------------------------------------------------


def _invoke(args: list[str]) -> tuple[int, str]:
    """Run the CLI; return its exit code and its whole output but the one newline Click adds.

    Click ends each message it prints with a newline. That one is removed, and nothing else:
    a blank line before or after the message, or any other output, is part of what the code
    produces and must fail the comparison with the page.
    """
    result = CliRunner().invoke(cli, args)
    output = result.output
    return result.exit_code, output.removesuffix("\n")


def produce_restore_collision(workdir: Path) -> str:
    """Restore a journalled database's own snapshot back into it, and return the refusal."""
    database, snapshot = workdir / "journalled.db", workdir / "backup.jsonl"
    write_store(database, [make_thought("t-1", "one journalled thought")], journal=True)
    assert _invoke(["--db", str(database), "snapshot", "-o", str(snapshot)])[0] == 0
    code, output = _invoke(["--db", str(database), "restore", "-i", str(snapshot)])
    assert code == 1, output
    return output


def produce_flag_conflict(workdir: Path) -> str:
    """Pass both ``--re-embed`` and ``--skip-embeddings`` to ``restore``."""
    database, snapshot = workdir / "conflict.db", workdir / "backup.jsonl"
    write_store(database, [make_thought("t-1", "one thought")])
    assert _invoke(["--db", str(database), "snapshot", "-o", str(snapshot)])[0] == 0
    code, output = _invoke(
        ["--db", str(database), "restore", "-i", str(snapshot), "--re-embed", "--skip-embeddings"]
    )
    assert code == 1, output
    return output


async def _build_vec_store(path: Path) -> None:
    async with aiosqlite.connect(str(path)) as conn:
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(db=conn, embedding_provider=None, auto_embed=False)
        await store.ensure_schema()
        await store._configure_vector_backend(backend_name="sqlite-vec", embedding_dimension=3)
        await store.create_thought(
            make_thought("t-archived", "to be collected", status=LifecycleStatus.ARCHIVED)
        )
        await store.store_embedding("t-archived", [0.1, 0.2, 0.3])
        await conn.commit()


def produce_vec_refusal(workdir: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run ``gc`` on a store with a persisted vec0 index, without ``sqlite_vec`` loadable.

    The deletion candidate (an ``ARCHIVED`` thought) must survive the refusal.
    """
    pytest.importorskip("sqlite_vec", reason="sqlite_vec cannot be imported")
    database = workdir / "vec.db"
    asyncio.run(_build_vec_store(database))

    async def refuse_to_load(db: object) -> bool:
        del db
        return False

    monkeypatch.setattr(
        "engrava.infrastructure.sqlite.vector_sqlite_vec.load_sqlite_vec", refuse_to_load
    )
    code, output = _invoke(["--db", str(database), "gc"])
    assert code == 1, output
    with contextlib.closing(
        sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)
    ) as connection:
        survivors = connection.execute(
            "SELECT thought_id FROM thought WHERE thought_id = 't-archived'"
        ).fetchall()
    assert survivors == [("t-archived",)], "the refused gc deleted the thought"
    return output


def produce_referential(workdir: Path) -> str:
    """Write an edge whose target does not exist, through the API call that raises."""
    database = workdir / "referential.db"
    write_store(database, [make_thought("t-1", "the only thought")])

    async def attempt() -> str:
        async with aiosqlite.connect(str(database)) as conn:
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA foreign_keys = ON")
            store = SqliteEngravaCore(conn)
            with pytest.raises(ReferentialIntegrityError) as caught:
                await store.create_edge(
                    EdgeRecord(
                        edge_id="e-1",
                        from_thought_id="t-1",
                        to_thought_id=_MISSING_ID,
                        edge_type=EdgeType.ASSOCIATED,
                        weight=0.5,
                        created_cycle=1,
                    )
                )
            return str(caught.value)

    return asyncio.run(attempt())


class _AlwaysCollides:
    """A connection stand-in whose journal insert always raises the sequence collision."""

    def __init__(self, real: aiosqlite.Connection) -> None:
        self._real = real
        self.insert_attempts = 0

    async def execute(self, sql: str, parameters: Sequence[object] = ()) -> aiosqlite.Cursor:
        if sql.lstrip().startswith("INSERT INTO journal_entry"):
            self.insert_attempts += 1
            message = "UNIQUE constraint failed: journal_entry.sequence_number"
            raise sqlite3.IntegrityError(message)
        return await self._real.execute(sql, parameters)

    def __getattr__(self, name: str) -> object:
        return getattr(self._real, name)


def produce_journal_retry(workdir: Path) -> str:
    """Make every append attempt collide, and return the error the writer raises."""
    database = workdir / "journal.db"
    write_store(database, [], journal=True)

    async def attempt() -> str:
        async with aiosqlite.connect(str(database)) as conn:
            conn.row_factory = aiosqlite.Row
            collider = _AlwaysCollides(conn)
            writer = JournalWriter(collider)  # type: ignore[arg-type]
            with pytest.raises(RuntimeError) as caught:
                await writer.append("INSERT_THOUGHT", "t-1", {"before": None, "after": {}})
            assert collider.insert_attempts == 5, "the message counts the attempts made"
            return f"{type(caught.value).__name__}: {caught.value}"

    return asyncio.run(attempt())


def produce(message: str, workdir: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Reproduce the situation a message documents, and return the text the code produced."""
    workdir.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(workdir)
    if message == "restore-collision":
        return produce_restore_collision(workdir)
    if message == "flag-conflict":
        return produce_flag_conflict(workdir)
    if message == "vec-refusal":
        return produce_vec_refusal(workdir, monkeypatch)
    if message == "referential":
        return produce_referential(workdir)
    return produce_journal_retry(workdir)


# ---------------------------------------------------------------------------
# Sites: found by registry, and found by similarity
# ---------------------------------------------------------------------------


def resolve_site(root: Path, site: Site) -> CodeBlock:
    """Return the one fence of ``site.rel`` under ``root`` that holds the site's anchor.

    Raises:
        AssertionError: When the anchor matches no fence of that language, or several.

    """
    matches = [
        block
        for info, block in all_fences(root)
        if info == site.language and block.rel == site.rel and site.anchor in block.body
    ]
    assert len(matches) == 1, (
        f"{site.rel}: the anchor {site.anchor!r} matched {len(matches)} {site.language!r} fences"
    )
    return matches[0]


def compare_site(block: CodeBlock, site: Site, produced: str) -> None:
    """The published text equals the produced text in full.

    The only placeholder is the referential message's ``'...'``, which stands for the id.

    Raises:
        AssertionError: Naming the page and the line.

    """
    published = normalize(block.body)
    if site.message == "referential":
        published = published.replace(_PLACEHOLDER_ID, f"'{_MISSING_ID}'")
    assert published == produced, (
        f"{block.location}: the page publishes\n  {published!r}\n"
        f"  the code produces\n  {produced!r}"
    )


#: A line's quote marker: up to three spaces of indentation, ``>`` and one optional space.
_QUOTE_RE = re.compile(r" {0,3}> ?")

#: A list marker (``-``, ``+``, ``*``, or up to nine digits and ``.`` or ``)``) with what follows
#: it on the line: nothing, or spaces and text.
_ITEM_RE = re.compile(
    r" {0,3}(?P<marker>[-+*]|(?P<number>\d{1,9})[.)])(?:(?P<gap> +)(?P<text>.*))?$"
)

_ATX_RE = re.compile(r" {0,3}#{1,6}(?:[ \t]|$)")
_THEMATIC_RE = re.compile(r" {0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$")
_SETEXT_RE = re.compile(r" {0,3}(?:=+|-+)[ \t]*$")
_FENCE_RE = re.compile(r"( {0,3})(?P<fence>`{3,}|~{3,})(?P<info>.*)$")

_BLOCK_TAGS = (
    "address|article|aside|base|basefont|blockquote|body|caption|center|col|colgroup|dd|details|"
    "dialog|dir|div|dl|dt|fieldset|figcaption|figure|footer|form|frame|frameset|h[1-6]|head|"
    "header|hr|html|iframe|legend|li|link|main|menu|menuitem|nav|noframes|ol|optgroup|option|p|"
    "param|search|section|summary|table|tbody|td|tfoot|th|thead|title|tr|track|ul"
)
_TAG = (
    r"(?:<[A-Za-z][A-Za-z0-9-]*(?:\s+[A-Za-z_:][A-Za-z0-9_.:-]*"
    r"""(?:\s*=\s*(?:[^\s"'=<>`]+|'[^']*'|"[^"]*"))?)*\s*/?>"""
    r"|</[A-Za-z][A-Za-z0-9-]*\s*>)"
)

#: The seven start conditions of an HTML block: what starts it, the pattern of the line that ends
#: it (``None``: a blank line ends it) and whether it may interrupt a paragraph.
_HTML_BLOCKS: tuple[tuple[re.Pattern[str], re.Pattern[str] | None, bool], ...] = (
    (
        re.compile(r" {0,3}<(?:pre|script|style|textarea)(?:\s|>|$)", re.IGNORECASE),
        re.compile(r"</(?:pre|script|style|textarea)>", re.IGNORECASE),
        True,
    ),
    (re.compile(r" {0,3}<!--"), re.compile(r"-->"), True),
    (re.compile(r" {0,3}<\?"), re.compile(r"\?>"), True),
    (re.compile(r" {0,3}<![A-Za-z]"), re.compile(r">"), True),
    (re.compile(r" {0,3}<!\[CDATA\["), re.compile(r"\]\]>"), True),
    (re.compile(rf" {{0,3}}</?(?:{_BLOCK_TAGS})(?:\s|/?>|$)", re.IGNORECASE), None, True),
    (re.compile(rf" {{0,3}}{_TAG}[ \t]*$"), None, False),
)


def _plain(text: str) -> str:
    """Return a line's text with table pipes turned to spaces and its white space collapsed."""
    return " ".join(text.replace("|", " ").split())


def _indent(text: str) -> int:
    return len(text) - len(text.lstrip(" "))


@dataclass(frozen=True)
class Cell:
    """One cell of a table row, with where it is in the text of its paragraph.

    Attributes:
        line: The page line of the row.
        text: The cell's text, its white space collapsed.
        start: Where the cell's first word starts in the paragraph's ``text``.
        end: Where the cell's last word ends in the paragraph's ``text``.
    """

    line: int
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class Paragraph:
    """The text of one CommonMark paragraph, heading, fence body, code block or HTML block.

    Container markers (``>`` and list markers) and indentation are removed, and the lines are
    joined with single spaces. A paragraph ends where CommonMark ends it (see the module
    docstring), so a quotation is scored on its own, not together with the sentence above it or
    the heading, list or fence below it. A line without a ``>`` after quote lines continues the
    quote (the lazy continuation), and a line that starts a block never does.

    Attributes:
        rel: The page.
        lines: The page line number of each joined line.
        starts: Where each line's text starts in ``text``.
        text: The lines joined with single spaces.
        cells: The cells of the table rows (lines with an unescaped pipe) of a paragraph.
    """

    rel: str
    lines: tuple[int, ...]
    starts: tuple[int, ...]
    text: str
    cells: tuple[Cell, ...] = ()

    def line_at(self, offset: int) -> int:
        """Return the page line number of the character at ``offset`` of ``text``."""
        return self.lines[bisect.bisect_right(self.starts, offset) - 1]


def _paragraph(
    rel: str, lines: list[int], parts: list[str], cells: list[Cell] | None = None
) -> Paragraph:
    starts = [0]
    for part in parts[:-1]:
        starts.append(starts[-1] + len(part) + 1)
    return Paragraph(rel, tuple(lines), tuple(starts), " ".join(parts), tuple(cells or ()))


_WORD_RE = re.compile(r"[^\s|]+")
_DELIMITER_CELL_RE = re.compile(r":?-+:?")


def _separators(text: str, *, odd: bool) -> list[int]:
    """Return where the pipes that separate cells are.

    A pipe is escaped when an odd number of backslashes precedes it. With ``odd`` false it is
    escaped when any backslash precedes it, which is how markdown-it reads ``\\|``.
    """
    found: list[int] = []
    for match in re.finditer(r"\|", text):
        at = match.start()
        backslashes = 0
        while at - backslashes > 0 and text[at - backslashes - 1] == "\\":
            backslashes += 1
        if not (backslashes % 2 == 1 if odd else backslashes >= 1):
            found.append(at)
    return found


def _row_cells(text: str) -> list[tuple[str, int, int]]:
    """Return the cells of a table row as ``(text, start, end)``.

    The offsets are those of the cell's words in ``_plain(text)``, the text the paragraph joins.
    The cells of both readings of an escaped pipe are returned when they differ. A row whose every
    non-empty cell is delimiter-shaped is the delimiter row and has none; in any other row every
    non-empty cell is kept, a ``--`` data cell included. A line with no unescaped pipe is not a
    row.
    """
    words = list(_WORD_RE.finditer(text))
    offsets: list[int] = []
    position = 0
    for word in words:
        offsets.append(position)
        position += len(word.group()) + 1
    found: list[tuple[str, int, int]] = []
    for odd in (True, False):
        points = _separators(text, odd=odd)
        if not points:
            continue
        bounds = [-1, *points, len(text)]
        cells: list[tuple[str, int, int]] = []
        for first, last in itertools.pairwise(bounds):
            inside = [k for k, word in enumerate(words) if first < word.start() < last]
            if inside:
                collapsed = " ".join(text[first + 1 : last].split())
                end = offsets[inside[-1]] + len(words[inside[-1]].group())
                cells.append((collapsed, offsets[inside[0]], end))
        if cells and all(_DELIMITER_CELL_RE.fullmatch(cell[0]) for cell in cells):
            continue
        found.extend(cell for cell in cells if cell not in found)
    return found


def _cells(text: str) -> list[str]:
    """Return the text of each cell of a table row (see :func:`_row_cells`)."""
    return [cell for cell, _start, _end in _row_cells(text)]


@dataclass
class _Leaf:
    """The open leaf block of a page: a paragraph, a fence, an indented code block or HTML."""

    kind: str
    lines: list[int] = field(default_factory=list)
    parts: list[str] = field(default_factory=list)
    fence: str = ""
    indent: int = 0
    end: re.Pattern[str] | None = None
    cells: list[Cell] = field(default_factory=list)
    length: int = 0


class _PageReader:
    """Read the lines of one page into paragraphs with a stack of open containers.

    The stack holds the open blockquotes (``0``) and list items (the columns their content is
    indented by). A line first matches the open containers, outermost first: a quote needs its
    ``>``, an item needs the indentation of its content or a blank line. What a line then starts
    (a quote, a list item, a heading, a fence, an HTML block, a thematic break, a setext
    underline) closes the containers it did not match and the paragraph. Otherwise a line that
    matched fewer containers than are open is a lazy continuation when a paragraph is open, and
    closes the unmatched containers when none is.
    """

    def __init__(self, rel: str) -> None:
        self.rel = rel
        self.found: list[Paragraph] = []
        self.stack: list[int] = []
        self.leaf: _Leaf | None = None

    def finish(self) -> list[Paragraph]:
        """Close everything that is open and return the paragraphs."""
        self._close(0)
        return self.found

    def _close(self, keep: int) -> None:
        """Close the open leaf and every container beyond the first ``keep``."""
        leaf, self.leaf = self.leaf, None
        if leaf is not None and leaf.parts:
            self.found.append(_paragraph(self.rel, leaf.lines, leaf.parts, leaf.cells))
        del self.stack[keep:]

    def _open(self, matched: int, indent: int) -> int:
        """Start a container after the first ``matched``; return the matched count with it."""
        self._close(matched)
        self.stack.append(indent)
        return len(self.stack)

    def _add(self, number: int, text: str) -> None:
        plain = _plain(text)
        if plain and self.leaf is not None:
            if self.leaf.kind == "paragraph":
                self.leaf.cells.extend(
                    Cell(number, cell, self.leaf.length + start, self.leaf.length + end)
                    for cell, start, end in _row_cells(text)
                )
            self.leaf.lines.append(number)
            self.leaf.parts.append(plain)
            self.leaf.length += len(plain) + 1

    def _match(self, rest: str) -> tuple[str, int]:
        """Match the open containers against a line; return what is left and how many matched."""
        matched = 0
        for container in self.stack:
            if container == 0:
                quote = _QUOTE_RE.match(rest)
                if quote is None:
                    break
                rest = rest[quote.end() :]
            elif rest.strip():
                if _indent(rest) < container:
                    break
                rest = rest[container:]
            matched += 1
        return rest, matched

    def feed(self, number: int, raw: str) -> None:
        """Read one page line (tabs are expanded to four-column stops first)."""
        rest, matched = self._match(raw.expandtabs(4))
        if matched == len(self.stack) and self._continue_leaf(number, rest):
            return
        started = self._start_blocks(number, rest, matched)
        if started is None:
            return
        rest, matched = started
        leaf = self.leaf
        if leaf is not None and leaf.kind == "paragraph" and rest.strip():
            self._add(number, rest)
            return
        self._close(matched)
        if rest.strip():
            self.leaf = _Leaf("code" if _indent(rest) >= 4 else "paragraph")
            self._add(number, rest)

    def _continue_leaf(self, number: int, rest: str) -> bool:
        """Give a line to the open fence, HTML block or code block; say whether it took it."""
        leaf = self.leaf
        if leaf is None or leaf.kind == "paragraph":
            return False
        if leaf.kind == "fence":
            self._continue_fence(number, rest, leaf)
        elif leaf.kind == "html":
            self._continue_html(number, rest, leaf)
        elif rest.strip():
            if _indent(rest) < 4:
                self._close(len(self.stack))
                return False
            self._add(number, rest)
        return True

    def _continue_fence(self, number: int, rest: str, leaf: _Leaf) -> None:
        closer = re.escape(leaf.fence[0])
        if _indent(rest) < 4 and re.fullmatch(rf" *{closer}{{{len(leaf.fence)},}}[ \t]*", rest):
            self._close(len(self.stack))
        else:
            self._add(number, rest[min(_indent(rest), leaf.indent) :])

    def _continue_html(self, number: int, rest: str, leaf: _Leaf) -> None:
        if leaf.end is None and not rest.strip():
            self._close(len(self.stack))
            return
        self._add(number, rest)
        if leaf.end is not None and leaf.end.search(rest):
            self._close(len(self.stack))

    def _start_blocks(self, number: int, rest: str, matched: int) -> tuple[str, int] | None:
        """Start the blocks a line opens; return what is left of it, or ``None`` if it is one."""
        while _indent(rest) < 4:
            leaf = self.leaf
            paragraph = leaf is not None and leaf.kind == "paragraph"
            interrupting = paragraph and matched == len(self.stack)
            quote = _QUOTE_RE.match(rest)
            if quote is not None:
                matched = self._open(matched, 0)
                rest = rest[quote.end() :]
                continue
            if self._start_leaf(number, rest, matched, paragraph=paragraph):
                return None
            item = _ITEM_RE.match(rest)
            if item is None:
                break
            text = item["text"] or ""
            if interrupting and (not text.strip() or int(item["number"] or 1) != 1):
                break
            gap = len(item["gap"] or "")
            offset = _indent(rest) + len(item["marker"]) + (gap if text.strip() and gap < 5 else 1)
            matched = self._open(matched, offset)
            rest = rest[offset:]
        return rest, matched

    def _start_leaf(self, number: int, rest: str, matched: int, *, paragraph: bool) -> bool:
        """Start the leaf block a line opens, if it opens one that is not text; say whether it did.

        A heading is a paragraph of its own, a fence and an HTML block stay open for the lines
        that follow, and a thematic break or a setext underline only ends the paragraph above it.
        """
        interrupting = paragraph and matched == len(self.stack)
        if _ATX_RE.match(rest):
            self._close(matched)
            self.found.append(_paragraph(self.rel, [number], [_plain(rest)]))
            return True
        fence = _FENCE_RE.match(rest)
        if fence is not None and not (fence["fence"][0] == "`" and "`" in fence["info"]):
            self._close(matched)
            self.leaf = _Leaf("fence", fence=fence["fence"], indent=len(fence[1]))
            return True
        for start, end, may_interrupt in _HTML_BLOCKS:
            if (may_interrupt or not paragraph) and start.match(rest):
                self._close(matched)
                self.leaf = _Leaf("html", end=end)
                self._add(number, rest)
                if end is not None and end.search(rest):
                    self._close(len(self.stack))
                return True
        if (interrupting and _SETEXT_RE.match(rest)) or _THEMATIC_RE.match(rest):
            self._close(matched)
            return True
        return False


def _read_page(rel: str, source: list[str]) -> list[Paragraph]:
    """Split the lines of one page into paragraphs and fence bodies, as CommonMark does."""
    reader = _PageReader(rel)
    for number, raw in enumerate(source, 1):
        reader.feed(number, raw)
    return reader.finish()


def paragraphs(root: Path) -> list[Paragraph]:
    """Read every page of ``root`` as paragraphs of text, with its container markers removed."""
    return [
        paragraph
        for path in page_paths(root)
        for paragraph in _read_page(
            path.relative_to(root).as_posix(), path.read_text(encoding="utf-8").splitlines()
        )
    ]


def find_candidates(root: Path) -> list[Candidate]:
    """List every fence line, every whole fence, every paragraph and every table cell."""
    found: list[Candidate] = []
    fences = all_fences(root)
    for _info, block in fences:
        lines = block.body.splitlines()
        for offset, line in enumerate(lines):
            if line.strip():
                found.append(
                    Candidate(
                        block.rel,
                        block.start_line + offset,
                        line.strip(),
                        "fence-line",
                        fence_start=block.start_line,
                    )
                )
        if sum(bool(line.strip()) for line in lines) > 1:
            found.append(
                Candidate(
                    block.rel,
                    block.start_line,
                    normalize(block.body),
                    "whole-fence",
                    fence_start=block.start_line,
                )
            )
    for para in paragraphs(root):
        found.append(Candidate(para.rel, para.lines[0], para.text, "paragraph", end=para.lines[-1]))
        found.extend(
            Candidate(
                para.rel,
                cell.line,
                cell.text,
                "table-cell",
                end=cell.line,
                paragraph=para.lines[0],
                span=(cell.start, cell.end),
            )
            for cell in para.cells
        )
    return found


#: What must be on a page, in one sentence, for a message to be quoted or named there: every
#: term of the tuple. The flag conflict needs both flags and the words "are mutually exclusive",
#: so that advice naming the two flags (use them in separate commands) is not a hit, and a
#: quotation that says "or" for "and" still is.
ANCHORS: dict[str, tuple[str, ...]] = {
    "restore-collision": ("Restore refused: snapshot line 2 collides",),
    "flag-conflict": ("--re-embed", "--skip-embeddings", "are mutually exclusive"),
    "vec-refusal": ("has a sqlite-vec index",),
    "referential": ("referential integrity violation",),
    "journal-retry": ("Failed to append journal entry",),
}


@dataclass(frozen=True)
class AnchorHit:
    """Where a message's anchor is on a page.

    Attributes:
        rel: The page.
        first: The page line of the hit's first character.
        last: The page line of its last character.
        message: The message the anchor belongs to.
        paragraph: The first line of the paragraph that holds the hit.
        start: Where the hit starts in that paragraph's ``text``.
        end: Where the hit ends in that paragraph's ``text``.
    """

    rel: str
    first: int
    last: int
    message: str
    paragraph: int
    start: int
    end: int


def find_anchor_hits(root: Path, anchors: dict[str, tuple[str, ...]]) -> list[AnchorHit]:
    """Find where a message's anchor is in the paragraphs of every page.

    A one-term anchor is found at each of its occurrences. A many-term anchor is found in each
    sentence of a paragraph that holds every term; the hit spans the lines of those terms.

    Returns:
        The hits; an anchor wrapped across lines is one hit spanning them.

    """
    hits: list[AnchorHit] = []
    for para in paragraphs(root):
        spans: list[tuple[str, int, int]] = []
        for message, terms in anchors.items():
            if len(terms) == 1:
                [anchor] = terms
                at = para.text.find(anchor)
                while at != -1:
                    spans.append((message, at, at + len(anchor)))
                    at = para.text.find(anchor, at + 1)
                continue
            spans.extend(
                (message, first, last + 1)
                for first, last in _sentences_with_every_term(para.text, terms)
            )
        hits.extend(
            AnchorHit(
                para.rel,
                para.line_at(start),
                para.line_at(end - 1),
                message,
                para.lines[0],
                start,
                end,
            )
            for message, start, end in spans
        )
    return hits


def _sentences_with_every_term(text: str, terms: tuple[str, ...]) -> list[tuple[int, int]]:
    """Return the offsets of the first and last character of each sentence that has every term."""
    found: list[tuple[int, int]] = []
    start = 0
    for boundary in [*_SENTENCE_END_RE.finditer(text), None]:
        end = boundary.start() if boundary is not None else len(text)
        sentence = text[start:end]
        positions = [sentence.find(term) for term in terms]
        if all(at != -1 for at in positions):
            first = start + min(positions)
            last = start + max(
                at + len(term) - 1 for at, term in zip(positions, terms, strict=True)
            )
            found.append((first, last))
        if boundary is not None:
            start = boundary.end()
    return found


@dataclass(frozen=True)
class ProseSite:
    """A sentence of a page that names a message without quoting it, registered with a digest.

    A fence site is compared with the text the code produces. A sentence that only names the
    message (an explanation that says the two flags are mutually exclusive) is not a copy, so
    it is not compared, but it is registered: a new one fails until it is listed, and one that
    is edited fails until its digest is renewed.

    Attributes:
        message: The message the sentence names.
        rel: The page.
        anchor: Text that is in the sentence and in no other paragraph of the page.
        digest: ``block_digest`` of the sentence that holds the anchor.
    """

    message: str
    rel: str
    anchor: str
    digest: str


_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


def _sentence_span(text: str, at: int) -> tuple[int, int]:
    """Return the start and end offsets of the sentence of ``text`` that holds offset ``at``."""
    start = 0
    for boundary in _SENTENCE_END_RE.finditer(text):
        if boundary.end() > at:
            return start, boundary.start()
        start = boundary.end()
    return start, len(text)


@dataclass(frozen=True)
class ProseSpan:
    """Where the registered sentence of a prose site is: its lines and its span in its paragraph.

    Attributes:
        rel: The page.
        first: The page line of the sentence's first character.
        last: The page line of its last character.
        paragraph: The first line of the paragraph that holds the sentence.
        start: Where the sentence starts in that paragraph's ``text``.
        end: Where it ends there.
    """

    rel: str
    first: int
    last: int
    paragraph: int
    start: int
    end: int

    def holds(self, rel: str, paragraph: int, start: int, end: int) -> bool:
        """Whether the text from ``start`` to ``end`` of a paragraph lies inside the sentence."""
        return (
            rel == self.rel
            and paragraph == self.paragraph
            and self.start <= start
            and end <= self.end
        )


def resolve_prose_site(root: Path, site: ProseSite) -> ProseSpan:
    """Return the lines and the span of the sentence of a prose site.

    Raises:
        AssertionError: When no paragraph, or more than one, holds the anchor, and when the
            sentence is no longer the text the digest was taken from.

    """
    matches = [
        para for para in paragraphs(root) if para.rel == site.rel and site.anchor in para.text
    ]
    assert len(matches) == 1, (
        f"{site.rel}: the anchor {site.anchor!r} matched {len(matches)} paragraphs"
    )
    [para] = matches
    start, end = _sentence_span(para.text, para.text.index(site.anchor))
    sentence = para.text[start:end]
    assert block_digest(sentence) == site.digest, (
        f"{site.rel}:{para.line_at(start)}: the sentence changed after it was registered "
        f"(digest {block_digest(sentence)}): {sentence!r}"
    )
    return ProseSpan(
        para.rel, para.line_at(start), para.line_at(end - 1), para.lines[0], start, end
    )


def _similarity(candidate: str, text: str) -> float:
    matcher = difflib.SequenceMatcher(None, candidate, text, autojunk=False)
    if matcher.real_quick_ratio() < SIMILARITY or matcher.quick_ratio() < SIMILARITY:
        return 0.0
    return matcher.ratio()


#: The prose sites of the tip: a sentence that names a message without quoting it.
PROSE_SITES: tuple[ProseSite, ...] = (
    ProseSite(
        "flag-conflict",
        "docs/backup-and-recovery.md",
        "are mutually exclusive",
        "3c88c3b5438eba13",
    ),
)


def check_candidates(
    root: Path,
    listed: Sequence[CodeBlock],
    raising: dict[str, str],
    anchors: dict[str, tuple[str, ...]] | None = None,
    prose: Sequence[ProseSite] = (),
) -> None:
    """Every candidate that looks like a message, and every anchor, is at a listed site.

    A listed site is a fence, or a registered sentence of prose. A fence lists everything on its
    lines; a sentence lists only the text inside its own span, so a cell or an anchor beside it in
    the same row of a table is not listed by it.

    Raises:
        AssertionError: Naming the page, the line and the message the text resembles.

    """
    starts = {(block.rel, block.start_line) for block in listed}
    fences = [
        (block.rel, block.start_line, block.start_line + max(len(block.body.splitlines()), 1) - 1)
        for block in listed
    ]
    sentences = [resolve_prose_site(root, site) for site in prose]
    inside = [*fences, *((span.rel, span.first, span.last) for span in sentences)]
    for candidate in find_candidates(root):
        for message, text in raising.items():
            if _similarity(candidate.text, text) < SIMILARITY:
                continue
            if candidate.kind == "paragraph":
                is_listed = any(
                    candidate.line <= line <= candidate.end
                    for rel, line in starts
                    if rel == candidate.rel
                ) or any(
                    rel == candidate.rel and first == candidate.line and last == candidate.end
                    for rel, first, last in inside
                )
            elif candidate.kind == "table-cell":
                is_listed = any(
                    rel == candidate.rel and first <= candidate.line <= last
                    for rel, first, last in fences
                ) or any(
                    span.holds(candidate.rel, candidate.paragraph, *candidate.span)
                    for span in sentences
                )
            else:
                is_listed = (candidate.rel, candidate.fence_start) in starts
            assert is_listed, (
                f"{candidate.rel}:{candidate.line}: this {candidate.kind} is a copy of the "
                f"{message} message and is not a listed site"
            )
    for hit in find_anchor_hits(root, ANCHORS if anchors is None else anchors):
        assert any(r == hit.rel and a <= hit.first and hit.last <= b for r, a, b in fences) or any(
            span.holds(hit.rel, hit.paragraph, hit.start, hit.end) for span in sentences
        ), (
            f"{hit.rel}:{hit.first}: the {hit.message} message is quoted or named here "
            "(its anchor is on this line) and this is not a listed site"
        )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def hermetic(tmp_path: Path) -> Iterator[RecordingTransport]:
    """Run every test of this module under the network guard, with a clean environment."""
    with docs_test_environment(tmp_path) as transport:
        yield transport


@pytest.fixture(scope="module")
def produced(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str | None]:
    """Produce each message once; a message that cannot be produced here maps to ``None``."""
    base = tmp_path_factory.mktemp("quoted-messages")
    results: dict[str, str | None] = {}
    home = base / "home"
    home.mkdir()
    with hermetic_process(home), pytest.MonkeyPatch.context() as patch:
        for message in MESSAGES:
            try:
                results[message] = produce(message, base / message, patch)
            except pytest.skip.Exception:
                results[message] = None
    return results


def _produced(produced: dict[str, str | None], message: str) -> str:
    text = produced[message]
    if text is None:
        pytest.skip("sqlite_vec cannot be imported")
    return text


def test_the_in_process_guard_refuses_all_three_socket_calls(
    hermetic: RecordingTransport,
) -> None:
    """Control: under this module's autouse guard, no socket entry point reaches an address."""
    assert_guard_refuses_all_three_calls(hermetic)


def test_the_autouse_fixture_alone_guards_the_process() -> None:
    """Control: no fixture is requested here, so the guard comes from ``autouse`` alone."""
    assert_autouse_guard_is_active()


def test_the_listed_sites_are_the_eight_the_tip_has() -> None:
    """Eight sites resolve to one fence each, with the text they were registered for."""
    assert len(SITES) == 8
    assert {site.message for site in SITES} == set(MESSAGES)
    for site in SITES:
        block = resolve_site(REPO_ROOT, site)
        assert block_digest(block.body) == site.digest, f"{block.location}: the fence changed"
        census = [
            row
            for row in BARE_AND_MISC_BLOCKS
            if row[0] == site.rel and row[1] == site.language and row[2] in block.body
        ]
        assert census, f"{block.location}: the fence is not in the census"


@pytest.mark.parametrize("site", SITES, ids=[f"{s.message}@{s.rel}" for s in SITES])
def test_each_site_equals_the_text_the_code_produces(
    produced: dict[str, str | None], site: Site
) -> None:
    """The published text equals the produced text in full, at every site."""
    compare_site(resolve_site(REPO_ROOT, site), site, _produced(produced, site.message))


def _raising(produced: dict[str, str | None]) -> dict[str, str]:
    texts = {m: normalize(t) for m, t in produced.items() if t is not None}
    if "referential" in texts:
        texts["referential"] = texts["referential"].replace(f"'{_MISSING_ID}'", _PLACEHOLDER_ID)
    return texts


def test_no_unlisted_copy_of_a_message_exists(produced: dict[str, str | None]) -> None:
    """Every fence line, joined fence and paragraph that resembles a message is listed."""
    listed = [resolve_site(REPO_ROOT, site) for site in SITES]
    check_candidates(REPO_ROOT, listed, _raising(produced), prose=PROSE_SITES)


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------


def rekey_census(root: Path, rel: str) -> list[CensusRow]:
    """Key the census rows of one page of a scratch copy to a prefix of their blocks.

    A quote whose last words are changed or removed can lose the words a census row is keyed
    on (``mutually exclusive``, ``sequence contention``). Before such an edit, each row of the
    page is re-keyed to the first words of its block, which stay.
    """
    rows: list[CensusRow] = []
    for row_rel, language, anchor, reason, _digest in BARE_AND_MISC_BLOCKS:
        if row_rel != rel:
            continue
        [real] = [
            block
            for info, block in all_fences(REPO_ROOT)
            if info == language and block.rel == rel and anchor in block.body
        ]
        scratch = [
            block
            for info, block in all_fences(root)
            if info == language and block.rel == rel and real.body.strip()[:40] in block.body
        ]
        assert len(scratch) == 1, f"{rel}: the block of {anchor!r} is not in the scratch copy"
        rows.append((rel, language, real.body.strip()[:40], reason, block_digest(scratch[0].body)))
    return rows


def _census_block(root: Path, row: CensusRow) -> CodeBlock:
    rel, language, anchor, _reason, _digest = row
    matches = [
        block
        for info, block in all_fences(root)
        if info == language and block.rel == rel and anchor in block.body
    ]
    assert len(matches) == 1, f"{rel}: census anchor {anchor!r} matched {len(matches)} fences"
    return matches[0]


def renew_census(root: Path, rows: Sequence[CensusRow]) -> list[CensusRow]:
    """Give each row the digest of the block it names now: the edit was deliberate."""
    renewed: list[CensusRow] = []
    for row in rows:
        block = _census_block(root, row)
        renewed.append((*row[:4], block_digest(block.body)))
    return renewed


def validate_census(root: Path, rows: Sequence[CensusRow]) -> list[CodeBlock]:
    """Check every row names exactly one fence, and that the fence still has its digest.

    Returns:
        The block each row names.

    Raises:
        AssertionError: Naming the row whose anchor matches no fence, or several, and the block
            whose text changed after its row was written (with the digest to register).

    """
    blocks = [_census_block(root, row) for row in rows]
    problems = exemption_digest_problems(
        "the scratch census", [(block, row[4]) for block, row in zip(blocks, rows, strict=True)]
    )
    assert not problems, "\n".join(problems)
    return blocks


def _scratch_site(
    tmp_path: Path, site: Site, mutate: Callable[[str], str]
) -> tuple[Path, CodeBlock]:
    """Copy the site's page, re-key its census rows, change the quote, and validate again.

    The scratch census is re-keyed to a prefix of each block before the quote is mutated. After
    the edit its digests are renewed and the census is validated, digests included, so the
    block stays registered whatever words the edit removes. The site is then resolved in the
    scratch copy, and must be one of the blocks the census names.
    """
    root = copy_pages(tmp_path / "pages", (site.rel,))
    rows = rekey_census(root, site.rel)
    published = normalize(resolve_site(REPO_ROOT, site).body)
    edit_page(root, site.rel, published, mutate(published))
    census_blocks = validate_census(root, renew_census(root, rows))
    block = resolve_site(root, site)
    assert block.location in {census.location for census in census_blocks}, (
        f"{block.location}: the edited block is not one the scratch census names"
    )
    return root, block


def _changed_last_word(text: str) -> str:
    return text + "x"


def _removed_last_word(text: str) -> str:
    return text.rsplit(" ", 1)[0]


@pytest.mark.parametrize(
    "mutate",
    [_changed_last_word, _removed_last_word],
    ids=["last-word-changed", "last-word-removed"],
)
@pytest.mark.parametrize("site", SITES, ids=[f"{s.message}@{s.rel}" for s in SITES])
def test_a_changed_or_truncated_quote_fails_at_every_site(
    produced: dict[str, str | None], tmp_path: Path, site: Site, mutate: Callable[[str], str]
) -> None:
    """Control: a copy of the page with the last word changed, or removed, fails the equality.

    The anchor of the block stays valid in both copies, and the failure names the page and line.
    """
    text = _produced(produced, site.message)
    _, block = _scratch_site(tmp_path, site, mutate)
    with pytest.raises(AssertionError, match=r"the page publishes") as caught:
        compare_site(block, site, text)
    assert str(caught.value).startswith(block.location)


_FLAG = next(site for site in SITES if site.message == "flag-conflict")
_REFERENTIAL = next(site for site in SITES if site.message == "referential")


def _copy_page(
    tmp_path: Path, text: str, *, fence_language: str = "text"
) -> tuple[Path, CodeBlock]:
    """Write a scratch page that quotes ``text`` in one fence, and return its block."""
    root = tmp_path / "scratch"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "copy.md").write_text(
        f"# Copy\n\n```{fence_language}\n{text}\n```\n", encoding="utf-8"
    )
    [block] = [b for info, b in all_fences(root) if info == fence_language]
    return root, block


def test_a_listed_scratch_site_with_one_word_changed_fails_and_unlisted_fails_the_search(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: one more site quoting the flag-conflict message, one word changed.

    Listed in a scratch registry it fails at the equality assertion. The same site, not
    listed, fails the search's only-listed-sites assertion.
    """
    text = _produced(produced, "flag-conflict").replace("mutually", "singly")
    root, block = _copy_page(tmp_path, text)
    scratch = Site("flag-conflict", "docs/copy.md", "text", "--re-embed and --skip-embeddings", "")
    with pytest.raises(AssertionError, match="the page publishes"):
        compare_site(resolve_site(root, scratch), scratch, _produced(produced, "flag-conflict"))
    with pytest.raises(AssertionError, match="is not a listed site"):
        check_candidates(root, [], _raising(produced))
    check_candidates(root, [block], _raising(produced))


def test_a_copy_with_its_opening_words_changed_is_found_by_similarity(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: a first word changed fails the comparison when listed, the search when not."""
    real = _produced(produced, "flag-conflict")
    changed = real.replace("Error:", "Failure:", 1)
    root, block = _copy_page(tmp_path, changed)
    scratch = Site("flag-conflict", "docs/copy.md", "text", "skip-embeddings", "")
    with pytest.raises(AssertionError, match="the page publishes"):
        compare_site(resolve_site(root, scratch), scratch, real)
    with pytest.raises(AssertionError, match="is not a listed site"):
        check_candidates(root, [], _raising(produced))
    assert block.rel == "docs/copy.md"


def test_an_overlong_quote_fails_the_equality(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: a listed site with one word appended fails the equality assertion."""
    real = _produced(produced, "flag-conflict")
    root, block = _copy_page(tmp_path, real + " Again.")
    scratch = Site("flag-conflict", "docs/copy.md", "text", "skip-embeddings", "")
    with pytest.raises(AssertionError, match="the page publishes"):
        compare_site(block, scratch, real)
    assert root.exists()


def test_an_unlisted_copy_wrapped_across_two_lines_is_found(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: the flag-conflict message wrapped across two fence lines fails the search."""
    real = _produced(produced, "flag-conflict")
    split = real.index(" ", len(real) // 2)
    root, block = _copy_page(tmp_path, f"{real[:split]}\n{real[split + 1 :]}")
    assert len(block.body.splitlines()) == 2
    with pytest.raises(AssertionError, match="whole-fence"):
        check_candidates(root, [], _raising(produced))


def test_a_wrong_literal_id_in_the_referential_quote_fails(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: ``'...'`` replaced by a wrong literal id is not the placeholder, and fails."""
    text = _produced(produced, "referential")
    _, block = _scratch_site(
        tmp_path, _REFERENTIAL, lambda published: published.replace(_PLACEHOLDER_ID, "'wrong-id'")
    )
    with pytest.raises(AssertionError, match="the page publishes"):
        compare_site(block, _REFERENTIAL, text)


def _stand_in(message: str, monkeypatch: pytest.MonkeyPatch, alter: Callable[[str], str]) -> None:
    """Change only the text the code emits for one message, by ``alter``; the page is left alone."""
    if message in {"restore-collision", "flag-conflict", "vec-refusal"}:
        real_echo, real_exception_echo = click.echo, click.exceptions.echo  # type: ignore[attr-defined]

        def altered(real: Callable[..., None]) -> Callable[..., None]:
            def echo(text: object = None, *args: object, **kwargs: object) -> None:
                real(alter(text) if isinstance(text, str) else text, *args, **kwargs)

            return echo

        monkeypatch.setattr(click, "echo", altered(real_echo))
        monkeypatch.setattr(click.exceptions, "echo", altered(real_exception_echo))
    elif message == "referential":
        monkeypatch.setattr(
            ReferentialIntegrityError, "__str__", lambda self: alter(Exception.__str__(self))
        )
    else:
        real_append = JournalWriter.append

        async def append(self: JournalWriter, *args: object, **kwargs: object) -> object:
            try:
                return await real_append(self, *args, **kwargs)  # type: ignore[arg-type]
            except RuntimeError as exc:
                raise RuntimeError(alter(str(exc))) from None

        monkeypatch.setattr(JournalWriter, "append", append)


def _changed_word(text: str) -> str:
    return (
        text.replace("Error:", "Failure:", 1) if text.startswith("Error:") else "changed: " + text
    )


def _newline_in_the_message(text: str) -> str:
    """Put a newline in place of the first space after the opening words."""
    head, _, tail = text.partition(" ")
    return f"{head}\n{tail}"


@pytest.mark.parametrize(
    "alter", [_changed_word, _newline_in_the_message], ids=["changed-word", "newline"]
)
@pytest.mark.parametrize("message", MESSAGES)
def test_the_comparison_uses_the_text_the_code_produces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, message: str, alter: Callable[[str], str]
) -> None:
    """Control: a stand-in that changes only the emitted text fails the equality, page untouched.

    The change is a different word, or a newline inside the message: the produced text keeps
    its white space, so a line break the product starts to emit is not flattened away.
    """
    if message in _NEEDS_VEC:
        pytest.importorskip("sqlite_vec", reason="sqlite_vec cannot be imported")
    site = next(site for site in SITES if site.message == message)
    block = resolve_site(REPO_ROOT, site)
    _stand_in(message, monkeypatch, alter)
    altered = produce(message, tmp_path / "altered", monkeypatch)
    with pytest.raises(AssertionError, match="the page publishes"):
        compare_site(block, site, altered)


def _blank_line_before(text: str) -> str:
    return f"\n{text}"


def _blank_line_after(text: str) -> str:
    return f"{text}\n"


@pytest.mark.parametrize(
    "alter", [_blank_line_before, _blank_line_after], ids=["blank-before", "blank-after"]
)
@pytest.mark.parametrize("message", ["restore-collision", "flag-conflict", "vec-refusal"])
def test_a_blank_line_around_the_cli_message_fails_the_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, message: str, alter: Callable[[str], str]
) -> None:
    """Control: a stand-in that prints a blank line before or after the message is not equal.

    Only the newline Click adds is removed from the captured output, so the page text, which
    has no blank line, differs from the produced text.
    """
    if message in _NEEDS_VEC:
        pytest.importorskip("sqlite_vec", reason="sqlite_vec cannot be imported")
    site = next(site for site in SITES if site.message == message)
    block = resolve_site(REPO_ROOT, site)
    _stand_in(message, monkeypatch, alter)
    altered = produce(message, tmp_path / "altered", monkeypatch)
    assert altered != normalize(block.body)
    with pytest.raises(AssertionError, match="the page publishes"):
        compare_site(block, site, altered)


def test_the_cli_capture_removes_exactly_one_terminal_newline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control: a result whose output is ``\\nx\\n\\n`` is captured as ``\\nx\\n``."""

    class _Result:
        exit_code = 1
        output = "\nx\n\n"

    def invoke(*_arguments: object) -> _Result:
        return _Result()

    monkeypatch.setattr(CliRunner, "invoke", invoke)
    assert _invoke(["anything"]) == (1, "\nx\n")


def test_a_quotation_on_a_page_without_a_fence_is_found(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: the flag-conflict message appended as a blockquote to a page with no fence.

    The candidate search visits every page in scope, so it is found, and it fails as unlisted.
    """
    root = copy_pages(tmp_path / "pages", ("docs/faq.md",))
    page = root / "docs" / "faq.md"
    assert "```" not in page.read_text(encoding="utf-8"), "pick a page without a fence"
    text = _produced(produced, "flag-conflict")
    page.write_text(page.read_text(encoding="utf-8") + f"\n> {text}\n", encoding="utf-8")
    with pytest.raises(AssertionError, match=r"docs/faq\.md:\d+: this paragraph is a copy"):
        check_candidates(root, [], _raising(produced))


def _append(root: Path, text: str) -> None:
    """Append ``text`` to the scratch copy of ``docs/faq.md``, after a blank line."""
    page = root / "docs" / "faq.md"
    page.write_text(page.read_text(encoding="utf-8") + f"\n{text}\n", encoding="utf-8")


@pytest.mark.parametrize(
    "template",
    [
        pytest.param("- > {m}", id="list-item-blockquote"),
        pytest.param("> > {m}", id="nested-blockquote"),
        pytest.param(">>> {m}", id="deeply-nested-blockquote"),
        pytest.param("1. {m}", id="ordered-list"),
        pytest.param("1) {m}", id="ordered-list-parenthesis"),
        pytest.param("* + > > {m}", id="nested-list-and-quotes"),
        pytest.param("   - > {m}", id="indented-list-item-blockquote"),
        pytest.param("| left | {m} |", id="table-row"),
        pytest.param("{m}", id="plain-paragraph"),
    ],
)
def test_a_copy_inside_a_markdown_container_is_found(
    produced: dict[str, str | None], tmp_path: Path, template: str
) -> None:
    """Control: the flag-conflict message, in each container, appended to a page, is unlisted.

    The page is read with the container markers removed, so a quotation in a list item, a
    nested quote, an ordered list or a table cell is the same text as a plain paragraph.
    """
    root = copy_pages(tmp_path / "pages", ("docs/faq.md",))
    _append(root, template.format(m=_produced(produced, "flag-conflict")))
    with pytest.raises(AssertionError, match=r"docs/faq\.md:\d+: this paragraph is a copy"):
        check_candidates(root, [], _raising(produced))


_BEFORE = "The command prints a refusal and exits with status 1, as the lines below show."
_AFTER = "Nothing else is written, and the stores are left exactly as they were before it ran."


#: Where each message is wrapped: the text after which a line break goes. For the restore
#: collision it is inside its one-term anchor, so the anchor is found only if the container
#: markers, the indentation and the table pipes between the two lines are removed.
_WRAPS = {
    "flag-conflict": "Error: --re-embed and",
    "restore-collision": "Restore refused: snapshot",
}


@pytest.mark.parametrize("message", _WRAPS)
@pytest.mark.parametrize(
    "template",
    [
        pytest.param("{a}\n{b}", id="lazy-continuation"),
        pytest.param("- > {a}\n  > {b}", id="list-item-blockquote"),
        pytest.param("> > {a}\n> > {b}", id="nested-blockquote"),
        pytest.param(">>> {a}\n>>> {b}", id="deeply-nested-blockquote"),
        pytest.param("1. {a}\n   {b}", id="ordered-list"),
        pytest.param("2) {a}\n   {b}", id="ordered-list-parenthesis"),
        pytest.param("  * + > {a}\n      > {b}", id="nested-list-and-quote"),
        pytest.param("  * + > {a}\n    {b}", id="nested-list-and-quote-lazy"),
        pytest.param(
            "| {a} | {b} " + " ".join([_AFTER] * 3) + " | exit 1 |",
            id="table-cells",
        ),
    ],
)
def test_a_wrapped_copy_inside_a_longer_paragraph_is_found_by_its_anchor(
    produced: dict[str, str | None], tmp_path: Path, template: str, message: str
) -> None:
    """Control: prose around a wrapped quotation keeps it below the ratio; the anchor finds it.

    The lines are one paragraph, far from the message as a whole, and the message is wrapped
    over two of them inside a container; in the table case it is one physical line, wrapped
    across two cells. The anchor spans the wrap (for the restore collision it is inside the
    one-term anchor), so it is found only if the container markers, the indentation and the table
    pipes are removed and the lines joined.
    """
    root = copy_pages(tmp_path / "pages", ("docs/faq.md",))
    text = _produced(produced, message)
    cut = text.index(_WRAPS[message]) + len(_WRAPS[message])
    quoted = template.format(a=text[:cut], b=text[cut:].lstrip())
    before, after = "\n".join([_BEFORE] * 4), "\n".join([_AFTER] * 4)
    _append(root, f"{before}\n{quoted}\n{after}")
    with pytest.raises(AssertionError, match=rf"docs/faq\.md:\d+: the {message} message is quoted"):
        check_candidates(root, [], _raising(produced))


_PROSE = (
    "The restore reads the snapshot line by line and checks each record against the target store.\n"
    "It stops at the first record it cannot apply, and nothing is written after that record."
)

#: One case per construct that ends a paragraph or a quote in CommonMark: the typo'd message
#: (``{m}``, which only its own similarity can find) directly followed by the construct, and then
#: enough prose (``{p}``) that the message joined to what follows is far from the message.
_BLOCK_CASES = {
    "atx-heading": "{m}\n## A heading long enough to keep the joined text far from it\n{p}",
    "atx-heading-above": "## A heading long enough to keep the joined text far from it\n{m}",
    "setext-underline": "{m}\n=====\n{p}",
    "thematic-break": "{m}\n***\n{p}",
    "fence-opener": "{m}\n```\nsome code\n```\n{p}",
    "html-block": "{m}\n<div>an html block, long enough to keep the joined text far off</div>\n{p}",
    "list-item": "{m}\n- {p}",
    "blank-line": "{m}\n\n{p}",
    "quote-start": "{p}\n> {m}",
    "quote-depth": "> {p}\n> > {m}",
    "quote-depth-ended-by-a-blank-quote-line": "> > {m}\n>\n> {p}",
}


@pytest.mark.parametrize("construct", _BLOCK_CASES)
def test_a_quotation_is_scored_on_its_own_at_every_commonmark_block_boundary(
    produced: dict[str, str | None], tmp_path: Path, construct: str
) -> None:
    """Control: each construct that ends a paragraph or a quote ends it in the scanner.

    The message has a typo in "exclusive", so the anchor misses it and only its own similarity
    (0.98) finds it. It is followed, with no blank line, by the construct and by prose that
    would drag the joined text far from the message; scored alone it is a copy and is not
    listed, scored with what follows it escapes.
    """
    root = copy_pages(tmp_path / "pages", ("docs/faq.md",))
    message = _produced(produced, "flag-conflict").replace("exclusive", "exclusiv")
    _append(root, _BLOCK_CASES[construct].format(m=message, p=_PROSE))
    with pytest.raises(AssertionError, match=r"docs/faq\.md:\d+: this paragraph is a copy"):
        check_candidates(root, [], _raising(produced))


def test_a_quotation_right_before_a_heading_is_found(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: the reviewer's case, a quotation on the line above ``## See also``.

    ``> Error: --re-embed and --skip-embeddings are mutually incompatible.`` has a similarity of
    0.868 to the message, the anchor misses it ("incompatible"), and CommonMark renders it as a
    quotation of its own. The real sites of the page, with the sentence registered as prose,
    do not hide it.
    """
    rel = "docs/backup-and-recovery.md"
    root = copy_pages(tmp_path / "pages", (rel,))
    quote = "Error: --re-embed and --skip-embeddings are mutually incompatible."
    message = _produced(produced, "flag-conflict")
    assert 0.85 <= difflib.SequenceMatcher(None, quote, message).ratio() <= 0.89
    listed = [resolve_site(root, site) for site in SITES if site.rel == rel]
    prose = [site for site in PROSE_SITES if site.rel == rel]
    check_candidates(root, listed, _raising(produced), prose=prose)
    edit_page(root, rel, "## See also", f"> {quote}\n## See also")
    with pytest.raises(AssertionError, match=r"docs/backup-and-recovery\.md:\d+: this paragraph"):
        check_candidates(root, listed, _raising(produced), prose=prose)


def test_a_nested_quotation_under_a_quoted_sentence_is_found(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: the reviewer's two lines, a quote and a quote nested in it, on a real page.

    ``> A restore with both embedding flags ends with the following diagnostic.`` and, on the
    next line, ``> > Error: --re-embed and --skip-embeddings are mutually incompatible.``
    CommonMark renders the second as a quotation nested in the first. It has a similarity of
    0.868 to the message and the anchor misses it ("incompatible"); read together with the
    sentence above it, it escaped.
    """
    rel = "docs/backup-and-recovery.md"
    root = copy_pages(tmp_path / "pages", (rel,))
    sentence = "A restore with both embedding flags ends with the following diagnostic."
    quote = "Error: --re-embed and --skip-embeddings are mutually incompatible."
    assert (
        difflib.SequenceMatcher(None, quote, _produced(produced, "flag-conflict")).ratio() >= 0.85
    )
    listed = [resolve_site(root, site) for site in SITES if site.rel == rel]
    prose = [site for site in PROSE_SITES if site.rel == rel]
    check_candidates(root, listed, _raising(produced), prose=prose)
    page = root / "docs" / "backup-and-recovery.md"
    page.write_text(
        page.read_text(encoding="utf-8") + f"\n> {sentence}\n> > {quote}\n", encoding="utf-8"
    )
    with pytest.raises(AssertionError, match=r"docs/backup-and-recovery\.md:\d+: this paragraph"):
        check_candidates(root, listed, _raising(produced), prose=prose)


def test_a_nested_quotation_with_a_lazy_continuation_line_is_found(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: ``> > Error: ...`` and, on the next line, ``> are mutually incompatible.``

    CommonMark renders one nested paragraph: the line with one ``>`` is a lazy continuation of
    the inner quote, not a new block. Together the text has a similarity of 0.868 to the message
    and the anchor misses it ("incompatible"); read as two blocks, neither half is close enough.
    """
    rel = "docs/backup-and-recovery.md"
    root = copy_pages(tmp_path / "pages", (rel,))
    first = "Error: --re-embed and --skip-embeddings"
    second = "are mutually incompatible."
    message = _produced(produced, "flag-conflict")
    assert 0.85 <= difflib.SequenceMatcher(None, f"{first} {second}", message).ratio() <= 0.89
    assert difflib.SequenceMatcher(None, first, message).ratio() < 0.8
    listed = [resolve_site(root, site) for site in SITES if site.rel == rel]
    prose = [site for site in PROSE_SITES if site.rel == rel]
    check_candidates(root, listed, _raising(produced), prose=prose)
    page = root / "docs" / "backup-and-recovery.md"
    page.write_text(
        page.read_text(encoding="utf-8") + f"\n> > {first}\n> {second}\n", encoding="utf-8"
    )
    with pytest.raises(AssertionError, match=r"docs/backup-and-recovery\.md:\d+: this paragraph"):
        check_candidates(root, listed, _raising(produced), prose=prose)


_LEFT_MARGIN_QUOTE = (
    "- > > Error: --re-embed and --skip-embeddings\n"
    "  > are mutually incompatible.\n"
    "> Choose one embedding mode before restoring the snapshot."
)


def test_a_quote_line_at_the_margin_after_a_list_item_is_a_paragraph_of_its_own() -> None:
    """Control: the diagnostic in a list item and the advice below it are two paragraphs.

    The second line is indented to the item's content, so it is a lazy continuation of the inner
    quote; the third is at the left margin, so it leaves the item, and a ``>`` starts a block and
    is never a lazy continuation. CommonMark renders the advice as a quote of its own.
    """
    found = [para.text for para in _read_page("page.md", _LEFT_MARGIN_QUOTE.splitlines())]
    assert found == [
        "Error: --re-embed and --skip-embeddings are mutually incompatible.",
        "Choose one embedding mode before restoring the snapshot.",
    ]


def test_a_diagnostic_in_a_list_item_is_found_apart_from_the_advice_below_it(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: appended to ``docs/backup-and-recovery.md``, the three lines fail as a copy.

    The diagnostic alone has a similarity of 0.868 to the message and the anchor misses it
    ("incompatible"). Joined to the advice under it, as a scanner that ignored the end of the
    list item would read it, it is far below the ratio and escapes (the census passed with nine
    anchor hits).
    """
    rel = "docs/backup-and-recovery.md"
    root = copy_pages(tmp_path / "pages", (rel,))
    message = _produced(produced, "flag-conflict")
    first, advice = [para.text for para in _read_page("page.md", _LEFT_MARGIN_QUOTE.splitlines())]
    assert difflib.SequenceMatcher(None, first, message).ratio() >= 0.85
    assert difflib.SequenceMatcher(None, f"{first} {advice}", message).ratio() < 0.8
    listed = [resolve_site(root, site) for site in SITES if site.rel == rel]
    prose = [site for site in PROSE_SITES if site.rel == rel]
    check_candidates(root, listed, _raising(produced), prose=prose)
    page = root / rel
    page.write_text(
        page.read_text(encoding="utf-8") + f"\n{_LEFT_MARGIN_QUOTE}\n", encoding="utf-8"
    )
    with pytest.raises(AssertionError, match=r"docs/backup-and-recovery\.md:\d+: this paragraph"):
        check_candidates(root, listed, _raising(produced), prose=prose)


_TABLE = (
    "| CLI diagnostic | Recovery |\n"
    "| --- | --- |\n"
    "| Error: --re-embed and --skip-embeddings are mutually incompatible. "
    "| Choose one embedding mode before restoring the snapshot. |"
)


def test_a_diagnostic_in_a_table_cell_is_found_apart_from_the_advice_beside_it(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: a two-column table with the diagnostic in one cell fails as an unlisted copy.

    The diagnostic cell alone has a similarity of 0.868 to the message and the anchor misses it
    ("incompatible"). The reader joins the header, the delimiter row, the diagnostic and the advice
    into one paragraph, which scores far below the ratio (0.514), so the cell is a candidate of its
    own.
    """
    rel = "docs/backup-and-recovery.md"
    root = copy_pages(tmp_path / "pages", (rel,))
    message = _produced(produced, "flag-conflict")
    cell = "Error: --re-embed and --skip-embeddings are mutually incompatible."
    advice = "Choose one embedding mode before restoring the snapshot."
    assert difflib.SequenceMatcher(None, cell, message).ratio() >= 0.85
    joined = f"CLI diagnostic Recovery --- --- {cell} {advice}"
    assert difflib.SequenceMatcher(None, joined, message).ratio() < 0.8
    listed = [resolve_site(root, site) for site in SITES if site.rel == rel]
    prose = [site for site in PROSE_SITES if site.rel == rel]
    check_candidates(root, listed, _raising(produced), prose=prose)
    page = root / rel
    page.write_text(page.read_text(encoding="utf-8") + f"\n{_TABLE}\n", encoding="utf-8")
    [paragraph] = [para for para in paragraphs(root) if cell in para.text]
    assert paragraph.text == joined
    with pytest.raises(AssertionError, match=r"docs/backup-and-recovery\.md:\d+: this table-cell"):
        check_candidates(root, listed, _raising(produced), prose=prose)


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        pytest.param("| a | b |", ["a", "b"], id="outer-pipes"),
        pytest.param("a | b", ["a", "b"], id="no-outer-pipes"),
        pytest.param("| --- | :-- | --: | :-: |", [], id="delimiter-row"),
        pytest.param("| | x |  | y |", ["x", "y"], id="empty-cells"),
        pytest.param("a \\| b | c", ["a \\| b", "c"], id="escaped-pipe"),
        pytest.param("no pipe at all", [], id="not-a-row"),
        pytest.param("a \\| b", [], id="only-an-escaped-pipe"),
        pytest.param("|  a   b  |  c |", ["a b", "c"], id="white-space-collapsed"),
        pytest.param("| -- | x |", ["--", "x"], id="mixed-row-keeps-a-dash-cell"),
        pytest.param("| --- | x | :-- |", ["---", "x", ":--"], id="mixed-row-keeps-delimiters"),
        pytest.param(
            "a\\\\| b | c", ["a\\\\", "b", "c", "a\\\\| b"], id="both-readings-of-two-backslashes"
        ),
        pytest.param("a\\\\\\| b | c", ["a\\\\\\| b", "c"], id="three-backslashes-escape"),
    ],
)
def test_the_cells_of_a_table_row_are_the_text_between_unescaped_pipes(
    row: str, expected: list[str]
) -> None:
    """Control: cells are split at unescaped pipes; empty cells and delimiter cells are dropped."""
    assert _cells(row) == expected


_BACKUP = "docs/backup-and-recovery.md"
_SENTENCE = "`--skip-embeddings` and `--re-embed` are mutually exclusive."
_DIAGNOSTIC = "Error: --re-embed and --skip-embeddings are mutually incompatible."
_ADVICE = "Choose one embedding mode before restoring the snapshot."


def _backup_page(
    produced: dict[str, str | None], tmp_path: Path
) -> tuple[Path, list[CodeBlock], list[ProseSite]]:
    """Copy ``docs/backup-and-recovery.md``, and check that the unedited copy is a clean census."""
    root = copy_pages(tmp_path / "pages", (_BACKUP,))
    listed = [resolve_site(root, site) for site in SITES if site.rel == _BACKUP]
    prose = [site for site in PROSE_SITES if site.rel == _BACKUP]
    check_candidates(root, listed, _raising(produced), prose=prose)
    return root, listed, prose


def _append_table(root: Path, *rows: str) -> None:
    page = root / _BACKUP
    page.write_text(page.read_text(encoding="utf-8") + "\n" + "\n".join(rows) + "\n", "utf-8")


def _ratio(candidate: str, message: str) -> float:
    return difflib.SequenceMatcher(None, candidate, message).ratio()


def test_a_registered_sentence_in_one_cell_does_not_list_the_diagnostic_in_the_next(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: the registered sentence of line 203 in one cell, the 0.868 diagnostic in the next.

    The sentence still resolves (its text and digest are unchanged) and lists its own cell. The
    diagnostic is on the same page line, but outside the sentence's span, so it is an unlisted copy.
    """
    root, listed, prose = _backup_page(produced, tmp_path)
    assert _ratio(_DIAGNOSTIC, _produced(produced, "flag-conflict")) >= 0.85
    edit_page(root, _BACKUP, _SENTENCE, f"{_SENTENCE} | {_DIAGNOSTIC}")
    with pytest.raises(
        AssertionError,
        match=r"docs/backup-and-recovery\.md:203: this table-cell is a copy of the "
        r"flag-conflict message",
    ):
        check_candidates(root, listed, _raising(produced), prose=prose)


def test_a_registered_sentence_in_one_cell_does_not_list_an_anchor_in_the_next(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: the anchor of the restore collision in the cell beside the registered sentence.

    The cell alone is far from the message, so only the anchor search sees it, and the sentence of
    its row must not list it.
    """
    root, listed, prose = _backup_page(produced, tmp_path)
    edit_page(root, _BACKUP, _SENTENCE, f"{_SENTENCE} | Restore refused: snapshot line 2 collides")
    with pytest.raises(
        AssertionError,
        match=r"docs/backup-and-recovery\.md:203: the restore-collision message is "
        r"quoted or named here",
    ):
        check_candidates(root, listed, _raising(produced), prose=prose)


def test_a_cell_is_scored_with_each_run_of_white_space_collapsed(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: four spaces between the words of the diagnostic do not lower its score.

    HTML shows the cell with one space between words. As written it scores 0.762, as shown 0.868.
    """
    root, listed, prose = _backup_page(produced, tmp_path)
    message = _produced(produced, "flag-conflict")
    spaced = "    ".join(_DIAGNOSTIC.split())
    assert _ratio(spaced, message) < 0.8
    assert _ratio(_DIAGNOSTIC, message) >= 0.85
    _append_table(
        root, "| CLI diagnostic | Recovery |", "| --- | --- |", f"| {spaced} | {_ADVICE} |"
    )
    with pytest.raises(AssertionError, match=r"docs/backup-and-recovery\.md:\d+: this table-cell"):
        check_candidates(root, listed, _raising(produced), prose=prose)


def test_a_cell_is_found_under_both_readings_of_an_even_number_of_backslashes(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: a pipe after two backslashes ends the cell for marked and not for markdown-it.

    Read as markdown-it reads it the diagnostic and the advice are one cell (0.577); read as marked
    reads it the diagnostic is a cell of its own, with its two backslashes. Both are candidates.
    """
    root, listed, prose = _backup_page(produced, tmp_path)
    message = _produced(produced, "flag-conflict")
    row = f"| {_DIAGNOSTIC}\\\\| {_ADVICE} |"
    cells = _cells(row)
    assert f"{_DIAGNOSTIC}\\\\| {_ADVICE}" in cells
    assert f"{_DIAGNOSTIC}\\\\" in cells
    assert _ratio(f"{_DIAGNOSTIC}\\\\| {_ADVICE}", message) < 0.8
    assert _ratio(f"{_DIAGNOSTIC}\\\\", message) >= 0.8
    _append_table(root, "| CLI diagnostic | Recovery |", "| --- | --- |", row)
    with pytest.raises(AssertionError, match=r"docs/backup-and-recovery\.md:\d+: this table-cell"):
        check_candidates(root, listed, _raising(produced), prose=prose)


def test_a_data_cell_that_looks_like_a_delimiter_does_not_hide_its_row(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: a row of a ``--`` cell and the diagnostic is not a delimiter row.

    Only a row whose every non-empty cell is delimiter-shaped is dropped, and then whole. This row
    keeps both cells, so the diagnostic in it is a candidate.
    """
    root, listed, prose = _backup_page(produced, tmp_path)
    row = f"| -- | {_DIAGNOSTIC} |"
    assert _cells(row) == ["--", _DIAGNOSTIC]
    _append_table(root, "| Note | CLI diagnostic |", "| --- | --- |", row)
    with pytest.raises(AssertionError, match=r"docs/backup-and-recovery\.md:\d+: this table-cell"):
        check_candidates(root, listed, _raising(produced), prose=prose)


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        pytest.param(["- a", "b"], ["a b"], id="item-lazy-continuation"),
        pytest.param(["- a", "  b"], ["a b"], id="item-continued-by-indentation"),
        pytest.param(["- a", "> b"], ["a", "b"], id="item-ended-by-a-quote"),
        pytest.param(["- > a", "> b"], ["a", "b"], id="item-quote-ended-by-a-quote"),
        pytest.param(["- > > a", "  > b", "> c"], ["a b", "c"], id="item-quote-lazy-then-margin"),
        pytest.param(["> > a", "> b"], ["a b"], id="quote-lazy-continuation"),
        pytest.param(["> a", "> > b"], ["a", "b"], id="deeper-quote-after-a-quote"),
        pytest.param(["- a", "- b"], ["a", "b"], id="item-ended-by-an-item"),
        pytest.param(["- a", "# b"], ["a", "# b"], id="item-ended-by-a-heading"),
        pytest.param(["- a", "```", "x", "```", "b"], ["a", "x", "b"], id="item-ended-by-a-fence"),
        pytest.param(["- a", "<div>b"], ["a", "<div>b"], id="item-ended-by-an-html-block"),
        pytest.param(["- a", "", "b"], ["a", "b"], id="item-ended-by-a-blank-line"),
        pytest.param(["a", "2. b"], ["a 2. b"], id="only-a-one-interrupts-a-paragraph"),
        pytest.param(["a", "1. b"], ["a", "b"], id="a-one-interrupts-a-paragraph"),
        pytest.param(["a", "    b"], ["a b"], id="indented-line-continues-a-paragraph"),
        pytest.param(["    a", "b"], ["a", "b"], id="indented-code-ends-at-the-margin"),
        pytest.param(["    a", "", "    b"], ["a b"], id="indented-code-spans-a-blank-line"),
        pytest.param(["a", "===", "b"], ["a", "b"], id="setext-underline-ends-a-paragraph"),
        pytest.param(["```", "- a", "> b", "```"], ["- a > b"], id="markers-in-a-fence-are-text"),
        pytest.param(["a", "<div>"], ["a", "<div>"], id="a-block-tag-interrupts-a-paragraph"),
        pytest.param(["a", "<span>"], ["a <span>"], id="a-lone-tag-does-not-interrupt-a-paragraph"),
    ],
)
def test_the_page_reader_ends_a_paragraph_where_commonmark_does(
    lines: list[str], expected: list[str]
) -> None:
    """Control: the paragraphs the reader yields for short pages, as CommonMark renders them."""
    assert [para.text for para in _read_page("page.md", lines)] == expected


def test_a_listed_fence_is_not_reported_as_an_unlisted_anchor(
    produced: dict[str, str | None],
) -> None:
    """The anchors in the listed fences and the registered prose sentence are the known sites."""
    listed = [resolve_site(REPO_ROOT, site) for site in SITES]
    hits = find_anchor_hits(REPO_ROOT, ANCHORS)
    assert len(hits) == len(SITES) + len(PROSE_SITES)
    check_candidates(REPO_ROOT, listed, _raising(produced), prose=PROSE_SITES)


def test_advice_that_names_both_flags_is_not_a_copy_of_the_message(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: "Use --re-embed and --skip-embeddings in separate restore commands" is no hit.

    The anchor of the flag conflict is both flags and the words "are mutually exclusive" in one
    sentence, so ordinary advice that only names the two flags passes the search.
    """
    root = copy_pages(tmp_path / "pages", ("docs/faq.md",))
    _append(root, "Use --re-embed and --skip-embeddings in separate restore commands.")
    check_candidates(root, [], _raising(produced))


def test_a_quotation_right_after_a_sentence_is_scored_on_its_own(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: no blank line before the quote; its similarity to the message is 0.96, and it fails.

    CommonMark renders the ``>`` line as a blockquote of its own, so the quotation is scored
    without the sentence above it. Scored together they would be too far from the message.
    """
    root = copy_pages(tmp_path / "pages", ("docs/faq.md",))
    message = _produced(produced, "flag-conflict")
    quote = message.replace(" and ", " or ")
    assert 0.95 <= difflib.SequenceMatcher(None, quote, message).ratio() <= 0.97
    _append(
        root, f"Restore stops at once, before it reads a single line of the snapshot.\n> {quote}"
    )
    with pytest.raises(AssertionError, match=r"docs/faq\.md:\d+: this paragraph is a copy"):
        check_candidates(root, [], _raising(produced))


def test_a_quotation_that_only_similarity_can_find_needs_the_blockquote_to_stand_alone(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: a typo in "exclusive" hides the anchor, so only the quote's own score finds it.

    It follows a sentence with no blank line. Joined to that sentence it would score below the
    ratio; as a block of its own it is a copy of the message and is not listed.
    """
    root = copy_pages(tmp_path / "pages", ("docs/faq.md",))
    quote = _produced(produced, "flag-conflict").replace("exclusive", "exclusiv")
    _append(
        root, f"Restore stops at once, before it reads a single line of the snapshot.\n> {quote}"
    )
    with pytest.raises(AssertionError, match=r"docs/faq\.md:\d+: this paragraph is a copy"):
        check_candidates(root, [], _raising(produced))


def test_a_quotation_inside_a_sentence_is_found_by_its_anchor(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: the message with "or" for "and", inside a longer sentence, is found by the anchor.

    The sentence is far from the message as a whole, so similarity cannot find it. It has both
    flags and the words "are mutually exclusive".
    """
    root = copy_pages(tmp_path / "pages", ("docs/faq.md",))
    _append(
        root,
        "When you pass both, the restore stops and prints Error: --re-embed or "
        "--skip-embeddings are mutually exclusive. before it touches the target database.",
    )
    with pytest.raises(
        AssertionError, match=r"docs/faq\.md:\d+: the flag-conflict message is quoted"
    ):
        check_candidates(root, [], _raising(produced))


def test_the_registered_prose_sentence_is_a_site_the_search_needs() -> None:
    """Without its row, the sentence of ``docs/backup-and-recovery.md`` is a hit and fails."""
    listed = [resolve_site(REPO_ROOT, site) for site in SITES]
    with pytest.raises(
        AssertionError, match=r"docs/backup-and-recovery\.md:203: the flag-conflict message"
    ):
        check_candidates(REPO_ROOT, listed, {}, prose=())


def test_a_prose_sentence_is_listed_by_a_row_and_its_digest_guards_it(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: a sentence that names the message is flagged, listed by a row, and then guarded.

    The row holds the digest of the sentence, not of the paragraph, so the text around it can
    change. Editing the sentence fails until the digest is renewed.
    """
    root = copy_pages(tmp_path / "pages", ("docs/faq.md",))
    sentence = "The options --re-embed and --skip-embeddings are mutually exclusive, so pass one."
    _append(root, f"{sentence} Nothing else is needed.")
    raising = _raising(produced)
    with pytest.raises(AssertionError, match=r"docs/faq\.md:\d+: the flag-conflict message"):
        check_candidates(root, [], raising)
    site = ProseSite(
        "flag-conflict", "docs/faq.md", "are mutually exclusive", block_digest(sentence)
    )
    check_candidates(root, [], raising, prose=[site])
    page = root / "docs" / "faq.md"
    page.write_text(
        page.read_text(encoding="utf-8").replace("so pass one", "so pass only one"),
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match=r"docs/faq\.md:\d+: the sentence changed"):
        check_candidates(root, [], raising, prose=[site])
    page.write_text(
        page.read_text(encoding="utf-8").replace(" Nothing else is needed.", " Nothing more."),
        encoding="utf-8",
    )
    assert page.read_text(encoding="utf-8").rstrip().endswith("Nothing more.")


def test_a_quotation_with_a_lazy_continuation_line_is_one_candidate(
    produced: dict[str, str | None], tmp_path: Path
) -> None:
    """Control: ``> Error: --re-embed and`` then ``--skip-embeddings ...`` is one blockquote.

    CommonMark keeps the paragraph going on the line that has no ``>``, so the page renders the
    whole message in one blockquote. The scanner finds it as one candidate, and it fails as
    unlisted.
    """
    root = copy_pages(tmp_path / "pages", ("docs/faq.md",))
    page = root / "docs" / "faq.md"
    message = _produced(produced, "flag-conflict")
    first, _, rest = message.partition(" and ")
    page.write_text(
        page.read_text(encoding="utf-8") + f"\n> {first} and\n{rest}\n\nAfter the quote.\n",
        encoding="utf-8",
    )
    ours = [
        candidate
        for candidate in find_candidates(root)
        if candidate.rel == "docs/faq.md"
        and candidate.kind == "paragraph"
        and first in candidate.text
    ]
    assert [candidate.text for candidate in ours] == [normalize(message)]
    assert ours[0].end == ours[0].line + 1
    with pytest.raises(AssertionError, match=r"docs/faq\.md:\d+: this paragraph is a copy"):
        check_candidates(root, [], _raising(produced))


def test_a_truncated_quote_with_a_stale_census_digest_fails_validation(tmp_path: Path) -> None:
    """Control: the flag-conflict row, re-keyed but not renewed, fails the digest check.

    The row carries the census digest of the unedited block. After the last word is removed the
    block has another digest, so validation names the block; once the edit is deliberately
    renewed, the same row validates.
    """
    site = next(site for site in SITES if site.message == "flag-conflict")
    root = copy_pages(tmp_path / "pages", (site.rel,))
    rows = rekey_census(root, site.rel)
    assert any(row[4] == site.digest for row in rows), "the row lost the census digest"
    published = normalize(resolve_site(REPO_ROOT, site).body)
    edit_page(root, site.rel, published, _removed_last_word(published))
    with pytest.raises(AssertionError, match=r"docs/cli\.md:\d+: the block's text changed"):
        validate_census(root, rows)
    assert validate_census(root, renew_census(root, rows))
