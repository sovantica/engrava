"""Layer 1 of the documentation-example tests — execute documentation code.

Compiling a snippet (Layer 2) proves it is *syntactically* valid Python, but it
cannot catch an example that calls an API which does not exist or behaves
differently from what the prose claims (e.g. reading ``result.is_valid`` when
the real attribute is ``result.valid``). This module closes that gap for the
highest-value examples by actually *running* them against the installed
``engrava`` and asserting a clean exit. It offers four execution shapes, and a fifth
lives beside it: ``test_docs_examples_promoted.py`` runs each block of
``PROMOTED_BLOCKS`` in its own subprocess, in a fresh working directory, under an
outer deadline, with its own prelude, files, environment and invocations, and pins
the row to the block's content digest (see ``_promoted_blocks.py``).

**Self-contained blocks.** Some documentation code blocks are complete, runnable
scripts (they import what they use and drive themselves via ``asyncio.run``).
Each such block is executed exactly as a reader would — written to a temp file
and run in a subprocess — and must exit 0. This is the strongest guarantee: the
published snippet *runs*.

**Self-contained blocks with no async entrypoint.** A block can be equally
self-contained — no undefined collaborator, no disk, no network — while never
awaiting anything at all (a plain construction, a stdlib capability probe, a
logging-config statement). ``EXECUTABLE_BLOCKS`` cannot register one of these:
its own resolver requires the literal ``asyncio.run(main())`` marker, which a
synchronous block never has. ``SYNC_EXECUTABLE_BLOCKS`` below is the same
allowlist-and-run mechanism without that marker requirement, but its guarantee
is narrower, not equal: the async path's marker at least forces the reader to
see the script drive itself, while a synchronous module can exit 0 by merely
defining a function it never calls, with that function's body never running.
``_uncalled_top_level_functions`` rejects that specific shape (a bare
top-level ``def``/``async def`` never invoked in the same module), so what
this path actually proves is: the module executes top to bottom without
raising, and none of its substance hides behind an uncalled top-level
function. It does not trace calls through indirection, and it says nothing
about a method inside a class body that the block never invokes — a class or
``Protocol`` definition sitting uninstantiated is an intended shape for
``DEFINITION_ONLY``, not a gap this check closes.

**Concatenated pages.** Some pages build *one* example across several
*consecutive* code blocks (imports, then a helper, then more helpers, then a
``main()`` that ties them together). No single block runs on its own, but the
contiguous run of blocks concatenated in document order is a complete script.
For an opted-in page this module joins that contiguous run into one script and
runs it in a subprocess, asserting a clean exit — so the whole worked example is
executed against the package, including the return-shape-sensitive search
round-trip in the middle of it.

**Fixture-executed fragments.** A fragment that only *assumes* a store/connection
already exists — the ``ASSUMES_STORE_OR_CONNECTION`` member of
``CompileOnlyReason`` — needs no subprocess and no ``asyncio.run(main())``
wrapper: it runs in-process against a fresh, plain fixture store built exactly
as ``docs/quickstart.md``'s "Create a Store" section builds one. Each such
block executes as written, and each helper it defines is then invoked with
literal arguments **registered per entry** in ``FIXTURE_EXECUTED_BLOCKS`` below
— never guessed from a parameter's name at run time.

Fragment blocks that are neither self-contained, part of an opted-in
concatenated run, registered in ``FIXTURE_EXECUTED_BLOCKS``, nor promoted to a row of
``PROMOTED_BLOCKS`` (they need a specially-configured store, a live external service,
an optional dependency, or an undefined domain value) are out of scope here; they are
covered by the compile + phantom-API guards in ``test_docs_examples_compile.py`` and by
the behaviour tests in ``test_docs_examples_behavior.py``.

Opting a page in
-----------------
All four execution shapes are **allowlist-driven**: a block runs only when it
has an explicit entry in ``EXECUTABLE_BLOCKS``, ``SYNC_EXECUTABLE_BLOCKS``,
``CONCATENATED_PAGES``, or ``FIXTURE_EXECUTED_BLOCKS`` below (and a promoted block
only when it has a row in ``PROMOTED_BLOCKS``). The opt-in
lives entirely in this test module — there is no special fence syntax or
marker in the Markdown — so the public docs (and the engrava.ai mirror) need
no magic annotations to be executed: published Markdown stays clean of any
test-only markers.

* To execute a **single** self-contained block, add a
  ``(markdown_path, anchor_substring)`` entry to ``EXECUTABLE_BLOCKS``. The
  anchor is a short string unique to that block; the block must also drive
  itself via ``asyncio.run(main())``.
* To execute a **single** self-contained block that has no async entrypoint,
  add a ``(markdown_path, anchor_substring)`` entry to
  ``SYNC_EXECUTABLE_BLOCKS`` instead. The anchor must still be unique to that
  block, but the block itself needs no ``asyncio.run(main())`` marker.
* To execute a **contiguous run** of blocks as one page, add a
  ``(markdown_path, first_anchor, last_anchor)`` entry to
  ``CONCATENATED_PAGES``. ``first_anchor`` must appear in exactly one block and
  ``last_anchor`` in exactly one (later or same) block; every block from the
  first match through the last match — inclusive — is concatenated in document
  order. Anchor a contiguous run, **not** a whole page: a page may follow a
  complete example with later illustrative fragments that do not compose, so the
  range is bounded explicitly by its end anchor.
* To execute a **store/connection fragment**, add a
  ``(markdown_path, anchor_substring, invoke)`` entry to
  ``FIXTURE_EXECUTED_BLOCKS``. ``invoke`` is ``None`` when the block needs no
  further call (it already does everything it claims once a store exists), or a
  registered async callback that invokes the block's own helper(s) with literal
  arguments when the block only *defines* one. An ``invoke=None`` entry is
  subject to the same ``_uncalled_top_level_functions`` guard as
  ``SYNC_EXECUTABLE_BLOCKS``: a top-level function it defines but never calls
  fails the test rather than passing on dead code.

When you move or edit one of these blocks, update its anchor — and remember:
editing the block means re-verifying the example.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import os
import re
import subprocess
import sys
from typing import TYPE_CHECKING, Literal, cast, overload

import aiosqlite
import pytest

from engrava import (
    EdgeRecord,
    EdgeType,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from tests.docs._docs_blocks import following_output_block
from tests.docs._docs_pages import copy_pages, docs_root, edit_page
from tests.docs._md_blocks import (
    REPO_ROOT,
    CodeBlock,
    extract_all_fenced_blocks,
    extract_fenced_blocks,
    extract_python_blocks,
    lines_outside_fences,
    markdown_lines,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from pathlib import Path

    # A registered post-execution call for one FIXTURE_EXECUTED_BLOCKS entry: given
    # the block's exec namespace and the fixture's own store, invoke exactly the
    # helper(s) the block defines with literal arguments -- never a parameter-name
    # guess. ``None`` means the block needs no such call (it already runs to
    # completion as a bare fragment).
    _FixtureInvoke = Callable[[dict[str, object], SqliteEngravaCore], Awaitable[None]]

# Bound for every documentation subprocess so a hung example cannot wedge CI.
_RUN_TIMEOUT_S = 120

# Timeout for a fixture-executed fragment (in-process, not a subprocess), applied
# with asyncio.wait_for, which can cancel only at an await -- see
# _run_fixture_block. Shorter than _RUN_TIMEOUT_S because these are fast
# in-memory operations, not a fresh interpreter start.
_FIXTURE_RUN_TIMEOUT_S = 15


def _isolated_child_env() -> dict[str, str]:
    """Return a deterministic, offline, single-threaded environment for a snippet.

    Documentation snippets are run in a fresh subprocess. Forcing the offline
    flags makes the run network-independent regardless of the caller's ambient
    environment, and pinning the native thread pools keeps a snippet that
    happens to import a heavy dependency from contending for native resources
    with the rest of the suite.

    Returns:
        A copy of ``os.environ`` with the deterministic overrides applied.

    """
    env = dict(os.environ)
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    return env


# Self-contained, executable blocks, identified by (markdown path, an anchor
# substring that must appear in the block body). The anchor makes the binding
# robust to small line-number drift and documents *which* block is meant.
EXECUTABLE_BLOCKS: tuple[tuple[str, str], ...] = (
    ("README.md", "async def main() -> None:"),
    ("docs/quickstart.md", 'print("Store ready!")'),
    ("docs/guides/migrating-from-other-memory.md", "Imported {total} thoughts."),
    # docs/bitemporal.md: four self-contained valid-time examples.
    ("docs/bitemporal.md", "# valid_until omitted -> open upper bound -> still valid"),
    ("docs/bitemporal.md", "assert len(march.rows) == 1  # inside the valid window"),
    ("docs/bitemporal.md", "await store.invalidate_thought("),
    ("docs/bitemporal.md", "await store.supersede_thought("),
    # docs/evidence-and-conflicts.md — the end-to-end single-value-slot conflict
    # workflow: create evidence + claims, detect the conflict with a caller-owned
    # rule, record a CONTESTED_BY edge, and open a clarification task.
    ("docs/evidence-and-conflicts.md", "incompatible_single_value_claims"),
)

# Self-contained blocks with no async entrypoint at all -- a plain script that
# imports what it uses and runs top-level, with no store/conn collaborator, no
# disk, and no network. Each one runs cleanly; the harness's own asyncio-only
# requirement is the only thing that keeps it out of EXECUTABLE_BLOCKS. Identified
# by (markdown path, an anchor substring that must
# appear in the block body); unlike EXECUTABLE_BLOCKS, the anchor alone is
# sufficient -- no ``asyncio.run(main())`` marker is required or expected.
SYNC_EXECUTABLE_BLOCKS: tuple[tuple[str, str], ...] = (
    # docs/dreaming.md -- custom DreamingSignalProtocol wiring (sync construction).
    ("docs/dreaming.md", "class MySignal:"),
    # docs/extension-hooks.md -- StructuralSplitProducer FIXED_WINDOW constructor.
    ("docs/extension-hooks.md", 'window_unit="word",'),
    # docs/concepts.md -- ThoughtRecord field tour (construction only).
    ("docs/concepts.md", "inner/outer-speech boundary"),
    # docs/known-limitations.md -- standalone stdlib sqlite3 FTS5 capability probe.
    ("docs/known-limitations.md", "FTS5 is available"),
    # docs/observability.md -- illustrative logging configuration.
    ("docs/observability.md", 'getLogger("engrava").setLevel'),
    # docs/api-reference.md -- a hand-built MindQL mutation plan (construction only).
    ("docs/api-reference.md", 'assignments=(MindQLAssignment(path=("metadata", "team")'),
)

# docs/tutorial.md builds one notes-memory example across five consecutive
# blocks: imports + embed() -> NOTES + ingest() -> link() -> search()
# (the search_hybrid round-trip) -> main() + asyncio.run. The whole run
# composes into a complete script; there is no trailing non-composing block.
_TUTORIAL_PAGE: tuple[str, str, str] = (
    "docs/tutorial.md",
    "def embed(text: str) -> list[float]:",
    "asyncio.run(main())",
)

# Pages that build one example across a contiguous run of code blocks, identified
# by (markdown path, first-block anchor, last-block anchor). The two anchors bound
# an inclusive, contiguous range of blocks that is concatenated in document order
# and run as a single script. Anchor the runnable run, not the whole page.
CONCATENATED_PAGES: tuple[tuple[str, str, str], ...] = (_TUTORIAL_PAGE,)

# docs/tutorial.md publishes the output of its own example as a ``text`` block —
# the ranked notes, their scores, the signal list, and the stored count — and
# then reasons about that output in prose. Executing the page proves only that
# it exits 0; the transcript is where the page makes a claim a reader will check.
# Anchor it here and compare it against a real run, so the two cannot diverge.
_TUTORIAL_TRANSCRIPT_ANCHOR = "Query: 'anything about coffee?'"

# The tutorial's ``NOTES`` list, so the test can work out which notes the example
# ranked and which it did not without being told either set.
_TUTORIAL_NOTES_ANCHOR = "NOTES = ["

# The page's exclusion claim. The paragraph carrying this phrase must name every
# note the example drops and no note it ranks — both directions derived from the
# run, never written down here.
_TUTORIAL_EXCLUSION_PHRASE = "never reaches `top_k=3`"


def _resolve_block_body(rel_path: str, anchor: str) -> str:
    path = REPO_ROOT / rel_path
    blocks = extract_python_blocks(path)
    matches = [b for b in blocks if anchor in b.body and "asyncio.run(main())" in b.body]
    if len(matches) != 1:
        pytest.fail(
            f"Expected exactly one self-contained block in {rel_path} containing "
            f"anchor {anchor!r} and 'asyncio.run(main())', found {len(matches)}. "
            f"Update EXECUTABLE_BLOCKS in {__file__}.",
        )
    return matches[0].body


def _uncalled_top_level_functions(body: str) -> list[str]:
    """Return every top-level function ``body`` defines but never calls, sorted.

    A synchronous block can exit 0 while its substance sits inert inside a
    function that is defined but never invoked, e.g.::

        def example():
            StructuralSplitProducer(window_unit="word", nonexistent_argument=True)
        # example() is never called

    ``_run_script`` would report a clean exit for that even though the
    constructor call inside ``example`` never runs. This is a narrow, cheap
    guard, not a coverage tool: it only looks at *top-level* (module-scope)
    ``def``/``async def`` statements and whether their name appears as the
    callee of a ``Call`` node anywhere in the same module. It does not trace
    calls through indirection (a name passed as a callback and invoked later,
    a method reached only via ``getattr``), and it says nothing about a method
    defined inside a class body that the block never invokes -- a class or
    ``Protocol`` definition is expected to sit uninstantiated in exactly that
    way, so this check does not apply to methods, only to bare functions.
    """
    tree = ast.parse(body)
    top_level_names = {
        node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if not top_level_names:
        return []
    called_names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    return sorted(top_level_names - called_names)


def _resolve_sync_block_body(rel_path: str, anchor: str) -> str:
    """Resolve a ``SYNC_EXECUTABLE_BLOCKS`` entry, with no async-marker requirement.

    Mirrors ``_resolve_block_body`` except it does not filter on
    ``"asyncio.run(main())"`` -- the whole point of this registry is a block
    that never awaits anything, so requiring that marker would defeat it. In
    its place, this rejects a block whose only top-level function is never
    called (see ``_uncalled_top_level_functions``): without that guard, exit-0
    would be satisfied by defining dead code, not by running it.
    """
    path = REPO_ROOT / rel_path
    blocks = extract_python_blocks(path)
    matches = [b for b in blocks if anchor in b.body]
    if len(matches) != 1:
        pytest.fail(
            f"Expected exactly one block in {rel_path} containing anchor "
            f"{anchor!r}, found {len(matches)}. Update SYNC_EXECUTABLE_BLOCKS "
            f"in {__file__}.",
        )
    body = matches[0].body
    uncalled = _uncalled_top_level_functions(body)
    if uncalled:
        pytest.fail(
            f"{rel_path}: the block anchored on {anchor!r} defines top-level "
            f"function(s) {uncalled} that are never called. Exiting 0 would prove "
            f"only that the module compiles and its top-level statements ran, not "
            f"that this function's body ever executes. Either call it within the "
            f"block, or this block does not belong in SYNC_EXECUTABLE_BLOCKS.",
        )
    return body


def _unique_block_index(blocks: list[CodeBlock], rel_path: str, anchor: str, role: str) -> int:
    matches = [i for i, b in enumerate(blocks) if anchor in b.body]
    if len(matches) != 1:
        pytest.fail(
            f"Expected exactly one block in {rel_path} containing the {role} anchor "
            f"{anchor!r}, found {len(matches)}. Update CONCATENATED_PAGES in {__file__}.",
        )
    return matches[0]


def _fresh_directory(parent: Path) -> Path:
    """Create and return a new, empty directory under ``parent`` to use as a working directory."""
    directory = parent / "cwd"
    directory.mkdir()
    return directory


def _resolve_page_script(rel_path: str, first_anchor: str, last_anchor: str) -> str:
    """Concatenate the inclusive, contiguous block range bounded by the anchors."""
    path = REPO_ROOT / rel_path
    blocks = extract_python_blocks(path)
    start = _unique_block_index(blocks, rel_path, first_anchor, "first")
    end = _unique_block_index(blocks, rel_path, last_anchor, "last")
    if end < start:
        pytest.fail(
            f"In {rel_path} the last anchor {last_anchor!r} (block {end}) precedes the "
            f"first anchor {first_anchor!r} (block {start}). Update CONCATENATED_PAGES "
            f"in {__file__}.",
        )
    return "\n\n".join(b.body for b in blocks[start : end + 1])


@overload
def _run_script(
    body: str, tmp_path: Path, *, cwd: Path | None = None, raw: Literal[False] = False
) -> subprocess.CompletedProcess[str]: ...
@overload
def _run_script(
    body: str, tmp_path: Path, *, cwd: Path | None = None, raw: Literal[True]
) -> subprocess.CompletedProcess[bytes]: ...
def _run_script(
    body: str, tmp_path: Path, *, cwd: Path | None = None, raw: bool = False
) -> subprocess.CompletedProcess[str] | subprocess.CompletedProcess[bytes]:
    """Run a snippet as a script; with ``raw``, its output is bytes, exactly as it was written.

    Text mode reads ``\r`` and ``\r\n`` as ``\n``, so a check of exact line endings needs
    ``raw``.
    """
    script = tmp_path / "doc_snippet.py"
    script.write_text(body, encoding="utf-8")
    return subprocess.run(  # noqa: S603 — trusted, repo-authored doc snippet
        [sys.executable, str(script)],
        check=False,
        capture_output=True,
        text=not raw,
        cwd=cwd,
        timeout=_RUN_TIMEOUT_S,
        # The snippets read nothing from stdin; closing it removes a stdin-
        # inheritance wedge when the parent runs under pytest's output capture.
        stdin=subprocess.DEVNULL,
        env=_isolated_child_env(),
    )


@pytest.mark.parametrize(
    ("rel_path", "anchor"),
    EXECUTABLE_BLOCKS,
    ids=[rel for rel, _ in EXECUTABLE_BLOCKS],
)
def test_self_contained_doc_block_runs(rel_path: str, anchor: str, tmp_path: Path) -> None:
    """A complete, runnable documentation snippet exits 0 against installed engrava."""
    body = _resolve_block_body(rel_path, anchor)
    # The README's example writes a relative ``agent.db``: run it where nothing else is, so the
    # file does not land in the checkout and does not accumulate across runs.
    cwd = _fresh_directory(tmp_path) if rel_path == "README.md" else None
    result = _run_script(body, tmp_path, cwd=cwd)
    assert result.returncode == 0, (
        f"Documentation snippet from {rel_path} exited {result.returncode}.\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )


@pytest.mark.parametrize(
    ("rel_path", "anchor"),
    SYNC_EXECUTABLE_BLOCKS,
    ids=[rel for rel, _ in SYNC_EXECUTABLE_BLOCKS],
)
def test_sync_self_contained_doc_block_runs(rel_path: str, anchor: str, tmp_path: Path) -> None:
    """A self-contained snippet with no async entrypoint runs top to bottom without raising.

    Closes the gap ``HARNESS_SHAPE_MISMATCH`` names: ``EXECUTABLE_BLOCKS`` only
    matches a block containing the literal ``asyncio.run(main())`` marker, so a
    synchronous self-contained script -- no store/conn, no disk, no network --
    could never be executed even though nothing about the example itself
    prevents running it. ``_resolve_sync_block_body`` also rejects a block whose
    only top-level function is never called, so a clean exit here is not
    satisfied by merely defining dead code (see ``_uncalled_top_level_functions``).
    That guard is narrower than proof every line ran: it does not see a method
    inside a class body that the block never invokes.
    """
    body = _resolve_sync_block_body(rel_path, anchor)
    result = _run_script(body, tmp_path)
    assert result.returncode == 0, (
        f"Documentation snippet from {rel_path} exited {result.returncode}.\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )


@pytest.mark.parametrize(
    ("rel_path", "first_anchor", "last_anchor"),
    CONCATENATED_PAGES,
    ids=[rel for rel, _, _ in CONCATENATED_PAGES],
)
def test_concatenated_doc_page_runs(
    rel_path: str,
    first_anchor: str,
    last_anchor: str,
    tmp_path: Path,
) -> None:
    """A page's contiguous run of blocks, concatenated, exits 0 against installed engrava.

    This executes a worked example that is split across several consecutive doc
    blocks and is therefore not runnable as any single block — catching API
    drift in the mid-example fragments (e.g. the search round-trip) that
    compile-only checks cannot see.
    """
    script = _resolve_page_script(rel_path, first_anchor, last_anchor)
    result = _run_script(script, tmp_path)
    assert result.returncode == 0, (
        f"Concatenated documentation page {rel_path} exited {result.returncode}.\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )


def _documented_transcript(rel_path: str, anchor: str) -> str:
    """Return the ``text`` block a page publishes as its example's output."""
    path = REPO_ROOT / rel_path
    matches = [b for b in extract_fenced_blocks(path, "text") if anchor in b.body]
    if len(matches) != 1:
        pytest.fail(
            f"Expected exactly one ```text block in {rel_path} containing "
            f"{anchor!r}, found {len(matches)}. The page must publish the output "
            f"its prose reasons about, so this test can compare the two.",
        )
    return matches[0].body


def _tutorial_notes(rel_path: str) -> list[str]:
    """Return the string literals of the page's own ``NOTES`` list."""
    path = REPO_ROOT / rel_path
    matches = [b for b in extract_python_blocks(path) if _TUTORIAL_NOTES_ANCHOR in b.body]
    if len(matches) != 1:
        pytest.fail(
            f"Expected exactly one block in {rel_path} containing "
            f"{_TUTORIAL_NOTES_ANCHOR!r}, found {len(matches)}.",
        )
    module = ast.parse(matches[0].body)
    for node in ast.walk(module):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "NOTES" for t in node.targets)
            and isinstance(node.value, ast.List)
        ):
            return [ast.literal_eval(element) for element in node.value.elts]
    pytest.fail(f"{rel_path} has no literal NOTES list to read.")


def _page_prose_paragraphs(rel_path: str) -> list[str]:
    """Return a page's prose paragraphs, fenced blocks removed.

    A note's text appears inside the example that defines it and inside the
    transcript that ranks it, so "the page says something about this note" is
    only evidence of a *claim* once the fenced blocks are stripped out. Each
    paragraph has its whitespace collapsed, so a quoted sentence still matches
    when Markdown wraps it across lines. Splitting on blank lines keeps the unit
    small enough that "this paragraph claims X about this note" means something:
    a page-wide search would let a claim about one note be satisfied by a
    sentence about another.
    """
    lines = lines_outside_fences(
        markdown_lines((REPO_ROOT / rel_path).read_text(encoding="utf-8")), rel_path
    )
    paragraphs: list[str] = []
    current: list[str] = []
    for raw in lines:
        if raw.strip(" \t"):
            current.append(raw)
        elif current:
            paragraphs.append(" ".join(" ".join(current).split()))
            current = []
    if current:
        paragraphs.append(" ".join(" ".join(current).split()))
    return paragraphs


@pytest.mark.parametrize(
    ("page", "expected"),
    [
        pytest.param(
            "Before.\n\n```text\nA hidden claim.\n```\n\nAfter.\n",
            ["Before.", "After."],
            id="fence-hides-its-text",
        ),
        pytest.param(
            "Before.\n\n    ```\n\nA claim.\n\n    ```\n\nAfter.\n",
            ["Before.", "```", "A claim.", "```", "After."],
            id="four-spaces-is-not-a-fence",
        ),
        pytest.param(
            "Before.\n\n```text\n```\u00a0\nA hidden claim.\n```\n\nAfter.\n",
            ["Before.", "After."],
            id="no-break-space-does-not-close",
        ),
        pytest.param(
            "First line\nsecond line\n\nNext.\n",
            ["First line second line", "Next."],
            id="paragraphs-split-on-blank-lines",
        ),
    ],
)
def test_page_prose_paragraphs_drops_exactly_the_fenced_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    page: str,
    expected: list[str],
) -> None:
    """The paragraphs are the page's text outside real fences, one per blank-line run.

    The fence rule is the one every documentation gate shares: four spaces open
    no fence, and a no-break space after the backticks does not close one.
    """
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    (tmp_path / "page.md").write_text(page, encoding="utf-8")

    assert _page_prose_paragraphs("page.md") == expected


def test_tutorial_page_produces_the_output_it_publishes(tmp_path: Path) -> None:
    """docs/tutorial.md's published transcript equals what running the page prints.

    The tutorial states which notes rank for its coffee query and reasons about
    the order in prose. Running the page proves only that it exits 0, so a page
    promising a ranking its own toy embedding cannot produce stays green in that
    tier.

    The expectation is therefore not written in this file: it is read out of the
    ``text`` block the page publishes as its own output. A page that documents a
    result it does not produce fails here, and a page whose prose reasons about
    numbers the run does not produce fails with it, because the block carries the
    scores and the signal list too.
    """
    rel_path, first_anchor, last_anchor = _TUTORIAL_PAGE
    documented = _documented_transcript(rel_path, _TUTORIAL_TRANSCRIPT_ANCHOR)

    script = _resolve_page_script(rel_path, first_anchor, last_anchor)
    result = _run_script(script, tmp_path)
    # Precondition, not a self-report: without a clean exit there is no output to
    # compare and the assertion below would report a misleading difference.
    assert result.returncode == 0, (
        f"Documentation page {rel_path} exited {result.returncode}.\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )

    assert result.stdout.strip() == documented.strip(), (
        f"{rel_path} publishes an output block its own example does not produce. "
        f"Re-read the page's prose against the real output before changing "
        f"either.\n--- documented ---\n{documented}\n--- actual ---\n{result.stdout}"
    )


def test_tutorial_page_claims_exclusion_for_exactly_the_notes_it_drops() -> None:
    """docs/tutorial.md's exclusion claim matches the notes its example drops.

    The page's own example defines four notes and ranks three. Which three is a
    property of the run, so this test derives both sets rather than being told
    either, then reads the page's exclusion claim — the prose paragraph carrying
    ``never reaches `top_k=3``` — and requires it to name every dropped note and
    no ranked one.

    Both directions matter and each catches a different fault. Dropping the
    claim, or stating that the coffee notes rank for the coffee query while one
    of them does not, fails the first. Moving the claim onto a note that in
    fact ranks fails the second. Between them, the page cannot go quiet about a
    note it drops, and cannot attribute the exclusion to the wrong note.

    The unit is the paragraph, not the page: a page-wide search would let a
    sentence about one note satisfy the claim owed to another. A dropped note is
    then confined to that paragraph, so a second paragraph elsewhere cannot make
    a competing claim about it.

    What this still does not do is parse English. It pins which notes the page's
    ranking claims are about; it cannot detect an arbitrary contradictory
    sentence that names no note at all. The sibling test above is what pins the
    numbers.
    """
    rel_path, _, _ = _TUTORIAL_PAGE
    notes = _tutorial_notes(rel_path)
    documented = _documented_transcript(rel_path, _TUTORIAL_TRANSCRIPT_ANCHOR)

    excluded = [note for note in notes if note not in documented]
    ranked = [note for note in notes if note in documented]
    # Preconditions: the example must both drop something and rank something, or
    # one of the two directions below would pass vacuously.
    assert excluded, (
        f"{rel_path} ranks every note it defines, so this test proves nothing. "
        f"Either the example changed or the transcript is stale."
    )
    assert ranked, f"{rel_path} ranks none of its notes; the transcript is stale."

    claims = [p for p in _page_prose_paragraphs(rel_path) if _TUTORIAL_EXCLUSION_PHRASE in p]
    assert len(claims) == 1, (
        f"Expected exactly one prose paragraph in {rel_path} containing "
        f"{_TUTORIAL_EXCLUSION_PHRASE!r}, found {len(claims)}. The page must state "
        f"once, in prose, which note its example leaves out."
    )
    claim = claims[0]

    for note in excluded:
        assert note in claim, (
            f"{rel_path} does not rank {note!r} — it is absent from the output the "
            f"page publishes — but the page's exclusion sentence does not name it. "
            f"A reader is left believing every note ranks.\n{claim}"
        )
    others = [p for p in _page_prose_paragraphs(rel_path) if _TUTORIAL_EXCLUSION_PHRASE not in p]
    for note in excluded:
        for paragraph in others:
            assert note not in paragraph, (
                f"{rel_path} discusses {note!r} outside its exclusion sentence. The "
                f"example does not rank that note, so a second paragraph about it "
                f"can only compete with the claim that it is left out.\n{paragraph}"
            )
    for note in ranked:
        assert note not in claim, (
            f"{rel_path} says {note!r} is left out of top_k=3, but the output the "
            f"page publishes ranks it.\n{claim}"
        )


# ---------------------------------------------------------------------------
# Fixture-executed fragments — a fragment that only assumes an existing
# store/connection, run in-process against a fresh fixture store.
# ---------------------------------------------------------------------------


async def _fresh_fixture_store(conn: aiosqlite.Connection) -> SqliteEngravaCore:
    """Build the plain store every ``ASSUMES_STORE_OR_CONNECTION`` block is promised.

    Mirrors ``docs/quickstart.md``'s "Create a Store" section exactly: a bare
    ``SqliteEngravaCore(conn)`` over an aiosqlite connection with
    ``row_factory = aiosqlite.Row``, schema applied via ``ensure_schema()`` --
    no extra constructor keyword, no wrapper class, no on-disk file. A block
    needing more than this belongs to a different ``CompileOnlyReason`` member
    (``REQUIRES_SPECIALLY_CONFIGURED_STORE``, ``REQUIRES_ON_DISK_ARTIFACT``, ...),
    not this one.
    """
    conn.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(conn)
    await store.ensure_schema()
    return store


async def _invoke_verify_journal_with_lock_retry(
    ns: dict[str, object], store: SqliteEngravaCore
) -> None:
    """docs/error-handling.md — call with only the store; ``attempts`` keeps its default."""
    fn = cast(
        "Callable[[SqliteEngravaCore], Awaitable[object]]", ns["verify_journal_with_lock_retry"]
    )
    await fn(store)


async def _invoke_recall_with_degradation_flags(
    ns: dict[str, object], store: SqliteEngravaCore
) -> None:
    """docs/error-handling.md — call with a literal query string."""
    fn = cast(
        "Callable[[SqliteEngravaCore, str], Awaitable[object]]",
        ns["recall_with_degradation_flags"],
    )
    await fn(store, "what does the user prefer?")


async def _invoke_damaged_records(ns: dict[str, object], store: SqliteEngravaCore) -> None:
    """docs/error-handling.md: damage records by hand, list them with the helper, repair them."""
    fn = cast(
        "Callable[[SqliteEngravaCore], Awaitable[list[tuple[str, str, tuple[str, ...]]]]]",
        ns["damaged_records"],
    )
    for thought_id in ("healthy", "broken", "unreadable"):
        await store.create_thought(
            ThoughtRecord(
                thought_id=thought_id,
                thought_type=ThoughtType.OBSERVATION,
                essence=f"A note called {thought_id}.",
                content=f"A note called {thought_id}.",
                priority=Priority.P2,
                lifecycle_status=LifecycleStatus.ACTIVE,
                source="docs",
            )
        )
    await store.create_edge(
        EdgeRecord(
            edge_id="e-broken",
            from_thought_id="healthy",
            to_thought_id="broken",
            edge_type=EdgeType.ASSOCIATED,
            weight=0.5,
            created_cycle=0,
        )
    )
    assert await fn(store) == []
    await store._db.execute("UPDATE thought SET metadata_json = '[]' WHERE thought_id = 'broken'")
    # Valid JSON holding a byte that is not valid UTF-8, which the provenance indexes accept.
    await store._db.execute(
        "UPDATE thought SET provenance = CAST(X'7b226163746f725f6964223a22ff227d' AS TEXT) "
        "WHERE thought_id = 'unreadable'"
    )
    await store._db.execute("UPDATE edge SET metadata_json = '[1]' WHERE edge_id = 'e-broken'")
    await store._db.commit()
    assert sorted(await fn(store)) == [
        ("edge", "e-broken", ("metadata_json",)),
        ("thought", "broken", ("metadata_json",)),
        ("thought", "unreadable", ("provenance",)),
    ]
    await store.update_thought("broken", metadata={})
    await store.update_thought("unreadable", provenance=None)
    await store.update_edge("e-broken", metadata={})
    assert await fn(store) == []


async def _invoke_journal_ok(ns: dict[str, object], store: SqliteEngravaCore) -> None:
    """docs/observability.md — call with only the store."""
    fn = cast("Callable[[SqliteEngravaCore], Awaitable[object]]", ns["journal_ok"])
    await fn(store)


async def _invoke_healthcheck(ns: dict[str, object], store: SqliteEngravaCore) -> None:
    """docs/observability.md — call with only the store."""
    fn = cast("Callable[[SqliteEngravaCore], Awaitable[object]]", ns["healthcheck"])
    await fn(store)


async def _invoke_mark_reviewed(ns: dict[str, object], store: SqliteEngravaCore) -> None:
    """docs/concurrency.md: store one thought, call the helper on it, check the write landed."""
    fn = cast(
        "Callable[[SqliteEngravaCore, str], Awaitable[ThoughtRecord | None]]",
        ns["mark_reviewed"],
    )
    stored = await store.remember("A note that a person reviews later.")
    reviewed = await fn(store, stored.thought_id)
    assert reviewed is not None
    assert reviewed.essence == stored.essence + " (reviewed)"
    assert await fn(store, "no-such-thought") is None


async def _invoke_store_percept(ns: dict[str, object], store: SqliteEngravaCore) -> None:
    """docs/guides/agent-memory.md — call with literal text/cycle/user/session/turn."""
    fn = cast(
        "Callable[[SqliteEngravaCore, str, int, str, str, int], Awaitable[object]]",
        ns["store_percept"],
    )
    await fn(store, "The user prefers dark mode.", 1, "user-1", "session-1", 0)


async def _invoke_store_turn(ns: dict[str, object], store: SqliteEngravaCore) -> None:
    """docs/recipes/index.md — call with literal turn text and conversation metadata."""
    fn = cast(
        "Callable[..., Awaitable[object]]",
        ns["store_turn"],
    )
    await fn(
        store,
        "What's the weather like?",
        "It's sunny today.",
        cycle=1,
        session_id="session-1",
        turn_index=0,
        user_id="user-1",
    )


async def _invoke_context_for(ns: dict[str, object], store: SqliteEngravaCore) -> None:
    """docs/recipes/index.md — call with a literal query and cycle."""
    fn = cast(
        "Callable[[SqliteEngravaCore, str, int], Awaitable[object]]",
        ns["context_for"],
    )
    await fn(store, "weather", 1)


async def _invoke_search_in_session(ns: dict[str, object], store: SqliteEngravaCore) -> None:
    """docs/recipes/index.md — call with a literal query, session id, and cycle."""
    fn = cast(
        "Callable[[SqliteEngravaCore, str, str, int], Awaitable[object]]",
        ns["search_in_session"],
    )
    await fn(store, "weather", "session-1", 1)


async def _invoke_assemble_unit(ns: dict[str, object], store: SqliteEngravaCore) -> None:
    """docs/search.md — seed one chunk the block's own filters can find, then call it.

    ``assemble_unit`` never creates the unit it reads (the page's prose calls it a
    caller-side recipe over data written earlier), so this seeds a single thought
    with the ``session_id``/``turn_index``/``chunk_index`` metadata the block's own
    ``FieldPredicate`` filters key on, mirroring the shape
    ``docs/recipes/index.md``'s ``store_turn`` helper writes -- a plain
    ``ThoughtRecord`` with conversation-scoping metadata, nothing the block would
    not otherwise assume already exists.
    """
    seed = ThoughtRecord(
        thought_id="seed-chunk-0",
        thought_type=ThoughtType.OBSERVATION,
        essence="What's the weather like?",
        content="What's the weather like?",
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="user-1",
        metadata={"session_id": "session-1", "turn_index": 0, "chunk_index": 0},
    )
    await store.create_thought(seed)
    fn = cast("Callable[[str, str], Awaitable[object]]", ns["assemble_unit"])
    await fn("weather", "seed-chunk-0")


# Fragments that only assume an existing store/connection -- the
# ``ASSUMES_STORE_OR_CONNECTION`` member of ``CompileOnlyReason`` -- identified by
# (markdown path, anchor substring, invoke). ``invoke`` is ``None`` when the block
# already does everything it claims once a store exists; otherwise it is a
# registered callback (above) that calls the block's own helper with literal
# arguments. This is the source of truth these promoted blocks live in;
# ``test_docs_examples_coverage.py`` folds their locations into the executed side.
FIXTURE_EXECUTED_BLOCKS: tuple[tuple[str, str, _FixtureInvoke | None], ...] = (
    (
        "docs/api-reference.md",
        'FieldPredicate("$.subtype", FieldOp.EQ, "supports")',
        None,
    ),
    (
        "docs/api-reference.md",
        "endpoint_filters=MetadataFilter",
        None,
    ),
    ("docs/api-reference.md", "on_the_day = ValidTime.at(", None),
    ("docs/bitemporal.md", "march = ValidTime.at(", None),
    (
        "docs/error-handling.md",
        "async def verify_journal_with_lock_retry",
        _invoke_verify_journal_with_lock_retry,
    ),
    (
        "docs/error-handling.md",
        "async def recall_with_degradation_flags",
        _invoke_recall_with_degradation_flags,
    ),
    (
        "docs/error-handling.md",
        "async def damaged_records",
        _invoke_damaged_records,
    ),
    ("docs/cli.md", "print(result.valid)", None),
    ("docs/concepts.md", "cycle_provider=StaticCycleProvider(0)", None),
    ("docs/concepts.md", "resume_from = await store.max_cycle()", None),
    ("docs/concurrency.md", "async def mark_reviewed", _invoke_mark_reviewed),
    ("docs/dreaming.md", "graph_edge_decay=0.3", None),
    ("docs/extensions.md", "discover_manifests()", None),
    (
        "docs/guides/agent-memory.md",
        "async def store_percept",
        _invoke_store_percept,
    ),
    (
        "docs/guides/agent-memory.md",
        "cycle = await store.max_cycle()   # the highest cycle stored",
        None,
    ),
    ("docs/guides/migrating-from-other-memory.md", "memory.add(", None),
    ("docs/guides/migrating-from-other-memory.md", "hits = memory.search(", None),
    (
        "docs/guides/migrating-from-other-memory.md",
        "over-fetch, then filter and trim",
        None,
    ),
    ("docs/guides/migrating-from-other-memory.md", "json_extract(metadata_json", None),
    (
        "docs/guides/migrating-from-other-memory.md",
        'allowed={"public"}, owner="u1"',
        None,
    ),
    ("docs/mindql.md", "Active thoughts: {count_result.count}", None),
    (
        "docs/mindql.md",
        "from engrava import parse\n\nresult = await store.execute_mindql",
        None,
    ),
    ("docs/observability.md", "async def journal_ok", _invoke_journal_ok),
    ("docs/observability.md", "async def healthcheck", _invoke_healthcheck),
    ("docs/quickstart.md", 'recall("what does the user prefer?")', None),
    ("docs/quickstart.md", "Python's async ecosystem and rich ML libraries", None),
    ("docs/quickstart.md", "search_fts returns (thought_id, score) tuples", None),
    ("docs/quickstart.md", "Found {len(result.rows)} thoughts", None),
    ("docs/recipes/index.md", "async def store_turn", _invoke_store_turn),
    ("docs/recipes/index.md", "async def context_for", _invoke_context_for),
    ("docs/recipes/index.md", "async def search_in_session", _invoke_search_in_session),
    ("docs/recipes/index.md", "resume from the stored high-water mark", None),
    ("docs/search.md", "print(store.fts_match_failure_count)", None),
    ("docs/search.md", 'thought_type="REFLECTION"', None),
    ("docs/search.md", "What was true on 15 March 2026", None),
    ("docs/search.md", 'Only thoughts whose visibility column is "public"', None),
    ("docs/search.md", "the caller owns", None),
    ("docs/search.md", "OR-matched", None),
    ("docs/search.md", "python async", None),
    ("docs/search.md", "async def assemble_unit", _invoke_assemble_unit),
    ("docs/troubleshooting.md", "['fts5', 'priority', 'recency']", None),
    ("docs/troubleshooting.md", "require an exact phrase", None),
    ("docs/troubleshooting.md", "lower it if nothing clears the bar", None),
)


def _resolve_fixture_block_body(rel_path: str, anchor: str, invoke: _FixtureInvoke | None) -> str:
    """Resolve a ``FIXTURE_EXECUTED_BLOCKS`` entry, guarding the ``invoke=None`` shape.

    When ``invoke`` is ``None`` the block is expected to do its work as written,
    with no external call into a helper it defines -- exactly the shape
    ``_resolve_sync_block_body`` guards for ``SYNC_EXECUTABLE_BLOCKS``, and for
    the same reason: a block could define a top-level function and never call
    it, in which case exiting 0 would prove only that the module compiles, not
    that the function's body ever ran. When ``invoke`` is a registered
    callback, an uncalled top-level function is the intended shape -- the
    callback is what invokes the block's own helper -- so the guard does not
    apply.
    """
    path = REPO_ROOT / rel_path
    matches = [b for b in extract_python_blocks(path) if anchor in b.body]
    if len(matches) != 1:
        pytest.fail(
            f"Expected exactly one block in {rel_path} containing anchor {anchor!r}, "
            f"found {len(matches)}. Update FIXTURE_EXECUTED_BLOCKS in {__file__}.",
        )
    body = matches[0].body
    if invoke is None:
        uncalled = _uncalled_top_level_functions(body)
        if uncalled:
            pytest.fail(
                f"{rel_path}: the block anchored on {anchor!r} defines top-level "
                f"function(s) {uncalled} that are never called and has no registered "
                f"invoke callback. Exiting 0 would prove only that the block's other "
                f"top-level statements ran, not that this function's body ever "
                f"executes. Either call it within the block, or register an invoke "
                f"callback in FIXTURE_EXECUTED_BLOCKS that calls it.",
            )
    return body


async def _run_fixture_block(body: str, invoke: _FixtureInvoke | None) -> None:
    """Execute one ``ASSUMES_STORE_OR_CONNECTION`` fragment against a fresh fixture.

    Per-block isolation: a brand-new in-memory connection and store are built for
    every call, so one block's rows are never what the next block's query finds.
    Only a block that contains a top-level ``await``, and the registered
    ``invoke`` call, run under ``asyncio.wait_for``. A block without one runs
    inside ``eval()`` with no timeout, and ``wait_for`` can cancel only at an
    ``await``, so code that never yields is not bounded.
    """
    conn = await aiosqlite.connect(":memory:")
    try:
        store = await _fresh_fixture_store(conn)
        ns: dict[str, object] = {
            "store": store,
            "conn": conn,
            "db": conn,
            "__name__": "__doc_fixture__",
        }
        code = compile(body, "<doc-fixture-block>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        result = eval(code, ns)  # noqa: S307 - trusted, repo-authored doc snippet
        if inspect.iscoroutine(result):
            await asyncio.wait_for(result, _FIXTURE_RUN_TIMEOUT_S)
        if invoke is not None:
            await asyncio.wait_for(invoke(ns, store), _FIXTURE_RUN_TIMEOUT_S)
    finally:
        await conn.close()


@pytest.mark.parametrize(
    ("rel_path", "anchor", "invoke"),
    FIXTURE_EXECUTED_BLOCKS,
    ids=[f"{rel}#{i}" for i, (rel, _anchor, _invoke) in enumerate(FIXTURE_EXECUTED_BLOCKS)],
)
async def test_fixture_executed_doc_block_runs(
    rel_path: str,
    anchor: str,
    invoke: _FixtureInvoke | None,
) -> None:
    """A fragment that only assumes a store/connection runs against a fresh fixture.

    Promotes the ``ASSUMES_STORE_OR_CONNECTION`` compile-only blocks listed above out of
    the compile-only tier: each executes against exactly the
    plain store ``docs/quickstart.md``'s "Create a Store" section builds, and each
    helper it defines is invoked with literal arguments registered in
    ``FIXTURE_EXECUTED_BLOCKS`` above -- never guessed from a parameter's name.
    """
    body = _resolve_fixture_block_body(rel_path, anchor, invoke)
    await _run_fixture_block(body, invoke)


# ---------------------------------------------------------------------------
# The README's Python example prints the line the page shows
# ---------------------------------------------------------------------------

_README = "README.md"
_README_EXAMPLE_ANCHOR = "async def main() -> None:"
_README_INSTALL_ANCHOR = "pip install engrava"

#: Each setup fence of the README, by an anchor, and the heading it must sit under. The nearest
#: heading above a fence names the section a reader is in when they reach it.
_README_SETUP_FENCES: tuple[tuple[str, tuple[int, str]], ...] = (
    ("claude mcp add", (2, "Use it from your coding agent")),
    (_README_INSTALL_ANCHOR, (2, "Use it from Python")),
)


def _readme_fence(fences: list[tuple[str, CodeBlock]], language: str, anchor: str) -> CodeBlock:
    """Return the one fence of that language whose body holds ``anchor``."""
    matches = [block for info, block in fences if info == language and anchor in block.body]
    assert len(matches) == 1, (
        f"README example: {len(matches)} {language!r} fences hold {anchor!r}, expected one"
    )
    return matches[0]


#: Raw HTML anywhere in a line: ``<`` then a letter, ``/``, ``!`` or ``?`` (a tag, a comment,
#: CDATA, a declaration or a processing instruction, finished or not), or the end of a comment,
#: of CDATA or of a processing instruction.
_RAW_HTML_RE = re.compile(r"<[A-Za-z/!?]|--!?>|\]\]>|\?>")
#: A block quote mark or a list marker, at the start of what is left of a line.
_CONTAINER_MARK_RE = re.compile(r">|(?:[-*+]|\d{1,9}[.)])(?=[ \t]|$)")
#: The marks that may open an ATX heading: one to six ``#``, then a space, a tab or the end.
_ATX_MARKS_RE = re.compile(r"#{1,6}(?:[ \t]|$)")
#: A run of only ``=`` or only ``-``: a setext underline when it follows a line of text.
_UNDERLINE_RE = re.compile(r"(?:=+|-+)[ \t]*$")
#: An ATX heading the check reads: at the first column, the marks, then its text.
_ATX_HEADING_RE = re.compile(r"(?P<marks>#{1,6})(?:[ \t]+(?P<text>.*))?$")
_CLOSING_HASHES_RE = re.compile(r"(?:^|[ \t]+)#+[ \t]*$")
#: A run of the only characters Markdown trims and collapses in a heading's text.
_SPACES_AND_TABS_RE = re.compile(r"[ \t]+")
#: The end of a line that may be a hard line break: two spaces or a backslash (Markdown's two
#: forms), or a tab, then any spaces and tabs.
_HARD_BREAK_RE = re.compile(r"(?:  |\t|\\)[ \t]*$")


def _remainders(line: str) -> Iterator[str]:
    """Yield what is left of a line as each leading indentation, ``>`` and list marker goes."""
    rest = line.lstrip(" \t")
    yield rest
    while (mark := _CONTAINER_MARK_RE.match(rest)) is not None:
        rest = rest[mark.end() :].lstrip(" \t")
        yield rest


def _looks_like_heading(line: str, *, after_text: bool) -> bool:
    """Whether a line may render as a heading, or as a heading's underline, in some container.

    Any indentation and any mix of ``>`` marks and list markers before the heading marks
    count, so a line in a block quote, a list item or even an indented code block looks like
    a heading here. An underline looks like one only after a line of text.
    """
    return any(
        _ATX_MARKS_RE.match(rest) is not None
        or (after_text and _UNDERLINE_RE.match(rest) is not None)
        for rest in _remainders(line)
    )


def _is_plain_text(line: str) -> bool:
    """Whether a line can only be paragraph text at the top level of the page.

    It starts at the first column with neither a ``>`` mark, a list marker nor heading marks,
    holds no table pipe, and is not an underline.
    """
    return (
        bool(line)
        and line[0] not in " \t"
        and "|" not in line
        and _CONTAINER_MARK_RE.match(line) is None
        and not _looks_like_heading(line, after_text=True)
    )


def _is_blank(line: str) -> bool:
    """Whether Markdown counts a line as blank: spaces and tabs only (a no-break space is text)."""
    return not line.strip(" \t")


def _read_heading(lines: list[str], index: int) -> tuple[int, str] | None:
    """Return the level and text of the heading at ``index``, if the check reads it.

    It reads a heading that starts at the first column, after a blank line, outside any block
    quote or list: an ATX line, or a paragraph of plain text lines with an underline of ``=``
    (level 1) or ``-`` (level 2) at the first column. The paragraph's lines are joined, and
    none but the last may end in what may be a hard line break (see ``_HARD_BREAK_RE``).
    Runs of spaces and tabs in the text become one space and none is kept at either end; any
    other character, other whitespace and control characters included, is kept as it is.
    """
    line = lines[index]
    atx = _ATX_HEADING_RE.fullmatch(line)
    if atx is not None:
        start = index
        level = len(atx.group("marks"))
        text = _CLOSING_HASHES_RE.sub("", atx.group("text") or "")
    elif _UNDERLINE_RE.fullmatch(line):
        start = index
        while start > 0 and not _is_blank(lines[start - 1]):
            start -= 1
        paragraph = lines[start:index]
        if not paragraph or not all(_is_plain_text(entry) for entry in paragraph):
            return None
        if any(_HARD_BREAK_RE.search(entry) for entry in paragraph[:-1]):
            return None
        level = 1 if line.startswith("=") else 2
        text = " ".join(paragraph)
    else:
        return None
    if start > 0 and not _is_blank(lines[start - 1]):
        return None
    return level, _SPACES_AND_TABS_RE.sub(" ", text).strip(" ")


def _heading_above(root: Path, fence: CodeBlock) -> tuple[int, str]:
    """Return the level and text of the heading a fence sits under, read conservatively.

    The page's source lines are read as they are, fences included; the fences only decide
    which lines may be a heading (none inside a fence is). The line nearest the fence that
    looks like a heading must be a heading this check can read exactly, and that heading is
    returned. The check does not interpret HTML, so a page with raw HTML anywhere above the
    fence fails it. The rule:

    * a line looks like a heading when, behind any indentation and any mix of ``>`` marks and
      list markers, it starts with one to six ``#`` and a space, a tab or the end; or when,
      behind the same, it is a run of only ``=`` or only ``-`` and the line above it has text
      (a line is blank only when it holds nothing but spaces and tabs; a fence line is text);
    * the check reads only a heading at the first column, after a blank line and outside any
      block quote or list: an ATX line, or plain paragraph lines over an underline at the
      first column (their text joined, so no line but the last may end in two spaces, a tab
      or a backslash: a hard line break). The text has its inner spacing collapsed to one space.
      A heading directly below a closing fence is not after a blank line;
    * no line from the first line of the page down to the fence, fenced lines included, may
      hold raw HTML: ``<`` followed by a letter, ``/``, ``!`` or ``?``, or the end of a
      comment, CDATA or a processing instruction (``-->``, ``--!>``, ``]]>``, ``?>``), inline
      code spans included, since HTML anywhere above (an unfinished tag, a declaration, a
      processing instruction) can hide the heading or add another.

    Anything else fails the check, even where Markdown would show the right section (an
    indented code block that only looks like a heading, an autolink, a comment): such a false
    failure is visible and the page can be fixed, while a misread could let the fence pass in
    the wrong section.

    Raises:
        AssertionError: When nothing above the fence looks like a heading, the nearest line
            that does is not a heading the check can read, or a line above the fence holds raw
            HTML.

    """
    page = markdown_lines((root / _README).read_text(encoding="utf-8"))
    lines = page[: fence.start_line - 1]
    # A line the mask changed is a fence line or a fence's body: it cannot be a heading.
    masked = lines_outside_fences(page, _README)[: fence.start_line - 1]
    nearest = None
    for index, line in enumerate(lines):
        if masked[index] != line:
            continue
        after_text = index > 0 and not _is_blank(lines[index - 1])
        if not _is_blank(line) and _looks_like_heading(line, after_text=after_text):
            nearest = index
    assert nearest is not None, f"README example: no heading above the fence at {fence.location}"
    heading = _read_heading(lines, nearest)
    assert heading is not None, (
        f"README example: the fence at {fence.location} sits under line {nearest + 1}, "
        f"{lines[nearest]!r}, which may render as a heading this check does not read"
    )
    for number, line in enumerate(lines, start=1):
        assert _RAW_HTML_RE.search(line) is None, (
            f"README example: the fence at {fence.location} sits under line {nearest + 1}, "
            f"with raw HTML at line {number}, {line!r}, which this check does not read"
        )
    return heading


def run_readme_example(root: Path, scratch: Path) -> subprocess.CompletedProcess[bytes]:
    """Check the README's setup fences, run its Python example, and compare what it prints.

    The example runs as a self-contained script, as a reader would run it, with a fresh empty
    directory as its working directory (its ``agent.db`` is relative). It must exit 0 and its
    stdout, as bytes, must equal the bare fence that directly follows it, exactly: the page's
    text in UTF-8 and one trailing ``\n``, nothing stripped and no line ending translated. Its
    stderr (the missing-provider ``UserWarning``) is what a terminal also shows, and is not
    compared.

    The script runs with an interpreter that already has engrava, so the page's own order is
    checked too: the install fence comes before the example, and each setup fence sits under
    its own heading.

    Args:
        root: A tree with the page (the real one, or a control's copy).
        scratch: A new directory to write the script and the working directory under.

    Returns:
        The finished run.

    Raises:
        AssertionError: Naming the README example, for any of the checks above.

    """
    with docs_root(root):
        fences = extract_all_fenced_blocks(root / _README)
    example = _readme_fence(fences, "python", _README_EXAMPLE_ANCHOR)
    install = _readme_fence(fences, "bash", _README_INSTALL_ANCHOR)
    for anchor, heading in _README_SETUP_FENCES:
        fence = _readme_fence(fences, "bash", anchor)
        found = _heading_above(root, fence)
        assert found == heading, (
            f"README example: the fence {anchor!r} sits under {found!r}, expected {heading!r}"
        )
    assert install.start_line < example.start_line, (
        f"README example: the install fence (line {install.start_line}) comes after the "
        f"example (line {example.start_line})"
    )
    documented = following_output_block(example).body
    scratch.mkdir(parents=True, exist_ok=True)
    result = _run_script(example.body, scratch, cwd=_fresh_directory(scratch), raw=True)
    assert result.returncode == 0, (
        f"README example: exited {result.returncode}.\n"
        f"--- stdout ---\n{result.stdout!r}\n--- stderr ---\n{result.stderr!r}"
    )
    expected = (documented + "\n").encode("utf-8")
    assert result.stdout == expected, (
        f"README example: prints {result.stdout!r}, the page shows {expected!r}"
    )
    return result


def test_the_readme_python_example_prints_the_line_the_page_shows(tmp_path: Path) -> None:
    """The README's example exits 0 in an empty directory and prints the page's output block."""
    run_readme_example(REPO_ROOT, tmp_path)


def test_the_readme_example_leaves_nothing_in_the_checkout(tmp_path: Path) -> None:
    """Control: the example's relative ``agent.db`` lands in its own directory, not the checkout."""
    before = (REPO_ROOT / "agent.db").exists()
    run_readme_example(REPO_ROOT, tmp_path)
    assert (tmp_path / "cwd" / "agent.db").is_file()
    assert (REPO_ROOT / "agent.db").exists() == before


def test_an_output_block_that_says_something_else_fails_at_the_comparison(tmp_path: Path) -> None:
    """Control: a copy of the page whose output block differs fails at the output comparison."""
    root = copy_pages(tmp_path / "pages", (_README,))
    edit_page(
        root,
        _README,
        "```\nUser prefers concise answers\n```",
        "```\nUser prefers long answers\n```",
    )
    with pytest.raises(AssertionError, match=r"README example: prints b'User prefers concise"):
        run_readme_example(root, tmp_path / "run")


def test_a_carriage_return_for_the_newline_fails_at_the_comparison(tmp_path: Path) -> None:
    """Control: an example that ends its line with ``\\r`` does not print the page's line.

    A terminal shows ``\\r`` as a return to the start of the line, not as a new line, and text
    mode would read it as ``\\n``: the bytes are compared.
    """
    root = copy_pages(tmp_path / "pages", (_README,))
    edit_page(root, _README, "print(thought.essence)", 'print(thought.essence, end="\\r")')
    with pytest.raises(
        AssertionError, match=r"README example: prints b'User prefers concise answers\\r'"
    ):
        run_readme_example(root, tmp_path / "run")


def test_an_install_fence_below_the_example_fails_the_order_check(tmp_path: Path) -> None:
    """Control: the install fence moved below the example and its output fails before it runs."""
    root = copy_pages(tmp_path / "pages", (_README,))
    install = "```bash\npip install engrava\n```\n\n"
    output = "```\nUser prefers concise answers\n```\n\n"
    edit_page(root, _README, install, "")
    edit_page(root, _README, output, output + install)
    scratch = tmp_path / "run"
    scratch.mkdir()
    with pytest.raises(AssertionError, match=r"the install fence .* comes after the example"):
        run_readme_example(root, scratch)
    assert not (scratch / "cwd").exists(), "the example ran although the order check failed"


@pytest.mark.parametrize(
    "heading",
    [
        pytest.param("### Another client\n", id="atx"),
        pytest.param("###  Another client\n", id="atx-two-spaces"),
        pytest.param(" ## Another client\n", id="atx-one-space-indent"),
        pytest.param("Another client\n--------------\n", id="setext-dashes"),
        pytest.param("Another client\n==============\n", id="setext-equals"),
    ],
)
def test_a_heading_between_the_section_and_its_fence_fails_the_heading_check(
    tmp_path: Path, heading: str
) -> None:
    """Control: any Markdown heading above the setup fence is the nearest, and is not its own."""
    root = copy_pages(tmp_path / "pages", (_README,))
    edit_page(root, _README, "```bash\nclaude mcp add", f"{heading}\n```bash\nclaude mcp add")
    scratch = tmp_path / "run"
    scratch.mkdir()
    with pytest.raises(AssertionError, match=r"README example: the fence .* sits under"):
        run_readme_example(root, scratch)
    assert not (scratch / "cwd").exists()


@pytest.mark.parametrize(
    "between",
    [
        pytest.param("\n## Output from a different example\n\n", id="heading"),
        pytest.param("\u00a0\n", id="no-break-space-paragraph"),
    ],
)
def test_a_fence_not_directly_below_the_example_is_not_its_output(
    tmp_path: Path, between: str
) -> None:
    """Control: anything but blank lines between the example and the next fence fails.

    A heading is another section, and a line holding a no-break space is a paragraph (Markdown
    counts only spaces and tabs as blank).
    """
    root = copy_pages(tmp_path / "pages", (_README,))
    edit_page(
        root,
        _README,
        "asyncio.run(main())\n```\n\n```\nUser prefers",
        f"asyncio.run(main())\n```\n{between}```\nUser prefers",
    )
    scratch = tmp_path / "run"
    scratch.mkdir()
    with pytest.raises(AssertionError, match=r"the next fence is not directly below the block"):
        run_readme_example(root, scratch)
    assert not (scratch / "cwd").exists()


_PYTHON_HEADING = "## Use it from Python\n"
_PIP_FENCE = "```bash\npip install engrava"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param(
            _PYTHON_HEADING,
            "## Other\n    Use it from Python\n---\n",
            id="indented-text-is-code-not-a-setext-heading",
        ),
        pytest.param(
            _PYTHON_HEADING,
            "## Other\n\n<pre>\n## Use it from Python\n</pre>\n",
            id="expected-heading-inside-pre",
        ),
        pytest.param(
            _PYTHON_HEADING,
            "## Other\n\n<script>\n## Use it from Python\n</script>\n",
            id="expected-heading-inside-script",
        ),
        pytest.param(_PIP_FENCE, "> ### Other\n\n" + _PIP_FENCE, id="block-quoted-heading-between"),
        pytest.param(_PIP_FENCE, "- ### Other\n\n" + _PIP_FENCE, id="list-item-heading-between"),
        pytest.param(
            _PIP_FENCE,
            "Notes for another tool\nUse it from Python\n------------------\n\n" + _PIP_FENCE,
            id="multi-line-setext-heading-between",
        ),
        pytest.param(
            _PIP_FENCE,
            "Troubleshooting\n\u00a0\n---\n\n" + _PIP_FENCE,
            id="setext-heading-over-a-no-break-space-line",
        ),
        pytest.param(
            _PYTHON_HEADING, "## Use it from\u001fPython\n", id="unit-separator-in-the-heading"
        ),
    ],
)
def test_a_page_that_renders_another_heading_nearest_the_fence_fails(
    tmp_path: Path, old: str, new: str
) -> None:
    """Control: what a renderer shows nearest the fence is not the section the check expects.

    Indented text over ``---`` is code and a rule, an expected heading inside a ``<pre>`` or
    ``<script>`` block is not shown, a heading inside a block quote or a list item is, and a
    setext heading's text is its whole paragraph, not only the line above the underline (a
    line holding a no-break space is text, not a blank line). Only spaces and tabs collapse in
    a heading's text: a control character such as U+001F is shown, so the title differs.
    """
    root = copy_pages(tmp_path / "pages", (_README,))
    edit_page(root, _README, old, new)
    scratch = tmp_path / "run"
    scratch.mkdir()
    with pytest.raises(AssertionError, match=r"README example: the fence .* sits under"):
        run_readme_example(root, scratch)


def test_a_list_item_setext_heading_under_each_section_fails_both_fences(tmp_path: Path) -> None:
    """Control: ``- Troubleshooting`` over ``  -----`` beneath each expected heading fails.

    Markdown shows a level-two heading ``Troubleshooting`` inside a list item, nearer each setup
    fence than its section's heading; each fence fails on its own, before the example runs.
    """
    root = copy_pages(tmp_path / "pages", (_README,))
    for _anchor, (_level, title) in _README_SETUP_FENCES:
        edit_page(root, _README, f"## {title}\n\n", f"## {title}\n\n- Troubleshooting\n  -----\n\n")
    with docs_root(root):
        fences = extract_all_fenced_blocks(root / _README)
    for anchor, _heading in _README_SETUP_FENCES:
        fence = _readme_fence(fences, "bash", anchor)
        with pytest.raises(AssertionError, match=r"sits under line \d+, '  -----', which may"):
            _heading_above(root, fence)
    scratch = tmp_path / "run"
    scratch.mkdir()
    with pytest.raises(AssertionError, match=r"README example: the fence .* sits under"):
        run_readme_example(root, scratch)
    assert not (scratch / "cwd").exists()


#: The end of the VS Code fence and the start of the paragraph below it.
_VS_CODE_FENCE_END = '"}}\n```\n'
_BELOW_VS_CODE_FENCE = "\nThe `engrava` command line"


@pytest.mark.parametrize(
    "edits",
    [
        pytest.param(
            [
                (f"\n{_PYTHON_HEADING}\n{_PIP_FENCE}", f"\n{_PIP_FENCE}"),
                (
                    _VS_CODE_FENCE_END + _BELOW_VS_CODE_FENCE,
                    _VS_CODE_FENCE_END + _PYTHON_HEADING + _BELOW_VS_CODE_FENCE,
                ),
            ],
            id="heading-directly-below-a-closing-fence",
        ),
        pytest.param(
            [(_PYTHON_HEADING, f"```text\n<path>\n```\n\n{_PYTHON_HEADING}")],
            id="raw-html-in-a-fence-above-the-heading",
        ),
    ],
)
def test_the_heading_rules_read_fence_lines_as_text(
    tmp_path: Path, edits: list[tuple[str, str]]
) -> None:
    """Control: a fence's lines count for the blank-line rule and the raw-HTML scan.

    In the first page the Python heading sits directly below the VS Code fence's closing
    backticks, with no blank line between; in the second a fence above it holds ``<path>``.
    """
    root = copy_pages(tmp_path / "pages", (_README,))
    for old, new in edits:
        edit_page(root, _README, old, new)
    with pytest.raises(AssertionError, match=r"README example: the fence .* sits under line"):
        run_readme_example(root, tmp_path / "run")


@pytest.mark.parametrize(
    "line",
    [
        pytest.param("    ### Other\n", id="heading-marks-in-indented-code"),
        pytest.param("Other\n    ---\n", id="underline-indented-four-columns"),
    ],
)
def test_a_line_that_only_looks_like_a_heading_fails_too(tmp_path: Path, line: str) -> None:
    """Control: the check is conservative, so a heading-like line it cannot read fails it.

    Markdown shows neither as a heading: the first is an indented code block, and the second
    is paragraph text, since an underline indented four columns continues the paragraph. The
    check does not follow indentation, and fails instead of guessing.
    """
    root = copy_pages(tmp_path / "pages", (_README,))
    edit_page(root, _README, _PIP_FENCE, f"{line}\n{_PIP_FENCE}")
    with pytest.raises(AssertionError, match=r"README example: the fence .* sits under line"):
        run_readme_example(root, tmp_path / "run")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param(
            _PIP_FENCE,
            "Write `<!--` to open a comment.\n\n## Troubleshooting\n\nand `-->` to close it.\n\n"
            + _PIP_FENCE,
            id="comment-delimiters-in-code-spans-around-a-heading",
        ),
        pytest.param(
            _PYTHON_HEADING,
            "## Troubleshooting\n\n<!-- Example -->## Use it from Python\n",
            id="comment-before-the-expected-heading-on-its-line",
        ),
        pytest.param(
            _PIP_FENCE, "<h2>Troubleshooting</h2>\n\n" + _PIP_FENCE, id="html-heading-between"
        ),
        pytest.param(
            _PYTHON_HEADING,
            "## Troubleshooting\n\n<![CDATA[\n\n## Use it from Python\n\n]]>\n",
            id="expected-heading-inside-cdata",
        ),
        pytest.param(
            _PYTHON_HEADING,
            "## Troubleshooting\n\n<?example\n\n## Use it from Python\n\n?>\n",
            id="expected-heading-inside-a-processing-instruction",
        ),
        pytest.param(
            _PYTHON_HEADING,
            "## Troubleshooting\n\n<!DOCTYPE\n\n## Use it from Python\n\nhtml>\n",
            id="expected-heading-inside-a-declaration",
        ),
        pytest.param(
            _PYTHON_HEADING,
            "## Troubleshooting\n\n<div\n\n" + _PYTHON_HEADING,
            id="unfinished-start-tag-above-the-expected-heading",
        ),
        pytest.param(
            _PYTHON_HEADING,
            "## Troubleshooting\n\n--!>\n\n" + _PYTHON_HEADING,
            id="comment-end-with-a-bang-above-the-expected-heading",
        ),
        pytest.param(
            _PIP_FENCE,
            "```text\n<path>\n```\n\n" + _PIP_FENCE,
            id="html-in-a-fence-between-the-heading-and-the-fence",
        ),
    ],
)
def test_raw_html_above_the_fence_fails(tmp_path: Path, old: str, new: str) -> None:
    """Control: the check does not read HTML, so any above the fence fails.

    Most pages render a heading other than the expected one nearest the fence: one a regex
    over comments would erase, an HTML heading, the expected heading's line hidden in a
    comment, CDATA, a processing instruction or a declaration under another heading, or the
    expected heading taken into a start tag left unfinished above it. The last page renders
    the right section; it fails because fenced lines between the heading and the fence are
    read too.
    """
    root = copy_pages(tmp_path / "pages", (_README,))
    edit_page(root, _README, old, new)
    scratch = tmp_path / "run"
    scratch.mkdir()
    with pytest.raises(AssertionError, match=r"README example: the fence .* with raw HTML at line"):
        run_readme_example(root, scratch)
    assert not (scratch / "cwd").exists()


def test_a_heading_inside_an_html_comment_is_not_the_nearest_heading(tmp_path: Path) -> None:
    """Control: a commented-out copy of the right heading does not stand in for a wrong one.

    The visible heading above the fence is changed, and the right one is left in a multi-line
    HTML comment between it and the fence. A renderer shows only the visible one.
    """
    root = copy_pages(tmp_path / "pages", (_README,))
    edit_page(
        root,
        _README,
        "## Use it from Python\n",
        "## Something else\n\n<!--\n## Use it from Python\n-->\n",
    )
    scratch = tmp_path / "run"
    scratch.mkdir()
    with pytest.raises(AssertionError, match=r"README example: the fence .* sits under"):
        run_readme_example(root, scratch)


@pytest.mark.parametrize(
    "spelling",
    [
        pytest.param("## Use it from Python ##\n", id="closing-hashes"),
        pytest.param("Use it from Python\n------------------\n", id="setext-level-two"),
        pytest.param("##   Use  it from   Python\n", id="inner-spacing"),
        pytest.param("Use it\nfrom Python\n---\n", id="setext-two-lines"),
        pytest.param("Use it \nfrom Python\n---\n", id="setext-one-trailing-space"),
        pytest.param("Use it\nfrom Python  \n---\n", id="setext-last-line-two-spaces"),
    ],
)
def test_an_equivalent_visible_level_two_heading_passes(tmp_path: Path, spelling: str) -> None:
    """Control: the same level-two heading, spelled another way Markdown allows, still passes."""
    root = copy_pages(tmp_path / "pages", (_README,))
    edit_page(root, _README, "## Use it from Python\n", spelling)
    run_readme_example(root, tmp_path / "run")


@pytest.mark.parametrize(
    "spelling",
    [
        pytest.param("Use it  \nfrom Python\n---\n", id="two-spaces"),
        pytest.param("Use it\\\nfrom Python\n---\n", id="backslash"),
        pytest.param("Use it\t\nfrom Python\n---\n", id="tab"),
        pytest.param("Use\nit  \nfrom Python\n---\n", id="two-spaces-on-a-middle-line"),
    ],
)
def test_a_hard_line_break_in_a_setext_heading_fails(tmp_path: Path, spelling: str) -> None:
    """Control: a paragraph line ending in a hard line break is not joined with a space.

    Markdown shows ``Use it`` and ``from Python`` on two lines, so the heading is not the one
    the check expects; a trailing tab fails as well, as the check reads it conservatively.
    """
    root = copy_pages(tmp_path / "pages", (_README,))
    edit_page(root, _README, "## Use it from Python\n", spelling)
    scratch = tmp_path / "run"
    scratch.mkdir()
    with pytest.raises(AssertionError, match=r"may render as a heading this check does not read"):
        run_readme_example(root, scratch)
    assert not (scratch / "cwd").exists()


def test_swapped_setup_fences_fail_the_heading_check(tmp_path: Path) -> None:
    """Control: the ``claude mcp add`` and ``pip install`` fences swapped fail the heading check."""
    root = copy_pages(tmp_path / "pages", (_README,))
    text = (root / _README).read_text(encoding="utf-8")
    claude = next(line for line in text.splitlines() if line.startswith("claude mcp add"))
    pip = "pip install engrava"
    swapped = text.replace(claude, "\0").replace(pip, claude).replace("\0", pip)
    (root / _README).write_text(swapped, encoding="utf-8")
    scratch = tmp_path / "run"
    scratch.mkdir()
    with pytest.raises(AssertionError, match=r"README example: the fence .* sits under"):
        run_readme_example(root, scratch)
