"""The README's two commands print what the page shows, and its client fragments parse.

``README.md`` shows two commands and the output of each, then two client-configuration
fragments. This module checks them against the program instead of exempting them.

**The two commands.** The remember block starts from an empty directory and the recall block
from its end state (the registry rows of ``test_docs_shell_examples_run.py``; the shared
harness refuses a row that chains from a block that is not above it on the page). Each
command's output block is read from the page when the test runs, never copied here. It must
equal what the command printed, line for line, after the id the page shows is replaced by the
id the same execution printed and trailing whitespace is dropped from each line; nothing else
is normalised, so a missing, extra or blank line fails. Two comparisons are made, because
neither can stand for the other:

* each stream against its own part of the page's block, from a run that captures stdout and
  stderr separately (``run_line_streams``): which lines of a block belong to which stream is
  stated once below, by position, from the command's code;
* the whole block against a run that merges the streams (``run_lines``), which proves the
  order a terminal shows.

The page's id and the printed id must each be a complete line that matches ``UUID_PATTERN``
and is a version-4 UUID (``remember`` calls ``uuid.uuid4()``) before they are bound, and the
binding is checked against the stored row by the registry's ``bound-thought`` effect.

**The client fragments.** Each of the two ``json`` fences is one entry, wrapped in braces and
parsed with duplicate keys refused, and compared whole with what ``engrava-mcp`` takes: it is
started by ``uvx engrava-mcp`` and reads its database from ``ENGRAVA_DB_PATH``. The second
entry is the VS Code shape, which also needs ``"type": "stdio"``.
"""

from __future__ import annotations

import contextlib
import json
import re
import shlex
import shutil
import sqlite3
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pytest

from tests.docs._docs_blocks import (
    BlockExecutor,
    chain_order_problems,
    discover_blocks,
    following_output_block,
    line_texts,
    locate,
    registry_digest_problems,
    resolve_specs,
)
from tests.docs._docs_lines import prepare_lines, run_line_streams, run_lines
from tests.docs._docs_pages import REPO_ROOT, copy_pages, docs_root
from tests.docs._docs_sandbox import docs_test_environment
from tests.docs._docs_synthetic import install_cli_standin, run_synthetic, synthetic_sandbox
from tests.docs._docs_transcripts import Bindings, bind_thought_id
from tests.docs._md_blocks import extract_exact_fenced_blocks
from tests.docs.test_docs_shell_examples_run import (
    BLOCKS,
    README,
    README_RECALL_ANCHOR,
    README_REMEMBER_ANCHOR,
    README_REMEMBERED_TEXT,
    SPECS,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path
    from typing import Self

    from tests.docs._docs_checks import BlockSpec
    from tests.docs._docs_sandbox import Sandbox
    from tests.docs._md_blocks import CodeBlock
    from tests.docs._network_guard import RecordingTransport

pytestmark = pytest.mark.integration

_SKIP_WITHOUT_BASH = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="the documented shell lines need bash",
)


@pytest.fixture
def hermetic(tmp_path: Path) -> Iterator[RecordingTransport]:
    """Run a shell test under the network guard, with a clean environment."""
    with docs_test_environment(tmp_path) as transport:
        yield transport


def needs_bash(test: Callable[..., Any]) -> Callable[..., Any]:
    """Mark a test that runs documented shell lines.

    It is skipped where bash is missing, and runs under the ``hermetic`` fixture (the network
    and write guards). The tests that only read Markdown or text carry neither, so they run
    wherever the guard cannot be installed.
    """
    return _SKIP_WITHOUT_BASH(pytest.mark.usefixtures("hermetic")(test))


# ---------------------------------------------------------------------------
# Which lines of a block are on which stream
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamLayout:
    """The lines of a command's output block, by position, that each stream carries.

    Attributes:
        stdout: The slice of the block's lines that stdout carries.
        stderr: The slice of the block's lines that stderr carries.

    """

    stdout: slice
    stderr: slice


#: ``remember`` writes ``Created database: ...`` to stderr, then the id to stdout
#: (``memory_commands.py``): the first line of its block is stderr, the rest is stdout.
REMEMBER_LAYOUT = StreamLayout(stdout=slice(1, None), stderr=slice(0, 1))

#: ``recall`` writes the table (header, rule, one row) to stdout, then the note that no
#: embedding provider was used to stderr: the first three lines are stdout, the rest stderr.
RECALL_LAYOUT = StreamLayout(stdout=slice(0, 3), stderr=slice(3, None))


def terminal_lines(text: str) -> list[str]:
    """Return the lines a process printed, as a terminal shows them, trailing whitespace dropped.

    The final newline ends the last line and is not a line. Nothing else is normalised: a
    blank line, in the middle or at the end, is a line. This is for captured output only; a
    page's fence body has no terminal newline (the extractor drops the line break before the
    closing fence), so it is split by :func:`page_lines`.
    """
    parts = text.split("\n")
    if parts[-1] == "":
        parts.pop()
    return [part.rstrip() for part in parts]


def page_lines(body: str) -> list[str]:
    """Return the lines of a fence body, trailing whitespace dropped from each, none removed.

    A blank line before the closing fence is a line, so a page that shows one differs from
    output that ends after its last line.
    """
    return [part.rstrip() for part in body.split("\n")]


def _difference(what: str, expected: list[str], actual: list[str]) -> str | None:
    if expected == actual:
        return None
    return f"{what} differs from the page.\n  page:    {expected!r}\n  printed: {actual!r}"


def _compare(label: str, *differences: str | None) -> None:
    found = [difference for difference in differences if difference is not None]
    if found:
        message = f"readme output: {label}: " + "\n".join(found)
        raise AssertionError(message)


def check_streams(
    label: str,
    layout: StreamLayout,
    page: list[str],
    bindings: Bindings,
    *,
    stdout: str,
    stderr: str,
) -> None:
    """Each stream equals its own part of the page's block, with the bound id substituted.

    Both equalities are made, and every one that fails is reported.
    """
    shown = [bindings.rewrite(line) for line in page]
    _compare(
        label,
        _difference("stdout", shown[layout.stdout], terminal_lines(stdout)),
        _difference("stderr", shown[layout.stderr], terminal_lines(stderr)),
    )


def check_merged(label: str, page: list[str], bindings: Bindings, merged: str) -> None:
    """The whole block equals the merged output, so the lines come in the order a terminal shows."""
    _compare(
        label,
        _difference(
            "the merged output", [bindings.rewrite(line) for line in page], terminal_lines(merged)
        ),
    )


# ---------------------------------------------------------------------------
# The two commands
# ---------------------------------------------------------------------------


def _pages(blocks: list[CodeBlock]) -> tuple[CodeBlock, CodeBlock, list[str], list[str]]:
    remember = locate(blocks, README, README_REMEMBER_ANCHOR)
    recall = locate(blocks, README, README_RECALL_ANCHOR)
    return (
        remember,
        recall,
        page_lines(following_output_block(remember).body),
        page_lines(following_output_block(recall).body),
    )


def _raw_id_line(text: str) -> str:
    """Return the last line of ``text`` that has any text, raw: no terminator, nothing trimmed.

    Blank lines are not skipped by the comparisons, which still fail for one; this only finds
    the id line to bind, so a page with a stray blank line fails at the comparison. Padding on
    the line itself is kept, so that the id check sees it. Text with no such line gives an
    empty line, which the id check then reports with the block's location.
    """
    return next((line for line in reversed(text.split("\n")) if line.strip()), "")


class _Differences:
    """Collect the differences of every comparison, so a failure shows all of them.

    Used as a context manager around a whole check: at the end it raises one error holding
    every difference kept, and when another failure leaves the block first it attaches them to
    that failure as notes, so the diagnosis already made is not lost.
    """

    def __init__(self) -> None:
        self._found: list[str] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: object, error: BaseException | None, trace: object) -> None:
        if error is not None:
            for difference in self._found:
                error.add_note(f"difference found before this failure:\n{difference}")
            return
        if self._found:
            raise AssertionError("\n".join(self._found))

    def attempt(self, check: Callable[..., None], *args: object, **kwargs: str) -> None:
        """Make one comparison and keep its difference; any other failure still raises."""
        try:
            check(*args, **kwargs)
        except AssertionError as error:
            if not str(error).startswith("readme output:"):
                raise
            self._found.append(str(error))


def _install_standin(sandbox: Sandbox, carried: Bindings, page: list[str], template: str) -> None:
    """Replace the sandbox's ``engrava`` by a stand-in whose body is ``template``.

    ``{0}``, ``{1}``... in the template are the page's lines, shell-quoted, with the bound id
    substituted.
    """
    shown = [shlex.quote(carried.rewrite(line)) for line in page]
    install_cli_standin(sandbox, template.format(*shown))


def _stored_content(sandbox: Sandbox, thought_id: str) -> str | None:
    """Return the content the sandbox's ``demo.db`` stores for an id, or ``None``."""
    path = sandbox.path / "demo.db"
    if not path.exists():
        return None
    with contextlib.closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as connection:
        row = connection.execute(
            "SELECT content FROM thought WHERE thought_id = ?", (thought_id,)
        ).fetchone()
    return None if row is None else str(row[0])


def check_readme_outputs(
    executor: BlockExecutor,
    blocks: list[CodeBlock],
    *,
    recall_standin: str | None = None,
    remember_standin: str | None = None,
) -> None:
    """Run the README's two commands and compare each with the output block the page shows.

    Captured text is compared raw: the only edits are the bound id and trailing whitespace on
    each line, so a changed database path or an extra line shows. Four equalities are made on
    separate-stream runs and two on merged runs, all against the page as it is when this
    runs. Both exit codes must be 0. The separate remember run's own id is checked against
    its own database, and a recall runs on that same state.

    Args:
        executor: The executor over the page's blocks.
        blocks: The page's discovered blocks.
        recall_standin: A control's stand-in for the recall command (a shell body, see
            :func:`_install_standin`), used in the recall block's merged and separate runs.
        remember_standin: A control's stand-in for the remember command, used in the separate
            remember run only.

    Raises:
        AssertionError: Starting ``readme output`` for a difference with the page, or naming
            the id check that failed.

    """
    remember, recall, remember_page, recall_page = _pages(blocks)
    remember_body = following_output_block(remember).body
    kind = "ordinary" if recall_standin is None else "stand-in"
    with _Differences() as differences:
        # The merged remember run, in a fresh sandbox, bound to the id it printed.
        execution = executor.execute(remember)
        assert [result.exit_code for result in execution.run.lines] == [0], remember.location
        differences.attempt(
            check_merged,
            f"{remember.location} [remember, merged]",
            remember_page,
            executor.bindings(remember),
            execution.run.lines[0].output,
        )

        # The merged recall run, from the remember block's end state. A control's stand-in runs
        # through its own sandbox, and both ways feed the one comparison below.
        if recall_standin is None:
            execution = executor.execute(recall)
            assert [result.exit_code for result in execution.run.lines] == [0], recall.location
            merged_recall = execution.run.lines[0].output
            merged_bindings = executor.bindings(recall)
        else:
            sandbox, merged_bindings, _ = executor.fresh_start(recall)
            _install_standin(sandbox, merged_bindings, recall_page, recall_standin)
            prepared = prepare_lines(
                line_texts(recall), sandbox, label=recall.location, rewrite=merged_bindings.forward
            )
            merged = run_lines(sandbox, prepared, label=recall.location)
            assert [result.exit_code for result in merged.lines] == [0], recall.location
            merged_recall = merged.lines[0].output
        differences.attempt(
            check_merged,
            f"{recall.location} [recall, merged, {kind} recall]",
            recall_page,
            merged_bindings,
            merged_recall,
        )

        # The separate-stream remember run, from an empty directory, bound to its own id. That id
        # must be the one this run stored, with the remembered text, and a recall on the same
        # state must print it.
        sandbox, start, _ = executor.fresh_start(remember)
        if remember_standin is not None:
            install_cli_standin(sandbox, remember_standin)
        prepared = prepare_lines(
            line_texts(remember), sandbox, label=remember.location, rewrite=start.forward
        )
        result = run_line_streams(sandbox, prepared[0], label=remember.location)
        assert result.returncode == 0, (remember.location, result.stderr)
        own = Bindings()
        printed_id = _raw_id_line(result.output)
        bind_thought_id(remember.location, _raw_id_line(remember_body), printed_id, own)
        differences.attempt(
            check_streams,
            f"{remember.location} [remember, separate streams]",
            REMEMBER_LAYOUT,
            remember_page,
            own,
            stdout=result.output,
            stderr=result.stderr,
        )
        stored = _stored_content(sandbox, printed_id)
        assert stored is not None, (
            f"{remember.location}: the id the run printed ({printed_id}) is not in its database"
        )
        assert stored == README_REMEMBERED_TEXT, (
            f"{remember.location}: the printed id stores {stored!r}, not {README_REMEMBERED_TEXT!r}"
        )
        recall_prepared = prepare_lines(
            line_texts(recall), sandbox, label=recall.location, rewrite=own.forward
        )
        result = run_line_streams(sandbox, recall_prepared[0], label=recall.location)
        assert result.returncode == 0, (recall.location, result.stderr)
        differences.attempt(
            check_streams,
            f"{recall.location} [recall, separate streams, own state]",
            RECALL_LAYOUT,
            recall_page,
            own,
            stdout=result.output,
            stderr=result.stderr,
        )

        # The separate-stream recall run, from the remember block's end state alone: the id
        # binding comes with the chain.
        sandbox, carried, _ = executor.fresh_start(recall)
        if recall_standin is not None:
            _install_standin(sandbox, carried, recall_page, recall_standin)
        prepared = prepare_lines(
            line_texts(recall), sandbox, label=recall.location, rewrite=carried.forward
        )
        result = run_line_streams(sandbox, prepared[0], label=recall.location)
        assert result.returncode == 0, (recall.location, result.stderr)
        differences.attempt(
            check_streams,
            f"{recall.location} [recall, separate streams, chained state, {kind} recall]",
            RECALL_LAYOUT,
            recall_page,
            carried,
            stdout=result.output,
            stderr=result.stderr,
        )


@needs_bash
def test_the_readme_commands_print_what_the_page_shows(docs_executor: BlockExecutor) -> None:
    """Both commands' output blocks equal what the commands print, per stream and merged."""
    check_readme_outputs(docs_executor, BLOCKS)


@needs_bash
def test_the_page_id_is_bound_in_the_chained_state_alone(docs_executor: BlockExecutor) -> None:
    """The id the remember block shows is bound for the recall block, which runs from its state."""
    remember, recall, remember_page, _ = _pages(BLOCKS)
    documented = remember_page[-1]
    carried = docs_executor.bindings(recall)
    assert documented in carried.forward, "the page's id was not carried to the recall block"
    printed = carried.forward[documented]
    assert printed != documented
    assert docs_executor.bindings(remember).forward == {documented: printed}


def test_every_chained_block_comes_after_its_source() -> None:
    """The rows that chain name a source that is above their block on the page."""
    assert chain_order_problems(BLOCKS, resolve_specs(BLOCKS, SPECS)) == []


# ---------------------------------------------------------------------------
# Controls: a copy of the page that must fail
# ---------------------------------------------------------------------------

_README_SPECS: tuple[BlockSpec, ...] = tuple(spec for spec in SPECS if spec.rel == README)


def _page_id() -> str:
    """The id the page shows, read from the page."""
    remember = locate(BLOCKS, README, README_REMEMBER_ANCHOR)
    return page_lines(following_output_block(remember).body)[-1]


def _copied_page(tmp_path: Path, edits: list[tuple[str, str, int]]) -> Path:
    """Copy the README, apply ``(old, new, occurrences)`` edits, and return the root."""
    root = copy_pages(tmp_path / "pages", (README,))
    path = root / README
    text = path.read_text(encoding="utf-8")
    for old, new, occurrences in edits:
        assert text.count(old) == occurrences, f"{old!r}: expected {occurrences}"
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")
    return root


def _executor_on(
    root: Path, template: Path, tmp_path: Path
) -> tuple[BlockExecutor, list[CodeBlock]]:
    """Build an executor over a copy of the page, with the README's own registry rows.

    The rows are pinned to the bash blocks, which the controls leave alone, so the registry's
    digests pass on the copy: a control fails at the comparison, not at a digest.
    """
    blocks = discover_blocks(root)
    assert registry_digest_problems(blocks, _README_SPECS) == []
    return BlockExecutor(
        template, tmp_path / "blocks", blocks, resolve_specs(blocks, _README_SPECS)
    ), blocks


def _fails(template: Path, tmp_path: Path, edits: list[tuple[str, str, int]], message: str) -> None:
    root = _copied_page(tmp_path, edits)
    executor, blocks = _executor_on(root, template, tmp_path)
    try:
        with pytest.raises(AssertionError, match=message):
            check_readme_outputs(executor, blocks)
    finally:
        executor.cleanup()


@needs_bash
def test_the_copy_of_the_page_with_no_edit_passes(docs_template: Path, tmp_path: Path) -> None:
    """Control: an unedited copy of the page passes, so the controls below are fair."""
    root = _copied_page(tmp_path, [])
    executor, blocks = _executor_on(root, docs_template, tmp_path)
    try:
        check_readme_outputs(executor, blocks)
    finally:
        executor.cleanup()


@needs_bash
def test_one_changed_character_of_the_essence_fails_at_the_comparison(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: ``theme`` changed to ``thema`` in the recall table's row fails."""
    row = "0.5142857142857143  The user prefers tabs over spaces and a dark theme"
    _fails(
        docs_template,
        tmp_path,
        [(row, row[:-1] + "a", 1)],
        r"readme output: README\.md:\d+ \[[^\]]+\]: (the merged output|stdout) differs",
    )


@needs_bash
def test_only_the_recall_blocks_id_changed_fails_at_the_comparison(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a different (valid) id in the recall table alone is not the bound id."""
    page_id = _page_id()
    other = ("8" if page_id[0] != "8" else "9") + page_id[1:]
    _fails(
        docs_template,
        tmp_path,
        [(f"{page_id}  0.5142857142857143", f"{other}  0.5142857142857143", 1)],
        r"readme output: README\.md:\d+ \[[^\]]+\]: the merged output differs from the page",
    )


@needs_bash
def test_a_remember_block_without_the_created_line_fails(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a remember block that lacks the ``Created database`` line fails."""
    _fails(
        docs_template,
        tmp_path,
        [("```\nCreated database: demo.db\n", "```\n", 1)],
        r"readme output: README\.md:\d+ \[[^\]]+\]: the merged output differs from the page",
    )


@needs_bash
def test_an_id_that_is_not_a_uuid_in_both_blocks_fails_the_pattern_check(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: the same digit of the id changed to ``z`` in both output blocks fails."""
    page_id = _page_id()
    broken = page_id[:9] + "z" + page_id[10:]
    _fails(
        docs_template,
        tmp_path,
        [(page_id, broken, 2)],
        r"the documented id line .* is not a UUID \(UUID_PATTERN\)",
    )


@needs_bash
def test_an_id_that_is_not_version_four_in_both_blocks_fails_the_version_check(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: the version digit ``4`` changed to ``1`` in both documented ids fails."""
    page_id = _page_id()
    assert page_id[14] == "4"
    old_version = page_id[:14] + "1" + page_id[15:]
    _fails(
        docs_template,
        tmp_path,
        [(page_id, old_version, 2)],
        r"the documented id .* is a version 1 UUID, not 4",
    )


@needs_bash
def test_a_tab_after_the_documented_id_fails_the_pattern_check(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a tab after the id in the remember block is not trimmed away before the check."""
    page_id = _page_id()
    _fails(
        docs_template,
        tmp_path,
        [(f"{page_id}\n```\n\n```bash\nuvx", f"{page_id}\t\n```\n\n```bash\nuvx", 1)],
        r"the documented id line .* is not a UUID \(UUID_PATTERN\)",
    )


@needs_bash
def test_a_space_after_the_printed_id_fails_the_pattern_check(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a remember that prints its id with a trailing space fails before binding."""
    _fails_with_standin(
        docs_template,
        tmp_path,
        None,
        r"the printed id line .* is not a UUID \(UUID_PATTERN\)",
        remember='out=$("$REAL" "$@")\nprintf \'%s \\n\' "$out"',
    )


@needs_bash
@pytest.mark.parametrize(
    "stdout",
    [pytest.param("", id="empty"), pytest.param(" \\n", id="whitespace-only")],
)
def test_a_remember_that_prints_no_id_names_the_block_and_the_missing_id(
    docs_template: Path, tmp_path: Path, stdout: str
) -> None:
    """Control: a remember whose stdout holds no id fails the id check, at the block's location.

    The stand-in writes the notice to stderr as the real command does, and to stdout nothing
    or one blank line, so there is no id line to bind.
    """
    _fails_with_standin(
        docs_template,
        tmp_path,
        None,
        r"README\.md:\d+: the printed id line '' is not a UUID \(UUID_PATTERN\)",
        remember=f"echo 'Created database: demo.db' >&2\nprintf '{stdout}'",
    )


@needs_bash
def test_an_early_note_and_padded_stored_content_are_both_diagnosed(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: two faults in one run are both named, though the second raises past the first.

    The recall writes its note first (a merged-comparison difference, collected), and the
    remember stores padded content (an assertion that raises). The raised failure carries the
    collected difference as a note.
    """
    text = _fails_with_standin(
        docs_template,
        tmp_path,
        "printf '%s\\n' {3} >&2\nprintf '%s\\n' {0} {1} {2}",
        r"the printed id stores",
        remember=(
            f"text=$(printf ' %s\\nX' {shlex.quote(README_REMEMBERED_TEXT)})\n"
            'text=${text%X}\nexec "$REAL" --db demo.db remember "$text"'
        ),
    )
    assert re.search(r"\[recall, merged, stand-in recall\]: the merged output differs", text)


@needs_bash
def test_an_extra_blank_line_in_the_remember_block_fails(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: one blank line before the remember block's closing fence is a line, and fails."""
    page_id = _page_id()
    _fails(
        docs_template,
        tmp_path,
        [(f"{page_id}\n```\n\n```bash\nuvx", f"{page_id}\n\n```\n\n```bash\nuvx", 1)],
        r"readme output: README\.md:\d+ \[[^\]]+\]: the merged output differs from the page",
    )


@needs_bash
def test_an_extra_blank_line_in_the_recall_block_fails(docs_template: Path, tmp_path: Path) -> None:
    """Control: one blank line before the recall block's closing fence is a line, and fails."""
    note = "https://docs.engrava.ai/guides/embeddings/\n```"
    _fails(
        docs_template,
        tmp_path,
        [(note, note.replace("/\n", "/\n\n"), 1)],
        r"readme output: README\.md:\d+ \[[^\]]+\]: the merged output differs from the page",
    )


@needs_bash
def test_a_changed_database_path_in_the_created_line_fails(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a visible path change (``./demo.db``) in the notice is not normalised away."""
    _fails(
        docs_template,
        tmp_path,
        [("Created database: demo.db", "Created database: ./demo.db", 1)],
        r"readme output: README\.md:\d+ \[[^\]]+\]: the merged output differs from the page",
    )


def test_the_raw_output_is_compared_so_a_printed_sandbox_path_shows() -> None:
    """Control: ``Created database: /sandbox/demo.db`` is not the page's ``demo.db``."""
    page = ["Created database: demo.db", "id"]
    with pytest.raises(AssertionError, match=r"the merged output differs"):
        check_merged(
            "README.md:19", page, Bindings(), "Created database: /validation/sandbox/demo.db\nid\n"
        )


@needs_bash
def test_a_printed_id_the_run_did_not_store_fails_the_stored_row_check(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a remember that prints a valid id it never stored fails the stored-row check.

    The stand-in's streams equal the page once its id is bound (a different valid version-4
    id on stdout), so only the check against the run's own database can fail.
    """
    root = _copied_page(tmp_path, [])
    executor, blocks = _executor_on(root, docs_template, tmp_path)
    try:
        with pytest.raises(AssertionError, match=r"is not in its database"):
            check_readme_outputs(
                executor,
                blocks,
                remember_standin=(
                    "echo 'Created database: demo.db' >&2\n"
                    "echo ffffffff-ffff-4fff-8fff-ffffffffffff"
                ),
            )
    finally:
        executor.cleanup()


@needs_bash
def test_stored_content_with_padding_fails_the_stored_row_check(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: the right id and essence, stored with a leading space and a trailing newline, fail.

    The stand-in runs the real command on the padded text, so the printed id, the notice and
    the table's essence read as the page's once trimmed; only the stored content differs.
    """
    root = _copied_page(tmp_path, [])
    executor, blocks = _executor_on(root, docs_template, tmp_path)
    try:
        with pytest.raises(AssertionError, match=r"the printed id stores"):
            check_readme_outputs(
                executor,
                blocks,
                remember_standin=(
                    f"text=$(printf ' %s\\nX' {shlex.quote(README_REMEMBERED_TEXT)})\n"
                    'text=${text%X}\nexec "$REAL" --db demo.db remember "$text"'
                ),
            )
    finally:
        executor.cleanup()


def _standin_checks(
    template: Path, tmp_path: Path, body: str
) -> tuple[Bindings, list[str], str, str, str]:
    """Run the recall line against a stand-in that prints what ``body`` says.

    Returns the bindings the chain carries, the page's recall block, stdout, stderr (from
    ``run_line_streams``) and the merged output (from ``run_lines``).
    """
    root = _copied_page(tmp_path, [])
    executor, blocks = _executor_on(root, template, tmp_path)
    try:
        _, recall, _, recall_page = _pages(blocks)
        sandbox, carried, _ = executor.fresh_start(recall)
        shown = [carried.rewrite(line) for line in recall_page]
        install_cli_standin(sandbox, body.format(*(shlex.quote(line) for line in shown)))
        prepared = prepare_lines(
            line_texts(recall), sandbox, label=recall.location, rewrite=carried.forward
        )
        streams = run_line_streams(sandbox, prepared[0], label=recall.location)
        merged = run_lines(sandbox, prepared, label=recall.location)
        return carried, recall_page, streams.output, streams.stderr, merged.lines[0].output
    finally:
        executor.cleanup()


def _full_text(error: BaseException) -> str:
    """The error's message and every note attached to it."""
    return "\n".join([str(error), *getattr(error, "__notes__", [])])


def _fails_with_standin(
    template: Path,
    tmp_path: Path,
    standin: str | None,
    message: str,
    *,
    remember: str | None = None,
) -> str:
    """Run :func:`check_readme_outputs` with stand-ins; its failure, notes included, must match."""
    root = _copied_page(tmp_path, [])
    executor, blocks = _executor_on(root, template, tmp_path)
    try:
        with pytest.raises(AssertionError) as caught:
            check_readme_outputs(
                executor, blocks, recall_standin=standin, remember_standin=remember
            )
    finally:
        executor.cleanup()
    text = _full_text(caught.value)
    assert re.search(message, text, re.DOTALL), text
    return text


@needs_bash
def test_a_note_written_before_the_table_fails_the_order_through_the_checker(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a recall that writes the note to stderr first fails the merged comparison.

    The stand-in is installed where the checker runs the recall line, and the failure comes
    from the checker's own merged comparison. The note is on stderr and the table on stdout, as
    the page's block says, so a terminal shows them in an order the page does not.
    """
    message = _fails_with_standin(
        docs_template,
        tmp_path,
        "printf '%s\\n' {3} >&2\nprintf '%s\\n' {0} {1} {2}",
        r"readme output: README\.md:\d+ \[[^\]]+\]: the merged output differs",
    )
    # The streams are right: the checker's stdout and stderr comparisons of that run pass.
    assert "stdout differs" not in message
    assert "stderr differs" not in message


@needs_bash
def test_a_note_written_to_stdout_fails_the_stream_check_through_the_checker(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a recall that writes the note to stdout after the table fails the stream check.

    The order is the page's, so the merged comparison passes and the failure is the checker's
    stream comparison of the recall run, which names stderr.
    """
    message = _fails_with_standin(
        docs_template,
        tmp_path,
        "printf '%s\\n' {0} {1} {2} {3}",
        r"(?s)readme output: README\.md:\d+ \[[^\]]+\]: stdout differs.*stderr differs",
    )
    assert "the merged output differs" not in message


@needs_bash
def test_a_table_missing_its_rule_fails_the_stdout_equality_alone(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a recall that prints the table without its rule line differs on stdout only."""
    carried, page, stdout, stderr, _ = _standin_checks(
        docs_template, tmp_path, "printf '%s\\n' {0} {2}\nprintf '%s\\n' {3} >&2"
    )
    with pytest.raises(AssertionError, match=r"(?s)readme output: .*stdout differs") as caught:
        check_streams("README.md:28", RECALL_LAYOUT, page, carried, stdout=stdout, stderr=stderr)
    assert "stderr differs" not in str(caught.value)


@needs_bash
def test_the_two_pairs_swapped_fail_the_chain_order_before_anything_runs(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a page that shows recall first is refused before a sandbox is made.

    A reader of that page runs ``recall`` on a directory with no database and gets
    ``Database not found: demo.db``.
    """
    root = copy_pages(tmp_path / "pages", (README,))
    text = (root / README).read_text(encoding="utf-8")
    pair = r"```bash\nuvx --from engrava engrava --db demo.db {}.*?\n```\n\n```\n.*?\n```\n"
    first = re.search(pair.format("remember"), text, re.DOTALL)
    assert first is not None
    second = re.search(pair.format("recall"), text[first.end() :], re.DOTALL)
    assert second is not None
    start = first.end() + second.start()
    end = first.end() + second.end()
    swapped = text[: first.start()] + text[start:end] + text[first.end() : start] + first.group(0)
    (root / README).write_text(swapped + text[end:], encoding="utf-8")
    blocks = discover_blocks(root)
    specs = resolve_specs(blocks, _README_SPECS)
    assert chain_order_problems(blocks, specs)
    with pytest.raises(AssertionError, match="a chained block must come after its source"):
        BlockExecutor(docs_template, tmp_path / "blocks", blocks, specs)
    assert not (tmp_path / "blocks").exists()
    recall = locate(blocks, README, README_RECALL_ANCHOR)
    reader = synthetic_sandbox(tmp_path / "reader")
    run = run_synthetic(reader, line_texts(recall))
    assert run.lines[0].exit_code != 0
    assert "Database not found: demo.db" in run.lines[0].output


# ---------------------------------------------------------------------------
# The client fragments
# ---------------------------------------------------------------------------

#: What ``engrava-mcp`` 0.8.0 takes: it is started by ``uvx engrava-mcp`` and reads its
#: database from ``ENGRAVA_DB_PATH``; the path is a placeholder the reader replaces.
_CLIENT_ENTRY: dict[str, Any] = {
    "command": "uvx",
    "args": ["engrava-mcp"],
    "env": {"ENGRAVA_DB_PATH": "/absolute/path/to/memory.db"},
}

#: The two fragments, in page order, and what each entry adds: VS Code needs the transport.
_CLIENT_FRAGMENTS: tuple[dict[str, Any], ...] = ({}, {"type": "stdio"})


def _refuse_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        message = f"duplicate key {duplicates[0]!r}"
        raise ValueError(message)
    return dict(pairs)


def parse_client_fragment(body: str) -> dict[str, Any]:
    """Parse one fragment, which is an object member, as the object that holds it.

    Raises:
        ValueError: For text that is not JSON, and for a key that occurs twice in an object.

    """
    parsed = json.loads("{" + body + "}", object_pairs_hook=_refuse_duplicate_keys)
    assert isinstance(parsed, dict)
    return parsed


def check_client_fragments(root: Path) -> None:
    """The README has two ``json`` fences, and each is the whole entry the server takes.

    Raises:
        AssertionError: For a count other than two, a fragment that does not parse or has a
            duplicate key, a key other than ``engrava``, and a value that is not the expected
            entry exactly.

    """
    with docs_root(root):
        blocks = extract_exact_fenced_blocks(root / README, "json")
    assert len(blocks) == len(_CLIENT_FRAGMENTS), (
        f"the README has {len(blocks)} json fences, expected {len(_CLIENT_FRAGMENTS)}"
    )
    for block, extra in zip(blocks, _CLIENT_FRAGMENTS, strict=True):
        try:
            parsed = parse_client_fragment(block.body)
        except ValueError as error:
            message = f"{block.location}: does not parse as one entry: {error}"
            raise AssertionError(message) from None
        assert list(parsed) == ["engrava"], f"{block.location}: keys are {list(parsed)}"
        assert parsed["engrava"] == {**extra, **_CLIENT_ENTRY}, (
            f"{block.location}: the entry is {parsed['engrava']!r}, "
            f"the server takes { ({**extra, **_CLIENT_ENTRY})!r}"
        )


def test_the_readme_client_fragments_are_the_entry_the_server_takes() -> None:
    """Both fragments parse, with no duplicate key, to exactly the entry ``engrava-mcp`` takes."""
    check_client_fragments(REPO_ROOT)


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        pytest.param('"a": 1, "a": 2', "duplicate key 'a'", id="duplicate-top-level-key"),
        pytest.param(
            '"engrava": {"env": {"K": "1", "K": "2"}}', "duplicate key 'K'", id="duplicate-nested"
        ),
        pytest.param('"engrava": {', "Expecting", id="truncated"),
    ],
)
def test_a_fragment_with_a_duplicate_key_or_bad_syntax_does_not_parse(
    body: str, fragment: str
) -> None:
    """Control: a duplicate key at any depth is refused, and so is text that is not JSON."""
    with pytest.raises(ValueError, match=fragment):
        parse_client_fragment(body)


@pytest.mark.parametrize(
    ("old", "new", "occurrences", "message"),
    [
        pytest.param(
            '"args": ["engrava-mcp"]', '"args": ["engrava"]', 2, "the entry is", id="args"
        ),
        pytest.param('"command": "uvx"', '"command": "npx"', 2, "the entry is", id="command"),
        pytest.param(
            '"ENGRAVA_DB_PATH": "/absolute/path/to/memory.db"',
            '"ENGRAVA_DB_PATH": "/absolute/path/to/memory.db", "ENGRAVA_X": "1"',
            2,
            "the entry is",
            id="extra-env-key",
        ),
        pytest.param(
            '"engrava": {"command": "uvx"',
            '"engrava": {"extra": true, "command": "uvx"',
            1,
            "the entry is",
            id="extra-key-in-the-first-entry",
        ),
        pytest.param('"type": "stdio", ', "", 1, "the entry is", id="vs-code-without-the-type"),
        pytest.param(
            '{"type": "stdio",', '{"type": "sse",', 1, "the entry is", id="vs-code-other-type"
        ),
        pytest.param('"engrava": {"type"', '"other": {"type"', 1, "keys are", id="other-name"),
    ],
)
def test_a_changed_fragment_fails(
    tmp_path: Path, old: str, new: str, occurrences: int, message: str
) -> None:
    """Control: a copy of the page whose fragment differs from the entry the server takes fails."""
    root = _copied_page(tmp_path, [(old, new, occurrences)])
    with pytest.raises(AssertionError, match=message):
        check_client_fragments(root)


def test_a_third_json_fence_fails_the_count(tmp_path: Path) -> None:
    """Control: a README with one more ``json`` fence is not the two the check is written for."""
    root = copy_pages(tmp_path / "pages", (README,))
    path = root / README
    path.write_text(
        path.read_text(encoding="utf-8") + '\n```json\n"engrava": {}\n```\n', encoding="utf-8"
    )
    with pytest.raises(AssertionError, match="the README has 3 json fences, expected 2"):
        check_client_fragments(root)
