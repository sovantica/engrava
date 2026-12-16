"""The seven documented session transcripts are compared with what their commands print.

A transcript block shows typed commands with the output they produce. Each command's
documented output must equal its captured output, line for line (see
``tests/docs/_docs_transcripts.py`` for the rules): trailing whitespace is ignored on both
sides, interior spacing, the score and the separators are not, an interior blank line is part
of the output, and a documented UUID is bound to the UUID the program printed, never matched
by shape alone. Each bound id is then looked up in the database, and its record is checked.

Where a page promises which stream a message uses, the command is also run on a fresh copy of
its start state with the streams captured separately, and the promise is asserted. The
controls at the end build transcripts that must fail, and assert the failure.
"""

from __future__ import annotations

import re
import shutil
import sys
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pytest

from tests.docs._docs_blocks import (
    BlockExecutor,
    is_transcript,
    line_texts,
    locate,
)
from tests.docs._docs_checks import Effect, check_effects
from tests.docs._docs_lines import prepare_lines, run_line_streams, unmap_text
from tests.docs._docs_pages import REPO_ROOT, copy_pages, edit_page
from tests.docs._docs_sandbox import docs_test_environment
from tests.docs._docs_synthetic import (
    assert_autouse_guard_is_active,
    assert_guard_refuses_all_three_calls,
    install_cli_standin,
    run_with_effects,
    synthetic_sandbox,
)
from tests.docs._docs_template import Seed, link_thoughts, seed_records
from tests.docs._docs_transcripts import (
    UUID_PATTERN,
    Bindings,
    DocumentedCommand,
    compare_output,
    compare_transcript,
    parse_transcript,
)
from tests.docs._md_blocks import CodeBlock
from tests.docs.test_docs_shell_examples import block_invocation_errors
from tests.docs.test_docs_shell_examples_run import BLOCKS

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from engrava import EdgeRecord, EdgeType
    from tests.docs._docs_lines import BlockRun
    from tests.docs._docs_sandbox import Sandbox
    from tests.docs._network_guard import RecordingTransport

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        sys.platform == "win32" or shutil.which("bash") is None,
        reason="the documented shell lines need bash",
    ),
]

TRANSCRIPTS = [block for block in BLOCKS if is_transcript(block)]

#: The transcripts at the tip: ``docs/cli.md`` and ``docs/quickstart.md``.
EXPECTED_TRANSCRIPTS = (
    "docs/cli.md:173",
    "docs/cli.md:212",
    "docs/cli.md:396",
    "docs/cli.md:406",
    "docs/cli.md:682",
    "docs/quickstart.md:343",
    "docs/quickstart.md:367",
)

_FIRST = "091aa106-fcc0-45a3-a19b-d335ad05ea45"
_SECOND = "f4620859-3dfa-4f13-8d2e-d35df62dbba4"
_EDGE = "b190dc41-9c87-4a66-9291-d70974fd2342"


@pytest.fixture(autouse=True)
def hermetic(tmp_path: Path) -> Iterator[RecordingTransport]:
    """Run every test of this module under the network guard, with a clean environment."""
    with docs_test_environment(tmp_path) as transport:
        yield transport


def test_the_in_process_guard_refuses_all_three_socket_calls(
    hermetic: RecordingTransport,
) -> None:
    """Control: under this module's autouse guard, no socket entry point reaches an address."""
    assert_guard_refuses_all_three_calls(hermetic)


def test_the_autouse_fixture_alone_guards_the_process() -> None:
    """Control: no fixture is requested here, so the guard comes from ``autouse`` alone."""
    assert_autouse_guard_is_active()


def test_the_transcripts_are_the_seven_the_tip_has() -> None:
    """Discovery finds exactly the seven transcript blocks."""
    assert sorted(block.location for block in TRANSCRIPTS) == list(EXPECTED_TRANSCRIPTS)


@pytest.mark.parametrize("block", TRANSCRIPTS, ids=[block.location for block in TRANSCRIPTS])
def test_documented_transcript_matches_its_run(
    docs_executor: BlockExecutor, block: CodeBlock
) -> None:
    """Each command's output equals the page's, ids are bound, and every bound id is found."""
    execution = docs_executor.execute(block)
    bindings = docs_executor.bindings(block)
    check_effects(block.location, execution.run, execution.spec, execution.texts, bindings)
    if re.search(UUID_PATTERN, block.body):
        assert bindings.forward, f"{block.location}: no id was bound"


def check_no_same_block_reuse(label: str, body: str) -> None:
    """No command of a transcript uses an id that an earlier command of the same block prints.

    The runner rewrites the ids a block inherits from the block it starts from, before the
    block's shell starts. It does not bind between the commands of one block, so a later
    command that names an id printed earlier on the page would run with the documented text.

    Raises:
        AssertionError: Naming the block and the command.

    """
    printed: set[str] = set()
    for command in parse_transcript(body):
        reused = sorted(set(re.findall(UUID_PATTERN, command.text)) & printed)
        assert not reused, (
            f"{label}: the command {command.text!r} uses {reused}, which an earlier command of "
            "the same block prints; the runner does not support same-block reuse of an id"
        )
        for line in command.output:
            printed.update(re.findall(UUID_PATTERN, line))


@pytest.mark.parametrize("block", TRANSCRIPTS, ids=[block.location for block in TRANSCRIPTS])
def test_no_transcript_reuses_a_printed_id_in_a_later_command(block: CodeBlock) -> None:
    """The runner binds ids across blocks only, so no transcript may need them within one."""
    check_no_same_block_reuse(block.location, block.body)


def test_a_later_command_that_names_an_earlier_printed_id_is_refused() -> None:
    """Control: a transcript whose second command uses the id the first prints fails."""
    body = (
        '$ engrava --db a.db remember "first"\n'
        f"{_FIRST}\n\n"
        f"$ engrava --db a.db link {_FIRST} {_SECOND} --type ASSOCIATED\n"
        f"{_EDGE}\n"
    )
    with pytest.raises(AssertionError, match="does not support same-block reuse") as caught:
        check_no_same_block_reuse("synthetic.md:1", body)
    assert str(caught.value).startswith("synthetic.md:1")
    clean = body.replace(f"link {_FIRST}", "link x")
    check_no_same_block_reuse("synthetic.md:1", clean)


# ---------------------------------------------------------------------------
# Streams
# ---------------------------------------------------------------------------

_REFUSAL = (
    "Database schema is at version 11; this engrava build's head version is 22. "
    "Run 'engrava migrate' before running 'gc' on it."
)


@dataclass(frozen=True)
class Promise:
    """A sentence of the page that says which stream carries something.

    Attributes:
        fragment: The words of the page (white space joined to single spaces), verbatim.
        stream: The stream word the fragment names, ``stderr`` or ``stdout``.
        about: ``message`` for the stream the message goes to, ``empty`` for a stream the
            page says carries nothing.

    """

    fragment: str
    stream: str
    about: str


@dataclass(frozen=True)
class Channel:
    """A stream promise of a page: where one command's message goes.

    Attributes:
        rel: The page.
        anchor: The block's anchor.
        stderr: A line the command writes to stderr.
        stdout: ``None`` when stdout must be empty, ``"uuid"`` for one UUID line.
        promises: The sentences of the page the expectations rest on.

    """

    rel: str
    anchor: str
    stderr: str
    stdout: str | None
    promises: tuple[Promise, ...] = ()


CHANNELS = (
    Channel(
        "docs/cli.md",
        "engrava --db old.db gc",
        _REFUSAL,
        None,
        (
            Promise("A refusal is a plain message on stderr", "stderr", "message"),
            Promise("and nothing on stdout", "stdout", "empty"),
        ),
    ),
    Channel(
        "docs/cli.md",
        'engrava --db new.db remember "first thought"',
        "Created database: new.db",
        "uuid",
        (Promise("printing the path to stderr", "stderr", "message"),),
    ),
    Channel(
        "docs/quickstart.md",
        'remember "User prefers concise answers"',
        "Created database: my_thoughts.db",
        "uuid",
        (Promise("(and says so on stderr)", "stderr", "message"),),
    ),
)

#: The stream every message of the three channels goes to.
MESSAGE_STREAM = "stderr"


def check_channels(
    label: str, channel: Channel, sandbox: Sandbox, stdout: str, stderr: str
) -> None:
    """The message is on stderr and not on stdout, and stdout holds only what the page says.

    An empty stream is compared with the empty string exactly: a stream holding only a newline
    is not empty.
    """
    stdout, stderr = unmap_text(sandbox, stdout), unmap_text(sandbox, stderr)
    out_lines = stdout.splitlines()
    err_lines = [line.rstrip() for line in stderr.splitlines()]
    assert channel.stderr in err_lines, (
        f"{label}: {channel.stderr!r} is not on stderr; stderr was {err_lines!r}"
    )
    assert channel.stderr not in [line.rstrip() for line in out_lines], (
        f"{label}: {channel.stderr!r} is on stdout"
    )
    if channel.stdout is None:
        assert stdout == "", f"{label}: stdout is not empty: {stdout!r}"
    else:
        assert len(out_lines) == 1, f"{label}: stdout holds {len(out_lines)} lines: {out_lines!r}"
        assert re.fullmatch(UUID_PATTERN, out_lines[0]), f"{label}: stdout is {out_lines[0]!r}"
        assert stdout == out_lines[0] + "\n", f"{label}: stdout is not exactly the id: {stdout!r}"


def check_promises(root: Path, channel: Channel) -> None:
    """The page sentences that name the streams say what the channel check expects.

    Each fragment must still be on the page, and name the stream the check expects: the stream
    of the message, or a stream the check requires to be empty. A prose change that moves the
    message to another stream fails here, not silently.

    Raises:
        AssertionError: Naming the page.

    """
    text = " ".join((root / channel.rel).read_text(encoding="utf-8").split())
    for promise in channel.promises:
        where = f"{channel.rel}: {promise.fragment!r}"
        assert promise.fragment in text, f"{where} is no longer on the page"
        named = re.findall(r"\bstd(?:err|out)\b", promise.fragment)
        assert named == [promise.stream], f"{where} names {named}, not {promise.stream}"
        if promise.about == "message":
            assert promise.stream == MESSAGE_STREAM, (
                f"{where}: the check expects the message on {MESSAGE_STREAM}, the page says "
                f"{promise.stream}"
            )
        else:
            assert promise.stream == "stdout", f"{where}: only stdout is promised empty"
            assert channel.stdout is None, (
                f"{where}: the page promises an empty {promise.stream}, the check expects "
                f"{channel.stdout!r}"
            )


def _run_channel(
    executor: BlockExecutor, channel: Channel, standin: str | None = None
) -> tuple[str, Sandbox, str, str]:
    block = locate(BLOCKS, channel.rel, channel.anchor)
    sandbox, bindings, _spec = executor.fresh_start(block)
    if standin is not None:
        install_cli_standin(sandbox, standin)
    texts = line_texts(block)
    prepared = prepare_lines(texts, sandbox, label=block.location, rewrite=bindings.forward)
    result = run_line_streams(sandbox, prepared[0], label=block.location)
    return block.location, sandbox, result.output, result.stderr


@pytest.mark.parametrize("channel", CHANNELS, ids=[c.rel + ":" + c.anchor[:24] for c in CHANNELS])
def test_the_page_promises_hold_for_the_streams(
    docs_executor: BlockExecutor, channel: Channel
) -> None:
    """A refusal and a creation notice are on stderr; stdout holds only what the page says."""
    label, sandbox, stdout, stderr = _run_channel(docs_executor, channel)
    check_channels(label, channel, sandbox, stdout, stderr)


@pytest.mark.parametrize("channel", CHANNELS, ids=[c.rel + ":" + c.anchor[:24] for c in CHANNELS])
def test_the_page_prose_names_the_streams_the_check_expects(channel: Channel) -> None:
    """The sentences that say which stream carries the message agree with the channel check."""
    check_promises(REPO_ROOT, channel)


@pytest.mark.parametrize("channel", CHANNELS, ids=[c.rel + ":" + c.anchor[:24] for c in CHANNELS])
def test_a_prose_change_of_the_stream_fails(channel: Channel, tmp_path: Path) -> None:
    """Control: a copy of the page that says ``stdout`` where it says ``stderr`` fails."""
    root = copy_pages(tmp_path / "pages", (channel.rel,))
    for promise in channel.promises:
        if promise.stream == "stderr":
            edit_page(
                root,
                channel.rel,
                promise.fragment,
                promise.fragment.replace("stderr", "stdout"),
            )
    with pytest.raises(AssertionError, match=r"names \['stdout'\]|is no longer on the page"):
        check_promises(root, channel)


def test_an_unclean_empty_stdout_is_not_empty(docs_executor: BlockExecutor) -> None:
    """Control: a refusal whose stdout is a lone newline fails the exact empty-stream check."""
    channel = CHANNELS[0]
    label, sandbox, _stdout, stderr = _run_channel(docs_executor, channel)
    with pytest.raises(AssertionError, match="stdout is not empty"):
        check_channels(label, channel, sandbox, "\n", stderr)


@pytest.mark.parametrize("channel", CHANNELS, ids=[c.rel + ":" + c.anchor[:24] for c in CHANNELS])
def test_a_message_on_the_other_stream_fails_the_channel_assertion(
    docs_executor: BlockExecutor, channel: Channel
) -> None:
    """Control: a stand-in that prints the message on stdout fails, at each of the three."""
    body = f"echo {_quote(channel.stderr)}\n"
    if channel.stdout is not None:
        body += "echo aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa\n"
    label, sandbox, stdout, stderr = _run_channel(docs_executor, channel, body)
    with pytest.raises(AssertionError, match=r"is on stdout|is not on stderr"):
        check_channels(label, channel, sandbox, stdout, stderr)


def _quote(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


# ---------------------------------------------------------------------------
# Controls: a transcript that must fail
# ---------------------------------------------------------------------------


def _edited_transcript(block: CodeBlock, old: str, new: str) -> str:
    assert block.body.count(old) == 1, f"{old!r} is in the block {block.body.count(old)} times"
    return block.body.replace(old, new)


def test_one_changed_character_of_an_output_line_fails(docs_executor: BlockExecutor) -> None:
    """Control: a copy of ``docs/quickstart.md:343`` with one character changed fails there."""
    block = locate(BLOCKS, "docs/quickstart.md", '"User prefers concise answers"')
    run = docs_executor.execute(block).run
    compare_transcript(block.location, block.body, run)
    edited = _edited_transcript(
        block,
        "0.5142857142857143  User prefers concise answers",
        "0.5142857142857143  User prefers concise answerz",
    )
    with pytest.raises(AssertionError, match="output line 3") as caught:
        compare_transcript(block.location, edited, run)
    assert block.location in str(caught.value)
    assert "recall" in str(caught.value)


def _assert_every_reader_refuses(
    docs_executor: BlockExecutor, block: CodeBlock, edited: str, refusal: str
) -> None:
    """The real block passes; the edited copy is refused by the checker, the run and the compare."""
    run = docs_executor.execute(block).run
    compare_transcript(block.location, block.body, run)
    copy = replace(block, body=edited)
    assert [error.message for error in block_invocation_errors(copy)] == [refusal]
    with pytest.raises(AssertionError, match=re.escape(refusal)):
        line_texts(copy)
    with pytest.raises(AssertionError, match=re.escape(refusal)):
        compare_transcript(block.location, edited, run)


@pytest.mark.parametrize(
    ("lead", "refusal"),
    [
        pytest.param("\u00a0$ engrava nosuchcommand", "output before the first prompt", id="nbsp"),
        pytest.param(
            "\u2028$ engrava nosuchcommand",
            "a line boundary other than a newline ('\\u2028')",
            id="line-separator",
        ),
        pytest.param("some text", "output before the first prompt", id="text"),
    ],
)
def test_a_line_before_the_first_prompt_is_refused(
    docs_executor: BlockExecutor, lead: str, refusal: str
) -> None:
    """Control: a line above ``docs/cli.md``'s first prompt is refused, not skipped.

    No command printed it, so neither the command reader nor the transcript reader may drop it.
    """
    block = locate(BLOCKS, "docs/cli.md", "missing.db recall")
    edited = f"{lead}\n{block.body}"
    _assert_every_reader_refuses(docs_executor, block, edited, refusal)


@pytest.mark.parametrize(
    "boundary",
    ["\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"],
    ids=["CR", "VT", "FF", "FS", "GS", "RS", "NEL", "LS", "PS"],
)
@pytest.mark.parametrize(
    "line", ["Created database: new.db", '$ engrava --db new.db remember "first thought"']
)
def test_a_line_boundary_other_than_a_newline_is_refused(
    docs_executor: BlockExecutor, line: str, boundary: str
) -> None:
    """Control: a boundary ``str.splitlines`` knows, before a newline of ``docs/cli.md:396``.

    The captured output is split by ``str.splitlines``, the page on newlines only: such a
    character would split the two sides differently, in an output line or in a command line.
    """
    block = locate(BLOCKS, "docs/cli.md", '"first thought"')
    edited = _edited_transcript(block, f"{line}\n", f"{line}{boundary}\n")
    refusal = f"a line boundary other than a newline ({boundary!a})"
    _assert_every_reader_refuses(docs_executor, block, edited, refusal)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param("$ echo $?\n3", "$ echo $?\n3\n\u00a0$ engrava nosuch", id="after-the-last"),
        pytest.param(
            "missing.db\n$ echo", "missing.db\n\u00a0$ engrava nosuch\n$ echo", id="between"
        ),
    ],
)
def test_a_prompt_behind_a_no_break_space_is_refused(
    docs_executor: BlockExecutor, old: str, new: str
) -> None:
    """Control: ``\\u00a0$ ...`` in ``docs/cli.md:406`` is refused by every reader.

    A no-break space is no Bash blank, so the line is no prompt; a reader of the page still sees
    one, so it may be neither run nor compared as output.
    """
    block = locate(BLOCKS, "docs/cli.md", "missing.db recall")
    edited = _edited_transcript(block, old, new)
    refusal = "a prompt behind a character that is no Bash blank"
    _assert_every_reader_refuses(docs_executor, block, edited, refusal)


def test_a_second_distinct_uuid_published_as_the_first_fails(docs_executor: BlockExecutor) -> None:
    """Control: the second memory's id, published as the first memory's, is not matched by shape."""
    block = locate(BLOCKS, "docs/quickstart.md", '"User prefers concise answers"')
    run = docs_executor.execute(block).run
    edited = _edited_transcript(block, f"{_SECOND}\n\n$ engrava", f"{_FIRST}\n\n$ engrava")
    with pytest.raises(
        AssertionError, match=r"two different documented ids|was bound to"
    ) as caught:
        compare_transcript(block.location, edited, run)
    assert block.location in str(caught.value)


def test_a_reused_uuid_published_wrong_fails(docs_executor: BlockExecutor) -> None:
    """Control: a later output that shows the other memory's id where the first one is printed."""
    block = locate(BLOCKS, "docs/quickstart.md", '"User prefers concise answers"')
    run = docs_executor.execute(block).run
    edited = _edited_transcript(
        block, f"{_FIRST}  0.5142857142857143", f"{_SECOND}  0.5142857142857143"
    )
    with pytest.raises(AssertionError, match="was bound to") as caught:
        compare_transcript(block.location, edited, run)
    assert block.location in str(caught.value)
    assert "recall" in str(caught.value)


@pytest.mark.parametrize(
    ("documented", "printed", "passes"),
    [
        pytest.param("alpha\n\nbeta", "alpha\n\nbeta\n", True, id="interior-blank-kept"),
        pytest.param("alpha\nbeta", "alpha\n\nbeta\n", False, id="interior-blank-missing"),
        pytest.param("alpha\n\ngamma", "alpha\n\nbeta\n", False, id="differs-after-the-blank"),
        pytest.param(
            "alpha\n\nbeta\n\n", "alpha\n\nbeta\n\n\n", True, id="trailing-blanks-dropped"
        ),
    ],
)
def test_an_interior_blank_line_is_part_of_the_output(
    documented: str, printed: str, passes: bool
) -> None:
    """Control: output is read to the next prompt, so a blank line inside it counts."""
    body = f"$ engrava --db engrava.db info\n{documented}\n$ echo $?\n0\n"
    [command, _] = parse_transcript(body)
    if passes:
        compare_output("synthetic.md:1", command, printed, Bindings())
        return
    with pytest.raises(AssertionError, match=r"synthetic\.md:1"):
        compare_output("synthetic.md:1", command, printed, Bindings())


def test_interior_spacing_and_trailing_padding(docs_executor: BlockExecutor) -> None:
    """Trailing padding is ignored, and the score and separators are compared exactly."""
    command = DocumentedCommand("engrava x", ("a  b   0.5142857142857143",))
    compare_output("synthetic.md:1", command, "a  b   0.5142857142857143   \n", Bindings())
    for wrong in (
        "a b   0.5142857142857143",
        "a  b   0.5142857142857144",
        "a  b   0.5142857142857143 .",
    ):
        with pytest.raises(AssertionError, match=r"synthetic\.md:1"):
            compare_output("synthetic.md:1", command, wrong + "\n", Bindings())


# --- ids that are bound, then looked up -------------------------------------

_A = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
_B = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
_C = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
_E = "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee"

_LINK = f"engrava --db my_thoughts.db link {_FIRST} {_SECOND} --type ASSOCIATED --weight 0.8"
_EDGE_BODY = f"$ {_LINK}\n{_EDGE}\n"
_EDGE_EFFECT = Effect(
    _LINK,
    "bound-edge",
    ("my_thoughts.db",),
    arg=(_EDGE, _FIRST, _SECOND, "ASSOCIATED", "0.8"),
)
_THOUGHT_BODY = (
    '$ engrava --db my_thoughts.db remember "first thought"\n'
    f"Created database: my_thoughts.db\n{_FIRST}\n"
)
_THOUGHT_EFFECT = Effect(
    'engrava --db my_thoughts.db remember "first thought"',
    "bound-thought",
    ("my_thoughts.db",),
    arg=(_FIRST, "first thought"),
)


def _transcript_run(
    template: Path,
    tmp_path: Path,
    body: str,
    printed: str,
    effects: list[Effect],
    *,
    seeds: list[Seed],
    edges: Sequence[tuple[str, EdgeRecord]] = (),
) -> tuple[BlockRun, list[str]]:
    """Run a one-command synthetic transcript whose command is a stand-in printing ``printed``."""
    sandbox = synthetic_sandbox(tmp_path / "sandbox", template=template)
    seed_records(sandbox, seeds, edges)
    install_cli_standin(sandbox, printed)
    texts = line_texts(CodeBlock(path=tmp_path, rel="synthetic.md", start_line=1, body=body))
    run, _ = run_with_effects(sandbox, texts, effects)
    return run, texts


def _check_transcript(
    run: BlockRun, texts: list[str], body: str, effects: list[Effect], bound: Bindings
) -> None:
    from tests.docs._docs_checks import BlockSpec

    bindings = compare_transcript("synthetic.md:1", body, run, bound)
    spec = BlockSpec("synthetic.md", "", "", effects=tuple(effects))
    check_effects("synthetic.md:1", run, spec, texts, bindings)


def _linked() -> Bindings:
    return Bindings({_FIRST: _A, _SECOND: _B}, {_A: _FIRST, _B: _SECOND})


def _edge(
    source: str, target: str, *, weight: float = 0.8, edge_type: EdgeType | None = None
) -> tuple[str, EdgeRecord]:
    options = {} if edge_type is None else {"edge_type": edge_type}
    return ("my_thoughts.db", link_thoughts(_E, source, target, weight=weight, **options))


_ENDPOINTS = [Seed("my_thoughts.db", _A, "first"), Seed("my_thoughts.db", _B, "second")]


def test_the_edge_lookup_accepts_the_real_edge(docs_template: Path, tmp_path: Path) -> None:
    """Control: the printed id of an ``ASSOCIATED`` edge of weight 0.8 between the two passes."""
    run, texts = _transcript_run(
        docs_template,
        tmp_path,
        _EDGE_BODY,
        f"echo {_E}",
        [_EDGE_EFFECT],
        seeds=_ENDPOINTS,
        edges=[_edge(_A, _B)],
    )
    _check_transcript(run, texts, _EDGE_BODY, [_EDGE_EFFECT], _linked())


@pytest.mark.parametrize(
    ("edges", "printed_id", "fragment"),
    [
        pytest.param([], _C, "is not an edge", id="unrelated-thought"),
        pytest.param([("reversed",)], _E, "the edge runs", id="reversed-endpoints"),
        pytest.param([("weight",)], _E, "weight", id="other-weight"),
        pytest.param([("type",)], _E, "the type", id="other-type"),
    ],
)
def test_the_edge_lookup_checks_the_edge_and_not_just_an_id(
    docs_template: Path, tmp_path: Path, edges: list[tuple[str]], printed_id: str, fragment: str
) -> None:
    """Control: an id that is not the documented edge fails at the id lookup.

    The printed id is an unrelated thought, or a real edge with the endpoints reversed, with
    another weight, or with the expected endpoints and weight but another type.
    """
    from engrava import EdgeType

    real = {
        "reversed": _edge(_B, _A),
        "weight": _edge(_A, _B, weight=0.5),
        "type": _edge(_A, _B, edge_type=EdgeType.DEPENDS_ON),
    }
    seeds = [*_ENDPOINTS, Seed("my_thoughts.db", _C, "unrelated")]
    run, texts = _transcript_run(
        docs_template,
        tmp_path,
        _EDGE_BODY,
        f"echo {printed_id}",
        [_EDGE_EFFECT],
        seeds=seeds,
        edges=[real[kind[0]] for kind in edges],
    )
    with pytest.raises(AssertionError, match=f"id lookup: .*{fragment}") as caught:
        _check_transcript(run, texts, _EDGE_BODY, [_EDGE_EFFECT], _linked())
    assert "synthetic.md:1" in str(caught.value)


def test_the_thought_lookup_checks_the_content(docs_template: Path, tmp_path: Path) -> None:
    """Control: ``docs/cli.md:396``'s shape, printing the id of a thought with other content, fails.

    The same transcript, printing a thought that says ``first thought``, passes.
    """
    notice = "echo 'Created database: my_thoughts.db' >&2\n"
    for content, passes in (("first thought", True), ("other content", False)):
        run, texts = _transcript_run(
            docs_template,
            tmp_path / content.replace(" ", "-"),
            _THOUGHT_BODY,
            f"{notice}echo {_A}",
            [_THOUGHT_EFFECT],
            seeds=[Seed("my_thoughts.db", _A, content)],
        )
        if passes:
            _check_transcript(run, texts, _THOUGHT_BODY, [_THOUGHT_EFFECT], Bindings())
            continue
        with pytest.raises(AssertionError, match=r"id lookup: .*other content"):
            _check_transcript(run, texts, _THOUGHT_BODY, [_THOUGHT_EFFECT], Bindings())


def test_a_caller_chosen_id_where_the_page_shows_a_uuid_fails_at_the_binding(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a real thought id that is not UUID-shaped is not bound to a documented UUID."""
    notice = "echo 'Created database: my_thoughts.db' >&2\n"
    run, _ = _transcript_run(
        docs_template,
        tmp_path,
        _THOUGHT_BODY,
        f"{notice}echo seed-alpha",
        [_THOUGHT_EFFECT],
        seeds=[],
    )
    with pytest.raises(AssertionError, match="not UUID-shaped"):
        compare_transcript("synthetic.md:1", _THOUGHT_BODY, run)


# --- the order of the two streams -------------------------------------------

_ORDER_COMMAND = "$ engrava --db engrava.db info\n{}\n"
_STANDIN_ORDER = "echo one\necho two >&2\necho three"


def test_stdout_then_stderr_then_stdout_is_compared_in_the_order_written(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: one command writing to stdout, stderr, stdout matches only in that order."""
    sandbox = synthetic_sandbox(tmp_path / "sandbox", template=docs_template)
    install_cli_standin(sandbox, _STANDIN_ORDER)
    run, _ = run_with_effects(sandbox, ["engrava --db engrava.db info"], [])
    right = _ORDER_COMMAND.format("one\ntwo\nthree")
    compare_transcript("synthetic.md:1", right, run)
    wrong = _ORDER_COMMAND.format("one\nthree\ntwo")
    with pytest.raises(AssertionError, match="output line 2"):
        compare_transcript("synthetic.md:1", wrong, run)
