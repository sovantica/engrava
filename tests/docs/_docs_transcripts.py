"""Compare a documented session transcript with what its commands printed.

A transcript block shows typed commands (a ``$ `` prompt marks each) with the output they
print. :func:`parse_transcript` reads the documented output of each command: everything up
to the next prompt or the end of the block, without trailing blank lines. An interior blank
line is part of the output.

:func:`compare_transcript` compares each command's documented lines with its captured
lines, in order, after trailing whitespace is removed from each line (the CLI pads table
lines). Interior spacing, the score and the separators are compared exactly. A UUID in the
documentation is not a wildcard: the first time a documented UUID appears it binds to the
UUID the program printed at that position, afterwards it must match the same one, and two
different documented UUIDs bind to two different actual UUIDs. A token binds only when it
has the UUID form, and so must its counterpart.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from tests.docs.test_docs_shell_examples import (
    _command_line_candidates,
    fence_lines,
    prompt_command,
)

if TYPE_CHECKING:
    from tests.docs._docs_lines import BlockRun

UUID_PATTERN = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_UUID_RE = re.compile(UUID_PATTERN)
_WORD = r"(\S+)"


@dataclass
class Bindings:
    """The documented-to-actual UUID bindings of a transcript, and of the blocks it chains to."""

    forward: dict[str, str] = field(default_factory=dict)
    backward: dict[str, str] = field(default_factory=dict)

    def bind(self, documented: str, actual: str) -> str | None:
        """Bind one pair; return what is wrong with it, or ``None``."""
        if documented in self.forward and self.forward[documented] != actual:
            return (
                f"the documented id {documented} was bound to {self.forward[documented]}, "
                f"and is published again where the program printed {actual}"
            )
        if actual in self.backward and self.backward[actual] != documented:
            return (
                f"two different documented ids ({self.backward[actual]} and {documented}) "
                f"would be bound to the one printed id {actual}"
            )
        self.forward[documented] = actual
        self.backward[actual] = documented
        return None

    def rewrite(self, text: str) -> str:
        """Replace every bound documented UUID in ``text`` by the actual one."""
        for documented, actual in self.forward.items():
            text = text.replace(documented, actual)
        return text


@dataclass(frozen=True)
class DocumentedCommand:
    """One typed command and the output the page shows for it."""

    text: str
    output: tuple[str, ...]


def parse_transcript(body: str) -> list[DocumentedCommand]:
    """Split a transcript block into its commands and their documented output.

    A line is a prompt by the same rule the command reader uses (:func:`prompt_command`), so
    a line it reads as output is output here too, and is compared.

    Raises:
        AssertionError: For a line the reader refuses: an empty prompt, output before the first
            prompt, or a line the page and the captured output would split differently.

    """
    candidates = _command_line_candidates(body)
    refused = [c for c in candidates if c.refusal is not None]
    assert not refused, "transcript lines refused: " + "; ".join(
        f"{c.refusal}: {c.display!r}" for c in refused
    )
    raw = fence_lines(body)
    commands: list[DocumentedCommand] = []
    position = 0
    for candidate in candidates:
        while prompt_command(raw[position]) is None:
            position += 1
        position += candidate.display.count("\n") + 1
        output: list[str] = []
        while position < len(raw) and prompt_command(raw[position]) is None:
            output.append(raw[position].rstrip())
            position += 1
        while output and not output[-1]:
            output.pop()
        commands.append(DocumentedCommand(candidate.text or "", tuple(output)))
    return commands


def _compare_line(documented: str, actual: str, bindings: Bindings) -> str | None:
    """Return what differs between one documented line and one captured line, or ``None``."""
    pieces = _UUID_RE.split(documented)
    uuids = _UUID_RE.findall(documented)
    if not uuids:
        return None if documented == actual else "the line differs"
    pattern = _WORD.join(re.escape(piece) for piece in pieces)
    match = re.fullmatch(pattern, actual)
    if match is None:
        return "the line differs"
    for documented_id, printed in zip(uuids, match.groups(), strict=True):
        if not _UUID_RE.fullmatch(printed):
            return (
                f"the printed token {printed!r} is not UUID-shaped where the page shows "
                f"{documented_id}"
            )
        problem = bindings.bind(documented_id, printed)
        if problem is not None:
            return problem
    return None


def compare_output(
    label: str,
    command: DocumentedCommand,
    captured: str,
    bindings: Bindings,
) -> None:
    """Compare one command's documented output with its captured output, line for line.

    Raises:
        AssertionError: Naming the block, the command and the first differing line.

    """
    actual = [line.rstrip() for line in captured.splitlines()]
    while actual and not actual[-1]:
        actual.pop()
    where = f"{label}: command {command.text!r}"
    for number, documented in enumerate(command.output):
        assert number < len(actual), (
            f"{where}: the page shows output line {number + 1} ({documented!r}), "
            f"the program printed only {len(actual)} lines"
        )
        problem = _compare_line(documented, actual[number], bindings)
        assert problem is None, (
            f"{where}: output line {number + 1}: {problem}\n"
            f"  page:    {documented!r}\n  printed: {actual[number]!r}"
        )
    assert len(actual) == len(command.output), (
        f"{where}: the program printed {len(actual)} lines, the page shows {len(command.output)}; "
        f"the first extra line is {actual[len(command.output)]!r}"
    )


def compare_transcript(
    label: str,
    body: str,
    run: BlockRun,
    bindings: Bindings | None = None,
) -> Bindings:
    """Compare every command of a transcript block with the run's captured output.

    Args:
        label: The block's location.
        body: The block's text.
        run: The finished run of the block.
        bindings: Bindings carried over from the block this one starts from.

    Returns:
        The bindings, extended by this block.

    """
    bindings = bindings if bindings is not None else Bindings()
    commands = parse_transcript(body)
    assert len(commands) == len(run.lines), (
        f"{label}: the page shows {len(commands)} commands, the run has {len(run.lines)} lines"
    )
    for command, result in zip(commands, run.lines, strict=True):
        compare_output(label, command, run.unmap(result.output), bindings)
    return bindings


def _checked_thought_id(label: str, role: str, line: str) -> str:
    """Return the id a complete line holds, which must be a version-4 UUID.

    The line is the raw one, without its line terminator, and nothing is dropped from it: the
    whole line must match ``UUID_PATTERN`` (lower case, no prefix, no suffix, no padding), and
    the id must be version 4, which is what ``remember`` generates.

    Raises:
        AssertionError: Naming the block and the role (``documented`` or ``printed``).

    """
    text = line
    assert re.fullmatch(UUID_PATTERN, text) is not None, (
        f"{label}: the {role} id line {line!r} is not a UUID (UUID_PATTERN)"
    )
    version = uuid.UUID(text).version
    assert version == 4, f"{label}: the {role} id {text} is a version {version} UUID, not 4"
    return text


def bind_thought_id(
    label: str, documented_line: str, printed_line: str, bindings: Bindings
) -> None:
    """Bind the id a page shows to the id the command that printed it printed.

    Both raw lines (no line terminator, nothing trimmed) are checked first: each must be a
    version-4 UUID. Then the pair is
    bound as for a transcript, so a documented id cannot stand for two printed ids, nor two
    documented ids for one printed id.

    Raises:
        AssertionError: For a line that is not a version-4 UUID, or a pair that does not bind.

    """
    documented = _checked_thought_id(label, "documented", documented_line)
    printed = _checked_thought_id(label, "printed", printed_line)
    problem = bindings.bind(documented, printed)
    assert problem is None, f"{label}: {problem}"
