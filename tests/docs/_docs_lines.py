"""Check a documented bash block before it runs, then run it as one shell process.

:func:`prepare_lines` is the static half, and it is deliberately narrow. Shell and option syntax
are too large to predict, and every prediction that differs from what Bash or Click does is a
hole. So the static half is a grammar that accepts only the forms the pages use, and refuses
everything else before anything runs. Containment is not left to it: where the consumer runs,
the write guard of ``_network_guard`` refuses a write outside the sandbox in every Python
process of the sandbox, and the script that :func:`run_lines` writes checks ``pwd -P`` after
every ``cd``.

The grammar, derived from the 80 lines of the 36 documented blocks, is, for one line:

* a comment (``#`` to the end) is dropped; a line of nothing else is accepted;
* ``engrava`` with words after it, or the launcher form ``uvx --from engrava engrava`` with
  words after it (the README's; it runs the same command, and no other ``uvx`` word sequence
  is accepted), where each word is one of: a long option ``--name`` or
  ``--name=value`` (lower case, digits and ``-``); the short options ``-o`` and ``-i`` followed
  by a separate value (an attached value such as ``-oX``, any other short option, ``--`` and
  ``-1`` are refused); the single word ``-`` (standard input); or a value or positional word,
  which is any word that does not begin with ``-``. The path options ``--db``, ``--config``,
  ``-o``, ``-i`` take a path, which must resolve inside the sandbox, as must any positional
  word that looks like a path. Without ``--db`` the database is ``ENGRAVA_DB`` or
  ``engrava.db``, and must resolve inside the sandbox too;
* the same, in either form, preceded by exactly one assignment, ``ENGRAVA_DISABLE_EXTENSIONS=1``
  (no other name, no other value, no second assignment);
* ``export ENGRAVA_DB=<path>``, alone, with the path inside the sandbox;
* ``echo $?`` alone;
* ``echo WORD | engrava ...``, the one pipeline (``WORD`` is one word, not an option; the
  consumer may use the ``uvx`` launcher form).

No other command word, no ``!``, no list of assignments, no ``;``, ``&&``, ``||`` or ``&``, no
redirection of any kind (not even to ``/dev/null``, which the pages do not use), no command or
process substitution, no backslash outside single quotes and no ANSI-C or locale quote. A
control that needs more asks for it by name: ``SYNTHETIC_COMMANDS`` adds ``cd`` (one literal
word, as the whole line), ``printf`` (no ``-v``), ``test``, ``true`` and ``false``, and a control
that runs the sandbox ``python`` adds that word. No documented line uses any of them.

:func:`run_lines` is the dynamic half. The lines become one ``bash`` script, so ``cd``,
``export`` and ``$?`` carry from line to line as they would for a reader typing them into
one shell. After each line the script prints a marker token and the line's exit status,
then restores the status. Where a recorder is registered for a line, the script runs it
right after that line, before the next one, through the sandbox ``python``.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from tests.docs._docs_sandbox import (
    DEFAULT_TIMEOUT,
    ProcessResult,
    Sandbox,
    build_environment,
    run_process,
)
from tests.docs.test_docs_shell_examples import BASH_BLANKS, _Token, _tokenize_shell_line

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

#: A token no documentation page contains; a test checks that against every page.
LINE_MARKER = "@@docs-line-end-5d1c9e@@"

#: The command words a documented line may start a segment with: the four the pages use.
#: ``uvx`` is allowed only as the exact launcher form :data:`UVX_ENGRAVA_PREFIX`.
ALLOWED_COMMANDS: frozenset[str] = frozenset({"engrava", "echo", "export", "uvx"})

#: The one ``uvx`` form a line may use: it runs the package under test with the words after it.
UVX_ENGRAVA_PREFIX: tuple[str, ...] = ("uvx", "--from", "engrava", "engrava")

#: What a control may start a segment with: the documented words, and the few more that the
#: carry-over of ``cd``, ``export`` and the exit status needs. No documented line uses them.
SYNTHETIC_COMMANDS: frozenset[str] = ALLOWED_COMMANDS | {"cd", "printf", "test", "true", "false"}

_NESTED_COMMAND_MARKS = ("$(", "`", "<(", ">(")
_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")

#: The one form of ``cd`` a line may use: ``cd`` and a single literal word, as the whole line.
#: No quote, escape, ``!``, ``--``, option, expansion, ``~`` or second word: anything else is a
#: form on which the check and Bash could disagree about where the block goes next.
_CD_RE = re.compile(r"cd[ \t]+(?P<operand>[A-Za-z0-9_./][A-Za-z0-9_./+@%,=-]*)")
_MARKER_RE = re.compile(rf"\n{re.escape(LINE_MARKER)} (\d+)\n")
_BASH = "/usr/bin/bash"


class BlockRejectedError(AssertionError):
    """A block the runner refuses to start; nothing ran."""


class BlockTimeoutError(AssertionError):
    """A block whose process group outlived its timeout and was killed.

    Attributes:
        result: What the runner saw, including the process-group id.

    """

    def __init__(self, message: str, result: ProcessResult) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class PreparedLine:
    """A documented line and the text that runs: the same, with the ``/data/`` prefix mapped.

    Attributes:
        text: The line as the page has it.
        mapped: The text that runs: the line with the documented absolute prefix replaced by
            the directory it is mapped to, and nothing else changed, so Bash applies its own
            rules to every operand.
        stops_on_failure: Whether the line is a ``cd``. A ``cd`` that fails ends the script
            at its marker, and after one that succeeds the script checks that ``pwd -P`` is
            inside the sandbox and ends with status 97 if it is not.

    """

    text: str
    mapped: str
    stops_on_failure: bool = False


@dataclass(frozen=True)
class Recorder:
    """A state recorder that runs right after one line.

    Attributes:
        line: Index of the line it follows.
        name: What it records, for the order assertion.
        dbs: Database files to dump, relative to the sandbox.
        files: Snapshot or export files whose thought ids are listed, relative to the sandbox.
        clear_before: Files removed before the line runs, so an existing one cannot pass.
        always: Run after a failing line too (a refusal that must leave the data alone).
        when: ``after`` (the default) or ``before``: a state to compare the later one with.

    """

    line: int
    name: str
    dbs: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    clear_before: tuple[str, ...] = ()
    always: bool = False
    when: str = "after"


def log_name(recorder: Recorder) -> str:
    """The name a recorder writes in its log: its own, and ``:before`` for an earlier state."""
    return f"{recorder.name}:before" if recorder.when == "before" else recorder.name


@dataclass(frozen=True)
class LineResult:
    """One line's exit status and its output, as captured (physical paths)."""

    index: int
    text: str
    exit_code: int
    output: str


@dataclass
class BlockRun:
    """Everything one block run produced."""

    label: str
    sandbox: Sandbox
    lines: list[LineResult]
    raw: str
    recorder_log: list[tuple[int, str]] = field(default_factory=list)
    states: dict[int, dict[str, object]] = field(default_factory=dict)
    states_before: dict[int, dict[str, object]] = field(default_factory=dict)
    expected_lines: int = -1

    def unmap(self, text: str) -> str:
        """Map the sandbox's physical paths back to the documented ones."""
        return unmap_text(self.sandbox, text)


def unmap_text(sandbox: Sandbox, text: str) -> str:
    """Map a sandbox's physical paths in captured output back to the documented ones.

    Mapped prefixes go back to their documented form; any other sandbox path loses its
    directory, so ``<sandbox>/engrava.db`` reads ``engrava.db``.
    """
    for prefix, physical in sandbox.mapped_prefixes:
        text = text.replace(physical, prefix)
    return text.replace(f"{sandbox.path}/", "")


# ---------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------


def _is_path_like(token: str) -> bool:
    return token.startswith(("/", "~")) or "/" in token or ".." in token.split("/")


#: Characters the shell expands: a variable, a substitution, a glob, a brace.
_EXPANSION_CHARS = frozenset("$`*?[]{}")

#: The short options the pages use; each takes a separate value, which is a path.
_SHORT_OPTIONS = frozenset({"-o", "-i"})

#: The long options whose value is a filesystem path.
_PATH_LONG_OPTIONS = frozenset({"--db", "--config", "--output", "--input"})

#: A long option: ``--name``, with an optional ``=value``.
_LONG_OPTION_RE = re.compile(r"--[a-z][a-z0-9-]*(=.*)?", re.DOTALL)


def _physical(operand: str, sandbox: Sandbox, cwd: Path) -> Path:
    """Resolve a path operand the way the line will see it: mapped, then resolved.

    Symbolic links are followed, so a link inside the sandbox that points out of it is seen.

    Raises:
        BlockRejectedError: For an operand that carries an expansion (a variable, a glob, a
            brace), and for an absolute path that is under no mapped prefix.

    """
    if any(char in _EXPANSION_CHARS for char in operand) or (
        operand.startswith("~") and operand != "~" and not operand.startswith("~/")
    ):
        message = f"the path operand {operand!r} carries a shell expansion, which is not resolved"
        raise BlockRejectedError(message)
    if operand == "~" or operand.startswith("~/"):
        operand = str(sandbox.home) + operand[1:]
    elif operand.startswith("/"):
        for prefix, physical in sandbox.mapped_prefixes:
            if operand.startswith(prefix) or operand == prefix.rstrip("/"):
                operand = physical + operand[len(prefix) :]
                break
        else:
            message = f"the absolute path {operand!r} is under no mapped prefix"
            raise BlockRejectedError(message)
    return Path(os.path.realpath(cwd / operand))


def _inside(path: Path, sandbox: Sandbox) -> bool:
    return path == sandbox.path or sandbox.path in path.parents


def _check_path(token: str, sandbox: Sandbox, cwd: Path) -> Path:
    resolved = _physical(token, sandbox, cwd)
    if not _inside(resolved, sandbox):
        message = f"the path {token!r} resolves to {resolved}, outside the sandbox"
        raise BlockRejectedError(message)
    return resolved


def _check_assignment(token: str, sandbox: Sandbox, cwd: Path) -> str | None:
    """Check ``NAME=value`` against the two assignments the pages use.

    Returns:
        The documented database path when the name is ``ENGRAVA_DB``, else ``None``.

    Raises:
        BlockRejectedError: For any other name, and for ``ENGRAVA_DISABLE_EXTENSIONS`` set
            to anything but ``1``, or ``ENGRAVA_DB`` set outside the sandbox or to a value
            that carries an expansion.

    """
    name, _, value = token.partition("=")
    if name == "ENGRAVA_DISABLE_EXTENSIONS":
        if value != "1":
            message = f"ENGRAVA_DISABLE_EXTENSIONS may only be set to 1, not {value!r}"
            raise BlockRejectedError(message)
        return None
    if name == "ENGRAVA_DB":
        _check_path(value, sandbox, cwd)
        return value
    message = f"an assignment to {name} is not allowed"
    raise BlockRejectedError(message)


def _reject_unmodelled_syntax(text: str) -> None:
    """Refuse the quoting the line tokeniser does not follow, where it could hide a path.

    The tokeniser tracks single and double quotes and nothing else. A backslash outside single
    quotes (it joins or splits words, and hides a ``..``) and an ANSI-C or locale quote
    (``$'..'``, ``$".."``) both build words the check does not see, so a line that has one is
    refused, not guessed at.

    Raises:
        BlockRejectedError: Naming the construct.

    """
    quote: str | None = None
    for position, char in enumerate(text):
        if quote == "'":
            quote = None if char == "'" else quote
            continue
        if char == "\\":
            message = "a backslash outside single quotes is not modelled by the line check"
            raise BlockRejectedError(message)
        if quote is None and char == "$" and text[position + 1 : position + 2] in {"'", '"'}:
            message = "ANSI-C and locale quoting ($'..', $\"..\") is not modelled by the line check"
            raise BlockRejectedError(message)
        if char in {"'", '"'} and quote in {None, char}:
            quote = None if quote else char


def _split_segments(tokens: Sequence[_Token]) -> tuple[list[list[str]], list[str]]:
    """Split a tokenised line at its real operators; quoted separators stay words.

    Returns:
        The segments, and the operators between them.

    """
    segments: list[list[str]] = [[]]
    operators: list[str] = []
    for piece in tokens:
        if piece.is_operator:
            operators.append(piece.text)
            segments.append([])
        else:
            segments[-1].append(piece.text)
    return segments, operators


def _path_value(
    words: Sequence[str], position: int, option: str, sandbox: Sandbox, cwd: Path
) -> str:
    """Check the separate value of a path option, and return it."""
    if position >= len(words) or (words[position].startswith("-") and words[position] != "-"):
        message = f"the option {option} needs a separate value"
        raise BlockRejectedError(message)
    value = words[position]
    if value != "-":
        _check_path(value, sandbox, cwd)
    return value


def _check_long_option(
    words: Sequence[str], position: int, word: str, sandbox: Sandbox, cwd: Path
) -> tuple[int, bool]:
    """Check a long option; return the position after it and whether it names the database."""
    if not _LONG_OPTION_RE.fullmatch(word):
        message = f"the option {word!r} is not '--name' or '--name=value'"
        raise BlockRejectedError(message)
    name, equals, value = word.partition("=")
    if name in _PATH_LONG_OPTIONS:
        if equals:
            _check_path(value, sandbox, cwd)
        else:
            _path_value(words, position, name, sandbox, cwd)
            position += 1
        return position, name == "--db"
    if equals and _is_path_like(value):
        _check_path(value, sandbox, cwd)
    return position, False


def engrava_arguments(words: Sequence[str]) -> list[str] | None:
    """Return the words after the engrava command word, or ``None`` if the segment is not one.

    A segment runs engrava when it starts with ``engrava``, or with the exact sequence
    ``uvx --from engrava engrava`` (the launcher the README shows, which the sandbox maps to
    its own ``engrava``). Every other ``uvx`` form returns ``None``.
    """
    if words and words[0] == "engrava":
        return list(words[1:])
    if list(words[: len(UVX_ENGRAVA_PREFIX)]) == list(UVX_ENGRAVA_PREFIX):
        return list(words[len(UVX_ENGRAVA_PREFIX) :])
    return None


def line_invokes_engrava(text: str) -> bool:
    """Whether some segment of a documented line runs engrava, by the rule the grammar uses.

    A segment runs engrava when its command word (after any leading assignments) is ``engrava``
    or the exact ``uvx --from engrava engrava`` sequence. A line that merely names engrava in a
    path or an assignment value (``export ENGRAVA_DB=/data/engrava.db``) does not.
    """
    segments, _ = _split_segments(_tokenize_shell_line(text))
    for words in segments:
        position = 0
        while position < len(words) and _ASSIGNMENT_RE.match(words[position]):
            position += 1
        if engrava_arguments(words[position:]) is not None:
            return True
    return False


def _check_engrava(
    words: Sequence[str], sandbox: Sandbox, cwd: Path, exported_db: str | None
) -> None:
    """Check the words after ``engrava`` against the grammar, and the paths among them.

    Raises:
        BlockRejectedError: For a short option the pages do not use, a short option with its
            value attached, a long option that is not ``--name`` or ``--name=value``, an
            option that needs a value and has none, and a path outside the sandbox.

    """
    explicit_database = False
    position = 0
    while position < len(words):
        word = words[position]
        position += 1
        if word == "-" or not word.startswith("-"):
            if word != "-" and _is_path_like(word):
                _check_path(word, sandbox, cwd)
            continue
        if word.startswith("--"):
            position, is_database = _check_long_option(words, position, word, sandbox, cwd)
            explicit_database = explicit_database or is_database
            continue
        if word in _SHORT_OPTIONS:
            _path_value(words, position, word, sandbox, cwd)
            position += 1
            continue
        message = (
            f"the short option {word!r} is not one the pages use "
            f"({', '.join(sorted(_SHORT_OPTIONS))}, each with a separate value)"
        )
        raise BlockRejectedError(message)
    if not explicit_database:
        _check_path(exported_db or "engrava.db", sandbox, cwd)


def _check_pipeline(
    segments: Sequence[Sequence[str]], sandbox: Sandbox, cwd: Path, exported_db: str | None
) -> None:
    """Check ``echo WORD | engrava ...``, the one pipeline the pages use."""
    feeder, consumer = segments
    if len(feeder) != 2 or feeder[0] != "echo" or feeder[1].startswith("-"):
        message = "a pipeline is only 'echo WORD | engrava ...'"
        raise BlockRejectedError(message)
    consumer_arguments = engrava_arguments(consumer)
    if consumer_arguments is None:
        message = "a pipeline is only 'echo WORD | engrava ...'"
        raise BlockRejectedError(message)
    _check_engrava(consumer_arguments, sandbox, cwd, exported_db)


def _check_synthetic(command: str, arguments: Sequence[str], sandbox: Sandbox, cwd: Path) -> None:
    """Check a command only a control uses (``printf``, ``test``, ``true``, ``false``)."""
    if command == "printf" and "-v" in arguments:
        message = "printf -v assigns a variable and is not allowed"
        raise BlockRejectedError(message)
    for argument in arguments:
        if argument.startswith("-"):
            _, equals, value = argument.partition("=")
            if equals and _is_path_like(value):
                _check_path(value, sandbox, cwd)
        elif _is_path_like(argument):
            _check_path(argument, sandbox, cwd)


def _check_prefix_assignment(words: Sequence[str]) -> int:
    """Check the assignments before the command; return how many words they take.

    The one assignment the pages use is ``ENGRAVA_DISABLE_EXTENSIONS=1``: its name is checked,
    and its value only because it is that assignment's. There is at most one, and a command
    follows it.
    """
    count = 0
    while count < len(words) and _ASSIGNMENT_RE.match(words[count]):
        name, _, value = words[count].partition("=")
        if name == "ENGRAVA_DISABLE_EXTENSIONS":
            if value != "1":
                message = f"ENGRAVA_DISABLE_EXTENSIONS may only be set to 1, not {value!r}"
                raise BlockRejectedError(message)
        else:
            message = f"an assignment to {name} is not allowed before a command"
            raise BlockRejectedError(message)
        count += 1
    if count > 1 or (count and count == len(words)):
        message = "only one assignment, followed by a command, is allowed on a line"
        raise BlockRejectedError(message)
    return count


def _check_cd(text: str, sandbox: Sandbox, cwd: Path) -> Path:
    """Check a ``cd`` (one literal word, as the whole line); return the directory it names."""
    form = _CD_RE.fullmatch(text.strip(BASH_BLANKS))
    if form is None:
        message = (
            "cd takes exactly one literal word as the whole line (no quote, escape, "
            "'!', option, '--' or expansion)"
        )
        raise BlockRejectedError(message)
    return _check_path(form.group("operand"), sandbox, cwd)


def _check_segment(
    text: str,
    words: Sequence[str],
    sandbox: Sandbox,
    cwd: Path,
    exported_db: str | None,
    *,
    allowed: frozenset[str],
) -> tuple[Path, str | None, bool]:
    """Check the one segment of a line; return the working directory, database and ``cd``-ness."""
    position = _check_prefix_assignment(words)
    command, arguments = words[position], list(words[position + 1 :])
    runs_engrava = engrava_arguments(words[position:])
    if command not in allowed or (command == "uvx" and runs_engrava is None):
        message = f"the command word {command!r} is not one a documented line may run"
        raise BlockRejectedError(message)
    if position and runs_engrava is None:
        message = f"an assignment before {command} is not one the pages use"
        raise BlockRejectedError(message)
    if runs_engrava is not None:
        _check_engrava(runs_engrava, sandbox, cwd, exported_db)
    elif command == "export":
        if len(arguments) != 1 or "=" not in arguments[0]:
            message = "export takes exactly one NAME=value assignment"
            raise BlockRejectedError(message)
        checked = _check_assignment(arguments[0], sandbox, cwd)
        if not arguments[0].startswith("ENGRAVA_DB="):
            message = "export takes only ENGRAVA_DB=<path>"
            raise BlockRejectedError(message)
        return cwd, checked, False
    elif command == "echo":
        if arguments != ["$?"]:
            message = "echo is only 'echo $?' or the first part of 'echo WORD | engrava ...'"
            raise BlockRejectedError(message)
    elif command == "cd":
        return _check_cd(text, sandbox, cwd), exported_db, True
    else:
        _check_synthetic(command, arguments, sandbox, cwd)
    return cwd, exported_db, False


def _check_line(
    text: str,
    sandbox: Sandbox,
    cwd: Path,
    exported_db: str | None,
    allowed: frozenset[str],
) -> tuple[Path, str | None, bool]:
    """Check one line against the grammar; return the working directory, database and ``cd``-ness.

    The grammar is the one in the module docstring: only the forms the pages use. Anything
    else is refused before the block runs, because a prediction of what Bash and Click will
    do with a form the pages do not use is a prediction that can be wrong. What the line
    then does is contained where it runs (the write guard, the check after ``cd``).
    """
    for mark in _NESTED_COMMAND_MARKS:
        if mark in text:
            message = f"command or process substitution ({mark!r}) is not allowed"
            raise BlockRejectedError(message)
    _reject_unmodelled_syntax(text)
    try:
        tokens = _tokenize_shell_line(text)
    except ValueError as exc:
        message = f"does not tokenise as shell input ({exc})"
        raise BlockRejectedError(message) from None
    if not tokens:
        return cwd, exported_db, False
    segments, operators = _split_segments(tokens)
    if len(segments) == 2 and operators == ["|"]:
        _check_pipeline(segments, sandbox, cwd, exported_db)
        return cwd, exported_db, False
    if len(segments) > 1:
        message = "a line with more than one segment is not one the pages use"
        raise BlockRejectedError(message)
    return _check_segment(text, segments[0], sandbox, cwd, exported_db, allowed=allowed)


def _quote_state_before(text: str, position: int) -> str:
    """Return the quote the shell is in at ``position``: ``""``, ``"'"`` or ``'"'``.

    A line the check accepts has no backslash outside single quotes, so the two quote
    characters are all there is to follow.
    """
    state = ""
    for char in text[:position]:
        if state == "":
            state = char if char in {"'", '"'} else ""
        elif char == state:
            state = ""
    return state


def _render_physical(physical: str, state: str) -> str:
    """Write a physical path so that, inserted where the shell is in ``state``, it is one word.

    Outside quotes it is shell-quoted. Inside single quotes only the single quote needs help
    (close, escaped quote, reopen), and inside double quotes the four characters the shell still
    reads there (``\\``, ``$``, ``"`` and the backtick) are escaped.
    """
    if state == "'":
        return physical.replace("'", "'\\''")
    if state == '"':
        return re.sub(r'([\\$"`])', r"\\\1", physical)
    return shlex.quote(physical)


def _map_prefixes(text: str, sandbox: Sandbox, *, render: bool = True) -> str:
    """Replace each documented absolute prefix by the directory it is mapped to.

    The prefix is replaced where it stands as a path: ``/data/engrava.db`` and a bare ``/data``
    (a ``cd`` target) alike, never inside a longer word, and the rest of the operand (its
    traversal included) is left as the page has it. With ``render`` the directory is written as
    the shell needs it where it is inserted (see :func:`_render_physical`), so a root with a
    space or a quote in it is still one word; without it the directory is inserted as it is, to
    get the words the shell will read.
    """
    replacements: list[tuple[int, int, str]] = []
    for prefix, physical in sandbox.mapped_prefixes:
        target = physical.rstrip("/")
        pattern = rf"(?<![\w/.~-]){re.escape(prefix.rstrip('/'))}(?=/|[\s\"';|&)]|$)"
        replacements.extend(
            (match.start(), match.end(), target) for match in re.finditer(pattern, text)
        )
    result = []
    position = 0
    for start, end, target in sorted(replacements):
        result.append(text[position:start])
        result.append(
            _render_physical(target, _quote_state_before(text, start)) if render else target
        )
        position = end
    result.append(text[position:])
    return "".join(result)


def _rendered_words(text: str) -> list[tuple[str, bool]]:  # noqa: C901, PLR0912, PLR0915
    """Read a mapped line as Bash reads it: quotes, the escapes the renderer writes, operators.

    The suite's own tokenizer follows quotes and nothing else, and the renderer writes a single
    quote in a root as ``'\\''`` (close, an escaped quote, reopen) and escapes four characters in
    double quotes. This reader follows those escapes too, so a line that holds them is read to
    the word the shell reads, and it is compared with the words the check validated.

    Returns:
        ``(word, is_operator)`` pairs; a ``#`` at the start of a word ends the line.

    Raises:
        BlockRejectedError: For an unquoted redirection or an unterminated quote.

    """
    words: list[tuple[str, bool]] = []
    current: list[str] = []
    have_word = False
    quote = ""
    at_start = True
    index = 0
    size = len(text)

    def flush() -> None:
        nonlocal have_word
        if have_word:
            words.append(("".join(current), False))
            current.clear()
            have_word = False

    while index < size:
        char = text[index]
        index += 1
        if quote == "'":
            if char == "'":
                quote = ""
            else:
                current.append(char)
            continue
        if quote == '"':
            if char == '"':
                quote = ""
            elif char == "\\" and index < size and text[index] in '\\$"`':
                current.append(text[index])
                index += 1
            else:
                current.append(char)
            continue
        if char in {"'", '"'}:
            quote = char
            have_word = True
            at_start = False
        elif char == "\\" and index < size:
            current.append(text[index])
            index += 1
            have_word = True
            at_start = False
        elif char == "#" and at_start:
            break
        elif char in BASH_BLANKS:
            flush()
            at_start = True
        elif char in "<>":
            message = f"the mapped line has an unquoted {char!r}, a redirection"
            raise BlockRejectedError(message)
        elif char in ";|&":
            flush()
            if index < size and text[index] == char and char in "|&":
                index += 1
                char *= 2
            words.append((char, True))
            at_start = True
        else:
            current.append(char)
            have_word = True
            at_start = False
    if quote:
        message = f"the mapped line has an unterminated {quote!r} quote"
        raise BlockRejectedError(message)
    flush()
    return words


def _check_same_words(text: str, mapped: str, sandbox: Sandbox, rewrite: Mapping[str, str]) -> None:
    """The line that runs has the words the check validated, each with its prefix mapped.

    The check reads the documented text, and Bash reads the mapped text. If the two tokenise
    to different words (a prefix split by a quote, so that it was never mapped), the path the
    check approved is not the path Bash gets.

    Raises:
        BlockRejectedError: Naming the first word that differs.

    """

    def validated(word: str) -> str:
        word = _map_prefixes(word, sandbox, render=False)
        for documented, actual in rewrite.items():
            word = word.replace(documented, actual)
        return word

    expected = [(validated(token.text), token.is_operator) for token in _tokenize_shell_line(text)]
    actual = _rendered_words(mapped)
    if expected != actual:
        differing = next(
            (pair for pair in zip(expected, actual, strict=False) if pair[0] != pair[1]),
            (expected[len(actual) :][:1], actual[len(expected) :][:1]),
        )
        message = (
            f"the shell would read the line as other words than the validated ones: {differing}"
        )
        raise BlockRejectedError(message)


def prepare_lines(
    texts: Sequence[str],
    sandbox: Sandbox,
    *,
    label: str,
    allowed_commands: frozenset[str] = ALLOWED_COMMANDS,
    rewrite: Mapping[str, str] | None = None,
) -> list[PreparedLine]:
    """Check every line of a block, in order, and map its absolute prefixes into the sandbox.

    The working directory and the exported ``ENGRAVA_DB`` are followed from line to line, so
    a path is judged where the line will run.

    Args:
        texts: The block's command lines, exactly as the page has them.
        sandbox: The sandbox the block will run in.
        label: The block's location, for the message.
        allowed_commands: The command words a line may start a segment with; a control may
            add the one stand-in it needs.
        rewrite: Documented UUIDs to replace, by the actual ids they are bound to, in the
            text that runs (a block that starts from an earlier one).

    Returns:
        The lines, each with the text that will run.

    Raises:
        BlockRejectedError: Naming the block and the line, when a line may not run.

    """
    cwd = sandbox.path
    exported: str | None = None
    prepared: list[PreparedLine] = []
    for text in texts:
        try:
            cwd, exported, is_cd = _check_line(text, sandbox, cwd, exported, allowed_commands)
        except BlockRejectedError as exc:
            message = f"{label}: line {text!r} is refused before it runs: {exc}"
            raise BlockRejectedError(message) from None
        mapped = _map_prefixes(text, sandbox)
        for documented, actual in (rewrite or {}).items():
            mapped = mapped.replace(documented, actual)
        try:
            _check_same_words(text, mapped, sandbox, rewrite or {})
        except BlockRejectedError as exc:
            message = f"{label}: line {text!r} is refused before it runs: {exc}"
            raise BlockRejectedError(message) from None
        prepared.append(PreparedLine(text, mapped, stops_on_failure=is_cd))
    return prepared


# ---------------------------------------------------------------------------
# The recorder: stdlib only, run by the sandbox python after the line it follows
# ---------------------------------------------------------------------------

RECORDER_SOURCE = '''\
"""Dump the state a registered check needs, through a read-only connection."""

import json
import sqlite3
import sys
from pathlib import Path

support = Path(__file__).resolve().parent
root = support.parent
index = int(sys.argv[1])
running = int(sys.argv[2])
spec = json.loads((support / "recorders.json").read_text(encoding="utf-8"))[index]


def dump_database(path):
    if not path.exists():
        return {"exists": False}
    try:
        con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        return {"exists": True, "error": str(exc)}
    try:
        def rows(sql):
            try:
                return [list(row) for row in con.execute(sql)]
            except sqlite3.Error:
                return None

        return {
            "exists": True,
            "user_version": con.execute("PRAGMA user_version").fetchone()[0],
            "thoughts": rows(
                "SELECT thought_id, thought_type, lifecycle_status, content, priority, "
                "metadata_json FROM thought ORDER BY thought_id"
            ),
            "edges": rows(
                "SELECT edge_id, from_thought_id, to_thought_id, edge_type, weight "
                "FROM edge ORDER BY edge_id"
            ),
            "journal_entries": rows("SELECT COUNT(*) FROM journal_entry"),
            "orphan_embeddings": rows(
                "SELECT COUNT(*) FROM embedding WHERE owner_type = 'THOUGHT' "
                "AND owner_id NOT IN (SELECT thought_id FROM thought)"
            ),
        }
    except sqlite3.Error as exc:
        return {"exists": True, "error": str(exc)}
    finally:
        con.close()


def dump_file(path):
    if not path.exists():
        return {"exists": False}
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
        ids = [r["data"]["thought_id"] for r in records if r.get("_type") == "thought"]
    else:
        ids = [t["thought_id"] for t in json.loads(text)["thoughts"]]
    return {"exists": True, "thought_ids": ids}


state = {
    "line": running,
    "when": spec["when"],
    "name": spec["name"],
    "dbs": {rel: dump_database(root / rel) for rel in spec["dbs"]},
    "files": {rel: dump_file(root / rel) for rel in spec["files"]},
}
(support / "recorded").mkdir(exist_ok=True)
(support / "recorded" / f"{index}.json").write_text(json.dumps(state), encoding="utf-8")
with (support / "recorder.log").open("a", encoding="utf-8") as log:
    suffix = ":before" if spec["when"] == "before" else ""
    log.write(f"{index} {running} {spec['name']}{suffix}\\n")
'''


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def _build_script(
    prepared: Sequence[PreparedLine],
    recorders: Sequence[Recorder],
    sandbox: Sandbox,
) -> str:
    """Return the bash script: for each line its prologue, the line, its status and marker.

    The prologue names the line that is about to run (``__docs_line``, which a recorder reads
    when it runs), removes the files a recorder asks to be cleared, runs the recorders that
    look at the state before the line, then restores the previous line's status, so a
    following ``echo $?`` prints it. After the line come its status, the marker and the
    recorders that follow it.
    """
    python = shlex.quote(str(sandbox.bin_dir / "python"))
    recorder_path = shlex.quote(str(sandbox.support / "recorder.py"))
    parts = ["set +e", "__docs_rc=0"]
    for index, line in enumerate(prepared):
        parts.append(f"__docs_line={index}")
        for number, recorder in enumerate(recorders):
            if recorder.line != index:
                continue
            parts.extend(
                f"rm -f -- {shlex.quote(str(sandbox.path / name))}"
                for name in recorder.clear_before
            )
            if recorder.when == "before":
                parts.append(f'{python} {recorder_path} {number} "$__docs_line" >/dev/null 2>&1')
        parts.append('(exit "$__docs_rc")')
        parts.append(line.mapped)
        parts.append("__docs_rc=$?")
        if line.stops_on_failure:
            inside = shlex.quote(str(sandbox.path))
            parts.append(
                f'if [ "$__docs_rc" -eq 0 ]; then case "$(pwd -P)" in {inside}|{inside}/*) ;; *) '
                f"printf '%s\\n' \"documentation test sandbox guard: the working directory after "
                f'cd is outside the sandbox: $(pwd -P)" >&2; __docs_rc=97;; esac; fi'
            )
        parts.append(f"printf '\\n%s %d\\n' {LINE_MARKER} \"$__docs_rc\"")
        if line.stops_on_failure:
            parts.append('[ "$__docs_rc" -eq 0 ] || exit "$__docs_rc"')
        for number, recorder in enumerate(recorders):
            if recorder.line != index or recorder.when == "before":
                continue
            guard = '[ "$__docs_rc" -eq 0 ] && ' if not recorder.always else ""
            parts.append(f'{guard}{python} {recorder_path} {number} "$__docs_line" >/dev/null 2>&1')
    return "\n".join(parts) + "\n"


def run_lines(
    sandbox: Sandbox,
    prepared: Sequence[PreparedLine],
    *,
    label: str,
    recorders: Sequence[Recorder] = (),
    timeout: float = DEFAULT_TIMEOUT,
    extra_env: Mapping[str, str] | None = None,
) -> BlockRun:
    """Run prepared lines as one bash process and split what came out per line.

    Args:
        sandbox: The sandbox to run in; its launchers must be written.
        prepared: The lines, from :func:`prepare_lines`.
        label: The block's location, for messages.
        recorders: State recorders, each following one line.
        timeout: Seconds before the process group is killed.
        extra_env: Further environment variables, for a control.

    Returns:
        The per-line results and the recorded states. When a ``cd`` fails, the script ends
        at that line, and the run holds only the lines up to it, with ``expected_lines`` still
        the number of lines the block has: ``check_outcomes`` rejects a run that stopped short.

    Raises:
        BlockTimeoutError: When the group outlived the timeout; it was killed.
        AssertionError: When the script ended early at a line that is not a failed ``cd``.

    """
    (sandbox.support / "recorder.py").write_text(RECORDER_SOURCE, encoding="utf-8")
    (sandbox.support / "recorders.json").write_text(
        json.dumps(
            [
                {
                    "line": r.line,
                    "name": r.name,
                    "when": r.when,
                    "dbs": list(r.dbs),
                    "files": list(r.files),
                }
                for r in recorders
            ]
        ),
        encoding="utf-8",
    )
    (sandbox.support / "recorder.log").unlink(missing_ok=True)
    shutil.rmtree(sandbox.support / "recorded", ignore_errors=True)
    script = sandbox.support / "block.sh"
    script.write_text(_build_script(prepared, recorders, sandbox), encoding="utf-8")
    result = run_process(
        [_BASH, "--noprofile", "--norc", str(script)],
        cwd=sandbox.path,
        env=build_environment(sandbox, extra_env),
        timeout=timeout,
    )
    if result.timed_out:
        message = f"{label}: the block ran past {timeout} s and its process group was killed"
        raise BlockTimeoutError(message, result)
    matches = list(_MARKER_RE.finditer(result.output))
    stopped = (
        0 < len(matches) < len(prepared)
        and prepared[len(matches) - 1].stops_on_failure
        and int(matches[-1].group(1)) != 0
    )
    if len(matches) != len(prepared) and not stopped:
        message = (
            f"{label}: the script ended after {len(matches)} of {len(prepared)} lines; "
            f"output so far: {result.output[-400:]!r}"
        )
        raise AssertionError(message)
    lines: list[LineResult] = []
    previous_end = 0
    for index, match in enumerate(matches):
        lines.append(
            LineResult(
                index,
                prepared[index].text,
                int(match.group(1)),
                result.output[previous_end : match.start()],
            )
        )
        previous_end = match.end()
    run = BlockRun(label, sandbox, lines, result.output, expected_lines=len(prepared))
    log_path = sandbox.support / "recorder.log"
    if log_path.exists():
        for entry in log_path.read_text(encoding="utf-8").splitlines():
            number, line_index, name = entry.split(" ", 2)
            run.recorder_log.append((int(line_index), name))
            recorded = sandbox.support / "recorded" / f"{number}.json"
            state = json.loads(recorded.read_text(encoding="utf-8"))
            target = run.states_before if state["when"] == "before" else run.states
            target[int(line_index)] = state
    return run


def run_line_streams(
    sandbox: Sandbox,
    line: PreparedLine,
    *,
    label: str,
    timeout: float = DEFAULT_TIMEOUT,
) -> ProcessResult:
    """Run one prepared line with stdout and stderr captured separately.

    A channel check uses it for the lines whose page promises which stream a message uses.

    Raises:
        BlockTimeoutError: When the process group outlived the timeout.

    """
    script = sandbox.support / "line.sh"
    script.write_text(f"set +e\n{line.mapped}\n", encoding="utf-8")
    result = run_process(
        [_BASH, "--noprofile", "--norc", str(script)],
        cwd=sandbox.path,
        env=build_environment(sandbox),
        timeout=timeout,
        merge_stderr=False,
    )
    if result.timed_out:
        message = f"{label}: the line ran past {timeout} s and its process group was killed"
        raise BlockTimeoutError(message, result)
    return result


def run_query(
    sandbox: Sandbox,
    database: str,
    query: str,
    *,
    label: str,
    timeout: float = DEFAULT_TIMEOUT,
) -> ProcessResult:
    """Run ``engrava --db <database> query <query>`` as its own process, with no shell.

    This is the runner's MindQL entry: an argv list through the one runner, with the built
    environment, a new session and a process group killed at the timeout.

    Args:
        sandbox: The sandbox to run in; its launchers must be written.
        database: The database file, relative to the sandbox.
        query: The MindQL query, one argument.
        label: The block's location and query, for the message.
        timeout: Seconds before the process group is killed.

    Raises:
        BlockTimeoutError: When the process group outlived the timeout.

    """
    result = run_process(
        [str(sandbox.bin_dir / "engrava"), "--db", database, "query", query],
        cwd=sandbox.path,
        env=build_environment(sandbox),
        timeout=timeout,
    )
    if result.timed_out:
        message = f"{label}: the query ran past {timeout} s and its process group was killed"
        raise BlockTimeoutError(message, result)
    return result
