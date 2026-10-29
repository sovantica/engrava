"""Publish gate: stop a release that carries a name from a maintainer-held denylist.

The terms come from the environment variable ``PUBLISH_DENYLIST`` (one literal
term per line) and never from a file in this repository, so the repository
itself holds no term. Matching is case-insensitive. Inside a term, a hyphen,
an underscore and any whitespace (a space, a tab, a no-break space, a line
break, a line separator) are one separator class, and a run of them counts as
one. A term therefore covers its spaced, hyphenated and underscored spellings,
and a spelling wrapped across a line break; a term written with whitespace
covers the same spellings. Another control character, an escape or a delete,
is a literal part of a term. Separators at the start or the end of a term are
dropped when it is compiled (``_name`` finds ``name``, and so also ``x_name``),
and a term that is only separators is refused. A match must start at the
beginning of the text or after a character that is not a letter or a digit,
and end at the end of the text or before such a character: an underscore,
hyphen, dot, slash or space is a boundary, so a term inside an identifier or a
file-name component is found, and a term inside a longer alphanumeric word is
not.

Diagnostics never carry a term or any part of one. A finding is an opaque
record: the scanned unit, a path in which every match of every term is
replaced by a constant marker, the line number, and the term's position in the
list (``term 3``, counted over the non-blank lines of the variable). Every
other message this script prints, exception text included, goes through the
same sanitizer.

Before any scan, a positive control writes every term into a temporary file in
each spelling and checks that the matcher flags each one; a failed control is
an error, not a pass.

Usage::

    python scripts/check_publish_denylist.py --tree --history
    python scripts/check_publish_denylist.py --wheel W --sdist S --changelog C
    python scripts/check_publish_denylist.py --run [--pass-denylist] -- COMMAND [ARGS...]

Run it from the repository root. ``--tree`` scans every tracked path and the
content of every tracked text file. ``--history`` scans the message of every
commit reachable from ``HEAD`` and refuses a shallow clone. ``--wheel``,
``--sdist`` and ``--changelog`` scan the given files: for an archive, every
member's name and every text member's content. A member that is not text is
checked by name only.

``--run -- COMMAND`` is for any command that builds from the checkout. It
checks the variable and the control, runs the command with stdout and stderr
captured, scans what the command generated (every ``*.egg-info``, ``build/``
and ``dist/`` tree and ``CHANGELOG.md``, whichever exist) and the captured
output itself, and only then prints the captured output, through the
sanitizer. On a finding it prints the opaque records and never the raw output.
The command does not see ``PUBLISH_DENYLIST``: the wrapper removes it from the
command's environment, so a build backend that pip fetches never gets the
list. ``--pass-denylist`` keeps it, for a command that runs the gate again.

Exit codes:

* ``0`` -- nothing found (with ``--run``: the command also exited 0).
* ``1`` -- a term was found.
* ``2`` -- no verified scan: the variable is missing or empty, the positive
  control failed, something could not be read, or the arguments are wrong.
  With ``--run`` the command is not started in these cases.
* with ``--run``, a command that failed with clean output and clean scans
  makes the wrapper exit with the command's own non-zero status.
"""

from __future__ import annotations

import argparse
import codecs
import lzma
import os
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile
import zlib
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

DENYLIST_ENV = "PUBLISH_DENYLIST"

EXIT_CLEAN = 0
EXIT_FOUND = 1
EXIT_UNVERIFIED = 2
EXIT_COMMAND_NOT_FOUND = 127
EXIT_COMMAND_NOT_EXECUTABLE = 126

# Replaces every match in any text this script prints. It holds no letter or
# digit, so no term can match it, and run_control() checks that it does not.
MARKER = "[***]"

# At most this many opaque records are printed; the rest are counted.
MAX_RECORDS = 100

# Inside a term, a hyphen, an underscore and any whitespace are one separator, and a
# run of them counts as one: a space, a tab, a no-break space, a line break (LF, CR or
# CRLF), a line separator. The same set stands for it in the text that is scanned.
_SEPARATOR_CLASS = r"[-_\s]+"
_SEPARATOR_RUN = re.compile(_SEPARATOR_CLASS)
# What the positive control writes in place of a run of separators.
_CONTROL_SEPARATORS = (
    "-",
    "_",
    " ",
    "\t",
    "\n",
    "\r\n",
    "\r",
    "\N{NO-BREAK SPACE}",
    "\N{LINE SEPARATOR}",
    " -\t_\r\n ",
)
_NOT_AFTER_ALNUM = r"(?<![^\W_])"
_NOT_BEFORE_ALNUM = r"(?![^\W_])"
_LINE_BREAKS = re.compile(r"\r\n|\r|\n")
_BYTE_ORDER_MARK = "\N{ZERO WIDTH NO-BREAK SPACE}"
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")
_SANITIZE_PASSES = 8
_STAGE_FIELDS = 3  # mode, object name, stage number
GITLINK_MODE = b"160000"

# Archives are read as archives, by suffix; everything else is read as a file.
_ZIP_SUFFIXES = (".whl", ".zip", ".egg")
_TAR_SUFFIXES = (".tar.gz", ".tgz", ".tar", ".tar.bz2", ".tar.xz")
_PRUNED_DIRECTORIES = frozenset({".git", "node_modules", ".venv", "venv"})
_GENERATED_TREES = ("build", "dist")


class DenylistError(Exception):
    """The denylist or a scan cannot be trusted. Its text never carries a term."""


@dataclass(frozen=True, slots=True)
class Span:
    """One match of one term: character offsets and the term's 1-based position."""

    start: int
    end: int
    term: int


@dataclass(frozen=True, slots=True)
class Finding:
    """One opaque record. ``label`` is already sanitized; ``line`` is None for a name."""

    unit: str
    label: str
    line: int | None
    term: int

    def render(self) -> str:
        """Return the record as one printable line."""
        where = f"{self.label} (name)" if self.line is None else f"{self.label}:{self.line}"
        return f"{self.unit}: {where}: term {self.term}"


def parse_terms(raw: str) -> list[str]:
    """Split the variable's value into terms: one per non-blank line, trimmed.

    Raises:
        DenylistError: If no term is left.

    """
    terms = [line.strip().strip(_BYTE_ORDER_MARK).strip() for line in _LINE_BREAKS.split(raw)]
    terms = [term for term in terms if term]
    if not terms:
        msg = f"{DENYLIST_ENV} is missing or empty"
        raise DenylistError(msg)
    return terms


def _is_separator(character: str) -> bool:
    """Say whether a character inside a term stands for any separator."""
    return character in "-_" or character.isspace()


def _core(term: str) -> str:
    """Return ``term`` without the separators at its ends.

    The outer boundary already accepts a separator next to a term, so a term
    that starts or ends with one finds nothing more by keeping it. Keeping it
    does cost: a separator run at the front of a pattern is tried from every
    position inside a long run of separators, which takes quadratic time.
    Dropping it makes the match set a superset (``_name`` finds ``name`` too),
    which is the safe way to be wrong for this gate.
    """
    start, end = 0, len(term)
    while start < end and _is_separator(term[start]):
        start += 1
    while end > start and _is_separator(term[end - 1]):
        end -= 1
    return term[start:end]


def _term_pattern(term: str) -> str:
    """Return the regular expression for one term, without its boundaries."""
    parts: list[str] = []
    in_separator_run = False
    for character in _core(term):
        if _is_separator(character):
            if not in_separator_run:
                parts.append(_SEPARATOR_CLASS)
            in_separator_run = True
        else:
            parts.append(re.escape(character))
            in_separator_run = False
    return "".join(parts)


def _escape_controls(text: str) -> str:
    """Replace control characters so a printed label cannot forge a log line."""
    return _CONTROL_CHARACTERS.sub("?", text)


class Matcher:
    """Finds the denylist terms in a text and removes them from a text."""

    def __init__(self, terms: Sequence[str]) -> None:
        """Compile the terms.

        Raises:
            DenylistError: If a term cannot be compiled. The error names the
                term's position only.

        """
        self.terms = tuple(terms)
        self._patterns: list[re.Pattern[str]] = []
        for number, term in enumerate(self.terms, start=1):
            if not _core(term):
                msg = f"term {number} holds nothing but separators"
                raise DenylistError(msg)
            source = _NOT_AFTER_ALNUM + _term_pattern(term) + _NOT_BEFORE_ALNUM
            try:
                self._patterns.append(re.compile(source, re.IGNORECASE))
            except (re.error, RecursionError, OverflowError):
                msg = f"term {number} cannot be compiled"
                raise DenylistError(msg) from None
        try:
            self._any = re.compile(
                "|".join(f"(?:{pattern.pattern})" for pattern in self._patterns), re.IGNORECASE
            )
        except (re.error, RecursionError, OverflowError):
            msg = "the terms cannot be compiled together"
            raise DenylistError(msg) from None

    def search(self, text: str) -> bool:
        """Return True when any term matches anywhere in ``text``."""
        return self._any.search(text) is not None

    def spans(self, text: str) -> list[Span]:
        """Return every occurrence of every term, overlapping ones included, in order."""
        if not self.search(text):
            return []
        found: list[Span] = []
        for number, pattern in enumerate(self._patterns, start=1):
            # Not finditer: it skips an occurrence that overlaps the previous
            # one, and the skipped part would survive masking.
            match = pattern.search(text)
            while match is not None:
                found.append(Span(match.start(), match.end(), number))
                match = pattern.search(text, match.start() + 1)
        return sorted(found, key=lambda span: (span.start, span.end, span.term))

    def sanitize(self, text: str) -> str:
        """Return ``text`` with every match of every term replaced by the marker.

        Overlapping matches of different terms are merged first, so no
        leftover of one term survives next to another. The result is checked
        again; if a term still matches, the whole text is withheld.
        """
        for _ in range(_SANITIZE_PASSES):
            spans = self.spans(text)
            if not spans:
                return text
            merged: list[tuple[int, int]] = []
            for span in spans:
                if merged and span.start <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], span.end))
                else:
                    merged.append((span.start, span.end))
            pieces: list[str] = []
            cursor = 0
            for start, end in merged:
                pieces.extend((text[cursor:start], MARKER))
                cursor = end
            pieces.append(text[cursor:])
            text = "".join(pieces)
        return MARKER

    def label(self, text: str) -> str:
        """Return ``text`` made safe to print as part of a record.

        Terms are masked first: a term may hold a control character, and
        escaping would break it before it could be found. What remains is
        escaped, so that it cannot forge a log line, and masked once more.
        """
        return self.sanitize(_escape_controls(self.sanitize(text)))


def _describe(exc: BaseException) -> str:
    """Name an exception's type for a message; its text may hold a path, so it is not used."""
    kind = type(exc)
    return kind.__name__ if kind.__module__ == "builtins" else f"{kind.__module__}.{kind.__name__}"


def decode_text(data: bytes) -> str | None:
    """Return ``data`` as text, or None when it is binary.

    Text is valid UTF-8 without a NUL byte, or UTF-16 or UTF-32 with a byte
    order mark.
    """
    if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        encoding = "utf-32"
    elif data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encoding = "utf-16"
    elif b"\x00" in data:
        return None
    else:
        encoding = "utf-8"
    try:
        return data.decode(encoding)
    except UnicodeDecodeError:
        return None


class Scanner:
    """Collects opaque findings from names, texts, files, archives and history."""

    def __init__(self, matcher: Matcher) -> None:
        """Start with no findings and no errors."""
        self.matcher = matcher
        self.findings: list[Finding] = []
        self.errors: list[str] = []
        self._seen: set[Finding] = set()
        self._labels: dict[str, str] = {}

    def _add(self, unit: str, label: str, line: int | None, term: int) -> None:
        # A file with many hits asks for the same label again and again, and masking a long
        # path is not free: do it once per label.
        shown = self._labels.get(label)
        if shown is None:
            shown = self._labels[label] = self.matcher.label(label)
        finding = Finding(unit, shown, line, term)
        if finding not in self._seen:
            self._seen.add(finding)
            self.findings.append(finding)

    def error(self, message: str) -> None:
        """Record that something could not be verified."""
        self.errors.append(message)

    def scan_name(self, unit: str, name: str, label: str | None = None) -> None:
        """Check one name (a path or a member name); ``label`` is shown instead."""
        for term in sorted({span.term for span in self.matcher.spans(name)}):
            self._add(unit, name if label is None else label, None, term)

    def scan_text(self, unit: str, label: str, text: str) -> None:
        """Check the content of one text, line by line."""
        spans = self.matcher.spans(text)
        if not spans:
            return
        breaks = [match.start() for match in re.finditer("\n", text)]
        for span in spans:
            self._add(unit, label, bisect_left(breaks, span.start) + 1, span.term)

    def scan_bytes(self, unit: str, label: str, data: bytes) -> None:
        """Check the content of one file or member, if it is text."""
        text = decode_text(data)
        if text is not None:
            self.scan_text(unit, label, text)

    def scan_file(
        self,
        unit: str,
        path: Path,
        label: str,
        *,
        missing_ok: bool = False,
        follow: bool = False,
    ) -> None:
        """Check a file's name (``label``) and, if it is text, its content.

        A symbolic link is not followed: its target path is the content. With
        ``follow``, a link to a regular file is also read as that file (for a
        file that ships, as the changelog does). Anything else that is not a
        regular file (a directory, a submodule checkout, a socket) cannot be
        read as text and is recorded as an error.
        """
        self.scan_name(unit, label)
        try:
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                self.scan_text(unit, label, str(path.readlink()))
                target = self._mode(path, "a link target", follow=True) if follow else None
                if target is not None and stat.S_ISREG(target):
                    self.scan_bytes(unit, label, path.read_bytes())
            elif stat.S_ISREG(info.st_mode):
                self.scan_bytes(unit, label, path.read_bytes())
            else:
                self.error(f"could not read {label}: not a regular file or a link")
        except FileNotFoundError:
            if not missing_ok:
                self.error(f"could not read {label}: FileNotFoundError")
        except OSError as exc:
            self.error(f"could not read {label}: {_describe(exc)}")

    def scan_zip(self, unit: str, path: Path, label: str | None = None) -> None:
        """Check a zip archive (a wheel): every member's name and every text member."""
        shown = path.name if label is None else label
        self.scan_name(unit, shown)
        try:
            with zipfile.ZipFile(path) as archive:
                for info in archive.infolist():
                    member = f"{shown}!{info.filename}"
                    self.scan_name(unit, info.filename, member)
                    if not info.is_dir():
                        self.scan_bytes(unit, member, archive.read(info))
        except (
            OSError,
            zipfile.BadZipFile,
            EOFError,
            RuntimeError,
            NotImplementedError,
            zlib.error,
        ) as exc:
            self.error(f"could not read {shown}: {_describe(exc)}")

    def scan_tar(self, unit: str, path: Path, label: str | None = None) -> None:
        """Check a tar archive (an sdist): every member's name and every text member."""
        shown = path.name if label is None else label
        self.scan_name(unit, shown)
        try:
            with tarfile.open(path, "r:*") as archive:
                for entry in archive:
                    member = f"{shown}!{entry.name}"
                    self.scan_name(unit, entry.name, member)
                    if entry.isfile():
                        extracted = archive.extractfile(entry)
                        if extracted is not None:
                            self.scan_bytes(unit, member, extracted.read())
                    elif entry.issym() or entry.islnk():
                        self.scan_text(unit, member, entry.linkname)
        except (OSError, tarfile.TarError, EOFError, zlib.error, lzma.LZMAError) as exc:
            self.error(f"could not read {shown}: {_describe(exc)}")

    def _scan_archive(self, path: Path, label: str) -> bool:
        """Check ``path`` as an archive if its suffix says it is one; say whether it is."""
        lowered = path.name.lower()
        if lowered.endswith(_ZIP_SUFFIXES):
            self.scan_zip("wheel" if lowered.endswith(".whl") else "generated", path, label)
        elif lowered.endswith(_TAR_SUFFIXES):
            self.scan_tar("sdist", path, label)
        else:
            return False
        return True

    def _follow_link(self, path: Path, label: str) -> int | None:
        """Check a link as a link (its name and its target text); return its target's mode.

        The mode is None when the link dangles. The link itself has been
        checked either way: a dangling link is never skipped.
        """
        self.scan_file("generated", path, label)
        return self._mode(path, "a link target", follow=True)

    def scan_generated_file(self, path: Path, label: str) -> None:
        """Check a file found in a generated tree: an archive by its suffix, else a file.

        A link is checked as a link first. A link to an archive is then read as
        the archive; a link to anything else is not followed.
        """
        mode = self._mode(path, "a generated file", follow=False)
        if mode is not None and stat.S_ISLNK(mode):
            if self._follow_link(path, label) is not None:
                self._scan_archive(path, label)
        elif not self._scan_archive(path, label):
            self.scan_file("generated", path, label)

    def scan_directory(self, root: Path, directory: Path) -> None:
        """Check every name and file below ``directory``; labels are relative to ``root``."""

        def unreadable(exc: OSError) -> None:
            self.error(f"could not list a directory: {_describe(exc)}")

        for current, dirnames, filenames in os.walk(directory, onerror=unreadable):
            dirnames.sort()
            base = Path(current)
            for name in dirnames:
                entry = base / name
                label = entry.relative_to(root).as_posix()
                mode = self._mode(entry, "a generated directory", follow=False)
                if mode is not None and stat.S_ISLNK(mode):
                    self.scan_file("generated", entry, label)
                else:
                    self.scan_name("generated", label)
            for name in sorted(filenames):
                path = base / name
                self.scan_generated_file(path, path.relative_to(root).as_posix())

    def scan_generated(self, root: Path) -> None:
        """Check what a build from the checkout leaves behind.

        That is every ``*.egg-info`` tree, ``build/``, ``dist/`` and
        ``CHANGELOG.md``, whichever exist.
        """
        for path in self.find_generated(root):
            self.scan_entry(root, path, optional=False)
        for tree in _GENERATED_TREES:
            self.scan_entry(root, root / tree, optional=True)
        changelog = root / "CHANGELOG.md"
        if self._mode(changelog, "CHANGELOG.md", follow=False) is not None:
            self.scan_file("changelog", changelog, "CHANGELOG.md", follow=True)

    def scan_entry(self, root: Path, path: Path, *, optional: bool) -> None:
        """Check one generated entry, classified without following a link.

        An ``optional`` entry (``build/``, ``dist/``) may be absent; one that was
        found by listing a directory may not. A link is checked as a link, and
        then followed if it leads to a directory or an archive.
        """
        label = path.relative_to(root).as_posix()
        mode = self._mode(path, "a generated tree", follow=False)
        if mode is None:
            if not optional:
                self.error(f"could not read {label}: FileNotFoundError")
            return
        self.scan_name("generated", label)
        if stat.S_ISLNK(mode):
            target = self._follow_link(path, label)
            if target is not None and stat.S_ISDIR(target):
                self.scan_directory(root, path)
            elif target is not None:
                self._scan_archive(path, label)
        elif stat.S_ISDIR(mode):
            self.scan_directory(root, path)
        else:
            self.scan_generated_file(path, label)

    def _mode(self, path: Path, what: str, *, follow: bool) -> int | None:
        """Return the file mode of ``path``, or None if it is absent.

        Any other failure is recorded, not read as "absent": a tree that
        cannot be looked at has not been checked.
        """
        try:
            return (os.stat if follow else os.lstat)(path).st_mode
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError as exc:
            self.error(f"could not look for {what}: {_describe(exc)}")
            return None

    def find_generated(self, root: Path) -> list[Path]:
        """Return the ``*.egg-info`` entries (files, directories, links) under ``root``.

        A directory that cannot be listed is recorded as an error, because
        it may hide one of them.
        """

        def unreadable(exc: OSError) -> None:
            self.error(f"could not list a directory: {_describe(exc)}")

        found: list[Path] = []
        for current, dirnames, filenames in os.walk(root, onerror=unreadable):
            base = Path(current)
            skipped = _PRUNED_DIRECTORIES | (set(_GENERATED_TREES) if base == root else set())
            dirnames[:] = sorted(name for name in dirnames if name not in skipped)
            found.extend(base / name for name in filenames if name.endswith(".egg-info"))
            found.extend(base / name for name in dirnames if name.endswith(".egg-info"))
            dirnames[:] = [name for name in dirnames if not name.endswith(".egg-info")]
        return found

    def scan_tracked_tree(self, root: Path) -> None:
        """Check every tracked path and the content of every tracked text file.

        Raises:
            DenylistError: If git cannot list the files or ``root`` is not the
                top of a repository.

        """
        _require_repository_top(root)
        entries = _tracked_entries(root)
        if not entries:
            msg = "git lists no tracked file"
            raise DenylistError(msg)
        for mode, raw in entries:
            relative = os.fsdecode(raw)
            if mode == GITLINK_MODE:
                # A submodule: its path name is part of this tree; its files are not.
                self.scan_name("tree", relative)
            else:
                self.scan_file("tree", root / relative, relative, missing_ok=True)

    def scan_history(self, root: Path) -> None:
        """Check the message of every commit reachable from ``HEAD``.

        Raises:
            DenylistError: If git cannot list the commits, ``root`` is not the
                top of a repository, or the history is shallow.

        """
        _require_repository_top(root)
        if (
            _git(root, "check for a shallow clone", "rev-parse", "--is-shallow-repository").strip()
            == b"true"
        ):
            msg = "the history is shallow; check out with full history"
            raise DenylistError(msg)
        listed = _git(
            root,
            "read the commit messages",
            "--no-replace-objects",
            "-c",
            "log.showSignature=false",
            "log",
            "-z",
            "--encoding=UTF-8",
            "--format=%H%n%B",
            "HEAD",
        )
        for record in listed.split(b"\0"):
            if record.strip():
                sha, _, message = record.partition(b"\n")
                label = f"commit {sha.decode('ascii', errors='replace').strip()[:12]}"
                self.scan_text("history", label, message.decode("utf-8", errors="replace"))


def _git(root: Path, purpose: str, *arguments: str) -> bytes:
    """Run git in ``root`` to ``purpose`` and return its stdout; its stderr is never shown."""
    try:
        completed = subprocess.run(  # noqa: S603 -- trusted internal git invocation
            ["git", *arguments],  # noqa: S607 -- git resolved via PATH, not user input
            cwd=root,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        msg = "git cannot be run"
        raise DenylistError(msg) from None
    if completed.returncode != 0:
        msg = f"git could not {purpose}"
        raise DenylistError(msg)
    return completed.stdout


def _tracked_entries(root: Path) -> list[tuple[bytes, bytes]]:
    """Return the index entries as (mode, path), keeping the type that a bare listing drops."""
    entries: list[tuple[bytes, bytes]] = []
    seen: set[tuple[bytes, bytes]] = set()
    for record in _git(root, "list the tracked files", "ls-files", "--stage", "-z").split(b"\0"):
        if not record:
            continue
        meta, tab, path = record.partition(b"\t")
        fields = meta.split(b" ")
        if not tab or len(fields) != _STAGE_FIELDS or not path:
            msg = "git printed an index entry in an unexpected form"
            raise DenylistError(msg)
        entry = (fields[0], path)
        if entry not in seen:
            seen.add(entry)
            entries.append(entry)
    return entries


def _require_repository_top(root: Path) -> None:
    """Refuse to scan from a subdirectory: it would list only part of the tree."""
    if _git(root, "locate the repository top", "rev-parse", "--show-prefix").strip():
        msg = "run from the top of the repository"
        raise DenylistError(msg)


def _spellings(term: str) -> list[str]:
    """Return a term in its cases and, where it has a separator, with each kind of separator."""
    cases = {term}
    cases.update(variant for variant in (term.lower(), term.upper()) if len(variant) == len(term))
    spellings: set[str] = set()
    for case in cases:
        spellings.add(case)
        if _SEPARATOR_RUN.search(case):
            spellings.update(_with_separator(case, separator) for separator in _CONTROL_SEPARATORS)
    return sorted(spellings)


def _with_separator(spelling: str, separator: str) -> str:
    """Return ``spelling`` with each run of separators replaced by ``separator``."""
    return _SEPARATOR_RUN.sub(lambda _match: separator, spelling)


def _control_forms(spelling: str) -> list[str]:
    """Return a spelling alone and as an identifier, a file name and a path component."""
    return [
        spelling,
        f"my_{spelling}",
        f"{spelling}_adapter",
        f"{spelling}-cli",
        f"{spelling}.py",
        f"dir/{spelling}/x",
    ]


def run_control(matcher: Matcher) -> None:
    """Prove that the matcher and the sanitizer handle every spelling of every term.

    Every spelling is written into a temporary file, scanned as a file, matched
    as a name and sanitized.

    Raises:
        DenylistError: If any spelling is not flagged or not removed. The error
            names the term's position only.

    """
    if matcher.search(MARKER):
        msg = "positive control: the redaction marker matches a term"
        raise DenylistError(msg)
    probes = [
        (form, number)
        for number, term in enumerate(matcher.terms, start=1)
        for spelling in _spellings(term)
        for form in _control_forms(spelling)
    ]
    encoded: list[bytes] = []
    for form, number in probes:
        try:
            encoded.append(form.encode("utf-8"))
        except UnicodeEncodeError:
            msg = f"positive control: term {number} cannot be written to a file"
            raise DenylistError(msg) from None
    # A spelling may hold line breaks, so each probe starts on the line that follows the
    # line breaks of the probes before it.
    probe_lines: list[range] = []
    line = 1
    for chunk in encoded:
        last = line + chunk.count(b"\n")
        probe_lines.append(range(line, last + 1))
        line = last + 1
    scanner = Scanner(matcher)
    with tempfile.TemporaryDirectory() as directory:
        probe_file = Path(directory) / "control.txt"
        probe_file.write_bytes(b"\n".join(encoded) + b"\n")
        scanner.scan_file("control", probe_file, "control.txt")
    flagged = {(finding.line, finding.term) for finding in scanner.findings}
    for lines, (form, number) in zip(probe_lines, probes, strict=True):
        # A spelling that starts with a separator is found where its core starts, which may
        # be a later line of the same probe.
        if not any((line, number) in flagged for line in lines):
            msg = f"positive control: term {number} was not flagged in a file"
            raise DenylistError(msg)
        named = Scanner(matcher)
        named.scan_name("control", form)
        if not any(finding.term == number for finding in named.findings):
            msg = f"positive control: term {number} was not flagged in a name"
            raise DenylistError(msg)
        cleaned = matcher.sanitize(form)
        if matcher.search(cleaned) or MARKER not in cleaned:
            msg = f"positive control: term {number} was not removed from a text"
            raise DenylistError(msg)


class Reporter:
    """Prints messages; every message goes through the sanitizer first."""

    def __init__(self, matcher: Matcher | None) -> None:
        """Use ``matcher`` to sanitize; None before the terms are loaded."""
        self._matcher = matcher

    def clean(self, text: str) -> str:
        """Return ``text`` made safe to print: terms masked, control characters escaped."""
        return text if self._matcher is None else self._matcher.label(text)

    def info(self, message: str) -> None:
        """Print a message on stdout."""
        print(self.clean(message), file=sys.stdout)

    def error(self, message: str) -> None:
        """Print a message on stderr."""
        print(self.clean(message), file=sys.stderr)

    def records(self, findings: Sequence[Finding]) -> None:
        """Print the opaque records, at most ``MAX_RECORDS`` of them, on stderr."""
        for finding in findings[:MAX_RECORDS]:
            self.error(finding.render())
        if len(findings) > MAX_RECORDS:
            self.error(f"... and {len(findings) - MAX_RECORDS} more")


def _conclude(scanner: Scanner, reporter: Reporter, units: Sequence[str]) -> int:
    """Report the scan and return the exit status: a finding wins over an error."""
    reporter.records(scanner.findings)
    for message in scanner.errors:
        reporter.error(message)
    if scanner.findings:
        reporter.error(f"FAIL: {len(scanner.findings)} finding(s); do not publish")
        return EXIT_FOUND
    if scanner.errors:
        reporter.error("FAIL: no verified scan; do not publish")
        return EXIT_UNVERIFIED
    reporter.info(f"publish denylist: clean ({', '.join(units)})")
    return EXIT_CLEAN


def _exit_status(returncode: int) -> int:
    """Map a child's return code to a non-negative exit status."""
    if returncode < 0:
        return min(128 - returncode, 255)
    return min(returncode, 255)


def _child_environment(environment: Mapping[str, str], *, pass_denylist: bool) -> dict[str, str]:
    """Return the environment of the wrapped command: the denylist only if asked for."""
    child = dict(environment)
    if not pass_denylist:
        child.pop(DENYLIST_ENV, None)
    return child


def run_wrapped(
    command: Sequence[str],
    matcher: Matcher,
    reporter: Reporter,
    environment: Mapping[str, str],
    *,
    pass_denylist: bool = False,
) -> int:
    """Run ``command`` captured, scan what it generated and printed, then print it sanitized.

    The command does not see ``PUBLISH_DENYLIST`` unless ``pass_denylist`` is
    set: a build backend that pip fetches has no use for the list.
    """
    try:
        completed = subprocess.run(  # noqa: S603 -- the command is the wrapper's argument
            list(command),
            env=_child_environment(environment, pass_denylist=pass_denylist),
            capture_output=True,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except FileNotFoundError:
        reporter.error("the wrapped command was not found")
        return EXIT_COMMAND_NOT_FOUND
    except OSError:
        reporter.error("the wrapped command could not be started")
        return EXIT_COMMAND_NOT_EXECUTABLE
    out = completed.stdout.decode("utf-8", errors="replace")
    err = completed.stderr.decode("utf-8", errors="replace")
    scanner = Scanner(matcher)
    scanner.scan_generated(Path.cwd())
    scanner.scan_text("output", "stdout", out)
    scanner.scan_text("output", "stderr", err)
    if scanner.findings or scanner.errors:
        return _conclude(scanner, reporter, ["generated files", "output"])
    sys.stdout.write(matcher.sanitize(out))
    sys.stdout.flush()
    sys.stderr.write(matcher.sanitize(err))
    sys.stderr.flush()
    status = _exit_status(completed.returncode)
    if status != 0:
        reporter.error(f"the wrapped command failed with status {status}")
    return status


def run_scans(options: argparse.Namespace, matcher: Matcher, reporter: Reporter) -> int:
    """Run the scans the options ask for and return the exit status."""
    scanner = Scanner(matcher)
    root = Path.cwd()
    units: list[str] = []
    if options.tree:
        scanner.scan_tracked_tree(root)
        units.append("tree")
    if options.history:
        scanner.scan_history(root)
        units.append("history")
    for name in options.wheel:
        scanner.scan_zip("wheel", Path(name))
        units.append("wheel")
    for name in options.sdist:
        scanner.scan_tar("sdist", Path(name))
        units.append("sdist")
    for name in options.changelog:
        scanner.scan_file("changelog", Path(name), Path(name).name, follow=True)
        units.append("changelog")
    return _conclude(scanner, reporter, units)


class _Parser(argparse.ArgumentParser):
    """Argument parser whose errors do not echo the arguments, which may hold a term."""

    def error(self, message: str) -> NoReturn:  # noqa: ARG002
        """Print the usage line only and exit with the unverified status."""
        sys.stderr.write(self.format_usage())
        sys.stderr.write("error: invalid arguments\n")
        raise SystemExit(EXIT_UNVERIFIED)


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="check_publish_denylist.py",
        description="Refuse to publish a release that carries a name from PUBLISH_DENYLIST.",
        epilog="With --run, the command follows a bare '--'.",
        allow_abbrev=False,
    )
    parser.add_argument("--tree", action="store_true", help="scan every tracked path and file")
    parser.add_argument("--history", action="store_true", help="scan every commit message")
    for flag, noun in (("--wheel", "wheel"), ("--sdist", "sdist"), ("--changelog", "changelog")):
        parser.add_argument(
            flag,
            nargs="+",
            action="extend",
            default=[],
            metavar="FILE",
            help=f"scan this {noun} file",
        )
    parser.add_argument(
        "--run", action="store_true", help="run the command after '--' and scan what it makes"
    )
    parser.add_argument(
        "--pass-denylist",
        action="store_true",
        help="with --run, leave PUBLISH_DENYLIST in the command's environment (a nested gate)",
    )
    return parser


def _usage_problem(options: argparse.Namespace, command: Sequence[str]) -> str | None:
    """Return what is wrong with the combination of options, or None."""
    scans = options.tree or options.history or options.wheel or options.sdist or options.changelog
    if options.pass_denylist and not options.run:
        return "--pass-denylist needs --run"
    if not options.run:
        if command:
            return "a command after '--' needs --run"
        return None if scans else "nothing to scan"
    if scans:
        return "--run takes no other scan option"
    return None if command else "--run needs a command after '--'"


def _replace_unencodable_output() -> None:
    """Print characters the terminal cannot encode as replacements, not as a crash."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="replace")
            except (ValueError, OSError):
                continue


def main(argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    """Run the gate and return its exit status (see the module docstring)."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    command: list[str] = []
    if "--" in arguments:
        split = arguments.index("--")
        arguments, command = arguments[:split], arguments[split + 1 :]
    options = _build_parser().parse_args(arguments)
    problem = _usage_problem(options, command)
    if problem is not None:
        sys.stderr.write(f"error: {problem}\n")
        return EXIT_UNVERIFIED
    environment = os.environ if environ is None else environ
    _replace_unencodable_output()
    reporter = Reporter(None)
    try:
        matcher = Matcher(parse_terms(environment.get(DENYLIST_ENV, "")))
        reporter = Reporter(matcher)
        run_control(matcher)
        if options.run:
            return run_wrapped(
                command, matcher, reporter, environment, pass_denylist=options.pass_denylist
            )
        return run_scans(options, matcher, reporter)
    except DenylistError as exc:
        reporter.error(f"no verified scan: {exc}")
    except Exception as exc:  # noqa: BLE001 -- anything unexpected must still fail closed
        reporter.error(f"no verified scan: unexpected {type(exc).__name__}: {exc}")
    return EXIT_UNVERIFIED


if __name__ == "__main__":
    sys.exit(main())
