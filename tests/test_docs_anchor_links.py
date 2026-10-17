"""Confirms every local Markdown anchor link resolves to a real heading.

Scope: every link of the form ``](target#fragment)`` inside an in-scope
tracked ``*.md`` file (the same set the keyboard-characters gate checks, see
``tests.docs.test_docs_keyboard_characters``), where ``target`` is either
empty (a same-page ``#fragment`` link) or another tracked Markdown file named
relative to the *linking* file's own directory -- so ``../configuration.md``
from ``docs/guides/embeddings.md`` and ``configuration.md`` from
``docs/search.md`` both resolve to ``docs/configuration.md``. A link whose
target is not of this shape (an external URL, a non-``.md`` file, a link with
no ``#fragment``) is out of scope -- this closes exactly the hole a stale or
mistyped anchor leaves, not general link-checking.

The check re-derives GitHub's heading-anchor slug for every heading in the
target file (skipping headings that appear inside a fenced code block, since
a Python or bash comment starting with ``#`` is not a heading -- fence
detection reuses ``tests.docs._md_blocks.lines_outside_fences``, so an
indented or blockquoted fence is handled the same way the rest of the
documentation-test suite handles it) and asserts the link's fragment matches
one of them. It does not validate Markdown table structure or prose
correctness, and it does not disambiguate duplicate headings the way GitHub
does (appending ``-1``, ``-2``, ...) -- no link in this documentation set
currently targets a suffixed anchor, so that disambiguation is out of scope
until one does.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

from tests.docs._md_blocks import REPO_ROOT, lines_outside_fences, markdown_lines
from tests.docs.test_docs_keyboard_characters import _tracked_markdown_files

if TYPE_CHECKING:
    from pathlib import Path

# A link target is either empty (group 1 absent: a same-page fragment) or a
# relative path ending in ``.md`` -- letters, digits, ``_``, ``.``, ``/`` and
# ``-`` cover every target name and every ``../`` this documentation set
# uses. An external URL's ``://`` breaks the character class before ``.md``
# can match, so it is never captured here.
_ANCHOR_LINK = re.compile(r"\]\(([A-Za-z0-9_./-]*\.md)?#([A-Za-z0-9_-]+)\)")
_HEADING = re.compile(r"^#{1,6}\s+(\S.*)$")


def _github_slug(heading_text: str) -> str:
    """Reproduce GitHub's heading-anchor slug algorithm.

    Lowercase, then spaces become hyphens, then anything outside
    ``[a-z0-9_-]`` is dropped outright (not replaced by a hyphen). Verified
    below against two known cases -- including a punctuated, multi-word one
    -- before being trusted against the real documentation set.
    """
    text = heading_text.strip().lower()
    text = text.replace(" ", "-")
    return re.sub(r"[^a-z0-9_-]", "", text)


def test_github_slug_of_a_plain_heading() -> None:
    assert _github_slug("Exceptions") == "exceptions"


def test_github_slug_of_a_punctuated_multiword_heading() -> None:
    assert (
        _github_slug("Optimistic concurrency and `StaleDataError`")
        == "optimistic-concurrency-and-staledataerror"
    )


def _headings_in(path: Path) -> set[str]:
    """Return the slug of every heading in ``path``, skipping fenced code blocks."""
    rel = path.relative_to(REPO_ROOT).as_posix()
    lines = markdown_lines(path.read_text(encoding="utf-8"))
    prose_lines = lines_outside_fences(lines, rel)
    slugs: set[str] = set()
    for line in prose_lines:
        match = _HEADING.match(line)
        if match:
            slugs.add(_github_slug(match.group(1)))
    return slugs


def _anchor_links_in(path: Path) -> list[tuple[str, int, str, str]]:
    """Return ``(source_name, line_no, target_name, fragment)`` for every in-scope link in ``path``.

    ``target_name`` is ``""`` for a same-page link. Every link matching the
    in-scope shape is returned, whether or not it resolves -- dropping one
    here because its target looks wrong would hide exactly the defect this
    module exists to catch.
    """
    rel = path.relative_to(REPO_ROOT).as_posix()
    links: list[tuple[str, int, str, str]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        for target_name, fragment in _ANCHOR_LINK.findall(line):
            links.append((rel, line_no, target_name, fragment))
    return links


def _all_anchor_links() -> list[tuple[str, int, str, str]]:
    links: list[tuple[str, int, str, str]] = []
    for path in _tracked_markdown_files():
        links.extend(_anchor_links_in(path))
    return links


@pytest.mark.parametrize(
    ("source_name", "line_no", "target_name", "fragment"),
    _all_anchor_links(),
)
def test_anchor_link_resolves(
    source_name: str, line_no: int, target_name: str, fragment: str
) -> None:
    source_path = REPO_ROOT / source_name
    target_path = source_path if not target_name else (source_path.parent / target_name).resolve()
    assert target_path.is_file(), (
        f"{source_name}:{line_no} links to {target_name or '(same page)'}, which does not exist"
    )
    target_headings = _headings_in(target_path)
    target_label = target_name or "(same page)"
    assert fragment in target_headings, (
        f"{source_name}:{line_no} links to {target_label}#{fragment}, but no heading in "
        f"{target_path.relative_to(REPO_ROOT).as_posix()} slugs to {fragment!r}"
    )
