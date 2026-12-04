"""Find fenced blocks and block-shaped text under any documentation root.

The suite's own extractors read the real tree. Every discovery function of the
documentation-run tests takes its root as a parameter instead, so that a control can run the
same discovery on a scratch copy of the pages, with one block added or one word changed.
This module points the suite's extractors at that root for the length of a call, and keeps
the copying helpers the controls share.
"""

from __future__ import annotations

import contextlib
import shutil
from typing import TYPE_CHECKING

from tests.docs import _md_blocks

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from tests.docs._md_blocks import CodeBlock

REPO_ROOT = _md_blocks.REPO_ROOT


@contextlib.contextmanager
def docs_root(root: Path) -> Iterator[None]:
    """Point the suite's extractors at ``root`` (a tree with ``README.md`` and ``docs/``)."""
    saved = (_md_blocks.REPO_ROOT, _md_blocks.DOCS_DIR, _md_blocks.README)
    _md_blocks.REPO_ROOT = root
    _md_blocks.DOCS_DIR = root / "docs"
    _md_blocks.README = root / "README.md"
    try:
        yield
    finally:
        _md_blocks.REPO_ROOT, _md_blocks.DOCS_DIR, _md_blocks.README = saved


def all_fences(root: Path) -> list[tuple[str, CodeBlock]]:
    """Return ``(info string, block)`` for every fenced block of every page under ``root``."""
    found: list[tuple[str, CodeBlock]] = []
    with docs_root(root):
        for path in _md_blocks.markdown_files():
            found.extend(_md_blocks.extract_all_fenced_blocks(path))
    return found


def fenced_blocks(root: Path, language: str) -> list[CodeBlock]:
    """Return every fenced block under ``root`` whose info string is exactly ``language``."""
    return [block for info, block in all_fences(root) if info == language]


def page_paths(root: Path) -> list[Path]:
    """Return the pages in scope under ``root``, sorted."""
    with docs_root(root):
        return _md_blocks.markdown_files()


def copy_pages(destination: Path, pages: tuple[str, ...] | None = None) -> Path:
    """Copy the real pages into ``destination`` and return it.

    Args:
        destination: A new directory.
        pages: The pages to copy, relative to the repository root. All pages by default.

    Returns:
        ``destination``, with the pages at their relative paths.

    """
    destination.mkdir(parents=True, exist_ok=True)
    if pages is None:
        shutil.copyfile(REPO_ROOT / "README.md", destination / "README.md")
        shutil.copytree(REPO_ROOT / "docs", destination / "docs", dirs_exist_ok=True)
        return destination
    for page in pages:
        target = destination / page
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / page, target)
    return destination


def edit_page(root: Path, page: str, old: str, new: str) -> None:
    """Replace one occurrence of ``old`` by ``new`` in a page of a scratch copy.

    Raises:
        AssertionError: When ``old`` is not in the page exactly once.

    """
    path = root / page
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"{page}: expected {old!r} exactly once, found {text.count(old)}"
    path.write_text(text.replace(old, new), encoding="utf-8")


def append_fence(root: Path, page: str, language: str, body: str) -> None:
    """Add one fenced block at the end of a page of a scratch copy."""
    path = root / page
    text = path.read_text(encoding="utf-8")
    path.write_text(f"{text}\n```{language}\n{body}\n```\n", encoding="utf-8")
