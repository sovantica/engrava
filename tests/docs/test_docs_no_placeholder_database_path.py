"""No documentation example or example script sets a database path it then ignores.

``open_store``, ``open_read_only`` and ``EngravaManager`` open a path of their
own and ignore the one an ``EngravaConfig`` carries, and the field is optional.
A snippet that builds ``EngravaConfig(database_path=...)`` beside one of them
shows a placeholder the reader then copies. This scan keeps it from coming back.

It looks at every fenced ``python`` block in ``README.md`` and ``docs/`` and at
every script under ``examples/``. A source is flagged when it both builds an
``EngravaConfig`` with a path (by keyword, or as the first positional argument)
and calls an opener or the manager. A source that builds a configuration with a
path and calls neither is left alone.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest

from tests.docs._md_blocks import REPO_ROOT, CodeBlock, all_python_blocks

if TYPE_CHECKING:
    from pathlib import Path

_CONSUMERS = frozenset({"open_store", "open_read_only", "EngravaManager"})
_COMPILE_FLAGS = ast.PyCF_ONLY_AST | ast.PyCF_ALLOW_TOP_LEVEL_AWAIT


def _called_name(call: ast.Call) -> str | None:
    """Return the name a call is made through: ``f(...)`` or ``module.f(...)``."""
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def placeholder_lines(source: str, filename: str) -> list[int]:
    """Return the lines where *source* builds an ``EngravaConfig`` with a path.

    The list is empty when *source* calls neither an opener nor the manager,
    because a configuration with a path is then not a placeholder.
    """
    tree = compile(source, filename, "exec", flags=_COMPILE_FLAGS)
    assert isinstance(tree, ast.Module)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    if not any(_called_name(call) in _CONSUMERS for call in calls):
        return []
    return sorted(
        call.lineno
        for call in calls
        if _called_name(call) == "EngravaConfig"
        and (call.args or any(keyword.arg == "database_path" for keyword in call.keywords))
    )


def _example_scripts() -> list[Path]:
    return sorted((REPO_ROOT / "examples").glob("*.py"))


_BLOCKS = all_python_blocks()
_SCRIPTS = _example_scripts()


@pytest.mark.parametrize("block", _BLOCKS, ids=[block.location for block in _BLOCKS])
def test_doc_block_sets_no_placeholder_database_path(block: CodeBlock) -> None:
    """A documentation block gives an opener or the manager a path-less configuration."""
    lines = placeholder_lines(block.body, block.location)
    assert lines == [], (
        f"{block.location} builds EngravaConfig with a database path beside an opener or "
        f"the manager (block lines {lines}); the opener's own path wins, so drop it."
    )


@pytest.mark.parametrize("script", _SCRIPTS, ids=[path.name for path in _SCRIPTS])
def test_example_script_sets_no_placeholder_database_path(script: Path) -> None:
    """An example script gives an opener or the manager a path-less configuration."""
    lines = placeholder_lines(script.read_text(encoding="utf-8"), script.name)
    assert lines == [], (
        f"examples/{script.name} builds EngravaConfig with a database path beside an "
        f"opener or the manager (lines {lines}); the opener's own path wins, so drop it."
    )


def test_the_scan_reaches_the_openers() -> None:
    """A scan that found no opener anywhere would pass for the wrong reason."""
    in_docs = [b for b in _BLOCKS if any(name in b.body for name in _CONSUMERS)]
    in_examples = [s for s in _SCRIPTS if "open_store(" in s.read_text(encoding="utf-8")]
    assert len(in_docs) >= 20
    assert len(in_examples) >= 4


class TestTheDetector:
    """The detector flags what it should and nothing else."""

    def test_a_keyword_path_beside_open_store_is_flagged(self) -> None:
        source = (
            "config = EngravaConfig(database_path=Path('x.db'))\n"
            "async with open_store('x.db', config=config) as store:\n"
            "    ...\n"
        )
        assert placeholder_lines(source, "snippet") == [1]

    def test_a_positional_path_beside_the_manager_is_flagged(self) -> None:
        source = (
            "base = engrava.EngravaConfig(Path('x.db'))\n"
            "manager = EngravaManager(base_config=base)\n"
        )
        assert placeholder_lines(source, "snippet") == [1]

    def test_a_path_beside_open_read_only_is_flagged(self) -> None:
        source = (
            "config = EngravaConfig(database_path=Path('x.db'))\n"
            "async with open_read_only('x.db', config=config) as view:\n"
            "    ...\n"
        )
        assert placeholder_lines(source, "snippet") == [1]

    def test_a_pathless_configuration_is_not_flagged(self) -> None:
        source = (
            "config = EngravaConfig(wal_mode=False)\n"
            "async with open_store('x.db', config=config) as store:\n"
            "    ...\n"
        )
        assert placeholder_lines(source, "snippet") == []

    def test_a_path_with_no_opener_or_manager_is_not_flagged(self) -> None:
        assert placeholder_lines("config = EngravaConfig(database_path=Path('x.db'))\n", "s") == []
