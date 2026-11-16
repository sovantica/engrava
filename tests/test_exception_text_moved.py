"""The exception describers live below the CLI, and the CLI module re-exports the same objects."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import engrava.cli.exception_reporting as cli_module
import engrava.infrastructure.exception_text as library_module

_FUNCTIONS = (
    "_describe_exception",
    "_describe_for_log",
    "_frame_only_stack",
    "_frame_line",
    "_exception_text",
    "_terminal_exception_text",
    "_exception_type_name",
    "_type_name",
)
_CONSTANTS = ("_UNAVAILABLE", "_STR_RAISED", "_TYPE_NAME_UNAVAILABLE")


@pytest.mark.parametrize("name", [*_FUNCTIONS, *_CONSTANTS])
def test_the_cli_module_re_exports_the_library_object(name: str) -> None:
    """Each name is importable from both modules and is one object, not a copy."""
    assert getattr(cli_module, name) is getattr(library_module, name)


@pytest.mark.parametrize("name", _FUNCTIONS)
def test_a_describer_is_defined_in_the_library_module(name: str) -> None:
    """The definition lives in the library module, not in the CLI package."""
    assert getattr(library_module, name).__module__ == "engrava.infrastructure.exception_text"


def test_the_library_module_imports_nothing_from_the_cli() -> None:
    """The describers stay below the CLI: the library module imports no ``engrava.cli`` name."""
    assert library_module.__file__ is not None
    tree = ast.parse(Path(library_module.__file__).read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.append(node.module)
        elif isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
    assert imported
    assert [name for name in imported if name.split(".")[:2] == ["engrava", "cli"]] == []
