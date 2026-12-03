"""JSON documents of a chosen nesting depth, for the tests of the nesting limit."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from engrava.domain.scope import MALFORMED_SCOPE_KEY, scope_key_of_value

if TYPE_CHECKING:
    from collections.abc import Callable

    from engrava.domain.scope import ScopeKey


def nested_objects(depth: int) -> str:
    """``depth`` objects inside one another."""
    return '{"a":' * depth + "1" + "}" * depth


def nested_arrays(depth: int) -> str:
    """``depth`` arrays inside one another."""
    return "[" * depth + "1" + "]" * depth


def alternating(depth: int) -> str:
    """``depth`` containers inside one another, objects and arrays in turn."""
    opening = ['{"a":' if level % 2 == 0 else "[" for level in range(depth)]
    closing = ["}" if level % 2 == 0 else "]" for level in range(depth)]
    return "".join(opening) + "1" + "".join(reversed(closing))


def scope_beside_a_deep_key(depth: int) -> str:
    """A top-level ``scope`` of ``a`` and ``depth`` levels in all, below another key."""
    return '{"scope":"a","x":' + "[" * (depth - 1) + "1" + "]" * (depth - 1) + "}"


def with_siblings(shape: Callable[[int], str], depth: int, siblings: int) -> str:
    """``shape`` at ``depth`` levels in all, beside ``siblings`` empty arrays.

    The brackets outnumber any limit at least as small as ``siblings``, whatever the
    depth, so a reader that skips a text with few brackets has to look at this one.
    """
    return "[" + shape(depth - 1) + "," + ",".join(["[]"] * siblings) + "]"


def python_decodes(document: str) -> bool:
    """Whether this interpreter's ``json.loads`` decodes ``document``.

    On Python 3.11 the C scanner is bound by the recursion limit, so a document nested
    close to it (1000 levels by default) raises ``RecursionError``; 3.12 and later decode
    it. A document the interpreter cannot decode gets the malformed key from
    ``scope_key_of_json`` whatever SQLite says of it, so a test that expects a document
    within SQLite's limit to keep its scope asks here first.
    """
    try:
        json.loads(document)
    except RecursionError:
        return False
    return True


def scope_a_where_decoded(document: str) -> ScopeKey:
    """The key of ``document``, a valid one within SQLite's limit whose ``scope`` is ``a``.

    That scope where the interpreter decodes the document, else the malformed key.
    """
    return scope_key_of_value("a") if python_decodes(document) else MALFORMED_SCOPE_KEY


SHAPES: dict[str, Callable[[int], str]] = {
    "objects": nested_objects,
    "arrays": nested_arrays,
    "alternating": alternating,
    "scope-beside-a-deep-key": scope_beside_a_deep_key,
}
