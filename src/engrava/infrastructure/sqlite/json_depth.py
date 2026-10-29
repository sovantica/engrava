"""The deepest nesting the running SQLite accepts as JSON, measured once.

SQLite's JSON functions refuse a document nested deeper than a limit, and the limit
is not one number: releases before 3.42 accept 2000 levels, later ones 1000, and a
build may set its own (``SQLITE_JSON_MAX_DEPTH``). Code that must agree with
``json_valid`` on which stored documents are JSON (the partition key of a scope)
therefore asks the library it runs on instead of carrying a number.
"""

from __future__ import annotations

import functools
import sqlite3
from typing import Final

#: Where the search stops: a library that accepts more is reported at this depth.
#: Python's own JSON decoder gives out near it, so a deeper document is unreadable
#: here anyway.
_PROBE_CEILING: Final = 10_000


def probe_json_max_depth(connection: sqlite3.Connection, *, ceiling: int = _PROBE_CEILING) -> int:
    """Return the deepest nesting of arrays that ``connection``'s ``json_valid`` accepts.

    A binary search over ``[[...]]`` documents, which assumes what holds for every
    SQLite release: a document is valid up to the limit and invalid beyond it.

    Args:
        connection: Any connection to the SQLite library to measure.
        ceiling: The deepest nesting to try.

    Returns:
        The largest depth ``json_valid`` accepts, or ``ceiling`` when it accepts that
        too. The outermost array counts as depth 1.

    Raises:
        sqlite3.OperationalError: If ``json_valid`` does not accept even one array.

    """

    def accepts(depth: int) -> bool:
        document = "[" * depth + "]" * depth
        return bool(connection.execute("SELECT json_valid(?)", (document,)).fetchone()[0])

    if not accepts(1):
        msg = "json_valid does not accept an empty array"
        raise sqlite3.OperationalError(msg)
    low, high = 1, ceiling
    while low < high:
        middle = (low + high + 1) // 2
        if accepts(middle):
            low = middle
        else:
            high = middle - 1
    return low


@functools.cache
def sqlite_json_max_depth() -> int:
    """Return the deepest nesting the running SQLite's ``json_valid`` accepts.

    Measured on first use, on a throwaway in-memory connection of the same
    ``sqlite3`` library the store's driver uses, and kept for the life of the
    process: the limit belongs to the library, not to a database.

    Returns:
        The limit; see :func:`probe_json_max_depth`.

    """
    connection = sqlite3.connect(":memory:")
    try:
        return probe_json_max_depth(connection)
    finally:
        connection.close()
